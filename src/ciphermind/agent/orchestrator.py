"""Orchestrator ReAct / Tool-Calling Loop untuk memecahkan encoding berlapis dan analisis CTF."""

import json
import re
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from ciphermind.agent.prompts import DEFAULT_SYSTEM_PROMPT
from ciphermind.agent.tools import ToolRegistry, build_default_registry
from ciphermind.providers.base import LLMProvider, Message, ToolCall

_CTF_FLAG_RE = re.compile(
    r"\b([A-Za-z0-9_]{2,32})\{([A-Za-z0-9_!@#$%^&*()+=\-.,:;/?'\" ]+)\}"
)
_OFFICIAL_FLAG_PREFIXES = frozenset(
    {"ctf", "academy", "htb", "picoctf", "flag", "ductf", "uiuctf", "csaw", "seccon"}
)
_FAKE_TOOL_RESPONSE_TAG_RE = re.compile(r"</?tool_response>", re.IGNORECASE)

_REFUSAL_RE = re.compile(
    r"(?:i'?m sorry|i cannot assist|i can'?t assist|"
    r"unable to (?:help|assist)|as an ai(?: language)? model)",
    re.IGNORECASE,
)

_CODE_BLOCK_RE = re.compile(r"```[A-Za-z0-9_+\-.]*[^\S\n]*\r?\n?(.*?)```", re.DOTALL)

AgentStatus = Literal["solved", "unsolved", "refused", "max_iterations"]


class AgentStep(BaseModel):
    """Catatan satu iterasi dalam loop ReAct/tool-calling."""

    iteration: int
    thought: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)


class AgentResult(BaseModel):
    """Hasil akhir eksekusi AgentOrchestrator (termasuk metrik untuk eksperimen jurnal)."""

    success: bool
    final_answer: str
    iterations: int
    latency_seconds: float
    extracted_flag: str | None = None
    status: AgentStatus = "unsolved"
    steps: list[AgentStep] = Field(default_factory=list)


def _extract_flag(text: str) -> str | None:
    """Mencari flag dengan prefix kompetisi resmi dari teks.

    Placeholder literal seperti ``CTF{...}`` atau ``FLAG{...}`` diabaikan agar tidak
    dianggap sebagai flag valid.
    """
    for match in _CTF_FLAG_RE.finditer(text):
        candidate = match.group(0)
        prefix = match.group(1).casefold()
        inner = match.group(2)
        if prefix not in _OFFICIAL_FLAG_PREFIXES:
            continue
        if inner and inner != "...":
            return candidate
    return None


def _find_unofficial_flag(text: str) -> str | None:
    """Mencari flag-like string yang harus dianalisis, bukan dianggap flag valid."""
    for match in _CTF_FLAG_RE.finditer(text):
        if match.group(1).casefold() not in _OFFICIAL_FLAG_PREFIXES and match.group(2) != "...":
            return match.group(0)
    return None


def _try_parse_inline_tool_call(content: str, available_tools: set[str]) -> list[ToolCall]:
    """Fallback parser jika model lokal menulis satu atau lebih JSON tool call di dalam content."""
    decoder = json.JSONDecoder()
    calls: list[ToolCall] = []
    idx = 0
    length = len(content)

    while idx < length:
        brace_pos = content.find("{", idx)
        if brace_pos == -1:
            break
        try:
            data, end_pos = decoder.raw_decode(content, brace_pos)
            idx = end_pos
        except json.JSONDecodeError:
            idx = brace_pos + 1
            continue

        if isinstance(data, dict):
            name = data.get("name")
            args = data.get("arguments", {})
            if isinstance(name, str) and name in available_tools and isinstance(args, dict):
                calls.append(ToolCall(id=f"inline_call_{len(calls)}", name=name, arguments=args))

    return calls


class AgentOrchestrator:
    """Mengatur siklus berpikir -> panggil tool -> observasi hasil hingga tugas selesai."""

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry | None = None,
        max_iterations: int = 10,
        temperature: float = 0.0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry or build_default_registry()
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.status_callback = status_callback

    def _notify(self, message: str, callback: Callable[[str], None] | None) -> None:
        """Meneruskan status progres saat ini ke callback (misalnya spinner CLI)."""
        if callback is not None:
            try:
                callback(message)
            except Exception:
                pass

    def run(
        self,
        task: str,
        status_callback: Callable[[str], None] | None = None,
    ) -> AgentResult:
        """Menjalankan loop ReAct/tool-calling untuk menyelesaikan input tantangan."""
        start_time = time.perf_counter()
        callback = status_callback or self.status_callback
        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task),
        ]
        tools_schema = self.registry.get_schemas()
        available_names = set(self.registry.list_names())

        steps: list[AgentStep] = []
        last_observed_text = ""
        nudge_count = 0
        code_nudge_count = 0
        tool_format_nudge_count = 0

        for iteration in range(1, self.max_iterations + 1):
            self._notify(f"Iteration {iteration:02d} // waiting for LLM response...", callback)
            response = self.provider.chat(
                messages=messages,
                tools=tools_schema,
                temperature=self.temperature,
            )

            if (
                not response.tool_calls
                and _FAKE_TOOL_RESPONSE_TAG_RE.search(response.content)
                and _extract_flag(last_observed_text) is None
            ):
                if iteration < self.max_iterations and tool_format_nudge_count < 2:
                    tool_format_nudge_count += 1
                    self._notify(
                        f"Iteration {iteration:02d} // nudging model to use an official tool call...",
                        callback,
                    )
                    messages.append(Message(role="assistant", content=response.content))
                    messages.append(
                        Message(
                            role="user",
                            content=(
                                "Tag <tool_response> dalam teks bukan hasil tool yang sah. "
                                "Jangan menulis atau meniru tag tersebut; panggil tool yang tersedia "
                                "secara resmi melalui function/tool calling JSON. Jangan menulis nama "
                                "tool sebagai pemanggilan fungsi Python atau blok markdown."
                            ),
                        )
                    )
                    steps.append(
                        AgentStep(iteration=iteration, thought="[auto-nudge: fake tool_response tags]")
                    )
                    continue

                self._notify(
                    f"Iteration {iteration:02d} // invalid tool-call format; stopping agent...",
                    callback,
                )
                steps.append(
                    AgentStep(iteration=iteration, thought="[format violation: fake tool_response tags]")
                )
                return AgentResult(
                    success=False,
                    final_answer=(
                        "Respons model melanggar format: tag tool_response ditulis sebagai teks, "
                        "bukan pemanggilan tool resmi."
                    ),
                    iterations=iteration,
                    latency_seconds=round(time.perf_counter() - start_time, 4),
                    extracted_flag=None,
                    status="unsolved",
                    steps=steps,
                )

            tool_calls = response.tool_calls
            used_inline_fallback = False
            if not tool_calls and response.content:
                tool_calls = _try_parse_inline_tool_call(response.content, available_names)
                used_inline_fallback = bool(tool_calls)

            if not tool_calls:
                final_text = response.content.strip()

                if (
                    code_nudge_count > 0
                    and _extract_flag(final_text) is None
                    and _extract_flag(last_observed_text) is None
                ):
                    self._notify(
                        f"Iteration {iteration:02d} // invalid response after format warning; stopping agent...",
                        callback,
                    )
                    steps.append(
                        AgentStep(
                            iteration=iteration,
                            thought="[format violation: no tool call or verified flag after code warning]",
                        )
                    )
                    return AgentResult(
                        success=False,
                        final_answer=(
                            "UNSOLVED: model tidak memanggil tool resmi atau memberikan flag "
                            "terverifikasi setelah satu peringatan format."
                        ),
                        iterations=iteration,
                        latency_seconds=round(time.perf_counter() - start_time, 4),
                        extracted_flag=None,
                        status="unsolved",
                        steps=steps,
                    )

                if _REFUSAL_RE.search(final_text):
                    self._notify(
                        f"Iteration {iteration:02d} // safety refusal detected; stopping agent...",
                        callback,
                    )
                    steps.append(AgentStep(iteration=iteration, thought=f"[refusal] {final_text}"))
                    return AgentResult(
                        success=False,
                        final_answer=final_text,
                        iterations=iteration,
                        latency_seconds=round(time.perf_counter() - start_time, 4),
                        extracted_flag=None,
                        status="refused",
                        steps=steps,
                    )

                tool_flag = _extract_flag(last_observed_text)
                response_flag = _extract_flag(final_text)
                flag = response_flag or tool_flag
                unofficial_flag = _find_unofficial_flag(final_text) or _find_unofficial_flag(
                    last_observed_text
                )

                code_block = None if flag is not None else _CODE_BLOCK_RE.search(final_text)
                if (
                    code_block is not None
                    and iteration < self.max_iterations
                    and code_nudge_count < 1
                ):
                    code_nudge_count += 1
                    self._notify(
                        f"Iteration {iteration:02d} // nudging model to execute code via run_python_solver...",
                        callback,
                    )
                    messages.append(Message(role="assistant", content=final_text))
                    messages.append(
                        Message(
                            role="user",
                            content=(
                                "Anda membalas dengan blok kode markdown alih-alih mengeksekusinya. "
                                "Jangan menulis `bruteforce_caesar(...)`, `rot13(...)`, atau "
                                "`peel_encoding_layers(...)` sebagai pemanggilan fungsi Python. "
                                "Panggil tool yang dibutuhkan melalui function/tool calling JSON resmi; "
                                "gunakan `run_python_solver` hanya untuk kode Python solver sebenarnya."
                            ),
                        )
                    )
                    steps.append(
                        AgentStep(iteration=iteration, thought="[auto-nudge: markdown code block]")
                    )
                    continue

                if flag is None and iteration < self.max_iterations and nudge_count < 2:
                    nudge_count += 1
                    self._notify(
                        f"Iteration {iteration:02d} // nudging model to call available tools...",
                        callback,
                    )
                    messages.append(Message(role="assistant", content=final_text))
                    if unofficial_flag is not None:
                        prefix = unofficial_flag.split("{", 1)[0]
                        nudge_text = (
                            f"Prefix '{prefix}' bukan prefix flag kompetisi resmi. Perlakukan "
                            "kandidat tersebut sebagai ciphertext. Panggil `bruteforce_caesar` "
                            "secara langsung lewat function/tool calling JSON resmi, bukan dengan "
                            "menulis `bruteforce_caesar(...)` di kode Python atau markdown, untuk "
                            "memeriksa pergeseran Caesar/ROT13."
                        )
                        nudge_thought = "[auto-nudge: non-standard flag prefix]"
                    else:
                        nudge_text = (
                            "Jangan hanya menjelaskan atau menuliskan blok kode teks. Panggil tool "
                            "yang tersedia melalui mekanisme function/tool calling JSON resmi; "
                            "jangan menulis nama tool seperti `bruteforce_caesar(...)`, `rot13(...)`, "
                            "atau `peel_encoding_layers(...)` sebagai fungsi Python. Gunakan "
                            "`run_python_solver` hanya untuk kode Python solver."
                        )
                        nudge_thought = "[auto-nudge: no tool call]"
                    messages.append(
                        Message(role="user", content=nudge_text)
                    )
                    steps.append(AgentStep(iteration=iteration, thought=nudge_thought))
                    continue

                self._notify(f"Iteration {iteration:02d} // final answer ready.", callback)
                elapsed = round(time.perf_counter() - start_time, 4)
                steps.append(AgentStep(iteration=iteration, thought=final_text))
                return AgentResult(
                    success=flag is not None,
                    final_answer=(
                        f"Flag berhasil ditemukan dan diverifikasi: {flag}"
                        if flag is not None
                        else final_text
                    ),
                    iterations=iteration,
                    latency_seconds=elapsed,
                    extracted_flag=flag,
                    status="solved" if flag is not None else "unsolved",
                    steps=steps,
                )

            nudge_count = 0

            messages.append(
                Message(
                    role="assistant",
                    content="" if used_inline_fallback else response.content,
                    tool_calls=tool_calls,
                )
            )

            step_calls: list[dict[str, Any]] = []
            step_results: list[dict[str, Any]] = []

            for tc in tool_calls:
                label = (
                    "running solver in sandbox"
                    if tc.name == "run_python_solver"
                    else f"calling {tc.name}"
                )
                self._notify(f"Iteration {iteration:02d} // {label}...", callback)
                output_json = self.registry.execute(tc.name, tc.arguments)
                last_observed_text = f"{last_observed_text}\n{output_json}"
                step_calls.append({"id": tc.id, "name": tc.name, "arguments": tc.arguments})
                step_results.append({"tool_call_id": tc.id, "name": tc.name, "output": output_json})

                messages.append(
                    Message(
                        role="tool",
                        content=output_json,
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )

            steps.append(
                AgentStep(
                    iteration=iteration,
                    thought=response.content,
                    tool_calls=step_calls,
                    tool_results=step_results,
                )
            )

        self._notify("Max iterations reached; stopping agent.", callback)
        elapsed = round(time.perf_counter() - start_time, 4)
        return AgentResult(
            success=False,
            final_answer="Batas maksimum iterasi tercapai sebelum agent menyelesaikan tugas.",
            iterations=self.max_iterations,
            latency_seconds=elapsed,
            extracted_flag=_extract_flag(last_observed_text),
            status="max_iterations",
            steps=steps,
        )
