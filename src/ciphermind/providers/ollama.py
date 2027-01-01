"""Implementasi provider untuk server Ollama lokal (/api/chat)."""

import json
import re
from typing import Any

import httpx

from ciphermind.providers.base import LLMProvider, LLMResponse, Message, ToolCall


class OllamaProvider(LLMProvider):
    """Menghubungkan CipherMind ke model lokal yang berjalan di Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5-coder:7b",
        timeout: float = 600.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = client

    def _to_ollama_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Mengonversi daftar Message internal ke format JSON /api/chat milik Ollama."""
        converted: list[dict[str, Any]] = []
        for msg in messages:
            payload: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
            }
            if msg.tool_calls:
                payload["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool" and msg.name:
                payload["tool_name"] = msg.name
            converted.append(payload)
        return converted

    def _parse_tool_calls(self, raw_calls: list[dict[str, Any]]) -> list[ToolCall]:
        """Menormalisasi daftar tool_calls dari respons Ollama menjadi objek ToolCall."""
        parsed: list[ToolCall] = []
        for idx, item in enumerate(raw_calls):
            func = item.get("function", {})
            raw_args = func.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            else:
                args = raw_args if isinstance(raw_args, dict) else {}

            parsed.append(
                ToolCall(
                    id=item.get("id") or f"ollama_call_{idx}",
                    name=func.get("name", ""),
                    arguments=args,
                )
            )
        return parsed

    def _parse_content_tool_call(
        self,
        content: str,
        tools: list[dict[str, Any]] | None,
    ) -> ToolCall | None:
        """Mengonversi JSON tool call tunggal di content jika namanya terdaftar."""
        if not tools:
            return None

        cleaned = content.strip()
        fenced = re.fullmatch(r"```json\s*(.*?)\s*```", cleaned, re.IGNORECASE | re.DOTALL)
        if fenced:
            cleaned = fenced.group(1).strip()

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None
        name = payload.get("name")
        arguments = payload.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return None

        available_names: set[str] = set()
        for tool in tools:
            function = tool.get("function")
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                available_names.add(function["name"])
        if name not in available_names:
            return None

        return ToolCall(id="ollama_content_call_0", name=name, arguments=arguments)

    def _tool_fallback_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Tambahkan protokol JSON tool-call untuk model tanpa native tool calling."""
        tool_specs = []
        for tool in tools:
            function = tool.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                continue
            tool_specs.append(
                {
                    "name": function["name"],
                    "parameters": function.get("parameters", {}),
                }
            )
        instruction = (
            "Native tool calling tidak tersedia. Jika ingin memanggil tool, balas hanya "
            'dengan satu objek JSON berbentuk {"name":"<nama_tool>","arguments":{...}}. '
            "Jangan gunakan markdown atau teks lain. Tool yang tersedia beserta parameter: "
            f"{json.dumps(tool_specs, ensure_ascii=False, separators=(',', ':'))}"
        )
        updated = [dict(message) for message in messages]
        system_message = next((message for message in updated if message["role"] == "system"), None)
        if system_message is None:
            updated.insert(0, {"role": "system", "content": instruction})
        else:
            system_message["content"] = f"{system_message['content']}\n\n{instruction}"
        return updated

    def _post_chat(self, client: httpx.Client, body: dict[str, Any]) -> httpx.Response:
        return client.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)

    def _post_chat_with_tool_fallback(
        self,
        client: httpx.Client,
        body: dict[str, Any],
        tools: list[dict[str, Any]] | None,
    ) -> httpx.Response:
        response = self._post_chat(client, body)
        if (
            tools
            and response.status_code == 400
            and "does not support tools" in response.text.casefold()
        ):
            body = dict(body)
            body.pop("tools", None)
            body["messages"] = self._tool_fallback_messages(body["messages"], tools)
            response = self._post_chat(client, body)
        return response

    def is_available(self) -> bool:
        """Mengecek apakah server Ollama lokal sedang aktif dan dapat dijangkau."""
        try:
            if self._client is not None:
                resp = self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            else:
                with httpx.Client(timeout=5.0) as client:
                    resp = client.get(f"{self.base_url}/api/tags")
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        """Mengirim permintaan chat (non-streaming) ke Ollama /api/chat."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_ollama_messages(messages),
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            body["tools"] = tools

        if self._client is not None:
            response = self._post_chat_with_tool_fallback(self._client, body, tools)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = self._post_chat_with_tool_fallback(client, body, tools)

        response.raise_for_status()
        data = response.json()
        msg_data = data.get("message", {})
        content = msg_data.get("content") or ""
        tool_calls = self._parse_tool_calls(msg_data.get("tool_calls") or [])
        if not tool_calls:
            content_tool_call = self._parse_content_tool_call(content, tools)
            if content_tool_call is not None:
                tool_calls = [content_tool_call]
                content = ""

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=data.get("model", self.model),
            raw=data,
        )
