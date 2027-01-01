"""Implementasi provider untuk API OpenAI-compatible (Groq, OpenRouter, OpenAI, dll)."""

import json
from typing import Any

import httpx

from ciphermind.providers.base import LLMProvider, LLMResponse, Message, ToolCall


class OpenAIAPIProvider(LLMProvider):
    """Menghubungkan CipherMind ke endpoint /chat/completions standar OpenAI."""

    def __init__(
        self,
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = "llama-3.3-70b-versatile",
        api_key: str = "",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._client = client

    def _to_openai_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Mengonversi daftar Message internal ke format OpenAI /chat/completions."""
        converted: list[dict[str, Any]] = []
        for msg in messages:
            payload: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
            }
            if msg.tool_calls:
                payload["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool" and msg.tool_call_id:
                payload["tool_call_id"] = msg.tool_call_id
            converted.append(payload)
        return converted

    def _parse_tool_calls(self, raw_calls: list[dict[str, Any]]) -> list[ToolCall]:
        """Memparsing daftar tool_calls dari respons OpenAI menjadi objek ToolCall."""
        parsed: list[ToolCall] = []
        for idx, item in enumerate(raw_calls):
            func = item.get("function", {})
            raw_args = func.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            else:
                args = raw_args if isinstance(raw_args, dict) else {}

            parsed.append(
                ToolCall(
                    id=item.get("id") or f"openai_call_{idx}",
                    name=func.get("name", ""),
                    arguments=args,
                )
            )
        return parsed

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        """Mengirim permintaan chat completions ke API OpenAI-compatible."""
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        url = f"{self.base_url}/chat/completions"
        if self._client is not None:
            response = self._client.post(url, headers=headers, json=body, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=body)

        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or [{}]
        msg_data = choices[0].get("message", {})

        return LLMResponse(
            content=msg_data.get("content") or "",
            tool_calls=self._parse_tool_calls(msg_data.get("tool_calls") or []),
            model=data.get("model", self.model),
            raw=data,
        )
