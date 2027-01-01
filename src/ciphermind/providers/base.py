"""Kontrak abstrak (interface) untuk seluruh provider LLM.

Dengan pola Abstract Base Class (ABC), AgentOrchestrator hanya berinteraksi
dengan LLMProvider.chat() tanpa peduli apakah di belakangnya ada Ollama lokal
atau API cloud seperti Groq/OpenRouter.
"""

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """Representasi terstandarisasi dari pemanggilan tool yang diminta oleh LLM."""

    id: str = Field(..., description="ID unik pemanggilan tool (digunakan untuk mencocokkan hasil).")
    name: str = Field(..., description="Nama fungsi tool yang dipanggil.")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="Argumen JSON yang sudah diparsing menjadi dict."
    )


class Message(BaseModel):
    """Satu pesan dalam riwayat percakapan antara user, assistant, dan tool."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    """Respons terstandarisasi dari LLM provider setelah satu kali pemanggilan chat."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMProvider(ABC):
    """Kelas dasar abstrak yang wajib diimplementasikan oleh setiap backend LLM."""

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        """Mengirim riwayat pesan dan daftar schema tool ke model LLM.

        Args:
            messages: Riwayat percakapan terstruktur.
            tools: Daftar JSON Schema tool (format OpenAI function calling).
            temperature: Mengatur tingkat determinisme jawaban (0.0 = paling konsisten).

        Returns:
            LLMResponse berisi teks jawaban dan/atau daftar ToolCall.
        """
