from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str = Field(
        ..., description="ID unik pemanggilan tool (digunakan untuk mencocokkan hasil)."
    )
    name: str = Field(..., description="Nama fungsi tool yang dipanggil.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Argumen JSON yang sudah diparsing menjadi dict.",
    )


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMProvider(ABC):
    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        pass
