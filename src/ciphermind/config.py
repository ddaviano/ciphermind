"""Loader konfigurasi berbasis Pydantic dan YAML untuk CipherMind."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ciphermind.providers.base import LLMProvider
from ciphermind.providers.ollama import OllamaProvider
from ciphermind.providers.openai_api import OpenAIAPIProvider


class AgentConfig(BaseModel):
    """Pengaturan perilaku loop ReAct/tool-calling agent."""

    max_iterations: int = Field(default=10, ge=1, le=50)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class OllamaConfig(BaseModel):
    """Pengaturan koneksi ke server Ollama lokal."""

    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5-coder:7b"
    timeout: float = 600.0


class OpenAIAPIConfig(BaseModel):
    """Pengaturan koneksi ke API OpenAI-compatible (Groq, OpenRouter, OpenAI)."""

    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "llama-3.3-70b-versatile"
    api_key_env: str = "CIPHERMIND_API_KEY"
    timeout: float = 60.0


class ProvidersConfig(BaseModel):
    """Kumpulan konfigurasi seluruh provider LLM yang didukung."""

    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openai_api: OpenAIAPIConfig = Field(default_factory=OpenAIAPIConfig)


class Settings(BaseModel):
    """Konfigurasi root CipherMind yang dimuat dari config/settings.yaml."""

    active_provider: Literal["ollama", "openai_api"] = "ollama"
    agent: AgentConfig = Field(default_factory=AgentConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    """Membaca file YAML konfigurasi dan memvalidasinya dengan Pydantic.

    Jika file tidak ditemukan, mengembalikan Settings default.
    """
    config_path = Path(path)
    if not config_path.exists():
        return Settings()

    with config_path.open("r", encoding="utf-8") as fh:
        raw_data = yaml.safe_load(fh) or {}

    return Settings.model_validate(raw_data)


def create_provider(settings: Settings) -> LLMProvider:
    """Factory function untuk membuat instance LLMProvider sesuai active_provider.

    Pola Factory ini memisahkan logika pemilihan backend dari kode Agent.
    """
    if settings.active_provider == "ollama":
        cfg = settings.providers.ollama
        return OllamaProvider(
            base_url=cfg.base_url,
            model=cfg.model,
            timeout=cfg.timeout,
        )

    cfg = settings.providers.openai_api
    api_key = os.environ.get(cfg.api_key_env, "")
    return OpenAIAPIProvider(
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=api_key,
        timeout=cfg.timeout,
    )
