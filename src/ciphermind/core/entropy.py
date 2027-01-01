"""Modul analisis entropi dan distribusi karakter.

Shannon entropy mengukur tingkat ketidakteraturan (randomness) data dalam satuan bit per simbol:
- Teks bahasa alami (misal Inggris/Indonesia) biasanya memiliki entropi ~3.5 - 5.0 bit/karakter.
- Encoding seperti Hex (16 simbol) maksimal 4.0 bit/karakter; Base64 (64 simbol) maksimal 6.0 bit/karakter.
- Data terenkripsi kuat atau terkompresi mendekati 8.0 bit/byte (untuk data biner 256 nilai).
"""

import math
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field


class CharacterDistribution(BaseModel):
    """Ringkasan statistik distribusi karakter atau byte dari suatu input."""

    total_length: int = Field(..., description="Total jumlah karakter atau byte.")
    unique_count: int = Field(..., description="Jumlah simbol unik yang muncul.")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description="Frekuensi kemunculan setiap simbol (diurutkan dari terbanyak).",
    )
    frequencies: dict[str, float] = Field(
        default_factory=dict,
        description="Proporsi kemunculan setiap simbol (0.0 sampai 1.0).",
    )
    printable_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Rasio karakter ASCII yang dapat dibaca (kode 32-126 plus whitespace umum).",
    )


class EntropyReport(BaseModel):
    """Laporan lengkap analisis entropi untuk membantu klasifikasi data CTF."""

    shannon_entropy: float = Field(..., ge=0.0, description="Nilai Shannon entropy (bit/simbol).")
    max_possible_entropy: float = Field(
        ..., ge=0.0, description="Batas atas teoritis entropi berdasarkan jumlah simbol unik."
    )
    normalized_entropy: float = Field(
        ..., ge=0.0, le=1.0, description="Entropi ternormalisasi (0.0 = seragam, 1.0 = acak sempurna)."
    )
    classification: Literal["empty", "low", "medium", "high"] = Field(
        ..., description="Kategori heuristik tingkat keacakan data."
    )
    distribution: CharacterDistribution


def _to_symbols(data: str | bytes) -> list[str]:
    """Mengubah str atau bytes menjadi daftar simbol string agar bisa diproses seragam.

    Untuk bytes, setiap byte direpresentasikan sebagai hex 2-digit (misal '41' untuk 0x41)
    agar aman dari karakter kontrol atau non-UTF8.
    """
    if isinstance(data, bytes):
        return [f"{byte:02x}" for byte in data]
    return list(data)


def _is_printable_byte(byte_val: int) -> bool:
    """Mengecek apakah nilai byte termasuk ASCII yang dapat dibaca manusia."""
    return 32 <= byte_val <= 126 or byte_val in (9, 10, 13)


def shannon_entropy(data: str | bytes) -> float:
    """Menghitung Shannon entropy: H(X) = -sum(p_i * log2(p_i)).

    Args:
        data: String teks atau data biner (bytes).

    Returns:
        Nilai entropi dalam satuan bit per simbol. Mengembalikan 0.0 jika data kosong.
    """
    if not data:
        return 0.0

    symbols = _to_symbols(data)
    total = len(symbols)
    counts = Counter(symbols)

    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)

    return round(entropy, 6)


def character_distribution(data: str | bytes) -> CharacterDistribution:
    """Menghitung frekuensi dan rasio keterbacaan karakter dari input.

    Args:
        data: String teks atau data biner (bytes).

    Returns:
        Objek CharacterDistribution berisi tabel frekuensi dan metrik dasar.
    """
    if not data:
        return CharacterDistribution(
            total_length=0,
            unique_count=0,
            counts={},
            frequencies={},
            printable_ratio=0.0,
        )

    symbols = _to_symbols(data)
    total = len(symbols)
    ordered_counts = dict(Counter(symbols).most_common())
    frequencies = {sym: round(cnt / total, 6) for sym, cnt in ordered_counts.items()}

    raw_bytes = data if isinstance(data, bytes) else data.encode("utf-8", errors="replace")
    printable_count = sum(1 for b in raw_bytes if _is_printable_byte(b))
    printable_ratio = round(printable_count / len(raw_bytes), 6)

    return CharacterDistribution(
        total_length=total,
        unique_count=len(ordered_counts),
        counts=ordered_counts,
        frequencies=frequencies,
        printable_ratio=printable_ratio,
    )


def analyze_entropy(data: str | bytes) -> EntropyReport:
    """Menghasilkan laporan entropi lengkap beserta klasifikasi heuristiknya.

    Args:
        data: String teks atau data biner (bytes).

    Returns:
        Objek EntropyReport yang menggabungkan nilai entropi dan distribusi karakter.
    """
    dist = character_distribution(data)
    if dist.total_length == 0:
        return EntropyReport(
            shannon_entropy=0.0,
            max_possible_entropy=0.0,
            normalized_entropy=0.0,
            classification="empty",
            distribution=dist,
        )

    entropy = shannon_entropy(data)
    max_entropy = math.log2(dist.unique_count) if dist.unique_count > 1 else 0.0
    normalized = round(entropy / max_entropy, 6) if max_entropy > 0 else 0.0

    if entropy < 2.5:
        classification: Literal["empty", "low", "medium", "high"] = "low"
    elif entropy < 4.8:
        classification = "medium"
    else:
        classification = "high"

    return EntropyReport(
        shannon_entropy=entropy,
        max_possible_entropy=round(max_entropy, 6),
        normalized_entropy=min(normalized, 1.0),
        classification=classification,
        distribution=dist,
    )
