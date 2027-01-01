"""Modul deteksi pola hash dan encoding secara deterministik.

Deteksi dilakukan dengan menggabungkan tiga sinyal utama:
1. Panjang string dan format struktural (regex prefix/separator).
2. Charset (himpunan karakter yang digunakan, misal hex vs base64).
3. Shannon entropy & validasi decode (misal mencoba decode Base64/JSON pada JWT).
"""

import base64
import binascii
import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from ciphermind.core.entropy import shannon_entropy

_ARGON2_RE = re.compile(
    r"^\$argon2(id|i|d)\$v=\d+\$m=\d+,t=\d+,p=\d+\$[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+$"
)
_BCRYPT_RE = re.compile(r"^\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}$")
_HEX_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]+$")
_URL_ENC_RE = re.compile(r"%[0-9a-fA-F]{2}")
_JWT_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*$")
_BASE64_STD_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_BASE64_URL_RE = re.compile(r"^[A-Za-z0-9_-]+={0,2}$")
_BASE32_RE = re.compile(r"^[A-Za-z2-7]+={0,6}$")
_DECIMAL_ASCII_RE = re.compile(r"^[0-9]{1,3}(?:\s+[0-9]{1,3})+$")
_BRACED_FLAG_RE = re.compile(r"^([A-Za-z0-9_]{2,15})\{[^}]+\}$")
_STANDARD_FLAG_PREFIXES = {"ctf", "htb", "picoctf", "flag", "academy"}

_HEX_HASH_LENGTHS: dict[int, str] = {
    32: "MD5",
    40: "SHA-1",
    64: "SHA-256",
}


class DetectionResult(BaseModel):
    """Hasil deteksi kandidat tipe data (hash atau encoding)."""

    kind: Literal["hash", "encoding"] = Field(..., description="Kategori temuan: hash atau encoding.")
    name: str = Field(..., description="Nama algoritma hash atau skema encoding.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Skor keyakinan (0.0 - 1.0).")
    entropy: float = Field(..., ge=0.0, description="Shannon entropy dari string input.")
    reason: str = Field(..., description="Penjelasan singkat mengapa pola ini cocok.")


def _decode_jwt_part(segment: str) -> dict | None:
    """Mencoba mendekode satu segmen JWT (Base64url tanpa padding) menjadi JSON dict."""
    padded = segment + "=" * (-len(segment) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def detect_hash(text: str) -> list[DetectionResult]:
    """Mendeteksi apakah string cocok dengan pola hash populer.

    Mendukung: MD5, SHA-1, SHA-256, Bcrypt, dan Argon2.

    Args:
        text: String kandidat hash (spasi awal/akhir akan diabaikan).

    Returns:
        Daftar DetectionResult yang terurut dari confidence tertinggi.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    entropy = shannon_entropy(cleaned)
    results: list[DetectionResult] = []

    if _ARGON2_RE.match(cleaned):
        results.append(
            DetectionResult(
                kind="hash",
                name="Argon2",
                confidence=0.99,
                entropy=entropy,
                reason="Matches the standard PHC Argon2 format ($argon2id/$argon2i/$argon2d).",
            )
        )

    if _BCRYPT_RE.match(cleaned):
        results.append(
            DetectionResult(
                kind="hash",
                name="Bcrypt",
                confidence=0.99,
                entropy=entropy,
                reason="Matches a Bcrypt prefix ($2a$/$2b$/$2y$) and the standard 60-character length.",
            )
        )

    hex_body = cleaned[2:] if cleaned.lower().startswith("0x") else cleaned
    if re.fullmatch(r"[0-9a-fA-F]+", hex_body) and len(hex_body) in _HEX_HASH_LENGTHS:
        algo_name = _HEX_HASH_LENGTHS[len(hex_body)]
        if entropy >= 3.0:
            confidence = 0.88
            reason = f"Valid {len(hex_body)}-character hexadecimal string with high entropy ({entropy:.2f})."
        else:
            confidence = 0.45
            reason = (
                f"The {len(hex_body)}-character hexadecimal length matches {algo_name}, "
                f"but entropy is low ({entropy:.2f})."
            )
        results.append(
            DetectionResult(
                kind="hash",
                name=algo_name,
                confidence=confidence,
                entropy=entropy,
                reason=reason,
            )
        )

    return sorted(results, key=lambda item: item.confidence, reverse=True)


def detect_encoding(text: str) -> list[DetectionResult]:
    """Mendeteksi apakah string cocok dengan pola encoding umum.

    Mendukung: JWT, URL encoding, Hex, Base64/Base32, Binary, dan Decimal ASCII.

    Args:
        text: String kandidat encoded data.

    Returns:
        Daftar DetectionResult yang terurut dari confidence tertinggi.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    entropy = shannon_entropy(cleaned)
    results: list[DetectionResult] = []

    if _JWT_RE.match(cleaned):
        parts = cleaned.split(".")
        header = _decode_jwt_part(parts[0])
        payload = _decode_jwt_part(parts[1])
        if header is not None and payload is not None:
            results.append(
                DetectionResult(
                    kind="encoding",
                    name="JWT",
                    confidence=0.99,
                    entropy=entropy,
                    reason="Contains three Base64url segments with valid JSON header and payload.",
                )
            )

    url_matches = _URL_ENC_RE.findall(cleaned)
    if url_matches:
        confidence = min(0.95, 0.70 + 0.05 * len(url_matches))
        results.append(
            DetectionResult(
                kind="encoding",
                name="URL",
                confidence=round(confidence, 2),
                entropy=entropy,
                reason=f"Found {len(url_matches)} percent-encoding pattern(s) (%XX).",
            )
        )

    has_prefix = cleaned.lower().startswith("0x")
    hex_body = cleaned[2:] if has_prefix else cleaned
    if _HEX_RE.match(cleaned) and len(hex_body) >= 4 and len(hex_body) % 2 == 0:
        has_hex_letters = any(c in "abcdefABCDEF" for c in hex_body)
        if has_prefix:
            confidence = 0.92
        elif has_hex_letters:
            confidence = 0.80
        else:
            confidence = 0.45

        results.append(
            DetectionResult(
                kind="encoding",
                name="Hex",
                confidence=confidence,
                entropy=entropy,
                reason=f"Hexadecimal character set with an even length ({len(hex_body)} characters).",
            )
        )

    if len(cleaned) >= 4 and len(cleaned) % 4 == 0:
        is_std = bool(_BASE64_STD_RE.match(cleaned))
        is_url = bool(_BASE64_URL_RE.match(cleaned))
        if is_std or is_url:
            try:
                if is_std:
                    base64.b64decode(cleaned.encode("ascii"), validate=True)
                else:
                    base64.urlsafe_b64decode(cleaned.encode("ascii"))

                has_padding = cleaned.endswith("=")
                mixed_case = any(c.islower() for c in cleaned) and any(c.isupper() for c in cleaned)
                if has_padding:
                    confidence = 0.90
                elif mixed_case and len(cleaned) >= 8:
                    confidence = 0.78
                else:
                    confidence = 0.55

                results.append(
                    DetectionResult(
                        kind="encoding",
                        name="Base64",
                        confidence=confidence,
                        entropy=entropy,
                        reason="Passes Base64 character-set validation and decoding (length is a multiple of 4).",
                    )
                )
            except Exception:
                pass

    if len(cleaned) >= 8 and _BASE32_RE.fullmatch(cleaned):
        padded = cleaned.upper() + "=" * (-len(cleaned) % 8)
        try:
            decoded = base64.b32decode(padded, casefold=True).decode("utf-8")
            if decoded.isprintable():
                results.append(
                    DetectionResult(
                        kind="encoding",
                        name="Base32",
                        confidence=0.88,
                        entropy=entropy,
                        reason="Valid Base32 character set; decoded result is printable UTF-8 text.",
                    )
                )
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass

    compact_binary = "".join(cleaned.split())
    binary_groups = cleaned.split()
    if (
        len(compact_binary) >= 8
        and len(compact_binary) % 8 == 0
        and all(bit in "01" for bit in compact_binary)
        and (len(binary_groups) == 1 or all(len(group) == 8 for group in binary_groups))
    ):
        raw = bytes(
            int(compact_binary[index : index + 8], 2)
            for index in range(0, len(compact_binary), 8)
        )
        try:
            decoded = raw.decode("utf-8")
            if decoded.isprintable():
                results.append(
                    DetectionResult(
                        kind="encoding",
                        name="Binary",
                        confidence=0.94,
                        entropy=entropy,
                        reason="Contains 8-bit groups of 0s and 1s that decode to printable UTF-8 text.",
                    )
                )
        except UnicodeDecodeError:
            pass

    if _DECIMAL_ASCII_RE.fullmatch(cleaned):
        values = [int(value) for value in cleaned.split()]
        if all(32 <= value <= 126 for value in values):
            decoded = bytes(values).decode("ascii")
            if decoded.isprintable():
                results.append(
                    DetectionResult(
                        kind="encoding",
                        name="Decimal ASCII",
                        confidence=0.90,
                        entropy=entropy,
                        reason="Space-separated decimal values from 32 to 126 form printable ASCII.",
                    )
                )

    return sorted(results, key=lambda item: item.confidence, reverse=True)


def detect_all(text: str) -> list[DetectionResult]:
    """Menjalankan deteksi hash, encoding, dan pola cipher klasik sekaligus."""
    combined = detect_hash(text) + detect_encoding(text)
    flag_match = _BRACED_FLAG_RE.fullmatch(text.strip())
    if flag_match and flag_match.group(1).casefold() not in _STANDARD_FLAG_PREFIXES:
        combined.append(
            DetectionResult(
                kind="encoding",
                name="caesar_or_rot13",
                confidence=0.85,
                entropy=shannon_entropy(text.strip()),
                reason="Flag-like format with a non-standard prefix; prioritize Caesar/ROT13 checks.",
            )
        )
    return sorted(combined, key=lambda item: item.confidence, reverse=True)
