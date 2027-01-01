"""Modul codec deterministik untuk transformasi data kriptografi dasar.

Berisi fungsi encode/decode yang sering muncul pada tantangan CTF:
- Base64, Base32, Base85, dan ASCII85
- Binary, Octal, dan Decimal ASCII
- Hexadecimal (dengan atau tanpa prefix '0x')
- URL encoding
- ROT13 (Caesar cipher dengan pergeseran 13 huruf)
- XOR single-byte, XOR repeating-key, dan bruteforce XOR single-byte
"""

import base64
import binascii
import re
import urllib.parse

from pydantic import BaseModel, Field

from ciphermind.core.classical import bruteforce_caesar

_OFFICIAL_FLAG_PREFIXES = frozenset(
    {"ctf", "academy", "htb", "picoctf", "flag", "ductf", "uiuctf", "csaw", "seccon"}
)
_BRACED_PREFIX_RE = re.compile(r"^([A-Za-z0-9_]{2,32})\{([^}]+)\}$")


class XorCandidate(BaseModel):
    """Kandidat hasil dekripsi XOR single-byte beserta skor keterbacaannya."""

    key: int = Field(..., ge=0, le=255, description="Kunci byte (0-255).")
    key_char: str = Field(..., description="Representasi karakter atau hex dari kunci.")
    plaintext: str = Field(..., description="Hasil dekripsi dalam bentuk teks UTF-8/latin-1.")
    score: float = Field(..., description="Skor heuristik kemiripan dengan teks bahasa Inggris.")


def _ensure_bytes(data: str | bytes) -> bytes:
    """Mengonversi input string menjadi UTF-8 bytes secara konsisten."""
    return data.encode("utf-8") if isinstance(data, str) else data


def _decode_printable_text(raw: bytes) -> str | None:
    """Mengembalikan teks UTF-8 yang dapat dicetak; menolak bytes lain."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return decoded if decoded.strip().isprintable() else None


def encode_base64(data: str | bytes, urlsafe: bool = False) -> str:
    """Mengubah teks atau bytes menjadi string Base64."""
    raw = _ensure_bytes(data)
    encoded = base64.urlsafe_b64encode(raw) if urlsafe else base64.b64encode(raw)
    return encoded.decode("ascii")


def decode_base64(text: str, urlsafe: bool = False) -> bytes:
    """Mendekode string Base64 menjadi bytes.

    Otomatis menambahkan padding '=' jika hilang (sering terjadi pada varian CTF/JWT).

    Raises:
        ValueError: Jika input bukan Base64 yang valid.
    """
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input Base64 tidak boleh kosong.")

    padded = cleaned + "=" * (-len(cleaned) % 4)
    try:
        if urlsafe:
            return base64.urlsafe_b64decode(padded.encode("ascii"))
        return base64.b64decode(padded.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError(f"Input bukan Base64 yang valid: {exc}") from exc


def encode_hex(data: str | bytes, prefix: bool = False) -> str:
    """Mengubah teks atau bytes menjadi string hexadecimal huruf kecil."""
    hex_str = _ensure_bytes(data).hex()
    return f"0x{hex_str}" if prefix else hex_str


def decode_hex(text: str) -> bytes:
    """Mendekode string hexadecimal menjadi bytes.

    Membersihkan spasi dan prefix '0x'/'0X' secara otomatis.

    Raises:
        ValueError: Jika input bukan hexadecimal yang valid.
    """
    cleaned = "".join(text.split())
    if cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:]

    if not cleaned:
        raise ValueError("Input hex tidak boleh kosong.")

    try:
        return bytes.fromhex(cleaned)
    except ValueError as exc:
        raise ValueError(f"Input bukan hexadecimal yang valid: {exc}") from exc


def rot13(text: str) -> str:
    """Menerapkan transformasi ROT13 pada huruf ASCII A-Z dan a-z.

    Karena alfabet Latin berjumlah 26 huruf, ROT13 bersifat simetris:
    rot13(rot13(text)) == text. Karakter non-huruf (angka, simbol) dibiarkan utuh.
    """
    result: list[str] = []
    for char in text:
        code = ord(char)
        if 65 <= code <= 90:
            result.append(chr((code - 65 + 13) % 26 + 65))
        elif 97 <= code <= 122:
            result.append(chr((code - 97 + 13) % 26 + 97))
        else:
            result.append(char)
    return "".join(result)


def xor_single_byte(data: bytes, key: int) -> bytes:
    """Melakukan operasi XOR setiap byte pada data dengan 1 byte kunci (0-255).

    Raises:
        ValueError: Jika nilai kunci berada di luar rentang 0..255.
    """
    if not 0 <= key <= 255:
        raise ValueError(f"Kunci XOR single-byte harus di antara 0 dan 255, diterima: {key}.")
    return bytes(byte ^ key for byte in data)


def xor_repeating_key(data: bytes, key: bytes) -> bytes:
    """Melakukan operasi XOR menggunakan kunci yang diulang secara siklis (Vigenere-style XOR).

    Raises:
        ValueError: Jika kunci kosong.
    """
    if not key:
        raise ValueError("Kunci XOR repeating-key tidak boleh kosong.")
    key_len = len(key)
    return bytes(byte ^ key[idx % key_len] for idx, byte in enumerate(data))


def _score_english_text(raw: bytes) -> float:
    """Memberi skor heuristik seberapa mirip hasil bytes dengan teks ASCII/Inggris yang terbaca."""
    common_chars = set(b"etaoin shrdluETAOINSHRDLU{}_0123456789")
    score = 0.0
    for byte in raw:
        if byte in common_chars:
            score += 2.0
        elif 32 <= byte <= 126:
            score += 1.0
        elif byte in (9, 10, 13):
            score += 0.5
        else:
            score -= 5.0
    return score


def bruteforce_xor_single_byte(data: bytes, top_n: int = 5) -> list[XorCandidate]:
    """Mencoba semua 256 kemungkinan kunci single-byte XOR dan mengembalikan kandidat terbaik.

    Berguna untuk memecahkan ciphertext XOR 1-byte secara deterministik tanpa AI.
    """
    if not data or top_n <= 0:
        return []

    candidates: list[XorCandidate] = []
    for key in range(256):
        decoded = xor_single_byte(data, key)
        score = _score_english_text(decoded)
        key_char = chr(key) if 32 <= key <= 126 else f"0x{key:02x}"
        candidates.append(
            XorCandidate(
                key=key,
                key_char=key_char,
                plaintext=decoded.decode("latin-1"),
                score=score,
            )
        )

    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:top_n]


def peel_encoding_layers(text: str, max_layers: int = 100) -> dict:
    """Mengupas lapisan encoding teks dan pembungkus b'...' secara berulang.

    Setiap hasil dekode harus berupa teks UTF-8 yang dapat dicetak sebelum
    dianggap sebagai lapisan valid.
    """
    current = text.strip()
    steps: list[str] = []
    hex_digits = set("0123456789abcdefABCDEF")

    for _ in range(max_layers):
        current = current.strip()

        if (
            len(current) > 3
            and current[:2] in ("b'", 'b"')
            and current[-1] == current[1]
        ):
            current = current[2:-1]
            steps.append("strip_byte_wrapper")
            continue

        hex_body = current[2:] if current.lower().startswith("0x") else current
        if (
            len(hex_body) >= 4
            and len(hex_body) % 2 == 0
            and all(ch in hex_digits for ch in hex_body)
        ):
            try:
                decoded = _decode_printable_text(bytes.fromhex(hex_body))
            except ValueError:
                decoded = None
            if decoded is not None and decoded != current:
                current = decoded
                steps.append("hex")
                continue

        if len(current) >= 8 and re.fullmatch(r"[A-Za-z2-7]+={0,6}", current):
            padded = current.upper() + "=" * (-len(current) % 8)
            try:
                decoded = _decode_printable_text(base64.b32decode(padded, casefold=True))
            except (binascii.Error, ValueError, UnicodeEncodeError):
                decoded = None
            if decoded is not None and decoded != current:
                current = decoded
                steps.append("base32")
                continue

        compact_binary = "".join(current.split())
        binary_groups = current.split()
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
            decoded = _decode_printable_text(raw)
            if decoded is not None and decoded != current:
                current = decoded
                steps.append("binary")
                continue

        number_groups = current.split()
        numeric_decodings: list[tuple[str, str]] = []
        if (
            len(number_groups) >= 2
            and all(re.fullmatch(r"[0-7]{1,3}", group) for group in number_groups)
        ):
            values = [int(group, 8) for group in number_groups]
            if all(value <= 255 for value in values):
                decoded = _decode_printable_text(bytes(values))
                if decoded is not None and decoded != current:
                    numeric_decodings.append((decoded, "octal"))

        if (
            len(number_groups) >= 2
            and all(re.fullmatch(r"[0-9]{1,3}", group) for group in number_groups)
        ):
            values = [int(group, 10) for group in number_groups]
            if all(32 <= value <= 126 for value in values):
                decoded = _decode_printable_text(bytes(values))
                if decoded is not None and decoded != current:
                    numeric_decodings.append((decoded, "decimal"))

        if numeric_decodings:
            decoded, encoding = max(
                numeric_decodings,
                key=lambda candidate: (
                    sum(char.isalpha() for char in candidate[0]),
                    sum(char.isupper() for char in candidate[0]),
                    sum(char in "{}_" for char in candidate[0]),
                    candidate[1] == "decimal",
                ),
            )
            current = decoded
            steps.append(encoding)
            continue

        if len(current) >= 4:
            padded = current + "=" * (-len(current) % 4)
            decoded = None
            for variant in ("standard", "urlsafe"):
                try:
                    if variant == "standard":
                        raw = base64.b64decode(padded.encode("ascii"), validate=True)
                    else:
                        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
                    decoded = _decode_printable_text(raw)
                    if decoded is not None and decoded != current:
                        break
                except (binascii.Error, ValueError, UnicodeEncodeError):
                    decoded = None
            if decoded is not None and decoded != current:
                current = decoded
                steps.append("base64")
                continue

        if len(current) >= 5:
            try:
                raw = base64.b85decode(current.encode("ascii"))
                decoded = _decode_printable_text(raw)
            except (binascii.Error, ValueError, UnicodeEncodeError):
                decoded = None
            if decoded is not None and decoded != current:
                current = decoded
                steps.append("base85")
                continue

            try:
                adobe = current.startswith("<~") and current.endswith("~>")
                raw = base64.a85decode(current.encode("ascii"), adobe=adobe)
                decoded = _decode_printable_text(raw)
            except (binascii.Error, ValueError, UnicodeEncodeError):
                decoded = None
            if decoded is not None and decoded != current:
                current = decoded
                steps.append("ascii85")
                continue

        if "%" in current:
            try:
                unquoted = _decode_printable_text(urllib.parse.unquote_to_bytes(current))
            except (UnicodeDecodeError, ValueError):
                unquoted = None
            if unquoted is not None and unquoted != current:
                current = unquoted
                steps.append("url")
                continue

        break

    current = current.strip()
    flag_match = _BRACED_PREFIX_RE.fullmatch(current)
    if flag_match and flag_match.group(1).casefold() not in _OFFICIAL_FLAG_PREFIXES:
        for candidate in bruteforce_caesar(current, top_n=26):
            shifted_match = _BRACED_PREFIX_RE.fullmatch(candidate.plaintext)
            if (
                shifted_match
                and shifted_match.group(1).casefold() in _OFFICIAL_FLAG_PREFIXES
                and shifted_match.group(2) != "..."
            ):
                current = candidate.plaintext
                steps.append("caesar_shift")
                break

    return {"final_text": current, "layers_peeled": len(steps), "steps": steps}
