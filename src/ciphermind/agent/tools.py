"""Registrasi fungsi deterministik core/ sebagai AI-callable tools.

Setiap tool dibungkus agar:
1. Memiliki JSON Schema standar (kompatibel dengan Ollama & OpenAI function calling).
2. Mengembalikan string JSON terstruktur ({"ok": true, "result": ...} atau {"ok": false, "error": ...})
   sehingga LLM tidak crash saat mencoba decoding yang salah, melainkan belajar dari error.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ciphermind.core.advanced_crypto import analyze_ioc_and_substitution
from ciphermind.core.classical import break_vigenere, bruteforce_caesar
from ciphermind.core.auto_crypto import try_auto_solve_math
from ciphermind.core.codec import (
    bruteforce_xor_single_byte,
    decode_base64,
    decode_hex,
    peel_encoding_layers,
    rot13,
    xor_repeating_key,
    xor_single_byte,
)
from ciphermind.core.detector import detect_all
from ciphermind.core.entropy import analyze_entropy
from ciphermind.core.hasher import lookup_hash_wordlist
from ciphermind.sandbox.runner import SandboxRunner


def _format_bytes_result(raw: bytes) -> dict[str, Any]:
    """Mengubah hasil bytes menjadi ringkasan teks & hex yang aman dibaca LLM."""
    text = raw.decode("utf-8", errors="replace")
    return {
        "text": text,
        "hex": raw.hex(),
        "length": len(raw),
    }


def _parse_input_bytes(text: str, input_format: str) -> bytes:
    """Mengonversi input string menjadi bytes sesuai format ('utf8' atau 'hex')."""
    if input_format == "hex":
        return decode_hex(text)
    return text.encode("utf-8")


def tool_analyze_entropy(data: str) -> dict[str, Any]:
    """Menghitung Shannon entropy dan statistik karakter dari string."""
    report = analyze_entropy(data)
    return report.model_dump()


def tool_analyze_ioc_and_substitution(text: str) -> dict[str, Any]:
    """Analisis IoC dan frekuensi huruf untuk teks substitusi klasik."""
    return analyze_ioc_and_substitution(text)


def tool_detect_pattern(text: str) -> dict[str, Any]:
    """Mendeteksi hash, Base32, Binary, Decimal ASCII, dan encoding umum lainnya."""
    results = detect_all(text)
    return {"candidates": [item.model_dump() for item in results]}


def tool_decode_base64(text: str, urlsafe: bool = False) -> dict[str, Any]:
    """Mendekode string Base64 (standard atau URL-safe) menjadi teks."""
    raw = decode_base64(text, urlsafe=urlsafe)
    return _format_bytes_result(raw)


def tool_decode_hex(text: str) -> dict[str, Any]:
    """Mendekode string hexadecimal menjadi teks."""
    raw = decode_hex(text)
    return _format_bytes_result(raw)


def tool_rot13(text: str) -> dict[str, Any]:
    """Menerapkan transformasi ROT13 (encode/decode Caesar shift 13) pada teks."""
    return {"text": rot13(text)}


def tool_peel_encoding_layers(text: str, max_layers: int = 25) -> dict[str, Any]:
    """Mengupas encoding umum, numerik, Base85, dan pembungkus b'...' tanpa LLM."""
    return peel_encoding_layers(text, max_layers=max_layers)


def tool_try_auto_solve_math(text: str) -> dict[str, Any]:
    """Mencoba pemecahan RSA lemah dan Diffie-Hellman XOR dengan batas sumber daya."""
    solution = try_auto_solve_math(text)
    return {"solved": solution is not None, "solution": solution}


def tool_xor_single_byte(text: str, key: int, input_format: str = "utf8") -> dict[str, Any]:
    """Melakukan operasi XOR 1-byte (kunci 0-255) pada teks atau hex."""
    raw = _parse_input_bytes(text, input_format)
    decoded = xor_single_byte(raw, key)
    return _format_bytes_result(decoded)


def tool_xor_repeating_key(text: str, key: str, input_format: str = "utf8") -> dict[str, Any]:
    """Melakukan operasi XOR menggunakan kunci string berulang pada teks atau hex."""
    raw = _parse_input_bytes(text, input_format)
    decoded = xor_repeating_key(raw, key.encode("utf-8"))
    return _format_bytes_result(decoded)


def tool_bruteforce_xor_single_byte(
    text: str, input_format: str = "hex", top_n: int = 3
) -> dict[str, Any]:
    """Mencoba seluruh 256 kunci XOR single-byte dan mengembalikan kandidat teks terbaik."""
    raw = _parse_input_bytes(text, input_format)
    candidates = bruteforce_xor_single_byte(raw, top_n=top_n)
    return {"candidates": [c.model_dump() for c in candidates]}


def tool_bruteforce_caesar(text: str, top_n: int = 5) -> dict[str, Any]:
    """Menguji 26 pergeseran Caesar/ROT13 dengan skor Chi-Squared huruf bahasa Inggris."""
    candidates = bruteforce_caesar(text, top_n=top_n)
    return {"candidates": [c.model_dump() for c in candidates]}


def tool_break_vigenere(ciphertext: str, max_key_length: int = 12) -> dict[str, Any]:
    """Memecahkan Vigenere cipher menggunakan estimasi panjang kunci IoC dan frekuensi huruf."""
    result = break_vigenere(ciphertext, max_key_length=max_key_length)
    return result.model_dump()


def tool_lookup_hash_wordlist(hash_str: str) -> dict[str, Any]:
    """Mencocokkan hash MD5, SHA-1, atau SHA-256 terhadap wordlist CTF lokal."""
    result = lookup_hash_wordlist(hash_str)
    if result is None:
        return {"found": False, "hash_value": hash_str.strip().lower()}
    return {"found": True, **result.model_dump()}


class ToolRegistry:
    """Menyimpan definisi schema JSON dan fungsi eksekutor untuk seluruh tool AI."""

    def __init__(self) -> None:
        self._schemas: dict[str, dict[str, Any]] = {}
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[..., dict[str, Any]],
    ) -> None:
        """Mendaftarkan satu tool baru ke dalam registry."""
        self._schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        self._handlers[name] = handler

    def get_schemas(self) -> list[dict[str, Any]]:
        """Mengembalikan daftar JSON Schema seluruh tool untuk dikirim ke LLM."""
        return list(self._schemas.values())

    def list_names(self) -> list[str]:
        """Mengembalikan daftar nama tool yang terdaftar."""
        return list(self._handlers.keys())

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Menjalankan tool berdasarkan nama dan mengembalikan hasil dalam format JSON string."""
        handler = self._handlers.get(name)
        if handler is None:
            return json.dumps({"ok": False, "error": f"Tool '{name}' tidak ditemukan."})

        try:
            result = handler(**arguments)
            return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


def build_default_registry(
    workspace_dir: str | Path | None = None,
    sandbox_timeout: int = 60,
) -> ToolRegistry:
    """Membangun ToolRegistry standar berisi tools deterministik core/ serta tools CTF sandbox."""
    registry = ToolRegistry()
    base_dir = Path(workspace_dir or Path.cwd()).resolve()
    sandbox = SandboxRunner(timeout_seconds=sandbox_timeout)

    registry.register(
        name="analyze_entropy",
        description="Hitung Shannon entropy dan distribusi karakter untuk menilai apakah data berupa teks, encoding, atau terenkripsi.",
        parameters={
            "type": "object",
            "properties": {
                "data": {"type": "string", "description": "String input yang akan dianalisis entropinya."}
            },
            "required": ["data"],
        },
        handler=tool_analyze_entropy,
    )

    registry.register(
        name="analyze_ioc_and_substitution",
        description=(
            "Hitung Index of Coincidence dan bandingkan frekuensi huruf teks dengan "
            "distribusi bahasa Inggris untuk analisis substitusi klasik."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Teks/ciphertext alfabetik untuk dianalisis."}
            },
            "required": ["text"],
        },
        handler=tool_analyze_ioc_and_substitution,
    )

    registry.register(
        name="detect_pattern",
        description="Deteksi hash, encoding umum, serta format flag non-standar yang mungkin memakai Caesar/ROT13.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "String kandidat hash atau data ter-encode."}
            },
            "required": ["text"],
        },
        handler=tool_detect_pattern,
    )

    registry.register(
        name="decode_base64",
        description="Dekode string Base64 (standard atau URL-safe) menjadi teks asli.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "String Base64 yang akan didekode."},
                "urlsafe": {
                    "type": "boolean",
                    "description": "Set true jika menggunakan varian Base64 URL-safe (- dan _).",
                    "default": False,
                },
            },
            "required": ["text"],
        },
        handler=tool_decode_base64,
    )

    registry.register(
        name="decode_hex",
        description="Dekode string hexadecimal (dengan atau tanpa prefix 0x) menjadi teks asli.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "String hexadecimal yang akan didekode."}
            },
            "required": ["text"],
        },
        handler=tool_decode_hex,
    )

    registry.register(
        name="rot13",
        description="Terapkan transformasi ROT13 (geser 13 huruf A-Z/a-z) pada teks.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Teks yang akan di-encode/decode dengan ROT13."}
            },
            "required": ["text"],
        },
        handler=tool_rot13,
    )

    registry.register(
        name="peel_encoding_layers",
        description=(
            "Kupas otomatis lapisan Base64, Base32, Base85/ASCII85, Binary, Octal, Decimal ASCII, "
            "Hex, URL encoding, dan pembungkus b'...' hingga plaintext akhir. "
            "Gunakan ini untuk multi-layer encoding "
            "alih-alih mendekode satu lapis pada satu waktu."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "String berlapis yang akan dikupas."},
                "max_layers": {
                    "type": "integer",
                    "description": "Batas maksimum lapisan yang dicoba dikupas.",
                    "default": 25,
                },
            },
            "required": ["text"],
        },
        handler=tool_peel_encoding_layers,
    )

    registry.register(
        name="try_auto_solve_math",
        description=(
            "Coba pecahkan RSA lemah hingga 360 bit dengan Wiener/Fermat/factorint bertimeout, "
            "atau dekripsi ciphertext XOR Diffie-Hellman jika p, A, dan b tersedia."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Teks soal yang memuat parameter kriptografi."}
            },
            "required": ["text"],
        },
        handler=tool_try_auto_solve_math,
    )

    registry.register(
        name="xor_single_byte",
        description="Lakukan XOR setiap byte input dengan 1 byte kunci (0-255).",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Data input (UTF-8 atau hex)."},
                "key": {"type": "integer", "description": "Kunci integer antara 0 dan 255."},
                "input_format": {
                    "type": "string",
                    "enum": ["utf8", "hex"],
                    "description": "Format input text ('utf8' atau 'hex').",
                    "default": "utf8",
                },
            },
            "required": ["text", "key"],
        },
        handler=tool_xor_single_byte,
    )

    registry.register(
        name="xor_repeating_key",
        description="Lakukan XOR pada data menggunakan kunci string yang diulang secara siklis.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Data input (UTF-8 atau hex)."},
                "key": {"type": "string", "description": "Kunci string untuk XOR berulang."},
                "input_format": {
                    "type": "string",
                    "enum": ["utf8", "hex"],
                    "description": "Format input text ('utf8' atau 'hex').",
                    "default": "utf8",
                },
            },
            "required": ["text", "key"],
        },
        handler=tool_xor_repeating_key,
    )

    registry.register(
        name="bruteforce_xor_single_byte",
        description="Coba seluruh 256 kunci XOR single-byte dan kembalikan kandidat plaintext terbaik.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Ciphertext (biasanya dalam format 'hex')."},
                "input_format": {
                    "type": "string",
                    "enum": ["hex", "utf8"],
                    "description": "Format input text ('hex' atau 'utf8').",
                    "default": "hex",
                },
                "top_n": {
                    "type": "integer",
                    "description": "Jumlah kandidat teratas yang dikembalikan.",
                    "default": 3,
                },
            },
            "required": ["text"],
        },
        handler=tool_bruteforce_xor_single_byte,
    )

    registry.register(
        name="bruteforce_caesar",
        description="Uji seluruh 26 pergeseran Caesar cipher & ROT13 berdasarkan skor Chi-Squared bahasa Inggris.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Ciphertext Caesar atau ROT13."},
                "top_n": {
                    "type": "integer",
                    "description": "Jumlah kandidat teratas yang dikembalikan.",
                    "default": 5,
                },
            },
            "required": ["text"],
        },
        handler=tool_bruteforce_caesar,
    )

    registry.register(
        name="break_vigenere",
        description="Pecahkan Vigenere cipher dengan estimasi panjang kunci Index of Coincidence (IoC) dan analisis frekuensi.",
        parameters={
            "type": "object",
            "properties": {
                "ciphertext": {"type": "string", "description": "Ciphertext Vigenere yang akan dipecahkan."},
                "max_key_length": {
                    "type": "integer",
                    "description": "Batas maksimum panjang kunci yang diuji.",
                    "default": 12,
                },
            },
            "required": ["ciphertext"],
        },
        handler=tool_break_vigenere,
    )

    registry.register(
        name="lookup_hash_wordlist",
        description="Cocokkan hash MD5, SHA-1, atau SHA-256 terhadap wordlist kata sandi dan istilah CTF lokal.",
        parameters={
            "type": "object",
            "properties": {
                "hash_str": {"type": "string", "description": "String hash MD5, SHA-1, atau SHA-256."}
            },
            "required": ["hash_str"],
        },
        handler=tool_lookup_hash_wordlist,
    )


    def _safe_resolve_file(filename: str) -> Path:
        """Memastikan path berada di dalam base_dir untuk mencegah path traversal."""
        target = (base_dir / filename).resolve()
        if not target.is_relative_to(base_dir):
            raise ValueError(f"Akses ditolak: '{filename}' berada di luar direktori challenge.")
        return target

    def tool_list_ctf_files() -> dict[str, Any]:
        """Menampilkan daftar file di direktori challenge saat ini."""
        if not base_dir.is_dir():
            return {"files": []}
        files = sorted(p.name for p in base_dir.iterdir() if p.is_file())
        return {"directory": str(base_dir), "files": files}

    def tool_read_ctf_file(filename: str, max_chars: int = 8000) -> dict[str, Any]:
        """Membaca isi file tantangan CTF (misal chall.py atau output.txt)."""
        target = _safe_resolve_file(filename)
        if not target.is_file():
            raise FileNotFoundError(f"File '{filename}' tidak ditemukan di {base_dir}.")
        content = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(content) > max_chars
        return {
            "filename": filename,
            "content": content[:max_chars],
            "truncated": truncated,
        }

    def tool_run_python_solver(code: str) -> dict[str, Any]:
        """Menjalankan skrip Python solver di sandbox terisolasi (timeout 10 detik)."""
        result = sandbox.run(code, read_only_dir=base_dir)
        return result.model_dump()

    registry.register(
        name="list_ctf_files",
        description="Lihat daftar file yang ada di direktori tantangan CTF (misal chall.py, output.txt).",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=tool_list_ctf_files,
    )

    registry.register(
        name="read_ctf_file",
        description="Baca isi file tantangan CTF seperti chall.py atau output.txt untuk dianalisis.",
        parameters={
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Nama file di dalam direktori challenge (misal 'chall.py').",
                }
            },
            "required": ["filename"],
        },
        handler=tool_read_ctf_file,
    )

    registry.register(
        name="run_python_solver",
        description=(
            "Jalankan skrip Python eksploitasi kriptografi di dalam sandbox terisolasi "
            "(timeout 10 detik). Mendukung library standar Python, sympy, dan pycryptodome (Crypto). "
            "Cetak hasil atau flag CTF{...} menggunakan print()."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Kode Python lengkap yang akan dieksekusi di sandbox.",
                }
            },
            "required": ["code"],
        },
        handler=tool_run_python_solver,
    )

    return registry
