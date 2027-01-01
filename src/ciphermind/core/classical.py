"""Modul analisis kriptografi klasik deterministik (Caesar/ROT13 & Vigenere).

Menggunakan dua teknik statistik klasik:
1. Chi-Squared test terhadap distribusi frekuensi huruf bahasa Inggris.
2. Index of Coincidence (IoC) untuk mengestimasi panjang kunci Vigenere.
"""

from collections import Counter

from pydantic import BaseModel, Field

_ENGLISH_FREQ: dict[str, float] = {
    "A": 0.08167, "B": 0.01492, "C": 0.02782, "D": 0.04253, "E": 0.12702,
    "F": 0.02228, "G": 0.02015, "H": 0.06094, "I": 0.06966, "J": 0.00153,
    "K": 0.00772, "L": 0.04025, "M": 0.02406, "N": 0.06749, "O": 0.07507,
    "P": 0.01929, "Q": 0.00095, "R": 0.05987, "S": 0.06327, "T": 0.09056,
    "U": 0.02758, "V": 0.00978, "W": 0.02360, "X": 0.00150, "Y": 0.01974,
    "Z": 0.00074,
}


class CaesarCandidate(BaseModel):
    """Kandidat hasil dekripsi Caesar cipher beserta skor Chi-Squared."""

    shift: int = Field(..., ge=0, le=25, description="Pergeseran enkripsi (0-25, ROT13 = 13).")
    plaintext: str = Field(..., description="Teks hasil dekripsi.")
    chi_squared: float = Field(..., ge=0.0, description="Skor Chi-Squared (semakin kecil semakin mirip bahasa Inggris).")


class VigenereResult(BaseModel):
    """Hasil pemecahan Vigenere cipher menggunakan IoC dan analisis frekuensi."""

    key: str = Field(..., description="Estimasi kunci alfabet (huruf kapital).")
    key_length: int = Field(..., ge=1, description="Panjang kunci hasil estimasi IoC.")
    ioc: float = Field(..., ge=0.0, description="Rata-rata Index of Coincidence terbaik.")
    plaintext: str = Field(..., description="Teks hasil dekripsi.")


def _shift_char(char: str, shift: int) -> str:
    """Menggeser satu huruf ASCII A-Z/a-z mundur sejauh `shift` untuk dekripsi."""
    code = ord(char)
    if 65 <= code <= 90:
        return chr((code - 65 - shift) % 26 + 65)
    if 97 <= code <= 122:
        return chr((code - 97 - shift) % 26 + 97)
    return char


def _chi_squared_score(text: str) -> float:
    """Menghitung skor Chi-Squared huruf A-Z terhadap frekuensi bahasa Inggris."""
    letters = [ch.upper() for ch in text if ch.isascii() and ch.isalpha()]
    total = len(letters)
    if total == 0:
        return 0.0

    counts = Counter(letters)
    score = 0.0
    for letter, expected_prob in _ENGLISH_FREQ.items():
        observed = counts.get(letter, 0)
        expected = expected_prob * total
        score += ((observed - expected) ** 2) / expected
    return round(score, 4)


def _index_of_coincidence(letters: list[str]) -> float:
    """Menghitung Index of Coincidence (IoC): sum(n_i*(n_i-1)) / (N*(N-1))."""
    n = len(letters)
    if n < 2:
        return 0.0
    counts = Counter(letters)
    numerator = sum(c * (c - 1) for c in counts.values())
    return numerator / (n * (n - 1))


def bruteforce_caesar(text: str, top_n: int = 5) -> list[CaesarCandidate]:
    """Menguji seluruh 26 pergeseran Caesar/ROT13 dan mengurutkan berdasarkan Chi-Squared terkecil."""
    if not text or top_n <= 0:
        return []

    candidates: list[CaesarCandidate] = []
    for shift in range(26):
        decoded = "".join(_shift_char(ch, shift) for ch in text)
        score = _chi_squared_score(decoded)
        candidates.append(
            CaesarCandidate(shift=shift, plaintext=decoded, chi_squared=score)
        )

    candidates.sort(key=lambda item: item.chi_squared)
    return candidates[:top_n]


def break_vigenere(ciphertext: str, max_key_length: int = 12) -> VigenereResult:
    """Memecahkan Vigenere cipher dengan estimasi panjang kunci via IoC dan Chi-Squared per kolom.

    Raises:
        ValueError: Jika ciphertext tidak mengandung huruf alfabet yang cukup.
    """
    letters = [ch.upper() for ch in ciphertext if ch.isascii() and ch.isalpha()]
    if len(letters) < 4:
        raise ValueError("Ciphertext terlalu pendek untuk analisis frekuensi Vigenere.")

    upper_limit = min(max_key_length, max(1, len(letters) // 2))
    best_len = 1
    best_ioc = -1.0
    english_ioc = 0.0667

    best_diff = float("inf")
    for klen in range(1, upper_limit + 1):
        col_iocs = [
            _index_of_coincidence(letters[offset::klen])
            for offset in range(klen)
        ]
        avg_ioc = sum(col_iocs) / klen
        if avg_ioc >= 0.055:
            best_len = klen
            best_ioc = avg_ioc
            break
        diff = abs(avg_ioc - english_ioc)
        if diff < best_diff:
            best_diff = diff
            best_len = klen
            best_ioc = avg_ioc

    key_chars: list[str] = []
    for offset in range(best_len):
        column_text = "".join(letters[offset::best_len])
        best_shift = bruteforce_caesar(column_text, top_n=1)[0].shift
        key_chars.append(chr(65 + best_shift))

    key = "".join(key_chars)

    decrypted: list[str] = []
    ki = 0
    for ch in ciphertext:
        if ch.isascii() and ch.isalpha():
            shift = ord(key[ki % best_len]) - 65
            decrypted.append(_shift_char(ch, shift))
            ki += 1
        else:
            decrypted.append(ch)

    return VigenereResult(
        key=key,
        key_length=best_len,
        ioc=round(best_ioc, 4),
        plaintext="".join(decrypted),
    )
