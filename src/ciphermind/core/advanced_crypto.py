"""Analisis statistik deterministik untuk teks substitusi klasik."""

from collections import Counter
import string

_ENGLISH_FREQUENCIES = {
    "A": 0.08167,
    "B": 0.01492,
    "C": 0.02782,
    "D": 0.04253,
    "E": 0.12702,
    "F": 0.02228,
    "G": 0.02015,
    "H": 0.06094,
    "I": 0.06966,
    "J": 0.00153,
    "K": 0.00772,
    "L": 0.04025,
    "M": 0.02406,
    "N": 0.06749,
    "O": 0.07507,
    "P": 0.01929,
    "Q": 0.00095,
    "R": 0.05987,
    "S": 0.06327,
    "T": 0.09056,
    "U": 0.02758,
    "V": 0.00978,
    "W": 0.02360,
    "X": 0.00150,
    "Y": 0.01974,
    "Z": 0.00074,
}


def analyze_ioc_and_substitution(text: str) -> dict:
    """Hitung IoC dan bandingkan frekuensi huruf dengan distribusi bahasa Inggris."""
    letters = [character.upper() for character in text if character.isascii() and character.isalpha()]
    counts = Counter(letters)
    sample_size = len(letters)
    ioc = (
        sum(count * (count - 1) for count in counts.values()) / (sample_size * (sample_size - 1))
        if sample_size > 1
        else 0.0
    )

    frequencies = {}
    for letter in string.ascii_uppercase:
        count = counts.get(letter, 0)
        observed = count / sample_size if sample_size else 0.0
        expected = _ENGLISH_FREQUENCIES[letter]
        frequencies[letter] = {
            "count": count,
            "observed_percent": round(observed * 100, 2),
            "english_percent": round(expected * 100, 2),
            "delta_percent": round((observed - expected) * 100, 2),
        }

    return {
        "letters_count": sample_size,
        "ioc": round(ioc, 6),
        "frequency_analysis": frequencies,
        "interpretation": (
            "language-like"
            if ioc >= 0.055
            else "polyalphabetic-or-random"
            if sample_size > 1
            else "insufficient-text"
        ),
    }
