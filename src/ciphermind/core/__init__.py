"""Deterministic Core Engine untuk CipherMind.

Modul ini berisi fungsi-fungsi murni (tanpa AI/LLM) yang hasilnya selalu
konsisten dan dapat diuji secara matematis:
- entropy: menghitung Shannon entropy dan distribusi karakter.
- detector: mengenali pola hash dan encoding.
- codec: encode/decode, operasi XOR deterministik, dan auto-peel encoding berlapis.
- classical: pemecahan Caesar (Chi-Squared) dan Vigenere (Index of Coincidence).
- hasher: lookup offline hash MD5/SHA-1/SHA-256 terhadap wordlist lokal.
"""

from ciphermind.core.advanced_crypto import analyze_ioc_and_substitution
from ciphermind.core.classical import (
    CaesarCandidate,
    VigenereResult,
    break_vigenere,
    bruteforce_caesar,
)
from ciphermind.core.auto_crypto import try_auto_solve_math
from ciphermind.core.codec import (
    XorCandidate,
    bruteforce_xor_single_byte,
    decode_base64,
    decode_hex,
    encode_base64,
    encode_hex,
    peel_encoding_layers,
    rot13,
    xor_repeating_key,
    xor_single_byte,
)
from ciphermind.core.detector import (
    DetectionResult,
    detect_all,
    detect_encoding,
    detect_hash,
)
from ciphermind.core.entropy import (
    CharacterDistribution,
    EntropyReport,
    analyze_entropy,
    character_distribution,
    shannon_entropy,
)
from ciphermind.core.hasher import (
    COMMON_WORDLIST,
    HashLookupResult,
    lookup_hash_wordlist,
)

__all__ = [
    "COMMON_WORDLIST",
    "CaesarCandidate",
    "CharacterDistribution",
    "DetectionResult",
    "EntropyReport",
    "HashLookupResult",
    "VigenereResult",
    "XorCandidate",
    "analyze_entropy",
    "analyze_ioc_and_substitution",
    "break_vigenere",
    "bruteforce_caesar",
    "bruteforce_xor_single_byte",
    "character_distribution",
    "decode_base64",
    "decode_hex",
    "detect_all",
    "detect_encoding",
    "detect_hash",
    "encode_base64",
    "encode_hex",
    "lookup_hash_wordlist",
    "peel_encoding_layers",
    "rot13",
    "shannon_entropy",
    "try_auto_solve_math",
    "xor_repeating_key",
    "xor_single_byte",
]
