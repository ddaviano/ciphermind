"""Unit tests untuk Deterministic Core Engine (entropy, detector, codec)."""

import base64
import hashlib
import urllib.parse

import pytest

from ciphermind.core.classical import break_vigenere, bruteforce_caesar
from ciphermind.core.advanced_crypto import analyze_ioc_and_substitution
from ciphermind.core.auto_crypto import try_auto_solve_math
from ciphermind.core.codec import (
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
from ciphermind.core.detector import detect_all, detect_encoding, detect_hash
from ciphermind.core.entropy import analyze_entropy, character_distribution, shannon_entropy
from ciphermind.core.hasher import COMMON_WORDLIST, lookup_hash_wordlist


def test_shannon_entropy_empty_and_uniform() -> None:
    """Input kosong atau 1 simbol berulang harus memiliki entropi 0.0."""
    assert shannon_entropy("") == 0.0
    assert shannon_entropy(b"") == 0.0
    assert shannon_entropy("aaaaaaa") == 0.0


def test_shannon_entropy_balanced_binary() -> None:
    """Dua simbol dengan frekuensi seimbang (50:50) menghasilkan entropi tepat 1.0 bit."""
    assert shannon_entropy("01010101") == pytest.approx(1.0)
    assert shannon_entropy(b"\x00\xff\x00\xff") == pytest.approx(1.0)


def test_analyze_ioc_and_substitution_reports_ioc_and_frequencies() -> None:
    """Analisis substitusi harus menghitung IoC serta observasi frekuensi huruf."""
    report = analyze_ioc_and_substitution("AAAB")

    assert report["letters_count"] == 4
    assert report["ioc"] == pytest.approx(0.5)
    assert report["frequency_analysis"]["A"]["count"] == 3
    assert report["frequency_analysis"]["B"]["observed_percent"] == 25.0


def test_character_distribution_and_analyze_report() -> None:
    """Memastikan distribusi frekuensi, rasio printable, dan klasifikasi bekerja benar."""
    dist = character_distribution("aab")
    assert dist.total_length == 3
    assert dist.unique_count == 2
    assert dist.counts == {"a": 2, "b": 1}
    assert dist.printable_ratio == 1.0

    all_bytes = bytes(range(256))
    report = analyze_entropy(all_bytes)
    assert report.shannon_entropy == pytest.approx(8.0)
    assert report.normalized_entropy == pytest.approx(1.0)
    assert report.classification == "high"


@pytest.mark.parametrize(
    ("sample", "expected_name"),
    [
        ("5d41402abc4b2a76b9719d911017c592", "MD5"),
        ("aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d", "SHA-1"),
        (
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
            "SHA-256",
        ),
        ("$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW", "Bcrypt"),
        (
            "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$RdescudvJCsgt3ub+b+dWRWJTmaaJObG",
            "Argon2",
        ),
    ],
)
def test_detect_hash_algorithms(sample: str, expected_name: str) -> None:
    """Memastikan MD5, SHA-1, SHA-256, Bcrypt, dan Argon2 terdeteksi dengan tepat."""
    results = detect_hash(sample)
    assert len(results) >= 1
    assert results[0].kind == "hash"
    assert results[0].name == expected_name
    assert results[0].confidence >= 0.85


def test_detect_encoding_variants() -> None:
    """Memastikan JWT, URL encoding, Hex, dan Base64 terdeteksi dengan benar."""
    jwt_token = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )
    jwt_res = detect_encoding(jwt_token)
    assert jwt_res[0].name == "JWT"
    assert jwt_res[0].confidence >= 0.95

    url_res = detect_encoding("CTF%7Bhello_world%21%7D")
    assert any(r.name == "URL" for r in url_res)

    hex_res = detect_encoding("0x4354467b746573747d")
    assert hex_res[0].name == "Hex"

    b64_res = detect_encoding("Q1RGe2hlbGxvX3dvcmxkIX0=")
    assert b64_res[0].name == "Base64"


def test_detect_new_encoding_patterns() -> None:
    """Detektor harus mengenali Base32, Binary, dan Decimal ASCII yang dapat dicetak."""
    base32 = base64.b32encode(b"printable text").decode("ascii")
    binary = " ".join(f"{byte:08b}" for byte in b"Binary text")

    for sample, expected_name in (
        (base32, "Base32"),
        (binary, "Binary"),
        ("67 84 70 123 104 105 125", "Decimal ASCII"),
    ):
        result = next(item for item in detect_all(sample) if item.name == expected_name)
        assert result.confidence >= 0.85
        assert result.reason


def test_detect_all_returns_sorted_candidates() -> None:
    """detect_all harus mengembalikan hasil terurut dari confidence tertinggi."""
    results = detect_all("5d41402abc4b2a76b9719d911017c592")
    confidences = [r.confidence for r in results]
    assert confidences == sorted(confidences, reverse=True)
    assert results[0].name == "MD5"


def test_detect_all_prioritizes_nonstandard_braced_flag_as_caesar_or_rot13() -> None:
    """Prefix flag non-standar harus memberi sinyal kuat untuk memeriksa cipher Caesar/ROT13."""
    candidate = next(item for item in detect_all("cipher{gur_synt_vf_uryyb}") if
                     item.name == "caesar_or_rot13")
    assert candidate.confidence == 0.85

    for standard_flag in (
        "CTF{ciphertext}",
        "HTB{ciphertext}",
        "picoCTF{ciphertext}",
        "FLAG{ciphertext}",
        "academy{ciphertext}",
    ):
        assert not any(item.name == "caesar_or_rot13" for item in detect_all(standard_flag))


def test_try_auto_solve_math_rsa_small_modulus() -> None:
    """RSA kecil dengan faktor berdekatan harus dipecahkan secara deterministik."""
    p, q, exponent = 1009, 1013, 17
    modulus = p * q
    plaintext = b"A"
    ciphertext = pow(int.from_bytes(plaintext, "big"), exponent, modulus)

    result = try_auto_solve_math(f"RSA n={modulus}, e={exponent}, ct={ciphertext}")

    assert result is not None
    assert result["algorithm"] == "RSA"
    assert result["method"] == "fermat"
    assert result["plaintext"] == plaintext.decode("ascii")
    assert result.get("flag") is None


def test_try_auto_solve_math_rsa_wiener_attack() -> None:
    """RSA dengan private exponent kecil harus dipecahkan melalui Wiener."""
    p, q = 1009, 1013
    modulus = p * q
    phi = (p - 1) * (q - 1)
    private_exponent = 5
    exponent = (1 + 4 * phi) // private_exponent
    message = ord("A")
    ciphertext = pow(message, exponent, modulus)

    result = try_auto_solve_math(
        f"n = {modulus}; e = {exponent}; c = {ciphertext}"
    )

    assert result is not None
    assert result["method"] == "wiener"
    assert result["plaintext"] == "A"


def test_try_auto_solve_math_rsa_uses_bounded_factorint_fallback() -> None:
    """RSA kecil dengan faktor berjauhan harus mencapai factorint yang dibatasi timeout."""
    p, q, exponent = 1009, 1_000_003, 17
    modulus = p * q
    ciphertext = pow(ord("A"), exponent, modulus)

    result = try_auto_solve_math(f"n={modulus}, e={exponent}, c={ciphertext}")

    assert result is not None
    assert result["method"] == "factorint"
    assert result["plaintext"] == "A"


@pytest.mark.parametrize(
    ("key_mode", "expected_method"),
    [
        ("minimal", "xor_big_endian"),
        ("fixed", "xor_big_endian_padded"),
        ("ascii", "xor_ascii"),
    ],
)
def test_try_auto_solve_math_diffie_hellman_xor(
    key_mode: str,
    expected_method: str,
) -> None:
    """DH shared secret harus mendekripsi ciphertext XOR dengan kedua representasi kunci."""
    prime, public_a, private_b = 257, 8, 6
    shared_secret = pow(public_a, private_b, prime)
    key = {
        "minimal": shared_secret.to_bytes(1, "big"),
        "fixed": shared_secret.to_bytes((prime.bit_length() + 7) // 8, "big"),
        "ascii": str(shared_secret).encode("ascii"),
    }[key_mode]
    plaintext = b"CTF{dh}"
    encrypted_hex = bytes(
        byte ^ key[index % len(key)] for index, byte in enumerate(plaintext)
    ).hex()

    result = try_auto_solve_math(
        f"p={prime}, A={public_a}, b={private_b}, enc={encrypted_hex}"
    )

    assert result is not None
    assert result["algorithm"] == "Diffie-Hellman"
    assert result["method"] == expected_method
    assert result["plaintext"] == plaintext.decode("ascii")
    assert result["flag"] == plaintext.decode("ascii")


def test_base64_encode_decode_roundtrip() -> None:
    """Encode dan decode Base64 (standard & urlsafe) harus menghasilkan data asli."""
    original = "CTF{base64_test_123!}"
    encoded = encode_base64(original)
    assert decode_base64(encoded).decode("utf-8") == original

    assert decode_base64(encoded.rstrip("=")).decode("utf-8") == original

    url_encoded = encode_base64(b"\xfb\xff\xfe", urlsafe=True)
    assert decode_base64(url_encoded, urlsafe=True) == b"\xfb\xff\xfe"


def test_hex_encode_decode_roundtrip() -> None:
    """Encode dan decode Hex harus menangani prefix 0x dan spasi dengan benar."""
    assert encode_hex("CTF", prefix=True) == "0x435446"
    assert decode_hex("0x43 54 46") == b"CTF"
    with pytest.raises(ValueError):
        decode_hex("ZZZZ")


def test_rot13_symmetry() -> None:
    """ROT13 bersifat simetris dan tidak mengubah angka/simbol."""
    plaintext = "CTF{Hello_World_2025!}"
    cipher = rot13(plaintext)
    assert cipher == "PGS{Uryyb_Jbeyq_2025!}"
    assert rot13(cipher) == plaintext


def test_xor_single_byte_and_bruteforce() -> None:
    """XOR single-byte harus reversibel dan dapat dipecahkan oleh bruteforce."""
    secret = b"CTF{xor_single_byte_is_easy}"
    key = 0x42
    encrypted = xor_single_byte(secret, key)
    assert encrypted != secret
    assert xor_single_byte(encrypted, key) == secret

    candidates = bruteforce_xor_single_byte(encrypted, top_n=3)
    assert candidates[0].key == key
    assert candidates[0].plaintext == secret.decode("utf-8")

    with pytest.raises(ValueError):
        xor_single_byte(secret, 300)


def test_xor_repeating_key() -> None:
    """XOR repeating-key harus reversibel dengan kunci yang sama."""
    secret = b"Attack at dawn! CTF{repeating_xor}"
    key = b"KEY"
    encrypted = xor_repeating_key(secret, key)
    assert xor_repeating_key(encrypted, key) == secret

    with pytest.raises(ValueError):
        xor_repeating_key(secret, b"")


def test_peel_encoding_layers_nested() -> None:
    """peel_encoding_layers harus mengupas lapisan Hex -> Base64 hingga plaintext akhir."""
    flag = "CTF{peel_test_ok}"
    layered_hex_b64 = encode_hex(encode_base64(flag))

    result = peel_encoding_layers(layered_hex_b64)
    assert result["final_text"] == flag
    assert result["layers_peeled"] == 2
    assert result["steps"] == ["hex", "base64"]


def test_peel_encoding_layers_base64_wrapper_and_caesar_shift() -> None:
    """Base64, pembungkus byte, dan prefix flag Caesar harus dikupas dalam satu lintasan."""
    flag = "CTF{combined_preprocessing}"
    shifted_flag = rot13(flag)
    encoded = encode_base64(f"b'{shifted_flag}'")

    result = peel_encoding_layers(encoded)

    assert result["final_text"] == flag
    assert result["steps"] == ["base64", "strip_byte_wrapper", "caesar_shift"]


def test_peel_encoding_layers_auto_decrypts_caesar_flag_after_encoded_layers() -> None:
    """Flag Caesar/ROT13 terdeteksi otomatis setelah lapisan Base64 dan Hex dikupas."""
    flag = "CTF{peel_then_rot13}"
    layered = encode_hex(encode_base64(rot13(flag)))

    result = peel_encoding_layers(layered)
    assert result["final_text"] == flag
    assert result["steps"] == ["hex", "base64", "caesar_shift"]


def test_peel_encoding_layers_wrapper_and_limits() -> None:
    """Pembungkus b'...' harus dikupas, teks polos tidak dikupas, dan max_layers dibatasi."""
    flag = "CTF{peel_wrapper_ok}"
    wrapped = f"b'{encode_base64(flag)}'"

    wrapped_result = peel_encoding_layers(wrapped)
    assert wrapped_result["final_text"] == flag
    assert wrapped_result["steps"] == ["strip_byte_wrapper", "base64"]

    plain_result = peel_encoding_layers(flag)
    assert plain_result["final_text"] == flag
    assert plain_result["layers_peeled"] == 0

    layered_hex_b64 = encode_hex(encode_base64(flag))
    capped = peel_encoding_layers(layered_hex_b64, max_layers=1)
    assert capped["layers_peeled"] == 1
    assert capped["final_text"] == encode_base64(flag)


def test_peel_encoding_layers_mixed_chain() -> None:
    """Rantai campuran (URL, prefix 0x pada hex, whitespace, b'...') harus terkupas berurutan."""
    flag = "CTF{mixed_chain_ok}"

    url_layer = urllib.parse.quote(flag, safe="")
    res_url_chain = peel_encoding_layers(encode_base64(url_layer))
    assert res_url_chain["final_text"] == flag
    assert res_url_chain["steps"] == ["base64", "url"]

    prefixed_hex = encode_hex(encode_base64(flag), prefix=True)
    res_prefix = peel_encoding_layers(f"  {prefixed_hex}  ")
    assert res_prefix["final_text"] == flag
    assert res_prefix["steps"] == ["hex", "base64"]

    wrapped = f"b'{encode_hex(encode_base64(flag))}'"
    res_wrapped = peel_encoding_layers(wrapped)
    assert res_wrapped["final_text"] == flag
    assert res_wrapped["steps"] == ["strip_byte_wrapper", "hex", "base64"]


def test_peel_encoding_layers_base32_binary_hex_chain() -> None:
    """Rantai Base32 -> Binary -> Hex harus dikupas dalam urutan lapisan yang tepat."""
    flag = "CTF{base32_binary_hex}"
    hex_text = encode_hex(flag)
    binary_text = "".join(f"{byte:08b}" for byte in hex_text.encode("ascii"))
    layered = base64.b32encode(binary_text.encode("ascii")).decode("ascii")

    result = peel_encoding_layers(layered)

    assert result["final_text"] == flag
    assert result["steps"] == ["base32", "binary", "hex"]


def test_peel_encoding_layers_base85_and_ascii85() -> None:
    """Base85 dan ASCII85 harus dikupas hanya saat hasilnya teks yang dapat dicetak."""
    flag = "CTF{base85_ok}"
    encoded_values = (
        (base64.b85encode(flag.encode("ascii")).decode("ascii"), "base85"),
        (base64.a85encode(flag.encode("ascii")).decode("ascii"), "ascii85"),
        (
            base64.a85encode(flag.encode("ascii"), adobe=True).decode("ascii"),
            "ascii85",
        ),
    )

    for encoded, expected_step in encoded_values:
        result = peel_encoding_layers(encoded)
        assert result["final_text"] == flag
        assert result["steps"][0] == expected_step


def test_peel_encoding_layers_binary_octal_and_decimal_ascii() -> None:
    """Binary berkelompok/kontinu, Octal, dan Decimal ASCII harus menghasilkan teks."""
    flag = "CTF{ascii_codes}"
    representations = (
        ("".join(f"{byte:08b}" for byte in flag.encode("ascii")), "binary", flag),
        (" ".join(f"{byte:08b}" for byte in flag.encode("ascii")), "binary", flag),
        (" ".join(f"{byte:03o}" for byte in flag.encode("ascii")), "octal", flag),
        (" ".join(str(byte) for byte in flag.encode("ascii")), "decimal", flag),
        ("65 66", "decimal", "AB"),
        ("101 102", "octal", "AB"),
    )

    for encoded, expected_step, expected_text in representations:
        result = peel_encoding_layers(encoded)
        assert result["final_text"] == expected_text
        assert result["steps"][0] == expected_step


def test_peel_encoding_layers_rejects_nonprintable_decoded_bytes() -> None:
    """Hasil decode biner yang bukan teks cetak tidak boleh diterima sebagai lapisan."""
    binary_nul = "00000000"
    result = peel_encoding_layers(binary_nul)

    assert result["final_text"] == binary_nul
    assert result["steps"] == []


def test_bruteforce_caesar_and_rot13() -> None:
    """bruteforce_caesar harus menemukan plaintext bahasa Inggris dengan Chi-Squared terendah."""
    plaintext = "The quick brown fox jumps over the lazy dog in the park."
    cipher = "".join(
        chr((ord(c) - 65 + 7) % 26 + 65) if "A" <= c <= "Z"
        else chr((ord(c) - 97 + 7) % 26 + 97) if "a" <= c <= "z"
        else c
        for c in plaintext
    )
    candidates = bruteforce_caesar(cipher, top_n=3)
    assert candidates[0].shift == 7
    assert candidates[0].plaintext == plaintext


def test_break_vigenere_with_ioc() -> None:
    """break_vigenere harus mengestimasi panjang kunci via IoC dan memulihkan plaintext."""
    plaintext = (
        "Cryptography is the practice and study of techniques for secure communication "
        "in the presence of adversarial behavior during capture the flag competitions."
    )
    key = "KEY"
    encrypted = []
    ki = 0
    for ch in plaintext:
        if ch.isalpha():
            s = ord(key[ki % len(key)]) - 65
            base = 65 if ch.isupper() else 97
            encrypted.append(chr((ord(ch) - base + s) % 26 + base))
            ki += 1
        else:
            encrypted.append(ch)

    result = break_vigenere("".join(encrypted))
    assert result.key == key
    assert result.key_length == 3
    assert result.plaintext == plaintext


def test_lookup_hash_wordlist_common_algorithms() -> None:
    """lookup_hash_wordlist mencocokkan hash umum terhadap wordlist lokal tetap."""
    assert len(COMMON_WORDLIST) >= 400

    md5_res = lookup_hash_wordlist(hashlib.md5(b"ciphermind").hexdigest())
    assert md5_res is not None
    assert md5_res.algorithm == "MD5"
    assert md5_res.plaintext == "ciphermind"

    sha1_res = lookup_hash_wordlist(hashlib.sha1(b"secret").hexdigest())
    assert sha1_res is not None
    assert sha1_res.algorithm == "SHA-1"
    assert sha1_res.plaintext == "secret"

    sha224_res = lookup_hash_wordlist(hashlib.sha224(b"secret").hexdigest())
    assert sha224_res is not None
    assert sha224_res.algorithm == "SHA-224"
    assert sha224_res.plaintext == "secret"

    sha256_res = lookup_hash_wordlist(hashlib.sha256(b"ctf").hexdigest())
    assert sha256_res is not None
    assert sha256_res.algorithm == "SHA-256"
    assert sha256_res.plaintext == "ctf"

    sha512_res = lookup_hash_wordlist(hashlib.sha512(b"secret").hexdigest())
    assert sha512_res is not None
    assert sha512_res.algorithm == "SHA-512"
    assert sha512_res.plaintext == "secret"

    assert lookup_hash_wordlist("0" * 32) is None

