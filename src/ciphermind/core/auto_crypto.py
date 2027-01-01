"""Auto-solver terbatas untuk pola RSA lemah dan Diffie-Hellman berbasis XOR."""

import multiprocessing
import re
from collections.abc import Iterator
from math import gcd, isqrt, prod
from multiprocessing.connection import Connection

_RSA_MAX_BITS = 360
_FERMAT_MAX_STEPS = 100_000
_FACTORINT_TIMEOUT_SECONDS = 30.0
_DH_MAX_BITS = 4096
_OFFICIAL_FLAG_RE = re.compile(
    r"\b(ctf|academy|htb|picoctf|flag|ductf|uiuctf|csaw|seccon)\{([^}]+)\}",
    re.IGNORECASE,
)


def _extract_integer(text: str, names: tuple[str, ...]) -> tuple[int, str] | None:
    alternatives = "|".join(re.escape(name) for name in names)
    match = re.search(
        rf"(?<![A-Za-z0-9_])(?:{alternatives})\s*[:=]\s*(0[xX][0-9a-fA-F]+|[0-9]+)",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    raw_value = match.group(1)
    if len(raw_value) > 1302:
        return None
    value = int(raw_value, 0) if raw_value.lower().startswith("0x") else int(raw_value)
    return value, raw_value


def _continued_fraction(numerator: int, denominator: int) -> Iterator[int]:
    while denominator:
        quotient, remainder = divmod(numerator, denominator)
        yield quotient
        numerator, denominator = denominator, remainder


def _wiener_private_exponent(e: int, n: int) -> int | None:
    """Mencari eksponen privat kecil melalui konvergen pecahan berlanjut e/n."""
    previous_numerator, numerator = 0, 1
    previous_denominator, denominator = 1, 0

    for coefficient in _continued_fraction(e, n):
        k = coefficient * numerator + previous_numerator
        d = coefficient * denominator + previous_denominator
        previous_numerator, numerator = numerator, k
        previous_denominator, denominator = denominator, d

        if k == 0 or d == 0 or (e * d - 1) % k:
            continue
        phi = (e * d - 1) // k
        sum_primes = n - phi + 1
        discriminant = sum_primes * sum_primes - 4 * n
        if discriminant < 0:
            continue
        root = isqrt(discriminant)
        if root * root != discriminant or (sum_primes + root) % 2:
            continue
        p = (sum_primes + root) // 2
        q = (sum_primes - root) // 2
        if p > 1 and q > 1 and p * q == n:
            return d
    return None


def _fermat_factors(n: int) -> tuple[int, int] | None:
    """Mencoba memfaktorkan n dengan selisih terbatas untuk faktor yang berdekatan."""
    a = isqrt(n)
    if a * a < n:
        a += 1

    for _ in range(_FERMAT_MAX_STEPS):
        difference = a * a - n
        b = isqrt(difference)
        if b * b == difference:
            p, q = a - b, a + b
            if p > 1 and p * q == n:
                return p, q
        a += 1
    return None


def _factorint_worker(n: int, connection: Connection) -> None:
    from sympy import factorint

    factors = factorint(n)
    connection.send({int(prime): int(power) for prime, power in factors.items()})
    connection.close()


def _bounded_factorint(n: int) -> dict[int, int] | None:
    """Menjalankan factorint di proses terpisah agar waktu komputasinya dapat dibatasi."""
    start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    context = multiprocessing.get_context(start_method)
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_factorint_worker, args=(n, sender))
    try:
        process.start()
    except (OSError, RuntimeError):
        receiver.close()
        sender.close()
        return None
    sender.close()

    try:
        if not receiver.poll(_FACTORINT_TIMEOUT_SECONDS):
            return None
        try:
            factors = receiver.recv()
        except EOFError:
            return None
        return factors if isinstance(factors, dict) else None
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
        process.join()


def _rsa_plaintext(
    n: int, ciphertext: int, private_exponent: int, method: str
) -> dict | None:
    message = pow(ciphertext, private_exponent, n)
    raw = message.to_bytes(max(1, (message.bit_length() + 7) // 8), "big").lstrip(b"\x00")
    try:
        plaintext = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not plaintext:
        return None
    return _solution("RSA", method, plaintext)


def _solution(algorithm: str, method: str, plaintext: str) -> dict[str, str]:
    result = {"algorithm": algorithm, "method": method, "plaintext": plaintext}
    for match in _OFFICIAL_FLAG_RE.finditer(plaintext):
        if match.group(2) != "...":
            result["flag"] = match.group(0)
            break
    return result


def _solve_rsa(n: int, e: int, ciphertext: int) -> dict | None:
    if n <= 1 or n.bit_length() > _RSA_MAX_BITS or e <= 1 or ciphertext < 0:
        return None

    private_exponent = _wiener_private_exponent(e, n)
    if private_exponent is not None:
        result = _rsa_plaintext(n, ciphertext, private_exponent, "wiener")
        if result is not None:
            return result

    factors = _fermat_factors(n)
    if factors is not None:
        phi = (factors[0] - 1) * (factors[1] - 1)
        if gcd(e, phi) == 1:
            private_exponent = pow(e, -1, phi)
            result = _rsa_plaintext(n, ciphertext, private_exponent, "fermat")
            if result is not None:
                return result

    factorization = _bounded_factorint(n)
    if not factorization or prod(prime**power for prime, power in factorization.items()) != n:
        try:
            import json
            import urllib.request

            url = f"https://factordb.com{n}"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_factors = data.get("factors", [])
            if data.get("status") in ("FF", "P") and raw_factors:
                factorization = {int(prime): int(power) for prime, power in raw_factors}
        except Exception:
            pass
    if not factorization or prod(prime**power for prime, power in factorization.items()) != n:
        return None

    phi = prod(prime ** (power - 1) * (prime - 1) for prime, power in factorization.items())
    if gcd(e, phi) != 1:
        return None
    private_exponent = pow(e, -1, phi)
    return _rsa_plaintext(n, ciphertext, private_exponent, "factorint")


def _extract_hex_ciphertext(text: str) -> bytes | None:
    match = re.search(
        r"""(?<![A-Za-z0-9_])enc["']?\s*[:=]\s*["']?(?:0[xX])?([0-9a-fA-F]+)""",
        text,
        re.IGNORECASE,
    )
    if match is None or len(match.group(1)) % 2:
        return None
    try:
        return bytes.fromhex(match.group(1))
    except ValueError:
        return None


def _solve_diffie_hellman(p: int, public_a: int, private_b: int, ciphertext: bytes) -> dict | None:
    if p <= 1 or p.bit_length() > _DH_MAX_BITS or private_b < 0 or not ciphertext:
        return None

    shared_secret = pow(public_a, private_b, p)
    key_bytes = shared_secret.to_bytes(
        max(1, (shared_secret.bit_length() + 7) // 8), "big"
    )
    fixed_width_key = shared_secret.to_bytes((p.bit_length() + 7) // 8, "big")
    candidates: list[dict[str, str]] = []
    key_options = [(key_bytes, "xor_big_endian")]
    if fixed_width_key != key_bytes:
        key_options.append((fixed_width_key, "xor_big_endian_padded"))
    key_options.append((str(shared_secret).encode("ascii"), "xor_ascii"))
    for key, method in key_options:
        plaintext_bytes = bytes(
            byte ^ key[index % len(key)] for index, byte in enumerate(ciphertext)
        )
        try:
            plaintext = plaintext_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if plaintext:
            result = _solution("Diffie-Hellman", method, plaintext)
            if "flag" in result:
                return result
            candidates.append(result)
    return candidates[0] if candidates else None


def try_auto_solve_math(text: str) -> dict | None:
    """Mencoba memecahkan RSA kecil yang lemah atau DH dengan ciphertext XOR.

    Hanya menggunakan parameter yang tertulis di input. RSA dibatasi hingga 360 bit,
    Fermat memiliki batas iterasi, dan factorint berjalan dengan timeout proses.
    """
    modulus = _extract_integer(text, ("n",))
    exponent = _extract_integer(text, ("e",))
    ciphertext = _extract_integer(text, ("ct", "c"))
    if modulus and exponent and ciphertext:
        if not modulus[1].lower().startswith("0x") and len(modulus[1]) > 110:
            return None
        result = _solve_rsa(modulus[0], exponent[0], ciphertext[0])
        if result is not None:
            return result

    prime = _extract_integer(text, ("p",))
    public_a = _extract_integer(text, ("A",))
    private_b = _extract_integer(text, ("b",))
    encrypted_hex = _extract_hex_ciphertext(text)
    if prime and public_a and private_b and encrypted_hex is not None:
        return _solve_diffie_hellman(
            prime[0],
            public_a[0],
            private_b[0],
            encrypted_hex,
        )
    return None
