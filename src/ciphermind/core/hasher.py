"""Modul lookup hash lokal menggunakan wordlist tetap kata sandi dan istilah CTF umum.

Mendukung pencocokan cepat MD5, SHA-1, SHA-224, SHA-256, dan SHA-512
secara offline tanpa perlu API eksternal.
"""

import hashlib

from pydantic import BaseModel, Field

COMMON_WORDLIST: tuple[str, ...] = (
    "password", "123456", "12345678", "123456789", "12345", "1234", "1234567890",
    "qwerty", "abc123", "letmein", "monkey", "dragon", "baseball", "football",
    "iloveyou", "trustno1", "sunshine", "princess", "admin", "administrator",
    "welcome", "shadow", "ashley", "michael", "charlie", "andrew", "matthew",
    "jessica", "joshua", "daniel", "david", "thomas", "robert", "james", "john",
    "master", "hello", "freedom", "whatever", "qazwsx", "password1", "passw0rd",
    "p@ssword", "p@ssw0rd", "admin123", "root", "toor", "guest", "user", "test",
    "testing", "demo", "default", "changeme", "secret", "secrets", "supersecret",
    "111111", "000000", "654321", "666666", "7777777", "88888888", "999999999",
    "qwertyuiop", "asdfghjkl", "zxcvbnm", "1q2w3e4r", "1qaz2wsx", "zaq12wsx",
    "batman", "superman", "spiderman", "ironman", "matrix", "starwars", "pokemon",
    "naruto", "hacker", "hackerman", "elite", "1337", "leet", "pwned", "owned",
    "ctf", "flag", "flags", "ciphermind", "cipher", "crypto", "cryptography",
    "encryption", "decryption", "plaintext", "ciphertext", "hash", "hashing",
    "md5", "sha1", "sha256", "sha512", "bcrypt", "argon2", "pbkdf2", "salt",
    "pepper", "rainbow", "wordlist", "bruteforce", "dictionary", "collision",
    "preimage", "rsa", "aes", "des", "3des", "rc4", "chacha20", "salsa20",
    "diffie", "hellman", "elgamal", "ecdsa", "ed25519", "curve25519", "ecc",
    "xor", "rot13", "caesar", "vigenere", "atbash", "railfence", "playfair",
    "base64", "base32", "base58", "base85", "hex", "binary", "ascii", "utf8",
    "jwt", "token", "bearer", "oauth", "session", "cookie", "csrf", "xss",
    "sqli", "injection", "payload", "exploit", "shell", "reverse", "bind",
    "binwalk", "strings", "objdump", "ghidra", "radare2", "gdb", "pwndbg",
    "pwntools", "rop", "canary", "aslr", "nx", "pie", "shellcode", "overflow",
    "buffer", "heap", "stack", "format", "ret2libc", "syscall", "kernel",
    "linux", "ubuntu", "debian", "kali", "parrot", "fedora", "arch", "alpine",
    "bash", "zsh", "python", "python3", "golang", "rust", "clang", "gcc",
    "docker", "container", "kubernetes", "ansible", "terraform", "vagrant",
    "nginx", "apache", "caddy", "redis", "postgres", "mysql", "sqlite", "mongo",
    "ssh", "sftp", "ftp", "telnet", "http", "https", "tls", "ssl", "x509",
    "pem", "der", "pkcs1", "pkcs8", "pubkey", "privkey", "modulus", "exponent",
    "prime", "primes", "totient", "euler", "fermat", "wiener", "hastad",
    "padding", "oracle", "cbc", "ecb", "ctr", "gcm", "iv", "nonce", "mac",
    "hmac", "signature", "verify", "digest", "checksum", "crc32", "adler32",
    "entropy", "shannon", "frequency", "coincidence", "kasiski", "lfsr", "prng",
    "random", "urandom", "seed", "mersenne", "twister", "z3", "sympy", "sagemath",
    "alpha", "beta", "gamma", "delta", "epsilon", "omega", "sigma", "theta",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "hundred", "thousand", "million", "first", "second", "third",
    "apple", "banana", "orange", "grape", "mango", "cherry", "lemon", "melon",
    "coffee", "tea", "matcha", "espresso", "latte", "mocha", "water", "juice",
    "server", "client", "network", "packet", "wireshark", "pcap", "tcpdump",
    "firewall", "proxy", "gateway", "router", "switch", "subnet", "localhost",
    "loopback", "domain", "dns", "whois", "nmap", "scan", "port", "socket",
    "database", "table", "column", "record", "query", "index", "schema", "backup",
    "config", "settings", "env", "dotenv", "apikey", "secretkey", "privatekey",
    "publickey", "passphrase", "pincode", "unlock", "access", "granted", "denied",
    "login", "logout", "signin", "signup", "register", "profile", "account",
    "system", "service", "daemon", "worker", "masterkey", "subkey", "roundkey",
    "block", "stream", "keystream", "feistel", "sbox", "pbox", "permutation",
    "substitution", "transposition", "affine", "hill", "bacon", "morse", "braille",
    "stego", "steganography", "lsb", "exif", "metadata", "forensics", "memory",
    "volatility", "autopsy", "sleuth", "timeline", "artifact", "evidence",
    "malware", "ransomware", "trojan", "backdoor", "rootkit", "keylogger",
    "phishing", "spoofing", "sniffing", "mitm", "replay", "downgrade",
    "vulnerability", "cve", "patch", "advisory", "audit", "pentest", "redteam",
    "blueteam", "soc", "siem", "alert", "incident", "response", "triage",
    "sandbox", "isolated", "timeout", "subprocess", "containerized",
    "ninja", "samurai", "knight", "wizard", "phoenix", "falcon", "eagle", "hawk",
    "tiger", "lion", "panther", "wolf", "fox", "bear", "shark", "whale",
    "silver", "gold", "platinum", "diamond", "emerald", "ruby", "sapphire",
    "crimson", "cobalt", "indigo", "violet", "scarlet", "emerald1", "gold123",
    "spring", "summer", "autumn", "winter", "january", "february", "march",
    "april", "may", "june", "july", "august", "september", "october", "november",
    "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "today", "tomorrow", "yesterday", "midnight", "sunrise",
    "sunset", "horizon", "galaxy", "nebula", "cosmos", "quantum", "photon",
    "electron", "neutron", "proton", "atom", "molecule", "matrix123",
    "cyber", "cybersecurity", "infosec", "appsec", "netsec", "devsecops",
    "github", "gitlab", "bitbucket", "commit", "branch", "merge", "rebase",
    "pullrequest", "release", "version", "benchmark", "journal", "paper",
    "experiment", "hypothesis", "baseline", "metric", "accuracy", "latency",
    "iteration", "solver", "agent", "autonomous", "hybrid", "deterministic",
    "openrouter", "groq", "ollama", "llama", "qwen", "gemini", "claude",
    "flag{test}", "CTF{test}", "CTF{hello}", "CTF{flag}", "CTF{admin}",
    "admin@123", "root@123", "test123", "user123", "guest123", "pass123",
    "secret123", "welcome1", "welcome123", "qwerty123", "abc12345", "123456a",
    "football1", "baseball1", "monkey123", "dragon123", "letmein123",
    "shadow123", "master123", "hacker123", "cyber123", "crypto123",
    "flag123", "ctf123", "ctf2024", "ctf2025", "ctf2026", "ctf2027",
    "indonesia", "jakarta", "bandung", "surabaya", "yogyakarta", "merdeka",
    "garuda", "nusantara", "rahasia", "sandi", "kunci", "gerbang", "aman",
    "belajar", "kriptografi", "keamanan", "jaringan", "komputer", "informatika",
    "mahasiswa", "skripsi", "jurnal", "penelitian", "portofolio",
    "hunter2", "correcthorsebatterystaple", "open_sesame", "opensesame",
    "sesame", "abracadabra", "hocuspocus", "alakazam", "eureka", "bingo",
    "victory", "champion", "winner", "success", "verified", "confirmed",
    "hello_world", "helloworld", "foo", "bar", "baz", "qux", "foobar",
    "lorem", "ipsum", "dolor", "amet", "null", "none", "true", "false",
    "void", "empty", "blank", "zero0", "one1", "two2", "three3", "four4",
    "five5", "six6", "seven7", "eight8", "nine9", "ten10", "a", "b", "c",
)

_ALGO_BY_LENGTH: dict[int, tuple[str, str]] = {
    32: ("MD5", "md5"),
    40: ("SHA-1", "sha1"),
    56: ("SHA-224", "sha224"),
    64: ("SHA-256", "sha256"),
    128: ("SHA-512", "sha512"),
}


class HashLookupResult(BaseModel):
    """Hasil pencocokan hash terhadap wordlist lokal."""

    hash_value: str = Field(..., description="String hash input (lowercase).")
    algorithm: str = Field(..., description="Algoritma hash yang cocok (MD5, SHA-1, atau SHA-256).")
    plaintext: str = Field(..., description="Kata sandi/istilah asli yang menghasilkan hash tersebut.")


def lookup_hash_wordlist(hash_str: str) -> HashLookupResult | None:
    """Cocokkan hash umum terhadap wordlist CTF lokal tetap (~500 entri).

    Returns:
        HashLookupResult jika ditemukan kecocokan, atau None jika tidak ditemukan.
    """
    cleaned = hash_str.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]

    algo_info = _ALGO_BY_LENGTH.get(len(cleaned))
    if algo_info is None:
        return None

    algo_name, hashlib_name = algo_info
    for word in COMMON_WORDLIST:
        digest = hashlib.new(hashlib_name, word.encode("utf-8")).hexdigest()
        if digest == cleaned:
            return HashLookupResult(
                hash_value=cleaned,
                algorithm=algo_name,
                plaintext=word,
            )
    return None
