# CipherMind

![CipherMind CLI Demo](assets/demo.png)


```text
        .-""""-.   .-""""-.
      .'  .-.  \ /  .-.  `.
     /   (   )  |  (   )   \
    |  .-`-'-.  |  .-`-'-.  |
    | | CIPHER | | | MIND | |
    |  `-.___.' | `.___.-'  |
     \          |          /
      `.        |        .'
        `-.___ CIPHERMIND'
```

**CipherMind** adalah toolkit edukasi kriptografi dan CTF berbasis Python. Arsitektur **Hybrid Deterministic-First + ReAct AI Agent** mencoba decoding dan solver matematis lokal terlebih dahulu, lalu menyerahkan kasus yang belum selesai kepada agent untuk memilih tool dan menguji hipotesis. Perhitungan deterministik membantu menjaga hasil tetap dapat diverifikasi; LLM digunakan sebagai orkestrator, bukan sebagai sumber jawaban kriptografi yang tidak teruji.

## Fitur

- **Core deterministik:** deteksi pola, analisis entropi dan IoC, decoding berlapis Base64/Base32/Base85/Hex/Binary/Octal/Decimal/URL, Caesar/ROT13, lookup hash lokal terbatas, serta solver RSA lemah dan Diffie-Hellman XOR.
- **ReAct agent:** Ollama lokal atau OpenAI-compatible API, dengan tool calling resmi dan fallback JSON untuk model Ollama yang tidak mendukung native tool calling.
- **Eksekusi solver:** skrip Python dijalankan lewat runner dengan batas waktu, pemeriksaan AST, dan isolasi environment. Ini adalah pembatasan proses, bukan sandbox keamanan untuk kode tak tepercaya.
- **Input & laporan:** file tantangan kecil UTF-8 dapat diberikan langsung; dukungan `--hint` untuk konteks dan `--writeup` untuk laporan Markdown setelah flag terverifikasi.
- **Evaluasi:** 30 sampel sintetis dengan hasil tersimpan di `benchmarks/results_final.csv`.

## Instalasi

CipherMind memerlukan Python **3.14+** dan [`uv`](https://docs.astral.sh/uv/).

### Instalasi global dengan uv

Jalankan dari direktori proyek:

```bash
uv tool install .
ciphermind --help
```

Untuk memakai konfigurasi dan contoh yang ada di checkout ini, tetap jalankan perintah dari root proyek atau tentukan `--config` secara eksplisit.

### Instalasi untuk pengembangan

```bash
uv sync
uv run pytest
```

## Konfigurasi model

Default menggunakan Ollama dengan model `qwen2.5-coder:7b`. Jalankan Ollama dan siapkan model:

```bash
ollama pull qwen2.5-coder:7b
```

Konfigurasi ada di `config/settings.yaml`. Untuk provider OpenAI-compatible, atur provider di konfigurasi atau gunakan `--provider openai_api`, lalu sediakan `CIPHERMIND_API_KEY` melalui environment variable.

## Penggunaan CLI

### Scan deterministik

`scan` menampilkan entropy, pola yang terdeteksi, dan hasil encoding pre-pass tanpa menjalankan LLM:

```bash
ciphermind scan "5d41402abc4b2a76b9719d911017c592"
ciphermind scan examples/01_multi_layer.txt
```

### Solve string, file, atau direktori

```bash
# Tantangan string, dengan narasi/hint sebagai konteks awal
ciphermind solve "ciphertext atau parameter soal" \
  --hint "Output merujuk RFC; panjang bloknya tidak lazim."

# Solve dan ekspor laporan hanya setelah flag terverifikasi
ciphermind solve examples/02_rsa_small.txt \
  --hint "Periksa kemungkinan faktor prima berdekatan." \
  --writeup writeups/rsa-small.md

# Tantangan berbasis direktori
ciphermind solve ./benchmarks/challenges/ctf_xor_repeating --verbose

# Override provider atau model
ciphermind solve examples/03_dh_xor.txt \
  --provider ollama --model qwen2.5-coder:7b
```

Opsi `--hint` memiliki alias `-H`; `--writeup` menerima path file Markdown. Hash yang dikenali dicocokkan hanya terhadap wordlist lokal tetap yang disertakan proyek. Opsi `--wordlist` untuk wordlist eksternal **belum tersedia**.

### Contoh tantangan siap pakai

Jalankan dari root proyek:

```bash
ciphermind scan examples/01_multi_layer.txt
ciphermind solve examples/01_multi_layer.txt
ciphermind solve examples/02_rsa_small.txt
ciphermind solve examples/03_dh_xor.txt
```

Contoh-contoh ini disusun agar deterministic pre-pass dapat mengupas encoding atau menyelesaikan parameter matematika tanpa memanggil LLM. Flag yang diharapkan:

| File | Teknik | Flag |
| :--- | :--- | :--- |
| `examples/01_multi_layer.txt` | Base64 → Hex → Caesar/ROT13 | `CTF{hibrid_deterministic_peeling_2027}` |
| `examples/02_rsa_small.txt` | RSA modulus kecil, faktor berdekatan | `CTF{rsa_small_modulus_cracked}` |
| `examples/03_dh_xor.txt` | Diffie-Hellman shared secret → repeating XOR | `CTF{diffie_hellman_shared_secret}` |

## Benchmark

Hasil berikut diringkas dari `benchmarks/results_final.csv` untuk evaluasi 30 tantangan dengan model lokal **Ollama `qwen2.5-coder:7b`**. Rata-rata iterasi dan latensi dihitung atas seluruh sampel, termasuk yang belum terselesaikan.

| Model | Tantangan selesai | Solve rate | Rata-rata iterasi | Rata-rata waktu |
| :--- | :---: | :---: | :---: | :---: |
| `qwen2.5-coder:7b` | 23/30 | 76.7% | 2.30 | 7.48 detik |

Untuk menjalankan evaluasi ulang:

```bash
uv run python benchmarks/run_eval.py \
  --provider ollama \
  --model qwen2.5-coder:7b \
  --output benchmarks/results.csv
```

## Struktur repository

```text
ciphermind/
├── config/settings.yaml
├── examples/                  # Contoh encoding, RSA, dan DH-XOR
├── benchmarks/
│   ├── challenges/
│   ├── dataset.json
│   ├── results_final.csv
│   └── run_eval.py
├── src/ciphermind/
│   ├── agent/                  # Prompt, registry tools, ReAct orchestrator
│   ├── core/                   # Codec, detektor, hash lookup, solver kripto
│   ├── providers/              # Ollama dan OpenAI-compatible API
│   ├── sandbox/                # Runner solver dengan pembatasan
│   └── cli.py
└── tests/
```

## Etika penggunaan

CipherMind ditujukan untuk pembelajaran kriptografi dan tantangan CTF yang diizinkan. Gunakan hanya terhadap data dan tantangan yang Anda miliki atau berwenang untuk analisisnya. Hasil LLM dan solver harus diverifikasi; tool ini tidak menjamin pemecahan setiap tantangan.
