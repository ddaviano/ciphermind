# CipherMind

![CipherMind CLI Demo](assets/demo.png)

```text
    .---.   |   .---.      C I P H E R M I N D
   /  ∑  \  |  /  π  \     HYBRID CRYPTOGRAPHY & REASONING SUITE
  (  ( ≡ )--⊕--( ≡ )  )    ─────────────────────────────────────
   \  ∫  /  |  \  √  /     Autonomous ReAct & Deterministic Engine
    '---'   |   '---'      v0.1.0 // Deterministic + ReAct Core
```

**CipherMind** is a Python toolkit for cryptography education and authorized CTF challenges. Its **Hybrid Deterministic-First + ReAct AI Agent** architecture attempts local decoding and mathematical solvers first, then delegates unresolved cases to an agent that selects tools and tests hypotheses. Deterministic results are verifiable; the LLM orchestrates tools rather than serving as an unchecked source of cryptographic answers.

## Features

- **Deterministic core:** pattern detection, entropy and IoC analysis, layered Base64/Base32/Base85/Hex/Binary/Octal/Decimal/URL decoding, Caesar/ROT13, bounded local hash lookup, and solvers for weak RSA and Diffie-Hellman XOR challenges.
- **ReAct agent:** local Ollama or OpenAI-compatible APIs, with native tool calling and a JSON fallback for Ollama models that do not support native tool calls.
- **Solver execution:** Python scripts run through a constrained runner with a timeout, AST checks, and environment isolation. These controls are process-level restrictions, not a security sandbox for untrusted code.
- **Context and reports:** small UTF-8 challenge files can be inlined; `--hint` adds challenge context and `--writeup` exports a Markdown report after a flag is verified.
- **Evaluation:** 30 synthetic samples with results recorded in `benchmarks/results_final.csv`.

## Installation

CipherMind requires Python **3.14+** and [`uv`](https://docs.astral.sh/uv/).

### Global installation with uv

Run this from the project directory:

```bash
uv tool install .
ciphermind --help
```

To use the configuration and examples in this checkout, run the command from the project root or pass `--config` explicitly.

### Development setup

```bash
uv sync
uv run pytest
```

## Model configuration

The default provider is Ollama with `qwen2.5-coder:7b`. Start Ollama and pull the model:

```bash
ollama pull qwen2.5-coder:7b
```

Provider settings are in `config/settings.yaml`. For an OpenAI-compatible provider, select it in the configuration or pass `--provider openai_api`, then set `CIPHERMIND_API_KEY` in the environment.

## CLI usage

### Deterministic scan

`scan` reports entropy, detected patterns, and encoding pre-pass results without starting an LLM:

```bash
ciphermind scan "5d41402abc4b2a76b9719d911017c592"
ciphermind scan examples/01_multi_layer.txt
```

### Solve a string, file, or directory

```bash
# Add challenge context as the primary analysis hint
ciphermind solve "ciphertext or challenge parameters" \
  --hint "The output references an RFC and has an unusual block length."

# Export a report after the flag has been verified
ciphermind solve examples/02_rsa_small.txt \
  --hint "Check whether the prime factors are close together." \
  --writeup writeups/rsa-small.md

# Solve a directory-based challenge
ciphermind solve ./benchmarks/challenges/ctf_xor_repeating --verbose

# Override the provider or model
ciphermind solve examples/03_dh_xor.txt \
  --provider ollama --model qwen2.5-coder:7b
```

`--hint` also has the `-H` alias. `--writeup` accepts a Markdown file path. Recognized hashes are checked against the project's fixed local wordlist. An external `--wordlist` option is not currently supported.

### Ready-to-run challenge examples

Run these commands from the project root:

```bash
ciphermind scan examples/01_multi_layer.txt
ciphermind solve examples/01_multi_layer.txt
ciphermind solve examples/02_rsa_small.txt
ciphermind solve examples/03_dh_xor.txt
```

The examples are designed to be solved by the deterministic pre-pass without an LLM:

| File | Technique | Expected flag |
| :--- | :--- | :--- |
| `examples/01_multi_layer.txt` | Base64 → Hex → Caesar/ROT13 | `CTF{hibrid_deterministic_peeling_2027}` |
| `examples/02_rsa_small.txt` | Small RSA modulus with close factors | `CTF{rsa_small_modulus_cracked}` |
| `examples/03_dh_xor.txt` | Diffie-Hellman shared secret → repeating XOR | `CTF{diffie_hellman_shared_secret}` |

## Benchmark

The following results are summarized from `benchmarks/results_final.csv` for 30 challenges using the local **Ollama `qwen2.5-coder:7b`** model. Average iterations and latency are calculated across all samples, including unsolved challenges.

| Model | Challenges solved | Solve rate | Average iterations | Average time |
| :--- | :---: | :---: | :---: | :---: |
| `qwen2.5-coder:7b` | 23/30 | 76.7% | 2.30 | 7.48 seconds |

To rerun the evaluation:

```bash
uv run python benchmarks/run_eval.py \
  --provider ollama \
  --model qwen2.5-coder:7b \
  --output benchmarks/results.csv
```

## Repository layout

```text
ciphermind/
├── config/settings.yaml
├── examples/                  # Encoding, RSA, and DH-XOR examples
├── benchmarks/
│   ├── challenges/
│   ├── dataset.json
│   ├── results_final.csv
│   └── run_eval.py
├── src/ciphermind/
│   ├── agent/                  # Prompts, tool registry, and ReAct orchestrator
│   ├── core/                   # Codecs, detectors, hash lookup, and crypto solvers
│   ├── providers/              # Ollama and OpenAI-compatible providers
│   ├── sandbox/                # Constrained solver runner
│   └── cli.py
└── tests/
```

## Responsible use

CipherMind is intended for cryptography education and authorized CTF challenges. Use it only with data and challenges you own or are authorized to analyze. Verify all LLM and solver results; the toolkit does not guarantee that every challenge can be solved.
