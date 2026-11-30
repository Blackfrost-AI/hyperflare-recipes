# Inkling-2-Mini-Derisked on DGX Spark (GB10) — Native Flare / Helios Recipe

Production-ready AOT compilation and pure-Rust serving recipe for **[`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)** on a single **NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** using **[NVIDIA Flare / Helios](https://github.com/NVIDIA/flare-local-inference)** and **`hyperflare-recipes`**.

This recipe exports the checkpoint's mixed NVFP4/MXFP8 trunk, native vision encoder, and built-in 3-layer **DSpark** speculative drafter (`mtp.safetensors`) with **NVFP4-quantized draft vocabulary and Markov transition heads** (`--draft-head-quantization nvfp4 --markov-head-quantization nvfp4`), delivering:

* **Full 1,048,576-token (1M) logical context** with **3.09M FP8 E4M3 KV-cache tokens** and **588 shared prefix-cache snapshot slots** resident on a single DGX Spark (with 24 GiB reserved for the host OS).
* **3,700–4,116 tok/s long-context prefill** on Blackwell `sm_121` tensor cores (`2.45 s` TTFT on ~10k tokens; `15.2 s` TTFT on ~56k tokens).
* **Up to 69.3 tok/s single-stream code decode** and **139.6 tok/s aggregate decode at 8 concurrent streams** — with DSpark speculative drafting active across all batch sizes (`1 → 8`) and zero Python at serve time.
* **Native multimodal vision (`text` + `image`), separated reasoning, and OpenAI-compatible tool calling** served directly from the native Rust `flare` binary (~18s warm boot).

---

## Why NVFP4 Draft & Markov Heads Matter on GB10

On DGX Spark (`sm_121`, ~273 GB/s LPDDR5X unified memory), single-stream autoregressive decode is memory-bandwidth bound. By default, Inkling 2 Mini's DSpark drafter executes its vocabulary head (`201,024 × 2,304` in BF16 ≈ **926 MB**) and Markov head in BF16 on every draft step.

Quantizing only the **draft proposal heads** to NVFP4 at export time (`--draft-head-quantization nvfp4 --markov-head-quantization nvfp4`):

1. **Cuts per-draft-step memory traffic by ~4×** across LPDDR5X.
2. **Lifts adaptive width-8 speculative utilization from 60% → 93%** on single-stream decode (no need to force fixed width-8, which penalizes prose).
3. **Preserves exact target-model verification precision** — every accepted token is still verified against the unmodified checkpoint weights (verified exact recall on a 56,169-token needle-in-a-haystack test and live tool calling).

---

## 1. Tested Hardware & Software Stack

| Component | Version / Pin |
| :--- | :--- |
| **Hardware** | NVIDIA DGX Spark — GB10 (`sm_121`), 20-core ARM (`Cortex-X925` / `Cortex-A725`), 121 GiB usable unified RAM |
| **OS / Driver / CUDA** | Ubuntu 24.04.5 LTS (`aarch64`), NVIDIA Driver `580.178.04`, CUDA Toolkit `13.0` |
| **Core Runtime (`flare-cli` / Helios)** | `NVIDIA/flare-local-inference` (`main`, post-`v0.4.1`) |
| **Recipes (`hyperflare-recipes`)** | `Blackfrost-AI/hyperflare-recipes` branch `recipe/inkling-2-mini-derisked-dgx-spark` (based on `1bd120f`) |
| **Checkpoint** | `Blackfrost-AI/Inkling-2-Mini-Derisked` @ `c352150aacc7d0ca4f6e4f4994cfe39b1077daa8` (alias: `inkling-2-mini-derisked`) |
| **Preparation Stack** | Python `3.12`, `torch==2.14.1+cu132`, `triton==3.8.0`, `flashinfer-python` (locked in `uv.lock`) |

---

## 2. Prerequisites

Install the native build toolchain and headers on Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config protobuf-compiler \
  libssl-dev python3-dev liburing-dev
```

Ensure you also have:
* **Rust toolchain** (`cargo` / `rustc`, via [rustup.rs](https://rustup.rs))
* **`uv`** (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
* **CUDA Toolkit 13.x** (`nvcc` and CUPTI on `PATH`)
* **Free disk:** ~25 GB for the checkpoint + ~25 GB for the exported runtime core and Triton/b12x kernel cache.

> **Note for non-root installs:** If `liburing-dev` or `libssl-dev` are unpacked into a userspace prefix (e.g. `~/.local`), export `PKG_CONFIG_PATH`, `LD_LIBRARY_PATH`, `CPATH`, `OPENSSL_INCLUDE_DIR`, and `OPENSSL_LIB_DIR` before running `uv sync` and `export.sh`. The included `export.sh` automatically checks `~/.local` for `liburing`.

---

## 3. Quick Start

### Step 1 — Build the Native Rust `flare` Server
```bash
git clone https://github.com/NVIDIA/flare-local-inference.git
cd flare-local-inference
cargo build --release --manifest-path flare-cli/Cargo.toml
# Produces: flare-cli/target/release/flare
```

### Step 2 — Clone This Recipe Branch & Sync Preparation Dependencies
```bash
git clone -b recipe/inkling-2-mini-derisked-dgx-spark \
  https://github.com/Blackfrost-AI/hyperflare-recipes.git
cd hyperflare-recipes
uv sync --locked
```

Verify the registered checkpoint alias offline:
```bash
.venv/bin/python -m hyperflare_recipes.cli export inkling-2-mini-derisked --help
```

### Step 3 — Export the AOT Runtime Core (One-Time Compile)
Stop any other GPU workloads so Ignition has full unified memory during compilation and graph capture, then run:

```bash
bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
```

Or invoke directly (pass a local directory path in place of `inkling-2-mini-derisked` if you already downloaded the checkpoint):

```bash
.venv/bin/python -m hyperflare_recipes.cli export inkling-2-mini-derisked \
  --gpus 0 \
  --max-concurrency 8 \
  --prefill-chunk-size 8192 \
  --autotune-effort default \
  --compile-workers 6 \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization nvfp4 \
  --repo-id Blackfrost-AI/Inkling-2-Mini-Derisked
```

* First-time cold export compiles **142 CUDA graphs** (`11,910` kernel functions) and populates `~/.cache/flare/kernels`. Expect ~45–60 minutes on a completely cold Triton cache; subsequent exports reuse the cached b12x/Triton kernels.
* At completion, export prints the core path, e.g.:
  `Exported cache entry: ~/.cache/flare/packages/models/Inkling-2-Mini-Derisked/gb10-tp1-<timestamp>`

> **Important flag note:** Do **not** combine `--native-dense-activations` with `--draft-head-quantization nvfp4`. On-the-fly NVFP4 quantization of `draft.head` is weight-only (no static input activation global scale in the checkpoint) and will fail validation during graph construction.

### Step 4 — Serve with Pure-Rust `flare` (Helios)

```bash
CORE_PATH=/path/to/exported/core \
FLARE_BIN=/path/to/flare-local-inference/flare-cli/target/release/flare \
HOST=127.0.0.1 \
PORT=8000 \
  bash recipes/dgx-spark-inkling2-mini-derisked/serve.sh
```

By default `serve.sh` binds `127.0.0.1:8000` with:
* `--served-model-name Inkling-2-Mini-Derisked`
* `--max-concurrency 8`
* `--mtp-draft-tokens 7` (adaptive verification enabled)
* `--prefix-cache-memory 2G`
* `--memory-limit -24G` (reserves 24 GiB for host OS/desktop/agents; allocates ~59.8 GiB GPU KV cache ≈ **3.09M FP8 KV tokens**)

> **Security:** Keep `HOST=127.0.0.1` or bind only to a private WireGuard/VPN interface when running without `--api-key-file`. Never bind an unauthenticated server to `0.0.0.0` on an untrusted LAN.

### Step 5 — Verify & Benchmark

```bash
curl -sf http://127.0.0.1:8000/v1/models
python3 recipes/dgx-spark-inkling2-mini-derisked/bench.py \
  --base http://127.0.0.1:8000/v1 \
  --model Inkling-2-Mini-Derisked
```

---

## 4. Measured DGX Spark (GB10) Benchmarks

All measurements were taken on a single **NVIDIA DGX Spark (GB10, `sm_121`)** serving `Inkling-2-Mini-Derisked` at `--max-concurrency 8`, `--mtp-draft-tokens 7`, `--memory-limit -24G` (**3.09M FP8 KV tokens**, **588 shared snapshot slots**, warm boot **17–18s**, vision enabled).

### Tuning Progression (BF16 Draft Baseline vs. NVFP4 Draft + Markov Heads)

| Benchmark | Baseline (BF16 draft, Adaptive) | Baseline (BF16 draft, Fixed W8) | **This Recipe (NVFP4 draft + Markov, Adaptive)** |
| :--- | ---: | ---: | ---: |
| **Width-8 draft utilization (`batch=1`)** | `60%` (`1544 / 2556`) | `100%` | **`93%` (`1974 / 2121`)** |
| **Short-prompt TTFT** | `0.14 – 0.16 s` | `0.16 – 0.17 s` | **`0.14 – 0.17 s`** |
| **Temp 0 decode (300 tok, median)** | `45.8 tok/s` | `39.1 tok/s` | **`49.1 tok/s`** |
| **Temp 0 — Code / DevOps / Prose** | `54.9` / `48.1` / `43.7` | `69.3` / `41.6` / `36.1` | **`61.3` / `49.7` / `45.8 tok/s`** |
| **Temp 1 decode (300 tok, median)** | `41.1 tok/s` | `38.3 tok/s` | **`45.0 tok/s`** |
| **Temp 1 — Code / DevOps / Prose** | `58.7` / `38.7` / `42.6` | `63.4` / `39.5` / `37.0` | **`69.3` / `47.6` / `42.4 tok/s`** |
| **Tool calling (`get_weather`, Tokyo)** | `55.7 tok/s` (PASS) | — | **`63.4 tok/s`** (`0.27 s` TTFT, PASS) |
| **~10k prompt prefill / TTFT** | `4,147 tok/s` (`2.43 s`) | — | **`4,116 tok/s` (`2.45 s`)** |
| **~56k needle prefill / TTFT / decode** | `3,700` / `15.2 s` / `62.0 tok/s` | — | **`3,704 tok/s` / `15.2 s` / `55.1 tok/s`** (exact recall PASS) |

### Concurrency Scaling (`n = 1 → 8`, 250 tok/stream, temp 0)

| Concurrent Streams | Baseline Aggregate | **NVFP4-Draft Aggregate** | **NVFP4-Draft Per-Stream Range** |
| ---: | ---: | ---: | ---: |
| **1** | `47.0 – 55.7 tok/s` | `42.0 – 57.7 tok/s` | `42.0 – 57.7 tok/s` |
| **2** | `58.2 – 62.0 tok/s` | **`67.5 – 68.9 tok/s`** | `33.8 – 38.0 tok/s` |
| **4** | `84.7 – 89.6 tok/s` | **`92.4 – 93.1 tok/s`** | `23.1 – 30.8 tok/s` |
| **8** | `123.7 – 126.7 tok/s` | **`125.9 – 139.6 tok/s`** | `15.7 – 24.9 tok/s` |

* Speculative telemetry (`/metrics`) on the NVFP4-draft run: **`5,682` accepted draft tokens** across **`4,379` draft rounds** with active width-8 drafting across `batch=1, 2, 4, 6, 8`.
* Full machine-readable benchmark receipt: [`benchmarks/gb10-nvfp4-draft-20261129.json`](benchmarks/gb10-nvfp4-draft-20261129.json).

### Fine-Tuned Derivative Validation (`Blackfrost-AI/Zero-Cool-Mini`)

The exact same export pipeline (`MODEL_SOURCE=/path/to/checkpoint`) was also validated on Blackfrost AI's fine-tuned `inkling2_loop` derivative **`Zero-Cool-Mini`** (reusing the warm Triton/b12x cache, all 142 forwards compiled in **119.4 s** and warm-booted in **16 s**):

| Metric | `Inkling-2-Mini-Derisked` | **`Zero-Cool-Mini` (Fine-Tuned)** |
| :--- | ---: | ---: |
| **Warm boot** | `18 s` | **`16 s`** |
| **Peak single-stream code decode** | `69.3 tok/s` | **`76.0 tok/s`** (`n=1` code) / `65.1` (300t temp 0) |
| **Temp 0 / Temp 1 short median** | `49.1` / `45.0 tok/s` | **`47.0` / `45.0 tok/s`** |
| **Tool calling (`get_weather`, Tokyo)** | `63.4 tok/s` | **`68.0 tok/s`** (`0.28 s` TTFT, PASS) |
| **~10k prompt prefill / decode** | `4,116` / `44.0 tok/s` | **`4,110` / `54.2 tok/s`** |
| **~56k needle prefill / decode** | `3,704` / `55.1 tok/s` | **`3,684` / `56.4 tok/s`** (exact recall PASS) |
| **Concurrency `n=8` aggregate** | `125.9 – 139.6 tok/s` | **`126.0 – 126.2 tok/s`** (`83%` W8 @ `batch=8`) |
| **DSpark depth-1 acceptance** | `69.6%` | **`67.7%`** (`2,729 / 4,033`, minimal drift) |

* Receipt: [`benchmarks/gb10-zero-cool-mini-20261129.json`](benchmarks/gb10-zero-cool-mini-20261129.json).

---

## 5. Persistent Service Deployment (`systemd --user`)

To keep the native Rust `flare` server running across logins and reboots:

```bash
# 1. Copy and customize the example unit (set CORE_PATH, --host, --port, --served-model-name)
mkdir -p ~/.config/systemd/user
cp recipes/dgx-spark-inkling2-mini-derisked/systemd/flare-inkling2-mini.service.example \
   ~/.config/systemd/user/flare-inkling2-mini.service
$EDITOR ~/.config/systemd/user/flare-inkling2-mini.service

# 2. Enable user lingering (so the unit starts automatically on boot) and start it
loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now flare-inkling2-mini.service
systemctl --user status flare-inkling2-mini.service
```

---

## 6. Optional Tuning Knobs

| Goal | Flag | Effect |
| :--- | :--- | :--- |
| **More host RAM for co-serving / desktop** | `--memory-limit -40G` (at `flare run`) | Reserves 40 GiB for host; still retains ~2.2M FP8 KV tokens with zero decode speed loss |
| **Omit vision tower** | `--language-model-only` (at `export`) | Drops vision encoder & 300 MiB image buffers, converting that memory into extra KV pages |
| **Disable speculative drafting at runtime** | `--mtp-draft-tokens 0` (at `flare run`) | Uses the plain non-speculative graphs exported in the same core |
| **Expose Prometheus telemetry** | Built-in `GET /metrics` | Exposes per-batch speculative round widths, draft acceptance, and prefix-cache histograms |

---

## 7. Files in This Folder

* [`README.md`](README.md) — Full setup, architecture rationale, persistence guide, and benchmark documentation
* [`export.sh`](export.sh) — Parameterized AOT export script (`NVFP4` draft + Markov heads)
* [`serve.sh`](serve.sh) — Parameterized pure-Rust `flare run` launch wrapper
* [`bench.py`](bench.py) — Stdlib-only single-stream, tool-call, 10k/56k needle, and concurrency (`1 → 8`) benchmark suite
* [`systemd/flare-inkling2-mini.service.example`](systemd/flare-inkling2-mini.service.example) — Reboot-persistent `systemd --user` service template
* [`benchmarks/gb10-nvfp4-draft-20261129.json`](benchmarks/gb10-nvfp4-draft-20261129.json) — Machine-readable GB10 benchmark receipt (`Inkling-2-Mini-Derisked`)
* [`benchmarks/gb10-zero-cool-mini-20261129.json`](benchmarks/gb10-zero-cool-mini-20261129.json) — Machine-readable GB10 benchmark receipt (`Zero-Cool-Mini` fine-tuned derivative)

## Attribution & License

* Recipe and scripts are licensed under **Apache 2.0** (matching `hyperflare-recipes`).
* Model weights: [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) (derived from [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)); upstream model license terms apply.
