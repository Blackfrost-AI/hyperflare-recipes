# Inkling-2-Mini Family on DGX Spark (GB10) — Native Flare / Helios Recipe

Production-ready AOT compilation and pure-Rust serving recipe for the **`Inkling-2-Mini`** (`inkling2_loop`) model family on a single **NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** using **[NVIDIA Flare / Helios](https://github.com/NVIDIA/flare-local-inference)** and **`hyperflare-recipes`**.

This branch supports **all three variants** out of the box — including **Blackfrost AI's** Derisked and Cyber-Tuned releases — and pairs them with a custom GB10 **NVFP4-quantized DSpark speculative drafting** configuration:

### Supported Model Variants

| CLI Alias | Model | Publisher | Description & Access |
| :--- | :--- | :--- | :--- |
| **`inkling-2-mini`** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`ed40e7da`) | Thinking Machines | Upstream stock base release (`inkling2_loop`, ModelOpt NVFP4/MXFP8 + vision + DSpark `mtp.safetensors`). Public. |
| **`inkling-2-mini-derisked`** | [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) (`c352150a`) | **Blackfrost AI** | **Blackfrost AI** DWM derisked release preserving full `inkling2_loop` NVFP4/MXFP8 geometry, vision, and DSpark `mtp.safetensors`. Public. |
| **`zero-cool-mini`** | [`Blackfrost-AI/Zero-Cool-Mini`](https://huggingface.co/Blackfrost-AI/Zero-Cool-Mini) (`a538faa1`) | **Blackfrost AI** | **Blackfrost AI** cyber-tuned release derived from `Inkling-2-Mini-Derisked` — fine-tuned for **security, coding, ML engineering, tool use, and authorized red-team operations**. *(Requires `hf auth login` while in Private Preview, or pass a local checkpoint path.)* |

All three variants share the exact same `Inkling2LoopForConditionalGeneration` architecture (24 physical layers executing as 48 logical looped visits, mixed NVFP4/MXFP8 SiTU experts, native vision encoder, and 3-layer DSpark `mtp.safetensors` drafter) and reuse the same warm Triton/`b12x` kernel cache on DGX Spark:

* **Full 1,048,576-token (1M) logical context** with **3.09M FP8 E4M3 KV-cache tokens** and **588 shared prefix-cache snapshot slots** resident on a single DGX Spark (with 24 GiB reserved for the host OS).
* **3,684–4,116 tok/s long-context prefill** on Blackwell `sm_121` tensor cores (`2.45 s` TTFT on ~10k tokens; `15.2 s` TTFT on ~56k tokens).
* **Up to 76.0 tok/s single-stream code decode** (`Zero-Cool-Mini`) and **139.6 tok/s aggregate decode at 8 concurrent streams** — with DSpark speculative drafting active across all batch sizes (`1 → 8`) and zero Python at serve time.
* **Native multimodal vision (`text` + `image`), separated reasoning, and OpenAI-compatible tool calling** served directly from the native Rust `flare` binary (**16–18s** warm boot).

---

## Custom GB10 Speculative Drafting Configuration (NVFP4 DSpark)

Flare's `inkling2_mini` recipe uses each checkpoint's built-in 3-layer **DSpark** recurrent drafter (`mtp.safetensors`, up to 7 draft tokens per round) rather than an external DFlash2 model. On DGX Spark (`sm_121`, ~273 GB/s LPDDR5X unified memory), single-stream decode is memory-bandwidth bound, and the default BF16 DSpark configuration becomes a bottleneck:

* By default, every draft step reads a **BF16 vocabulary head** (`201,024 × 2,304 × 2 B ≈ 926 MB`) plus a **BF16 Markov transition head** across LPDDR5X.
* With BF16 draft heads, Flare's adaptive verification scheduler dropped **40% of single-stream rounds** (`1,012 / 2,556`) back to `width=1` (no drafting). Forcing fixed width-8 (`--no-mtp-adaptive-verification`) boosted code (`54.9 → 69.3 tok/s`) but hurt prose/devops (`43.7 → 35.4 tok/s`) because rejected BF16 draft rounds cost more bandwidth than they saved.

### Our Tuned Drafting Setup (Enabled by Default in `export.sh` & `serve.sh`)
1. **Export-time NVFP4 draft & Markov head quantization:**
   ```bash
   --draft-head-quantization nvfp4 --markov-head-quantization nvfp4
   ```
   * Cuts per-draft-token memory traffic by **~4×** across GB10's LPDDR5X bus while keeping **target-model verification at exact checkpoint precision** (zero output drift; verified exact recall on 56k-token needle-in-a-haystack and live tool calling).
   * Lifts adaptive single-stream width-8 drafting utilization from **60% → 93%** on `Inkling-2-Mini-Derisked` (and **81%** on cyber-tuned `Zero-Cool-Mini`), improving **both** code and prose/devops simultaneously.
   * Keeps DSpark width-8 drafting active across **all concurrent batch sizes (`batch=1, 2, 4, 6, 8`)**, pushing 8-stream aggregate throughput from `126.7 → 139.6 tok/s`.
2. **Runtime speculative verification control (`serve.sh`):**
   * `--mtp-draft-tokens 7` with adaptive verification **on** (`MTP_ADAPTIVE_VERIFICATION=on`, default) delivers the best all-around single-stream and multi-stream performance.
   * Set `MTP_ADAPTIVE_VERIFICATION=off` in `serve.sh` to pass `--no-mtp-adaptive-verification` for fixed width-8 verification experiments, or `MTP_DRAFT_TOKENS=0` to run the plain non-speculative graphs exported in the same core.
3. **Fine-tuned drafter alignment (`Zero-Cool-Mini`):**
   * Even though Blackfrost AI's **`Zero-Cool-Mini`** fine-tunes the trunk weights while retaining the stock `mtp.safetensors` DSpark sidecar, live `/metrics` confirmed **67.7% depth-1 draft acceptance** (`2,729 / 4,033`, vs. `69.6%` on `Inkling-2-Mini-Derisked`) — less than 2% drift, sustaining **76.0 tok/s** peak code decode and **68.0 tok/s** tool calling without retraining the drafter.
4. **Known flag incompatibility:**
   * Do **not** combine `--native-dense-activations` with `--draft-head-quantization nvfp4`. On-the-fly NVFP4 quantization of `draft.head` is weight-only (no static input activation global scale in the checkpoint) and fails graph construction (`native NVFP4 dense activations require an activation global scale`).

---

## 1. Tested Hardware & Software Stack

| Component | Version / Pin |
| :--- | :--- |
| **Hardware** | NVIDIA DGX Spark — GB10 (`sm_121`), 20-core ARM (`Cortex-X925` / `Cortex-A725`), 121 GiB usable unified RAM |
| **OS / Driver / CUDA** | Ubuntu 24.04.5 LTS (`aarch64`), NVIDIA Driver `580.178.04`, CUDA Toolkit `13.0` |
| **Core Runtime (`flare-cli` / Helios)** | `NVIDIA/flare-local-inference` (`main`, post-`v0.4.1`) |
| **Recipes (`hyperflare-recipes`)** | `Blackfrost-AI/hyperflare-recipes` branch `recipe/inkling-2-mini-derisked-dgx-spark` (based on `1bd120f`) |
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
* **Free disk:** ~25 GB per checkpoint + ~25 GB for exported runtime core and Triton/`b12x` kernel cache.

> **Note for non-root installs:** If `liburing-dev` or `libssl-dev` are unpacked into a userspace prefix (e.g. `~/.local`), export `PKG_CONFIG_PATH`, `LD_LIBRARY_PATH`, `CPATH`, `OPENSSL_INCLUDE_DIR`, and `OPENSSL_LIB_DIR` before running `uv sync` and `export.sh`. The included `export.sh` automatically detects `~/.local` for `liburing`.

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

Verify all three registered checkpoint aliases offline:
```bash
.venv/bin/python -m hyperflare_recipes.cli export inkling-2-mini --help
.venv/bin/python -m hyperflare_recipes.cli export inkling-2-mini-derisked --help
.venv/bin/python -m hyperflare_recipes.cli export zero-cool-mini --help
```

### Step 3 — Export Your Chosen Variant (One-Time Compile)
Stop any other GPU workloads so Ignition has full unified memory during compilation and graph capture, then pick your variant:

```bash
# Stock upstream Inkling-2-Mini (Thinking Machines):
MODEL_SOURCE=inkling-2-mini bash recipes/dgx-spark-inkling2-mini-derisked/export.sh

# Blackfrost AI — Inkling-2-Mini-Derisked:
MODEL_SOURCE=inkling-2-mini-derisked bash recipes/dgx-spark-inkling2-mini-derisked/export.sh

# Blackfrost AI — Zero-Cool-Mini (Cyber-Tuned; requires hf auth login if private, or pass a local dir):
MODEL_SOURCE=zero-cool-mini bash recipes/dgx-spark-inkling2-mini-derisked/export.sh
```

* **Cold vs. Warm Export Timing:** First-time cold export compiles **142 CUDA graphs** (`~11,900` kernel functions) and populates `~/.cache/flare/kernels` (~45–60 min cold). Once `~/.cache/flare/kernels` is warm, exporting a second variant (e.g. switching from `Inkling-2-Mini-Derisked` to `Zero-Cool-Mini`) compiles all 142 forwards in **~119 seconds** (~10 min end-to-end including warmup, capture, and payload write).
* At completion, export prints the core path, e.g.:
  `Exported cache entry: ~/.cache/flare/packages/models/Zero-Cool-Mini/gb10-tp1-<timestamp>`

### Step 4 — Serve with Pure-Rust `flare` (Helios)

```bash
CORE_PATH=/path/to/exported/core \
FLARE_BIN=/path/to/flare-local-inference/flare-cli/target/release/flare \
SERVED_MODEL_NAME=Zero-Cool-Mini \
HOST=127.0.0.1 \
PORT=8000 \
  bash recipes/dgx-spark-inkling2-mini-derisked/serve.sh
```

Default serving flags in `serve.sh`:
* `--max-concurrency 8`
* `--mtp-draft-tokens 7` (adaptive verification enabled; set `MTP_ADAPTIVE_VERIFICATION=off` for fixed width-8)
* `--prefix-cache-memory 2G`
* `--memory-limit -24G` (reserves 24 GiB for host OS/desktop/agents; allocates ~59.8 GiB GPU KV cache ≈ **3.09M FP8 KV tokens**)

> **Security:** Keep `HOST=127.0.0.1` or bind only to a private WireGuard/VPN interface when running without `--api-key-file`. Never bind an unauthenticated server to `0.0.0.0` on an untrusted LAN.

### Step 5 — Verify & Benchmark

```bash
curl -sf http://127.0.0.1:8000/v1/models
python3 recipes/dgx-spark-inkling2-mini-derisked/bench.py \
  --base http://127.0.0.1:8000/v1 \
  --model Zero-Cool-Mini
```

---

## 4. Measured DGX Spark (GB10) Benchmarks

All measurements were taken on a single **NVIDIA DGX Spark (GB10, `sm_121`)** at `--max-concurrency 8`, `--mtp-draft-tokens 7`, `--memory-limit -24G` (**3.09M FP8 KV tokens**, **588 shared snapshot slots**, vision enabled).

### Custom Drafting Progression & Variant A/B Comparison

| Benchmark | Derisked (BF16 Draft, Adaptive) | Derisked (BF16 Draft, Fixed W8) | **Blackfrost AI `Inkling-2-Mini-Derisked` (NVFP4 Draft, Adaptive)** | **Blackfrost AI `Zero-Cool-Mini` Cyber-Tuned (NVFP4 Draft, Adaptive)** |
| :--- | ---: | ---: | ---: | ---: |
| **Warm boot** | `17 s` | `17 s` | `18 s` | **`16 s`** |
| **Width-8 draft utilization (`batch=1`)** | `60%` (`1544/2556`) | `100%` | **`93%` (`1974/2121`)** | **`81%` (`1914/2367`)** |
| **DSpark depth-1 acceptance** | `69.6%` | — | **`69.6%`** | **`67.7%`** (`2729/4033`) |
| **Short-prompt TTFT** | `0.14 – 0.16 s` | `0.16 – 0.17 s` | `0.14 – 0.17 s` | `0.16 – 0.17 s` |
| **Temp 0 short decode (median)** | `45.8 tok/s` | `39.1 tok/s` | **`49.1 tok/s`** | `47.0 tok/s` |
| **Temp 0 — Code / DevOps / Prose** | `54.9` / `48.1` / `43.7` | `69.3` / `41.6` / `36.1` | `61.3` / **`49.7`** / `45.8` | **`65.1`** (`76.0` peak) / `46.7` / **`47.3`** |
| **Temp 1 short decode (median)** | `41.1 tok/s` | `38.3 tok/s` | **`45.0 tok/s`** | **`45.0 tok/s`** |
| **Temp 1 — Code / DevOps / Prose** | `58.7` / `38.7` / `42.6` | `63.4` / `39.5` / `37.0` | **`69.3`** / **`47.6`** / `42.4` | `64.5` / `44.8` / **`47.9`** |
| **Tool calling (`get_weather`, Tokyo)** | `55.7 tok/s` (PASS) | — | `63.4 tok/s` (PASS) | **`68.0 tok/s`** (`0.28 s` TTFT, PASS) |
| **~10k prompt prefill / decode** | `4,147` / `53.2 tok/s` | — | `4,116` / `44.0 tok/s` | **`4,110` / `54.2 tok/s`** (`2.45 s` TTFT) |
| **~56k needle prefill / decode** | `3,700` / `62.0 tok/s` | — | `3,704` / `55.1 tok/s` (PASS) | **`3,684` / `56.4 tok/s`** (`15.25 s` TTFT, PASS) |

### Concurrency Scaling (`n = 1 → 8`, 250 tok/stream, temp 0)

| Concurrent Streams | Derisked BF16 Draft | **Blackfrost AI `Inkling-2-Mini-Derisked` (NVFP4 Draft)** | **Blackfrost AI `Zero-Cool-Mini` (NVFP4 Draft)** |
| ---: | ---: | ---: | ---: |
| **1** | `47.0 – 55.7 tok/s` | `42.0 – 57.7 tok/s` | **`44.4 – 76.0 tok/s`** |
| **2** | `58.2 – 62.0 tok/s` | `67.5 – 68.9 tok/s` | **`55.7 – 69.9 tok/s`** |
| **4** | `84.7 – 89.6 tok/s` | **`92.4 – 93.1 tok/s`** | `85.2 – 86.7 tok/s` |
| **8** | `123.7 – 126.7 tok/s` | **`125.9 – 139.6 tok/s`** | **`126.0 – 126.2 tok/s`** (`83%` W8 @ `batch=8`) |

Machine-readable receipts:
* [`benchmarks/gb10-nvfp4-draft-20261129.json`](benchmarks/gb10-nvfp4-draft-20261129.json) (`Blackfrost-AI/Inkling-2-Mini-Derisked`)
* [`benchmarks/gb10-zero-cool-mini-20261129.json`](benchmarks/gb10-zero-cool-mini-20261129.json) (`Blackfrost-AI/Zero-Cool-Mini`)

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

| Goal | Flag / Env Var | Effect |
| :--- | :--- | :--- |
| **More host RAM for co-serving / desktop** | `MEMORY_LIMIT=-40G` (at `serve.sh`) | Reserves 40 GiB for host; still retains ~2.2M FP8 KV tokens with zero decode speed loss |
| **Compare BF16 vs. NVFP4 draft heads** | `DRAFT_HEAD_QUANTIZATION=none MARKOV_HEAD_QUANTIZATION=none` | Exports checkpoint BF16 draft heads for baseline comparison |
| **Force fixed width-8 verification** | `MTP_ADAPTIVE_VERIFICATION=off` (at `serve.sh`) | Passes `--no-mtp-adaptive-verification` |
| **Omit vision tower** | `--language-model-only` (at `export.sh`) | Drops vision encoder & 300 MiB image buffers, converting that memory into extra KV pages |
| **Disable speculative drafting at runtime** | `MTP_DRAFT_TOKENS=0` (at `serve.sh`) | Uses the plain non-speculative graphs exported in the same core |
| **Expose Prometheus telemetry** | Built-in `GET /metrics` | Exposes per-batch speculative round widths, depth-1..7 draft acceptance, and prefix-cache histograms |

---

## 7. Files in This Folder

* [`README.md`](README.md) — Full setup, variant guide (Stock + Blackfrost AI Derisked & Zero-Cool-Mini), custom NVFP4 drafting guide, persistence instructions, and benchmarks
* [`export.sh`](export.sh) — Multi-variant AOT export script (`inkling-2-mini`, `inkling-2-mini-derisked`, `zero-cool-mini`, or local path) with NVFP4 draft + Markov head quantization
* [`serve.sh`](serve.sh) — Parameterized pure-Rust `flare run` wrapper with adaptive/fixed-width drafting toggle
* [`bench.py`](bench.py) — Stdlib-only single-stream, tool-call, 10k/56k needle, and concurrency (`1 → 8`) benchmark suite
* [`systemd/flare-inkling2-mini.service.example`](systemd/flare-inkling2-mini.service.example) — Reboot-persistent `systemd --user` service template
* [`benchmarks/gb10-nvfp4-draft-20261129.json`](benchmarks/gb10-nvfp4-draft-20261129.json) — Machine-readable GB10 benchmark receipt (`Blackfrost-AI/Inkling-2-Mini-Derisked`)
* [`benchmarks/gb10-zero-cool-mini-20261129.json`](benchmarks/gb10-zero-cool-mini-20261129.json) — Machine-readable GB10 benchmark receipt (`Blackfrost-AI/Zero-Cool-Mini`)

## Attribution & License

* Recipe, scripts, and DGX Spark NVFP4 drafting optimizations are maintained by **Blackfrost AI** and licensed under **Apache 2.0** (matching `hyperflare-recipes`).
* **Model Weights:**
  * Upstream base: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines)
  * Derisked release: [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) (**Blackfrost AI**)
  * Cyber-tuned release: [`Blackfrost-AI/Zero-Cool-Mini`](https://huggingface.co/Blackfrost-AI/Zero-Cool-Mini) (**Blackfrost AI**)
  * Upstream and Blackfrost AI model license terms apply to downloaded weights and exported cores.
