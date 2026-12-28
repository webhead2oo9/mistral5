# mistral5

Standalone, zero-dependency C++20 / CUDA / AVX-512 inference engine for **Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)**, running directly from the official Hugging Face safetensors checkpoint with **lossless native OCP MXFP4 routed experts** (no GGUF conversion required).

Designed for heterogeneous consumer hardware — primary NVIDIA GPU (e.g. RTX 4090) + optional secondary NVIDIA GPU (e.g. RTX 3060) + AVX-512 CPU — with full support for Mistral 5's hybrid **Gated Delta Product (GDP) + NoPE Sparse MQA + DSA Top-2048 Indexer**, **native MTP speculative decoding**, **Pixtral 30-layer vision**, **Q8_0 KV cache up to 1M context**, **hybrid KV+GDP prefix caching**, and an **OpenAI-compatible HTTP/1.1 + SSE server**.

---

## Highlights & Measured Performance

Measured on **RTX 4090 (24 GB, sm_89) + RTX 3060 (12 GB, sm_86) + Ryzen 9 7950X3D (AVX-512, 96 GB DDR5-6000)** on Windows 11:

| Workload (`--dense q8 --mtp-draft 1`) | Throughput / Result |
|---|---|
| **Sustained decode** (MTP `K=1`, `--draft-vocab 65536`) | **`88 – 115 tok/s`** |
| **Prefill @ 12K context** | **`1,872 tok/s`** (`6.56 s`) |
| **Prefill @ 100K context** | **`1,893 tok/s`** (`54.1 s`) |
| **Prefill @ 512K context (`--kv q8`)** | **`1,826 tok/s`** (`280.3 s`, `3.52 GiB` KV VRAM) |
| **1M context window (`--ctx 1048576 --kv q8`)** | **Fits on 1× 4090 + 1× 3060** (`7.03 GiB` KV VRAM, `1,635 tok/s` prefill) |
| **4 × 64K parallel agents (`--slots 4 --kv q8`)** | **`~151 tok/s` peak aggregate** (`33–38 tok/s` × 4, `132 tok/s` wave avg, `80 tok/s` solo MTP) |
| **4 × 256K parallel agents (`--slots 4 --ctx 262144 --kv q8`)** | **`6.45 GiB` KV VRAM** (`1.39 GiB` free), **`~133 tok/s` peak aggregate** (`30–33 tok/s` × 4, `71 tok/s` solo MTP) |
| **4 × 256K paged-LRU agents (`--slots 4 --ctx 262144 --kv paged`)** | **`1.38 GiB` KV VRAM** + `4.25 GiB` DDR5 (`2.24 GiB` free), **`2,064 tok/s`** 95K prefill (**6/6 NIAH**), **`~118 tok/s`** 4× agg (`99.2%` LRU hit) |
| **16 × 256K paged-LRU agents (`--slots 16 --ctx 262144 --kv paged`)** | **`4.92 GiB` KV VRAM** + `17.0 GiB` DDR5 (`2.21 GiB` free), **`~120 tok/s`** 16× decode agg (`6.6–8.6 tok/s` × 16, `98.9%` LRU hit) |
| **Hybrid KV + GDP prefix-cache restore** | **`2.4 – 9.4 ms`** (1.5K–12K), **`62 ms`** (100K), **`208 ms`** (512K) |
| **Pixtral 30-layer Vision (`--vision`)** | **`832 ms`** encode, **`0 GiB` permanent VRAM** (streamed on demand) |
| **Parity vs FP32 reference (`mini_ckpt`)** | **`cos = 1.0000000`** (`--kv fp16`), **`cos = 0.9999970`** (`--kv q8`) |
| **Multi-turn real-world stress suite (`temp=1.0, min_p=0.005`)** | **6 / 6 PASS** (4-turn Python+`exec()`, 20K 4-fact synthesis, parallel tools, anti-hallucination, high-temp WAL+C struct, multi-turn vision) |

See [BENCHMARKS.md](BENCHMARKS.md) for detailed kernel breakdowns, NIAH long-context recall, and full stress-test logs.

---

## Architecture Support

- **Lossless Native OCP MXFP4 MoE**: Reads `weight` + `weight_scale` directly from safetensors (`512` routed experts, `top-10` active, clamped squared-ReLU shortcut MoE + shared expert) with 3-way parallel execution:
  - **GPU 0 (primary)**: DP4A / Tensor Core MXFP4 + 4-stream concurrent prefill + dynamic hot-expert VRAM cache promotion.
  - **GPU 1 (optional)**: Dedicated persistent worker thread + async PCIe DMA rings (disable with `--no-gpu1`).
  - **CPU (AVX-512 VBMI+VNNI)**: Compact page-locked cold-expert pool (`cudaHostRegisterPortable`) for fast zero-copy DMA + 16-core AVX-512 compute.
- **Hybrid Attention (32 layers)**:
  - **24 × Gated Delta Product (GDP)** linear attention layers (`O(1)` decode cost at any context length) with exact FP32 recurrence + in-place `conv1d_silu`.
  - **8 × NoPE Sparse MQA + DSA Top-2048 Indexer** (`head_dim = 256`, `n_kv_heads = 1`) with FP16 multi-block warp-aggregated radix top-k and full-chunk MQA Flash-Prefill.
  - **Selectable KV modes (`--kv fp16` / `--kv q8` / `--kv paged`)**:
    - `fp16` (`11.0 MiB/1K`) and `q8` (`6.87 MiB/1K`, block-32 Q8_0 K/V + lossless FP16 `idxK`) keep all KV resident in VRAM.
    - `paged` (MFlashKV-inspired **GPU Clock-LRU**): stores full Q8_0 K/V in mapped page-locked host RAM (`4.25 GiB` per `4×256K`), keeps a hot VRAM token cache (`--kv-cache-slots N`, default `4096`/slot/layer, 100% CUDA-Graph compatible) plus compact per-token INT8 `idxK` (`130 B/tok/layer`) in VRAM, enabling **`4×256K` in `~1.4 GiB` VRAM** and up to **`16×256K` continuous-batching slots in `~5.0 GiB` VRAM** (round-robin waves of up to `B=8` active decoders).
- **Wide Residual (3 streams)**, **native MTP 1..3-token speculative decoding** (with CUDA Graph capture + exact GDP rollback), **Tekken v15 tokenizer**, **Mistral 5 chat template** (`[THINK]` / `[/THINK]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[ARGS]`, `[IMG]`), and **Pixtral 30-layer Vision**.

---

## Building (Windows)

### Prerequisites
- Windows 10/11 x64
- **Visual Studio 2022** (C++20 toolchain)
- **CUDA Toolkit 12.8+ / 13.x** (`nvcc`, `cublas`)
- **CMake ≥ 3.25** + **Ninja**
- CPU with **AVX-512** (Zen 4 / Ice Lake+ — used in `src/cpu_moe.cpp`)

### Compile
From an **x64 Native Tools Command Prompt for VS 2022**:

```bat
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;89"
ninja -C build
```

Adjust `-DCMAKE_CUDA_ARCHITECTURES` to match your GPU(s) (e.g., `"89"` for RTX 4090 only, `"86;89"` for RTX 3060 + 4090, `"90"` for H100, `"120"` for RTX 5090).

---

## Quick Start

### 1. Download Official Weights
```powershell
python tools/download_nano.py ./models/NemoChonk-Nano-95B-A7B-Preview
```
*(Or download `mistralai/NemoChonk-Nano-95B-A7B-Preview` via `hf download`.)*

### 2. Start the OpenAI-Compatible Server
```powershell
.\build\mistral5.exe serve `
  -m .\models\NemoChonk-Nano-95B-A7B-Preview `
  --alias mistral5-nano `
  --dense q8 `
  --kv q8 `
  --mtp-draft 1 --draft-vocab 65536 `
  --vision `
  --ctx 65536 `
  --host 127.0.0.1 --port 4850
```

Or use one of the ready-made Windows launchers:
- `serve-nano.bat <model_dir>` — 64K daily driver (`--dense q8`, MTP `K=1`, Vision)
- `serve-nano-bf16.bat <model_dir>` — 64K lossless BF16 dense + MXFP4 experts
- `serve-nano-256k.bat <model_dir>` — 256K FP16 KV
- `serve-nano-512k.bat <model_dir>` — 512K Q8_0 KV (`3.52 GiB` KV VRAM)
- `serve-nano-2x256k.bat <model_dir>` — **2 × 256K continuous-batching agents** (`3.31 GiB` Q8_0 KV, Vision enabled)
- `serve-nano-3x256k.bat <model_dir>` — **3 × 256K continuous-batching agents** (`4.88 GiB` Q8_0 KV, Vision enabled)
- `serve-nano-4x256k.bat <model_dir>` — **4 × 256K continuous-batching agents** (`6.45 GiB` Q8_0 KV, Vision enabled)
- `serve-nano-4x256k-paged.bat <model_dir>` — **4 × 256K paged-LRU agents** (`~1.4 GiB` KV VRAM, `4.25 GiB` DDR5, Vision enabled)
- `serve-nano-8x256k-paged.bat <model_dir>` — **8 × 256K paged-LRU agents** (`~2.7 GiB` KV VRAM, `8.50 GiB` DDR5, Vision enabled)
- `serve-nano-16x256k-paged.bat <model_dir>` — **16 × 256K paged-LRU agents** (`~5.0 GiB` KV VRAM, `17.0 GiB` DDR5, Vision enabled)
- `serve-nano-lazy.bat [model_dir]` — **Lazy 4 × 256K paged-LRU** (`--lazy --idle-unload 300`, starts at `0 MiB` VRAM / `0 MiB` model RAM, hot-loads on first request, auto-unloads + resets CUDA after 300 s idle)

### 3. Query via OpenAI API
```bash
curl http://127.0.0.1:4850/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral5-nano",
    "messages": [{"role": "user", "content": "Explain Gated Delta Product attention concisely."}],
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "reasoning_effort": "low"
  }'
```

Full CLI flags (`--lazy`, `--idle-unload <sec>`, etc.), endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/unload`), vision `image_url`, tool calling, and prefix caching are documented in [SERVER_API.md](SERVER_API.md).

---

## Parity Verification

You can verify exact numerical parity against an independent FP32 Python reference without downloading the 58 GiB model:

```powershell
python tools/mini_oracle.py
.\build\mistral5.exe -m .\data\mini_ckpt --parity --exact-mxfp4
.\build\mistral5.exe -m .\data\mini_ckpt --parity --exact-mxfp4 --kv q8
.\build\mistral5.exe -m .\data\mini_ckpt --parity --exact-mxfp4 --kv paged
```

---

## License

- Engine source code: **MIT License** — see [LICENSE](LICENSE).
- Bundled third-party single-header library: `src/stb_image.h` (public domain / MIT, Sean Barrett).
- **Model weights** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) are **not** included in this repository and are governed by the **Mistral 5 Ecosystem Open-Weight License**.
