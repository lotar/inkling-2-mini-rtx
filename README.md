# DUNNO Engine

**Deep Unified Neural Network Optimizer — turn a single NVIDIA RTX 5090 (32 GB), RTX PRO 6000 Blackwell (96 GB), Google Colab G4, or Apple Silicon Mac (Metal 4) into a fast, crash-free local coding powerhouse at full 262K context — with `0 B` inference SSD writes by default.**

> **Core Thesis — Intelligence Through Inference:** DUNNO Engine unlocks higher real-world intelligence strictly through **inference-time engineering** — decoding, KV-preserving long-horizon memory, speculative execution, and serving optimization — **regardless of the underlying weights** (zero fine-tuning, zero LoRA, zero benchmaxing).

**DUNNO Engine** (**Release [`1.0.2`](./VERSION)** — see [`VERSIONING.md`](./VERSIONING.md)) is an open-source inference engine and deployment stack built around our verified winning default **DUNNO Minimal (`max`, `210K`)** (CUDA SM120 engine patches `0054`–`0085` excluding omitted `0064` + Apple Silicon Metal 4 patches `0001`–`0004` on `ashhart/TensorFold@40c4595f9` + **`proxy/dunno_proxy.py`** `PROXY_MINIMAL_MODE=1`, `CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `DUNNO_COMPACT_MIN_YIELD_CHARS=24000`, `DUNNO_COMPACT_STRUCTURED=1`, `DUNNO_SMALL_CAP_THINK_GUARD=1`, `MIN_P_BV_GUARD=1`, uniform `T=1.0`, `REASONING_EFFORT=max`, KL-proven Blackwell defaults — `B_ring` on RTX 5090 & `R`/`B_both` all-BF16 on RTX PRO 6000 — and `--prompt-cache-disk` OFF) for **single-weight `Inkling-2-Mini-Derisked`** (`17.6B` total / `5.4B` active NVFP4 looped MoE, 262,144-token context, DFlash2 + Suffix-Lookup hybrid speculative decoding) plus multi-model Apple Silicon Metal support (`Qwen4-35B-A3B-NVFP4` & `Cyber-Frost-35B-NVFP4`).

> **Credits & Inspiration — Standing on the Shoulders of Open-Source Giants:**
> **DUNNO Engine** is proudly forked from and built directly upon:
> - **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** ([@ashhart](https://github.com/ashhart) · [@ashxhart](https://x.com/ashxhart)) and the TensorFold contributors — CUDA SM120 base via **Jürgen Schmied** ([`jschmied/TensorFold`](https://github.com/jschmied/TensorFold) PR #4441, commit `dc2ca8a1`); Apple Silicon Metal base via `ashhart/TensorFold@40c4595f9` (upgraded from `ee3be612b`, with **BlivionIaG**, **sethforprivacy**, **gilby**, **ajensenwaud**, **BobClawblaw**, **joshuaswarren**, and contributors).
> - **[Mia (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([@MiaAI_lab](https://x.com/MiaAI_lab)) — original creator of the **[Inkling-2-Mini RTX PRO 6000](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold)** (`43aa991`, patches `0001`–`0050`) & **[DGX Spark](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)** recipes and **[`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval)** (plus **professorpalmer**, **tonyd2wild**, **plotarmordev**, **knapcio**, **Andy Shu / pico**, **SvangenStudios**, and **Basalt**).
> - **Models & Drafters (downloaded separately, never bundled):** **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`Inkling-2-Mini`), **[Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** & **[z-lab](https://github.com/z-lab/dflash)** (`DFlash` / `DFlash 2`), **[Blackfrost AI](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks)** (`Inkling-2-Mini-Derisked`, `Cyber-Frost-35B`, independent SWE-bench replication), **[Qwen Team](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (`Qwen4-35B-A3B`), and **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (`Qwen4-35B-A3B-NVFP4`).
> - See **[`CREDITS.md`](CREDITS.md)** and **[`NOTICE`](NOTICE)** for full upstream provenance, compiled library notices (`xgrammar`, `dlpack`, `picojson`, `libjpeg-turbo`, `libwebp`, Zig), research paper citations, and licenses.

![DUNNO Engine Beats Claude Sonnet 5.5 on SWE-bench Pro V2 HARD-51](docs/assets/dunno-hard51-vs-sonnet55.png)

### Headline Verified Results (DUNNO Engine `1.0.2` — DUNNO Minimal `max`, `210K`)

**Single-weight `Inkling-2-Mini-Derisked` ONLY** across **1× RTX 5090 (32 GB)**, **1× RTX PRO 6000 (96 GB) / Colab G4**, and **Apple Silicon M5 Max Metal** — full tables, telemetry, disclosures, reproduction commands, and rejected optimizations are documented in **[`BENCHMARKS.md`](BENCHMARKS.md)**, **[`RECOMMENDED_ENV.md`](RECOMMENDED_ENV.md)**, and **[`VERSIONING.md`](VERSIONING.md)**:

- **SWE-bench Pro V2 `HARD-51` Record (`DUNNO Minimal max`, Fresh-Sandbox `PatchReplayAgent`):**
  - **`39 / 51 (76.47%)`** (**`39 / 49 = 79.59%`** solvable\*; **`14 / 15 = 93.3%`** on Stratified-15; **`51 / 51`** shared=fresh parity; **`0`** infra fails; **`96.14%`** KV cache hit).
  - *Mandatory disclosure:* Run with `command_timeout=300s` (Disclosed Track-2 default; pass `COMMAND_TIMEOUT=60` in `swebench/run_swebench.sh` for strict Track-1 stock parity) and `210K` watermark-quantized stale-reasoning compaction vs. Scale V2 **Claude Sonnet 5.5 `xhigh` (`36/51 = 70.59%`, stock `60s` timeout)**. \*The 2 excluded upstream-unsolvable tasks in `39/49` are `teleport-7744f72c` and `flipt-c188284f` (uncached Go modules in stock `no-network` containers).
- **Apple Silicon M5 Max Metal 3-Way Evaluation (Serial Consensus Mode `PROXY_MINIMAL_MODE=0`, `0 B` SSD writes):**
  - **`Inkling-2-Mini-Derisked`** (DFlash2 + `auto`): **`70 / 72 (97.22%)`** General-72 (`46/48` + **`24 / 24 = 100%`** unseen-24); Mia `CORE6` `4/6` (`31/38 = 81.6%` total; **`4/5 = 31/32 = 96.9%`** agentic-5).
  - **`Qwen4-35B-A3B-NVFP4` (Base)** (native `--mtp-drafts 1` + `xhigh`): **`71 / 72 (98.61%)`** General-72 (`48/48` + `23/24`); Mia `CORE6` `2/6` (`33/38 = 86.8%` total; `2/5 = 29/32 = 90.6%` agentic-5).
  - **`Cyber-Frost-35B-NVFP4`** (`--drafter` DFlash2 + `xhigh`): **`68 / 72 (94.44%)`** General-72 (`45/48` + `23/24`); Mia `CORE6` `2/6` (`29/38 = 76.3%` total; `2/5 = 29/32 = 90.6%` agentic-5).
  - **Release `1.0.2` Metal 4 Upstream Sync & Chip-Aware Qwen4 Projection (`0004` on `ashhart/TensorFold@40c4595f9`):** `13/13` bit-exact SHA-256 parity vs `v1.0.1`, `0 B` SSD writes, `q4_route` 32-lane SIMD fix (`#6663`), opt-in `DUNNO_PREFILL_BETWEEN`, and chip-aware `DUNNO_QWEN4_METAL_PROJECTION` (`Ultra=wide`, `Max/Pro/Base=scalar`, explicit `scalar|wide|auto` override) restoring `+5.83%` T1 / `-0.30%` T2 vs `v1.0.1` (`+48.8%` to `+138.7%` vs forced `wide` under memory pressure).
  - **Release `1.0.1` Metal 4 & KV Upgrades (`0003`):** Qwen4 MTP KV-resume **`+19.0%`** (`25.03 → 29.79 tok/s`, `17/17` SHA), Inkling-2 GPU Verify + Keyed-Gumbel DFlash2 **`+18.8%`** overall `T=1.0` (`40.0 → 47.5 tok/s`, cold `50.9 tok/s`, peak `+25.1%`, `8/8` SHA), Metal Zero-RoPE Delete-Only KV Splice (**median `89.45×` faster compaction TTFT**, max `170.5×`, `5.2×` lower KL, `100%` 0-hole bit-exact, Metal `0003`), Metal `c >= 2` batch concurrency (Inkling-2 `c=4` `82.2/132.1 tok/s`, Qwen4 `c=2` `+41–62%` / `49.8–52.5 tok/s`, `0` SHA mismatches), and proxy min-yield compaction + dual-fit same-turn KV anchor pinning (`findSameTurnAnchor` in CUDA `0085` / Metal `0003`, **`-48.4%` / `9.8M` tok** HARD-51 KV misses eliminated).
- **RTX 5090 Blackwell Exact (`B_ring`) vs. Opt-In `FAST_FP8` (`C_ring`) & 300-Run 5-Seed [`pi20-bench`](https://github.com/jamesarslan/pi20-bench) (`v1.0.2`, crediting James Arslan's feedback):**
  - **RTX 5090 Exact Default (`B_ring`: `RING_KV_BF16=1`, rest `0`):** **`#1` KL (`2.94e-4` Med KL0, `0.046` Max MKL, `16/16` P16)**, **`+2.70 GiB` 262K boot margin** (40/48 visits BF16; immune to PR `#4` WDDM boot failures), **`97/100` clean** on 5-seed `pi20-bench` (`5/5` `#09`, `0` timeouts, `1,853.8s` total wall), **`13,692 tok/s`** cold 20K prefill, **`264.8 tok/s`** (`277.8` OLS) `c=1`, **`444.4 tok/s`** `c=4` agg.
  - **RTX 5090 Opt-In `FAST_FP8` (`C_ring`: `RING_KV_BF16=1, ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1, FOUROVERSIX=0`):** **`22,014 tok/s`** cold 20K prefill (**`+60.8%`** vs `B_ring` / `+63.4%` vs `A`), **`297.5 tok/s`** `c=1` (**`+12.4%`** vs `B_ring`), **`494.3 tok/s`** `c=4` agg. (**`+11.2%`** vs `B_ring`), **`+3.31 GiB` WDDM-safe 262K boot margin** (4.8× `V100`), with `FOUROVERSIX=0` (regressed speed & KL on `sm_120`).
  - **RTX PRO 6000 (96 GB) Default (`R` / `B_both`: `FULL_KV_BF16=1, RING_KV_BF16=1`, rest `0`):** Exact `0.000e+00` KL reference across all 48 visits with `>55 GiB` VRAM headroom.
- **SM120 Engine Speed & Stability (100% `temp=0.0` SHA-256 bit-exact):**
  - **`597.5 tok/s`** `n=4` agg. on RTX PRO 6000 (**`+23.6%`** vs earlier paged-KV baseline); historical `v1.0.0` `fast-fp8` (`V100`) RTX 5090 microbenches: `321.1 tok/s` `n=1` / `450–466 tok/s` `n=2` (see [`BENCHMARKS.md`](BENCHMARKS.md#1c-blackwell-rtx-5090-8-config-kl-matrix--300-run-5-seed-pi20-bench-v102-defaults) for full exact vs `fast-fp8` tables).
  - **`446 tok/s` mean / `630 tok/s` peak** on codebase edits with Hybrid Suffix-Lookup + DFlash2 (`+40.7%` on 5090; `394 / 554 tok/s` `+36.7%` on 6000).
  - **`10.89×` faster 160K cold KV restore** from opt-in persistent NVMe cache (`1.086s` TTFT / `4.9 GB/s` vs `11.82s` cold prefill, `100%` SHA-256 bit-exact).
  - **`99.97%` live `auto ↔ max` KV prefix invariance** (`0079`), **`0` `GraphNotPermitted`** crashes (`0075`), and **`2,875 / 2,875`** passing Zig unit tests (`0080`).
- **Third-Party Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & Full `Suite 12`):**
  - **RTX PRO 6000 Direct (`auto`, ZERO proxy):** **`5/6` (`37/38 = 97.4%`, `37/37` unambiguous — tying Claude Sonnet 5.5 `high`) in `16.4m`** (`5.44×` faster than Mia `medium` `89.5m`, `2.07×` faster than stock `medium` `34.1m`).
  - **RTX PRO 6000 with DUNNO Proxy (Consensus `auto`):** **`5/6` (`37/38 = 97.4%`) in `22.4m`**; Full Suite 12 **`10/12` (`54/56 = 96.4%`) in `48.8m`** (`91.6%` KV hit).
  - **RTX 5090 Direct (`auto`, ZERO proxy):** `CORE6` **`30/38 (78.9%)` in `12.1m`** (`100%` `22/22` Agentic Backend in `8.5m`); Full Suite 12 **`8/12` (`47/56 = 83.9%`) in `21.4m`**.
  - **RTX 5090 with DUNNO Proxy (Consensus `auto`):** `CORE6` **`4/6` (`36/38 = 94.7%`) in `17.2m`** (`1.33` calls/req, `0/76` truncations, `0` arbiters).
- **General-72 (`eval_general_48` + unseen `eval_unseen_24`, RTX 5090 `auto`):** **`69/72 (95.8%)`** with DUNNO Proxy Consensus (including **`23/24 = 95.8%`** unseen); `56/72 (77.8%)` Direct in `13.9m`.
- **Zero-Leakage SWE-bench Pro V2 `Disjoint-Val24` (`0%` HARD-51 overlap, 11/11 repos, fresh-sandbox):** **`21/24 (87.5%)`** (`10/12` RTX 5090 + `11/12` RTX PRO 6000, `0` exceptions).
- **Pure Direct Engine SWE-bench Pro V2 `HARD-51` (`auto`, ZERO proxy):** **`35/51 (68.63%)`** (`20/26 = 76.92%` RTX 5090 at `272.3 tok/s` med decode / `209 ms` TTFT / `98.37%` KV hit + `15/25 = 60.00%` RTX PRO 6000; `51/51` shared=fresh parity, `0` exceptions).

---

## Quick Start — Pick Your Platform

### Prerequisites

- **GPU:** NVIDIA Blackwell (`sm_120`) — **RTX 5090 (32 GB)** (64 GB+ system RAM recommended for 38 GiB pinned host KV spill; reduce `KV_HOST_GIB` to `16`–`24` on 32 GB hosts) or **RTX PRO 6000 Blackwell (96 GB)** (all-VRAM, `KV_HOST_GIB=0`), or **Apple Silicon Mac (Metal 4)**.
- **Software:** NVIDIA Driver + CUDA `12.8+`, Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and Python `3.10+` (standard library only for `dunno_proxy.py` & tests).
- **Single-Weight Model & Speculative Drafter** (downloaded from Hugging Face, mounted read-only):

```bash
# Install Hugging Face CLI if needed: pip install -U "huggingface_hub[cli]"
mkdir -p ./models

# Recommended single-weight default for RTX 5090 (32 GB), RTX PRO 6000 (96 GB), and Apple Silicon Metal:
hf download Blackfrost-AI/Inkling-2-Mini-Derisked --local-dir ./models/Inkling-2-Mini-Derisked

# Required: DFlash2 block-diffusion speculative drafter (Apache-2.0)
hf download incoai/Inkling-2-Mini-DFlash2         --local-dir ./models/Inkling-2-Mini-DFlash2
```

### Step 1 — Build the `DUNNO Engine 1.0.2` Container Image

Builds `dunno-engine:1.0.2` (derived from root [`VERSION`](./VERSION)) by compiling upstream TensorFold (`dc2ca8a1`) with pinned MiaAI-Lab patches (`0001`–`0050` @ `43aa991`), our foundation patches (`0054`–`0061`), and the ordered SM120 + DUNNO patch stack (`patches/0062`–`0085`, excluding omitted `0064`; verified against [`patches/SHA256SUMS.txt`](patches/SHA256SUMS.txt)) plus portable `x86_64_v3` `xgrammar` / vision codecs and automated `0-zmm` & `GLIBC<=2.34` gates on portable builds:

```bash
# Native SM120 build on your RTX 5090 / RTX PRO 6000 host -> dunno-engine:1.0.2
./scripts/build_cuda.sh

# Portable build (x86_64_v3, glibc<=2.34) + tarball export -> dunno-engine-sm120-1.0.2.tar.gz
./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm120-1.0.2.tar.gz
```

### Step 2A — Launch on RTX 5090 (32 GB) — Proxy Mode (Default)

Starts **`dunno-engine`** with our KL-proven **`B_ring` exact default** (`RING_KV_BF16=1`, `FULL_KV_BF16=0`, exact BF16 attention/experts, `max`, uniform `T=1.0`; opt-in **`C_ring` `FAST_FP8`** preset documented in [`rtx5090/.env.example`](rtx5090/.env.example)) internally behind **`dunno-proxy` (`PROXY_MINIMAL_MODE=1`, `210K` compaction)**, exposing a single production endpoint at `http://127.0.0.1:8897/v1`:

```bash
cd rtx5090
cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, and DUNNO_API_KEY (e.g. `openssl rand -hex 24`)
docker compose up -d
docker compose logs -f
```

### Step 2B — Launch on RTX PRO 6000 (96 GB) — Proxy Mode (Default)

Starts **`dunno-engine`** with our KL-proven **`R` / `B_both` all-BF16 KV default** (`FULL_KV_BF16=1`, `RING_KV_BF16=1`, exact `0.000e+00` KL across all 48 attention visits, `max`, uniform `T=1.0`) internally behind **`dunno-proxy` (`PROXY_MINIMAL_MODE=1`, `210K` compaction)**, exposing a single production endpoint at `http://127.0.0.1:8888/v1`:

```bash
cd rtx6000
cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, and DUNNO_API_KEY (e.g. `openssl rand -hex 24`)
docker compose up -d
docker compose logs -f
```

### Step 2C — Build & Launch on Apple Silicon Mac (Metal 4, Native macOS, `0 B` SSD Writes)

Builds **`dunno` (Metal 4)** from pinned upstream TensorFold (`40c4595f9`) + [`patches/metal/`](patches/metal/) (`0001`–`0004`, including chip-aware Qwen4 Metal projection `DUNNO_QWEN4_METAL_PROJECTION=auto`: `Ultra=wide`, `Base/Pro/Max=scalar`) into `mac-metal/bin/dunno`, then starts `dunno` on `:8890` + **`dunno-proxy`** on `:8891` (`PROXY_MINIMAL_MODE=1`, `210K` compaction, `--prompt-cache-disk` OFF):

```bash
./scripts/build_metal.sh
MODEL_ROOT=/path/to/models ./mac-metal/serve_metal.sh start inkling2-mini-derisked
./mac-metal/serve_metal.sh health
```

*(See [`mac-metal/README.md`](mac-metal/README.md) for `cyber-frost-35b` and `qwen4-35b-a3b-base` profiles and macOS Memory Preflight details.)*

### Optional — Direct Mode or Opt-In Multi-Sample Consensus Mode (`PROXY_MINIMAL_MODE=0`)

- **Direct Mode (engine only, zero proxy):** `docker compose -f docker-compose.yml -f docker-compose.direct.yml up -d dunno-engine` (or pass `"model": "Inkling-2-Mini-Derisked-direct"` per request).
- **Opt-in Consensus Mode:** set `PROXY_MINIMAL_MODE=0` in `.env` (or pass `--consensus-mode` to `proxy/dunno_proxy.py`) to enable full 4-tier Quorum-2 semantic bash consensus and `run_python` verification.

> **Configuration Details:** See [`RECOMMENDED_ENV.md`](RECOMMENDED_ENV.md) for bare-metal `DUNNO_*` `.env` blocks, exact SM120 cost curves, RTX 5090 vs. RTX PRO 6000 vs. Apple Silicon Metal differences, and flags that must remain disabled/unset.

### Step 3 — Verify Everything

```bash
# 1. Verify SHA-256 checksums of all CUDA SM120 and Apple Silicon Metal patches
(cd patches && sha256sum -c SHA256SUMS.txt)
(cd patches/metal && shasum -a 256 -c SHA256SUMS.txt)

# 2. Offline Python unit tests (DUNNO Proxy, Metal preflight, SWE-bench runner/regrade/hygiene & KL audit)
python3 -B -I proxy/test_dunno_proxy.py
python3 -B -I mac-metal/test_preflight_mac_mem.py
python3 -B -I swebench/test_run_swebench.py
python3 -B swebench/test_verify_regrade.py
python3 -B swebench/test_harness_hygiene.py
python3 -B -I benchmarks/test_verify_numerics_kl.py
python3 -B benchmarks/verify_numerics_kl.py self-test

# 3. Live 6-gate E2E verifier against your running Proxy Mode stack (5090: :8897, 6000: :8888, Metal: :8891)
DUNNO_API_KEY="$DUNNO_API_KEY" \
  BASE_URL="http://127.0.0.1:8897" \
  MODEL="Inkling-2-Mini-Derisked" \
  python3 colab/e2e_verify.py
```

### Step 4 — Connect Any OpenAI-Compatible Client

Point **Claude Code**, **Pi**, **Codex**, **mini-swe-agent**, **OpenHands**, or `curl` at your Proxy Mode endpoint (`http://127.0.0.1:8897/v1` on RTX 5090, `http://127.0.0.1:8888/v1` on RTX PRO 6000, or `http://127.0.0.1:8891/v1` on Apple Silicon Metal) with model `Inkling-2-Mini-Derisked`:

```bash
curl -s http://127.0.0.1:8897/v1/chat/completions \
  -H "Authorization: Bearer $DUNNO_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini-Derisked",
    "reasoning_effort": "max",
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache with TTL support."}],
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 4096
  }' | jq -r '.choices[0].message.content'
```

---

## Architecture — DUNNO Engine `1.0.2` + DUNNO Proxy

```text
OpenAI Clients (Claude Code / Pi / Codex / mini-swe-agent / OpenHands / curl)
   │
   ▼  Default Proxy Mode (:8897 on 5090 / :8888 on 6000 / :8891 on Apple Silicon Metal)
proxy/dunno_proxy.py (dunno-proxy/1.0.2 — PROXY_MINIMAL_MODE=1 default, PROXY_MINIMAL_MODE=0 opt-in consensus)
   │  • Default DUNNO Minimal (max, 210K): 1-stream transparent pass-through + attempt-isolated 210K
   │    watermark-quantized stale-reasoning compaction (X-Dunno-Attempt-Id, atomic rollback, JSON-safe
   │    DUNNO_COMPACT_STRUCTURED=1, opt-in DUNNO_COMPACT_DELETE_ONLY=0, DUNNO_COMPACT_MIN_YIELD_CHARS=24000)
   │    + small-cap <1024 thinking_budget guard (DUNNO_SMALL_CAP_THINK_GUARD=1) + seed forwarding
   │    + SSE partial-JSON EOF 502 guard + min_p/top_p BV guardrail (MIN_P_BV_GUARD=1, top_k=64)
   │  • Opt-in Consensus Mode (PROXY_MINIMAL_MODE=0): KV-prefix-safe 4-tier routing, anti-loop escape,
   │    Quorum-2 bash consensus, ALLOW_ARBITER=0, multi-model BackendCapabilities (inkling2 + qwen4_moe)
   │
   ▼  Internal Docker Network / Localhost (:8899 on 5090 / :8889 on 6000 / :8890 on Metal)
DUNNO Engine 1.0.2 (`dunno` binary — CUDA SM120 + Apple Silicon Metal 4; forked from TensorFold)
      • Single-weight Inkling-2-Mini-Derisked + DFlash2 + Suffix-Lookup Hybrid Spec (0062+0072)
      • KL-proven Blackwell defaults: B_ring (RING_KV_BF16=1) on 5090, R/B_both (FULL+RING BF16) on 6000; opt-in FAST_FP8 (C_ring)
      • Apple Silicon Metal 4 @ ashhart/TensorFold 40c4595f9 + 0004 chip-aware Qwen4 projection (Ultra=wide, Max/Pro/Base=scalar)
      • Answer-phase loop guard + think_arm fix + opt-in DUNNO_PGMD=1 (0084/0003) + dual-fit KV anchor pinning (0085/0003) + Metal Zero-RoPE KV splice (0003)
      • Clean 0055/0079 auto KV prefix hygiene + chosen-token NLL (0081) + Soft Landing (0070+0078)
      • Uniform T=1.0 (0069 ANSWER_TEMP OFF) + --prompt-cache-disk OFF default (0 B inference SSD writes)
      • SM120 SLIDING_V2 / CONV_V2 / QKV_V2 / COMBINE_V2 + Self-Healing Graph Cache (0075)
      • First-class DUNNO_* env vars with transparent TF_* / TENSORFOLD_* compatibility bridge (0082)
```

See [`patches/PATCH_ORDER.txt`](patches/PATCH_ORDER.txt) for the full ordered patch table (`0062`–`0085`), [`BENCHMARKS.md`](BENCHMARKS.md) for all verified numbers and rejected experiments, and [`CHANGELOG.md`](CHANGELOG.md) for release history.

---

## Security & Threat Model

- **Localhost-only by default + constant-time auth:** Both Docker Compose stacks bind ports strictly to `127.0.0.1`, and both `dunno-engine` and `dunno-proxy` enforce constant-time Bearer token verification against `DUNNO_API_KEY`.
- **`run_python` execution surface:** In opt-in consensus mode (`PROXY_MINIMAL_MODE=0`), for non-tool requests (`<40K` chars), `dunno_proxy.py` can execute LLM-generated Python via `run_python` (`NONTOOL_PY_TOOL=1` by default, with `15s` timeout). Set `NONTOOL_PY_TOOL=0` to disable Python execution entirely.
- **Isolation guidance:** For untrusted prompts or shared networks, **always** run the proxy inside the provided Docker Compose containers ([`rtx5090/`](rtx5090/) or [`rtx6000/`](rtx6000/)) rather than bare-metal host Python, and **never** bind `0.0.0.0` without strong `DUNNO_API_KEY` authentication plus container/network isolation.

---

## Repository Layout

```text
dunno-engine/
├── VERSION                         # Single-source SemVer (1.0.2) driving tags, Docker image, tarball & proxy /health
├── VERSIONING.md                   # SemVer 2.0.0 policy, artifact derivation & release checklist
├── README.md                       # Overview & Quick Start (DUNNO Engine 1.0.2: DUNNO Minimal max, 210K)
├── BENCHMARKS.md                   # Verified throughput, 8-config KL + 5-seed pi20, Mia Suite 12, General-72, HARD-51 & Metal proofs
├── RECOMMENDED_ENV.md              # Copy-pasteable DUNNO_* .env configs (RTX 5090, RTX PRO 6000 & Apple Silicon Metal)
├── CHANGELOG.md                    # Release history
├── rtx5090/
│   ├── docker-compose.yml          # Default 1x RTX 5090 (32 GB) Proxy Mode (:8897; B_ring exact default)
│   ├── docker-compose.direct.yml   # Optional Direct Mode override (:8899 dunno-engine only)
│   └── .env.example                # Ready-to-copy DUNNO_* env template (+ opt-in FAST_FP8 C_ring preset)
├── rtx6000/
│   ├── docker-compose.yml          # Default 1x RTX PRO 6000 (96 GB) Proxy Mode (:8888; R/B_both all-BF16 default)
│   ├── docker-compose.direct.yml   # Optional Direct Mode override (:8889 dunno-engine only)
│   └── .env.example                # Ready-to-copy DUNNO_* env template
├── scripts/
│   ├── build_cuda.sh               # Reproducible DUNNO Engine 1.0.2 CUDA SM120 builder (+ portable 0-zmm/GLIBC<=2.34 gates)
│   └── build_metal.sh              # Reproducible DUNNO Engine 1.0.2 Apple Silicon Metal 4 builder (pinned 40c4595f9)
├── patches/
│   ├── PATCH_ORDER.txt             # Exact sequential apply order for the ordered SM120 + DUNNO patch stack (0062..0085)
│   ├── SHA256SUMS.txt              # SHA-256 verification manifest for ordered CUDA patches + PATCH_ORDER.txt
│   ├── 0054..0061-*.patch          # Foundation Shared-KV, Paged Host KV, BF16 Full-Attn, Async DMA, SM120 cost curves
│   ├── 0062..0085-*.patch          # Ordered SM120 + DUNNO patches (Suffix spec, NVMe KV, SM120 kernels, 0075..0085)
│   └── metal/                      # Apple Silicon Metal 4 patch stack (0001..0004, PATCH_ORDER.txt, SHA256SUMS.txt)
├── proxy/
│   ├── dunno_proxy.py              # DUNNO Proxy 1.0.2 (5090, 6000, colab & mac-metal; Minimal 210K default + opt-in consensus)
│   └── test_dunno_proxy.py         # Offline unit & E2E tests for dunno_proxy.py
├── mac-metal/                      # Native Apple Silicon Metal 4 stack (serve_metal.sh, memory preflight, 3 profiles, plist)
├── benchmarks/
│   ├── bench_suite.py              # 7-test reproducible suite (KV, prefill, decode, DeepConf, needles, cliff)
│   ├── test_overflow_265k.py       # >262K hard context-cliff compaction resilience test
│   ├── test_verify_numerics_kl.py  # Offline unit tests for KL harness (reasoning_content + >=64 step gate)
│   └── verify_numerics_kl.py       # Hardened T=0 KL divergence numerics audit harness (+ offline self-test)
├── colab/                          # Colab G4 (RTX PRO 6000) controller (dunno-colab), setup script, stream bench & 6-gate E2E verifier
├── swebench/                       # Stock-parity mini-swe-agent runner (run_swebench.sh), try/finally patch & re-grade tools
├── docs/assets/                    # Verified benchmark charts (dunno-hard51-vs-sonnet55.png)
├── LICENSE                         # Apache License 2.0
├── NOTICE                          # Complete upstream & third-party license notices
└── CREDITS.md                      # Full contributor roll, models, libraries & paper citations
```

---

## Credits & License

**DUNNO Engine** is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

Model weights and speculative drafters are **not** included in this repository and remain subject to their respective upstream licenses (Thinking Machines Lab Apache-2.0 + Model Acceptable Use Policy, Blackfrost AI derivative terms, Inco AI Apache-2.0, Qwen / RadixArk Apache-2.0). See **[`CREDITS.md`](CREDITS.md)** and **[`NOTICE`](NOTICE)** for full upstream attribution to **TensorFold (Ash Hart & Jürgen Schmied)**, **MiaAI-Lab**, **Blackfrost AI**, **Thinking Machines Lab**, **Inco AI**, **z-lab**, **Qwen / RadixArk**, **Scale AI**, **Harbor**, **mini-swe-agent**, **Zig**, **xgrammar / dlpack / picojson**, **libjpeg-turbo**, and **libwebp**.

---

## Agent / AI Reproduction Guide

*Copy this section (or point an AI coding agent such as Claude Code, Codex, Antigravity, or Cursor at `README.md`) to reproduce **DUNNO Engine `1.0.2`** end-to-end with zero benchmaxing and `0 B` default inference SSD writes.*

### 0. Non-Negotiable Invariants (Verify Before & After)
1. **Single-Source Version:** Read root [`VERSION`](VERSION) (`1.0.2`). Every built binary (`dunno --version`), Docker image (`dunno-engine:1.0.2`), portable tarball (`dunno-engine-sm120-1.0.2.tar.gz`), and proxy `/health` (`"release": "1.0.2"`) must match `VERSION`.
2. **Zero Inference SSD Writes:** Keep `--prompt-cache-disk` OFF and `DUNNO_INKLING2_KV_DISK_DIR` / `TF_INKLING2_KV_DISK_DIR` UNSET by default on every platform.
3. **Uniform Sampling (`0069` OFF):** Keep `DUNNO_INKLING2_ANSWER_TEMP` and `TF_INKLING2_ANSWER_TEMP` UNSET (uniform `T=1.0`, `top_p=1.0`, `top_k=0`).
4. **Patch Integrity First:** Verify both SHA-256 manifests before building:
   ```bash
   (cd patches && sha256sum -c SHA256SUMS.txt)
   (cd patches/metal && shasum -a 256 -c SHA256SUMS.txt)
   ```
5. **KL-Proven Precision & Metal 4 Projection Defaults (`v1.0.2`):**
   - **RTX 5090 (32 GB):** Defaults to **`B_ring`** (`RING_KV_BF16=1`, `FULL_KV_BF16=0`, `ATTN_FP8=0`, `ATTN_FP8_TC=0`, `PREFILL_TC=0`, `FOUROVERSIX=0`). For opt-in `FAST_FP8` (**`C_ring`**), set `ATTN_FP8=1`, `ATTN_FP8_TC=1`, `PREFILL_TC=1` while keeping `RING_KV_BF16=1`, `FULL_KV_BF16=0`, and `FOUROVERSIX=0`.
   - **RTX PRO 6000 (96 GB) / Colab G4:** Defaults to **`R` / `B_both`** all-BF16 (`FULL_KV_BF16=1`, `RING_KV_BF16=1`, `ATTN_FP8=0`, `ATTN_FP8_TC=0`, `PREFILL_TC=0`, `FOUROVERSIX=0`).
   - **Apple Silicon Metal (`40c4595f9` + `0001`–`0004`):** Defaults to chip-aware `DUNNO_QWEN4_METAL_PROJECTION=auto` (`Ultra=wide`, `Base/Pro/Max=scalar`; override with `scalar|wide|auto`).

### 1. Download Identical Model Weights (Not Bundled)
Download into a local directory `$MODEL_ROOT` (using `huggingface-cli` or `hf download`):
- **Default SWE / Agentic Model (all platforms):** `Blackfrost-AI/Inkling-2-Mini-Derisked` + speculative drafter `incoai/Inkling-2-Mini-DFlash2`
- **Optional Apple Silicon Metal Qwen4 Profiles:** `Blackfrost-AI/Cyber-Frost-35B-NVFP4` (+ `Blackfrost-AI/Cyber-Frost-35B-DFlash2`) and `RadixArk/Qwen4-35B-A3B-NVFP4`

### 2. Build & Serve by Target Platform

#### A. NVIDIA RTX 5090 (32 GB) or RTX PRO 6000 Blackwell (96 GB) — CUDA SM120
```bash
# 1. Build reproducible Docker image from pinned upstream TensorFold (dc2ca8a1) + MiaAI-Lab (43aa991) + patches/0054..0085
./scripts/build_cuda.sh

# 2. Configure and launch default Proxy Mode stack (rtx5090 -> :8897, rtx6000 -> :8888)
cd rtx5090   # or: cd rtx6000
cp .env.example .env
# Set MODEL_DIR, DRAFTER_DIR, and DUNNO_API_KEY (e.g. openssl rand -hex 24) in .env
docker compose up -d
```

#### B. Google Colab G4 (RTX PRO 6000)
```bash
# 1. Build portable x86_64_v3 tarball (enforces 0 AVX-512 zmm instructions & GLIBC <= 2.34)
./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm120-1.0.2.tar.gz

# 2. Provision, upload, and verify via SSH tunnel on localhost:8888
./colab/dunno-colab start
./colab/dunno-colab status
```

#### C. Apple Silicon Mac (M-series, Native macOS Metal 4)
```bash
# 1. Requires Xcode Metal Toolchain + Zig 0.17.x; clones pinned ashhart/TensorFold (40c4595f9) + patches/metal/0001..0004
./scripts/build_metal.sh

# 2. Start native Metal engine (:8890) + DUNNO Proxy (:8891) with macOS memory preflight & 0 B SSD writes
MODEL_ROOT=/path/to/models ./mac-metal/serve_metal.sh start inkling2-mini-derisked
./mac-metal/serve_metal.sh health
```

### 3. Full Verification Gate (Run Before Claiming Reproduction)
```bash
# 1. Offline unit tests (all 176 proxy, Metal preflight, SWE-bench hygiene & KL harness tests + self-test must pass)
python3 -B -I proxy/test_dunno_proxy.py
python3 -B -I mac-metal/test_preflight_mac_mem.py
python3 -B -I swebench/test_run_swebench.py
python3 -B swebench/test_verify_regrade.py
python3 -B swebench/test_harness_hygiene.py
python3 -B -I benchmarks/test_verify_numerics_kl.py
python3 -B benchmarks/verify_numerics_kl.py self-test

# 2. Live 6-gate E2E smoke test (point BASE_URL at :8897 [5090], :8888 [6000/Colab], or :8891 [Metal])
DUNNO_API_KEY="$DUNNO_API_KEY" BASE_URL="http://127.0.0.1:8891" MODEL="Inkling-2-Mini-Derisked" \
  python3 colab/e2e_verify.py

# 3. Optional: 7-test throughput & KV-cache benchmark suite
DUNNO_API_KEY="$DUNNO_API_KEY" python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8891/v1 --model Inkling-2-Mini-Derisked
```

### 4. Reproduce SWE-bench Pro HARD-51 (`39/51 = 76.47%` Raw / `39/49 = 79.59%` Solvable)
1. Clone [`scaleapi/SWE-bench_Pro-os`](https://github.com/scaleapi/SWE-bench_Pro-os) (`v2.0.0`) with Harbor + `mini-swe-agent`.
2. Apply [`swebench/host_mini_swe_try_finally.patch`](swebench/host_mini_swe_try_finally.patch) so patches are cleanly extracted even on agent time-limit exit (`try...finally`).
3. Run [`swebench/run_swebench.sh`](swebench/run_swebench.sh) using [`swebench/mini_local.yaml`](swebench/mini_local.yaml) (`step_limit: 0`, `reasoning_effort: max`, `PROXY_MINIMAL_MODE=1`, `210K` compaction; disclose `command_timeout=300` vs stock `60`).
4. Independently re-grade patches in fresh clean Docker containers using [`swebench/verify_regrade.py`](swebench/verify_regrade.py) (`--strict-parity` ON by default; see [`swebench/REGRADING.md`](swebench/REGRADING.md)) and verify `51/51` shared == fresh parity.
