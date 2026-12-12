# Apple Silicon Metal Serving Stack (`mac-metal/`)

Native macOS Metal 4 launcher for **DUNNO Engine `1.0.2`** (`dunno`) + **DUNNO Proxy** (`proxy/dunno_proxy.py --profile mac-metal`).

> **Default Configuration (DUNNO Minimal `max`, `210K`, `0 B` SSD writes):** `REASONING_EFFORT="max"`, `ENGINE_HAS_0079="1"`, `PROXY_MINIMAL_MODE="1"`, `CONTEXT_COMPACT_TOKEN_LIMIT="210000"`, `0069` `DUNNO_INKLING2_ANSWER_TEMP` UNSET (uniform `T=1.0`), and `--prompt-cache-disk` OFF by default (`0 B` inference SSD writes). Set `PROXY_MINIMAL_MODE=0` to opt in to serial consensus mode.

> **Why native macOS (no Docker GPU):** Docker Desktop on macOS runs a Linux VM with zero Apple Silicon Metal pass-through. Running `dunno` and `dunno_proxy.py` natively on macOS gives full Metal 4 NAX GPU acceleration and unified-memory zero-copy mmap while keeping `rtx5090/` and `rtx6000/` Docker recipes 100% untouched.

---

## 1. Port Allocation & Safety Guards

| Port | Role | Notes |
|---|---|---|
| `127.0.0.1:8890` | Native `dunno` Metal engine | Direct OpenAI endpoint |
| `127.0.0.1:8891` | `dunno_proxy.py --profile mac-metal` | Use `<MODEL>` (proxy) or `<MODEL>-direct` (bypass) |

`preflight_mac_mem.py` automatically enforces **macOS Memory Preflight** checks before launch:
- macOS VM pressure level `== 1` (normal)
- Swap usage `< 20 GiB`
- Reclaimable unified RAM (`vm_stat`) `>= max(MIN_AVAIL_GIB, WEIGHTS_GIB + KV_BUDGET_GIB + 12 GiB)`
- Hard refusal of reserved Mac ports (`8888, 8896, 8120, 8081, 8083, 7077, 11434, 47800`) and refusal to stack two concurrent Metal models.

---

## 2. Declarative Model Profiles (`mac-metal/profiles/`)

| Profile | Served Name | Model Profile | Default Weights (`$MODEL_ROOT`, defaults to `$HOME/models`) | Default Context / Effort / Draft |
|---|---|---|---|---|
| `inkling2-mini-derisked` | `Inkling-2-Mini-Derisked` | `inkling2` | `Inkling-2-Mini-Derisked` + `Inkling-2-Mini-DFlash2` | `262K` / `max` (Minimal `210K`, `0069` OFF) / `--drafter` |
| `cyber-frost-35b` | `Cyber-Frost-35B-NVFP4` | `qwen4_moe` | `Cyber-Frost-35B-NVFP4` (+ optional `Cyber-Frost-35B-DFlash2`, `WEIGHTS_GIB=30`) | `131K` (`120K` compact) / constant `xhigh` / `--mtp-drafts 1` *(or `--draft-mode drafter`)* |
| `qwen4-35b-a3b-base` | `Qwen4-35B-A3B-NVFP4` | `qwen4_moe` | `Qwen4-35B-A3B-NVFP4` (RadixArk ModelOpt 0.48.0 official quant, `WEIGHTS_GIB=30`) | `131K` (`120K` compact) / constant `xhigh` / `--mtp-drafts 1` |

*All profile variables use `${VAR:-default}` — override `MODEL_ROOT` (for example `MODEL_ROOT=/path/to/models`), `PROXY_MINIMAL_MODE=0`, `REASONING_EFFORT`, or ports cleanly via environment variables or `mac-metal/.env`. Optional macOS LaunchAgent template: `mac-metal/launchd/com.dunno-engine.metal.plist.template`.*

### Verified M5 Max Metal 3-Way Results (Serial Consensus `PROXY_MINIMAL_MODE=0`, `0 B` SSD Writes)
- **`Inkling-2-Mini-Derisked`** (`--drafter` DFlash2 + `auto`, `PROXY_MINIMAL_MODE=0`): **`70/72 (97.22%)`** General-72 (`46/48` + **`24/24 = 100%`** unseen-24); Mia `CORE6` `4/6` (`31/38 = 81.6%` total; **`4/5 = 31/32 = 96.9%`** agentic-5).
- **`Qwen4-35B-A3B-NVFP4` (Base)** (native `--mtp-drafts 1` + `xhigh`, `PROXY_MINIMAL_MODE=0`): **`71/72 (98.61%)`** General-72 (`48/48` + `23/24`); Mia `CORE6` `2/6` (`33/38 = 86.8%` total; `2/5 = 29/32 = 90.6%` agentic-5).
- **`Cyber-Frost-35B-NVFP4`** (`--drafter` **`DFlash2`** + `xhigh`, `PROXY_MINIMAL_MODE=0`): **`68/72 (94.44%)`** General-72 (`45/48` + `23/24`); Mia `CORE6` `2/6` (`29/38 = 76.3%` total; `2/5 = 29/32 = 90.6%` agentic-5).
- *Release `1.0.2` Metal 4 upgrades (`0004-dunno-v102-qwen4-metal-chip-projection.patch` on upstream `ashhart/TensorFold@40c4595f9`):*
  - **Upstream TensorFold `40c4595f9` Sync (+634 commits):** Gains opt-in `DUNNO_PREFILL_BETWEEN` (`TENSORFOLD_PREFILL_BETWEEN`), `#7531` pipelined shared rounds, `#7545` Qwen4 DFlash2 tap gather, `#6663` 32-lane SIMD `q4_route` (fixed in `metal_safetensors_experts.zig`), and `#5831` split residency sets — `13/13` bit-exact SHA-256 parity with `v1.0.1`, `0 B` SSD writes.
  - **Chip-Aware Qwen4 Metal Projection (`DUNNO_QWEN4_METAL_PROJECTION` / `TF_QWEN4_METAL_PROJECTION`):** Defaults to `auto` (`wide` on Apple Silicon **Ultra** GPUs; `scalar` on **Base / Pro / Max** GPUs), with explicit `scalar` / `wide` / `auto` override. Fixes upstream `#6547`'s `-5.5%` to `-7.5%` idle (and `-33%` to `-56%` under memory pressure) Qwen4-35B-A3B decode regression on M5 Max with 100% bit-exact SHA-256 parity (`+5.83%` T1, `-0.30%` T2 vs `v1.0.1`; `+48.8%` to `+138.7%` vs forced `wide` under memory pressure).
- *Release `1.0.1` Metal 4 upgrades (`0003-dunno-v101-metal-speed-kv-safety.patch`):*
  - **Qwen4 MTP KV-resume (`#1`):** `+19.0%` (`25.03 → 29.79 tok/s`, `61.0%` accept, `17/17` bit-exact SHA).
  - **GPU Verify Draws + Keyed-Gumbel DFlash2 (`#2`):** `+18.8%` overall `T=1.0` (`40.0 → 47.5 tok/s`, cold `50.9 tok/s`, peak `+25.1%`, `+11.7 pts` accept, `8/8` bit-exact SHA).
  - **Zero-RoPE Delete-Only KV Splice (`#6`):** `100%` 0-hole bit-exact, median `89.45×` faster compaction TTFT (max `170.5×`), `5.2×` lower KL (`0.19×`) than fresh re-prefill.
  - **Batch Concurrency `c >= 2` (`#8`):** Inkling-2 `c=4` `82.2/132.1 tok/s`; Qwen4 `c=2` `+41–62%` (`49.8–52.5 tok/s`), `0` SHA mismatches.
- *Historical `1.0.0` Metal smoke baseline:* `60.7 tok/s`, `99.28%` post-wrap KV hit, `0 B` SSD writes.

### Optional Serial Consensus Mode (`PROXY_MINIMAL_MODE=0`)
Historical `1.0.0` M5 Max Metal telemetry showed `32K` `c=4` multi-stream decode collapsing aggregate throughput by **`3.6×`** vs `c=1` (fixed in `v1.0.1` `0003` batching above). For conservative serial consensus, `--profile mac-metal` still defaults to:
- `CONSENSUS_N=2`, `CONSENSUS_MAX_PARALLEL=1`
- `NONTOOL_CONSENSUS_N=2`, `NONTOOL_PARALLEL_ESCALATE=0`
- `PRESUBMIT_CRITIQUE_MAX_TOKENS=16384`, `ADAPTIVE_FLOOR_PRESUBMIT=12288`
- `UPSTREAM_TIMEOUT_S=1200.0`, `SSE_EARLY_HEADERS_SEC=10.0`

---

## 3. Quick Start

```bash
# 0. Build the native macOS arm64 DUNNO Engine binary from scratch (installs mac-metal/bin/dunno)
./scripts/build_metal.sh

# Optional: create mac-metal/.env with DUNNO_API_KEY and MODEL_ROOT (gitignored)

# 1. Start Inkling-2-Mini-Derisked (or cyber-frost-35b / qwen4-35b-a3b-base)
MODEL_ROOT=/path/to/models ./mac-metal/serve_metal.sh start inkling2-mini-derisked

# 2. Check health & status
./mac-metal/serve_metal.sh status
./mac-metal/serve_metal.sh health

# 3. Switch models cleanly (always stop first — 1 model resident at a time!)
./mac-metal/serve_metal.sh stop
MODEL_ROOT=/path/to/models ./mac-metal/serve_metal.sh start cyber-frost-35b
```

### Benchmark Parity Modes
- **No-draft parity baseline:** pass `--draft-mode none`
- **Qwen4 DFlash2 vs MTP:** pass `--draft-mode drafter` vs `--draft-mode mtp` *(mutually exclusive in the Metal engine)*
- **Direct vs Proxy:** query `"model": "<SERVED_NAME>-direct"` vs `"model": "<SERVED_NAME>"` on `http://127.0.0.1:8891/v1`!
