# Changelog

All notable changes to **DUNNO** (**Deep Unified Neural Network Optimizer**) are documented in this file.

## [1.0.2] — 2026-12-12

Strict bugfix, numerics-parity, and upstream-Metal-sync patch release (`VERSION=1.0.2`) bundling KL-proven Blackwell defaults (`rtx5090/`, `rtx6000/`, `colab/`), hardened KL & SWE-bench/proxy hygiene (`proxy/`, `swebench/`, `benchmarks/`), and the Apple Silicon Metal 4 upstream sync + chip-aware Qwen4 Metal projection fix (`patches/metal/0001`–`0004` on `ashhart/TensorFold@40c4595f9`) — preserving `0 B` default inference SSD writes (`--prompt-cache-disk` OFF) and full TensorFold/MiaAI upstream attribution.

### Fixed & Hardened
- **KL-Proven Blackwell Precision Defaults (`rtx5090/`, `rtx6000/`, `colab/dunno_colab_g4.sh`, `BENCHMARKS.md`, `RECOMMENDED_ENV.md`):**
  - Backed by a hardened **8-config Blackwell `sm_120` KL matrix** (16 prompts spanning `46–28,696` prompt tokens, `160–190` ordered `reasoning_content + content` logprob steps/prompt) and a **300-run 5-seed [`pi20-bench`](https://github.com/jamesarslan/pi20-bench)** audit (`100` attempts/config across seeds `113, 227, 349, 461, 577`; thanking **James Arslan** for the `pi20-bench` feedback!):
  - **RTX 5090 (32 GB) Exact Default → `B_ring` (`RING_KV_BF16=1`, rest `0`):** `#1` KL (`2.94e-4` Med KL0, `0.046` Max MKL, `16/16` P16), `#1` 5-seed `pi20-bench` (`97/100` clean, `5/5` `#09` Atomic Ledger, `0` timeouts, `1,853.79s` wall), and `+2.70 GiB` 262K boot margin (40/48 attention visits in BF16; resolves PR `#4` Windows WDDM boot tightness).
  - **RTX 5090 Opt-In `FAST_FP8` Preset (`C_ring`: `RING_KV_BF16=1, ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1, FOUROVERSIX=0`):** Documented explicitly alongside `B_ring` (`22,014 tok/s` cold 20K prefill `+60.8%` vs `B_ring`, `297.5 tok/s` `c=1` `+12.4%`, `494.3 tok/s` `c=4` `+11.2%`, `+3.31 GiB` WDDM-safe 262K boot margin).
  - **RTX PRO 6000 (96 GB) & Colab G4 Default → `R` / `B_both` (`FULL_KV_BF16=1`, `RING_KV_BF16=1`, rest `0`):** Exact `0.000e+00` KL reference across all 48 attention visits with `>55 GiB` VRAM headroom.
  - **`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=0`:** Kept OFF after live RTX 5090 `sm_120` testing showed it regressed both cold prefill speed (`-6.0%` to `-9.1%`) and KL (`Med KL0` `1.02e-3 → 3.95e-3`).
  - *Follow-up tracking note:* `DUNNO_INKLING2_SHARED_COSTS_SPEC` / `DUNNO_INKLING2_HOLD_COSTS_SPEC` in `rtx5090/docker-compose.yml` currently retain the measured RTX 5090 curve (captured under `V100` `ATTN_FP8=1`); dedicated `ATTN_FP8=0` (`B_ring`) cost-curve recalibration is tracked alongside `v1.0.2`.
- **Hardened KL Verification Harness (`benchmarks/verify_numerics_kl.py` + `benchmarks/test_verify_numerics_kl.py`):**
  - Fixed the silent `reasoning_content` drop bug: `_extract_token_steps` now parses **ordered `logprobs.reasoning_content + logprobs.content`** starting at exact token 0 (never silently ignoring thinking tokens).
  - Updated `capture` defaults to `--reasoning-effort medium` (top-level `reasoning_effort`, supporting `medium`/`max`), `--max-tokens 192`, and a hard `>= 64` logprob-step assertion (`--min-steps 64`), plus short-prefix rejection in `compare_captures` (degenerate `<64`-token outputs can never pass `EQUIVALENT`).
- **Apple Silicon Metal 4 Upstream Sync & Chip-Aware Qwen4 Projection (`patches/metal/0001`–`0004`, `scripts/build_metal.sh`):**
  - Synced pinned Apple Silicon Metal base to `ashhart/TensorFold@40c4595f9ee24e8da9daaad814eddf4c75c4ae85` (`+634` commits ahead of `ee3be612b`, gaining opt-in `DUNNO_PREFILL_BETWEEN` / `TENSORFOLD_PREFILL_BETWEEN`, `#7531` pipelined shared rounds, `#7545` Qwen4 DFlash2 tap gather, and `#5831` split residency sets; verified `13/13` bit-exact SHA-256 parity vs `v1.0.1`, `0 B` SSD writes).
  - Added `0004-dunno-v102-qwen4-metal-chip-projection.patch`:
    - Fixes `metal_safetensors_experts.zig` `q4_route` dispatch to 32-lane SIMD (`#6663`) restoring 100% bit-exact Qwen4-35B-A3B-NVFP4 inference.
    - Selects Qwen4 Metal dense projection default by Apple Silicon chip tier (**Ultra = `.wide`**, **Base / Pro / Max = `.scalar`**) with explicit `DUNNO_QWEN4_METAL_PROJECTION` / `TF_QWEN4_METAL_PROJECTION={scalar,wide,auto}` override — fixing upstream `#6547`'s M5 Max decode regression (`-5.5%`/`-7.5%` idle, `-33%` to `-56%` under memory pressure) with 100% bit-exact SHA-256 parity (`+5.83%` T1, `-0.30%` T2 vs `v1.0.1`).
- **Proxy & SWE-bench Evaluation Hygiene Hardening (`proxy/dunno_proxy.py`, `swebench/`):**
  - **Attempt-isolated compaction (`X-Dunno-Attempt-Id`) & atomic watermark rollback:** Isolates compaction watermarks per attempt/session and rolls back state atomically on upstream failure so retries never corrupt KV prefixes.
  - **Small-cap `<1024` `thinking_budget` guard (`DUNNO_SMALL_CAP_THINK_GUARD=1`):** Prevents thinking models under `--reasoning-effort max` from exhausting small `max_tokens` (`<1024`) caps inside `<think>` with empty `content`.
  - **Structured JSON-safe compaction (`DUNNO_COMPACT_STRUCTURED=1`) & opt-in delete-only compaction (`DUNNO_COMPACT_DELETE_ONLY=0`):** Preserves structured tool/JSON message invariants during compaction.
  - **`seed` forwarding & SSE partial-JSON EOF `502` rejection:** Forwards caller `seed` deterministically and rejects truncated/partial-JSON SSE EOF streams with HTTP `502` instead of silently truncating replies.
  - **SWE-bench harness hardening (`swebench/`):** Immutable tail `seconds_left` + `$PIPESTATUS[0]` + stall breaker in `mini_local.yaml` / `host_mini_swe_try_finally.patch`, patched host enforcement in `run_swebench.sh`, and `--strict-parity` verification in `verify_regrade.py` (with full offline unit tests in `swebench/test_harness_hygiene.py`).

---

## [1.0.1] — 2026-12-11

Point release **`1.0.1`** (`VERSION=1.0.1`) integrating 7 independently verified inference-engine and proxy upgrades across CUDA SM120 (`0083`–`0085`), Apple Silicon Metal 4 (`0003-dunno-v101-metal-speed-kv-safety.patch`), and `proxy/dunno_proxy.py` (`130` unit tests) — preserving `0 B` default inference SSD writes and strict zero-benchmax discipline.

### Added & Improved
- **`#1` Qwen4 Metal MTP KV-Resume (`0003`):** Eliminates redundant MTP KV rebuilds on Metal 4 — **`+19.0%`** decode speed (**`25.03 → 29.79 tok/s`**, **`61.0%`** accept rate, **`17/17`** bit-exact SHA-256 parity).
- **`#2` Metal GPU Verify Draws + Keyed-Gumbel DFlash2 (`0003`):** Moves speculative verification draws on-GPU with keyed-Gumbel DFlash2 sampling — **`+18.8%`** overall `T=1.0` decode (**`40.0 → 47.5 tok/s`**, cold **`50.9 tok/s`**, peak **`+25.1%`**, **`+11.7 pts`** accept rate, **`8/8`** bit-exact SHA-256 parity).
- **`#3` Proxy Compaction Min-Yield + Dual-Fit Same-Turn KV Anchor Pinning (`proxy/dunno_proxy.py` + CUDA `0085` / Metal `0003`):**
  - Adds configurable `DUNNO_COMPACT_MIN_YIELD_CHARS=24000` pin (below ~250K hard-overflow safety threshold) and nested monotone quantized watermarks (`wm1 >= wm2 >= wm3 >= 0`) escalating only the oldest block when level-1 material runs out (`test_129` in `proxy/test_dunno_proxy.py`).
  - Paired with dual-fit same-turn pre-reply KV anchor pinning (`findSameTurnAnchor` in CUDA `0085` `zig/src/core/lane_cache_queue.zig` `keepDecoded` and Metal `0003` `zig/src/core/lane_host_reply_keep.zig` `keepReply`, preserving all upstream `prompt_cache_policy.zig` invariants): reduces `tutanota` post-`t=310` compaction rebuilds **`28 → 3`**, drops peak prompt **`241.7K → 210.0K`**, and eliminates **`-48.4%`** (**`9.8M` tokens**) of all HARD-51 KV misses.
- **`#4` Exact `39/51` Numerics Defaults + CUDA `0083` + KL Audit Harness:**
  - Aligns shipped `rtx5090/`, `rtx6000/`, `colab/dunno_colab_g4.sh`, `RECOMMENDED_ENV.md`, and `BENCHMARKS.md` defaults strictly to the verified `39/51` exact numerics (`DUNNO_INKLING2_ATTN_FP8=0`, `DUNNO_INKLING2_ATTN_FP8_TC=0`, `DUNNO_INKLING2_PREFILL_TC=0`, `DUNNO_INKLING2_FULL_KV_BF16=0`, `DUNNO_INKLING2_RING_KV_BF16=0`).
  - Adds opt-in CUDA `0083` higher-precision BF16 sliding rings (`DUNNO_INKLING2_RING_KV_BF16=1`, **`+86.34 MB`/slot**) and checkpoint-declared `fouroversix_mae` prefill quantization (`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1`, **`-5.24%`** Gaussian MAE), plus reproducible 4-config `T=0` KL harness [`benchmarks/verify_numerics_kl.py`](benchmarks/verify_numerics_kl.py).
- **`#6` Zero-RoPE Delete-Only KV Splice (Apple Silicon Metal `0003`):** Deletes compacted middle message spans directly out of live KV caches on Apple Silicon Metal without re-rotating RoPE — **`100%` 0-hole bit-exact**, **median `89.45×` faster compaction TTFT** (max **`170.5×`**), and **`5.2×` lower KL (`0.19×`)** than fresh re-prefill. *(CUDA `0085` ships dual-fit same-turn KV anchor pinning + `dunno_env.zig` prefix wildcard cleanup; Zero-RoPE KV splice is Apple Silicon Metal `0003`-only in `v1.0.1`.)*
- **`#7` Answer-Phase Loop Guard + `think_arm` Panic Fix + `min_p` BV Guard + Opt-In `DUNNO_PGMD=1` (`0084`/`0003` + `proxy/dunno_proxy.py`):**
  - Engine adds answer-phase loop guard, fixes `think_arm` panic edge case, and exposes opt-in `DUNNO_PGMD=1` (**`3/3`** bit-exact at default `DUNNO_PGMD=0`; **`+1`** pass & **`5.3×`** fewer minority draws at `DUNNO_PGMD=1`).
  - Proxy adds `min_p`/`top_p` Block-Verification guardrail (`MIN_P_BV_GUARD=1`, `BV_SAFE_TOP_K=64` + loud warning so callers passing `min_p > 0` or `0 < top_p < 1` never silently disable `mini_bv` Block Verification).
- **`#8` Metal `c >= 2` Batch Concurrency (`0003`):** Fixes Metal multi-stream batching — Inkling-2 `c=4` **`82.2/132.1 tok/s`** and Qwen4 `c=2` **`+41–62%`** (**`49.8–52.5 tok/s`**), **`0`** SHA-256 mismatches.

### Explicitly Rejected
- **`#5` One-Shot Blind Columns:** Audited and killed (`zero` false-positive columns, combined ceiling `+2.50`, caused cold one-shot JS/TS/Go friction).

---

## [1.0.0] — 2026-12-11

First unified **DUNNO (`1.0.0`)** release (`VERSION=1.0.0`; see [`VERSIONING.md`](VERSIONING.md)) combining the **DUNNO CUDA SM120 engine** (forked from TensorFold `dc2ca8a1` + pinned MiaAI-Lab `0001`–`0050` @ `43aa991` + local patches `0054`–`0082`, excluding omitted `0064`), the **DUNNO Apple Silicon Metal engine** (forked from TensorFold `ee3be612b`), and **DUNNO Proxy (`proxy/dunno_proxy.py`)** around our verified **DUNNO Minimal (`max`, `210K`)** default across RTX 5090, RTX PRO 6000, Google Colab G4, and Apple Silicon Metal.

### Added
- **DUNNO Brand, CLI, Environment & Telemetry Layer (`0082-dunno-rebrand.patch`):**
  - Primary binary `dunno` (installed under `/opt/dunno/native/bin/dunno` with `/usr/local/bin/dunno` and compat symlink `/usr/local/bin/tensorfold-native -> dunno`), `DUNNO_*` primary environment variables with automatic fallback bridge to legacy `TF_*`/`TENSORFOLD_*` vars, JSON telemetry key `"dunno"`, engine `/health` `"engine": "dunno"` / `"brand": "DUNNO Engine"` / `"based_on": "tensorfold"` (and proxy `/health` `"brand": "DUNNO"`), and OCI + `dunno.*` Docker labels.
- **Single-source SemVer (`VERSION` + `VERSIONING.md`):** Root [`VERSION`](./VERSION) (`1.0.0`) drives Docker image tag (`dunno-engine:1.0.0`), portable Colab tarball (`dunno-engine-sm120-1.0.0.tar.gz`), proxy `/health` (`"service": "dunno-proxy"`, `"brand": "DUNNO"`, `"full_name": "Deep Unified Neural Network Optimizer"`, `"based_on": "tensorfold"`, `"release": "1.0.0"`, `"version": "dunno-proxy/1.0.0"`, `"git_sha"`), and git release tags (`v1.0.0`).
- **Clean Auto KV Prefix Preservation & Chosen-Token NLL (`patches/0081-v6p1-clean-auto-kv-and-nll.patch`):**
  - Clean `0055`/`0079` `auto` KV prefix preservation (`first_forced_at` / `shouldKeepDecoded` skipping post-decode snapshots on forced warn/wrap/loop/length turns), general tool-call wrap (`"or the next tool call"`), and internal chosen-token NLL (with BV `in_cand` guard) across both CUDA SM120 and Apple Silicon Metal.
- **Reproducible CUDA SM120 Builder ([`scripts/build_cuda.sh`](scripts/build_cuda.sh)):**
  - Pins upstream TensorFold (`dc2ca8a1785d`) and MiaAI-Lab recipes (`UPSTREAM_RECIPE_REF=43aa991`), applies all local patches (`0054`–`0082`, verified via `patches/SHA256SUMS.txt`), builds `dunno-engine:1.0.0`, pins `-Dtarget=${ZIG_ARCH}-linux-gnu.2.34` + portable `zig cc` codecs on portable (`--cpu x86_64_v3` / `--export-tarball`) builds, bundles upstream licenses (`NOTICE`, `CREDITS.md`, `xgrammar`, `dlpack`, `picojson`, `libjpeg-turbo`, `libwebp`), and enforces automated **`0` AVX-512 `zmm`**, **max `GLIBC <= 2.34`**, and `0081`/`0082` symbol gates.
- **Unified Apple Silicon Metal Serving Stack (`mac-metal/`):**
  - Native macOS launcher ([`mac-metal/serve_metal.sh`](mac-metal/serve_metal.sh)), macOS Memory Preflight guard ([`mac-metal/preflight_mac_mem.py`](mac-metal/preflight_mac_mem.py) + 6 unit tests), `launchd` plist template (`com.dunno-engine.metal.plist.template`), and overridable `${VAR:-default}` profiles (`inkling2-mini-derisked`, `cyber-frost-35b`, `qwen4-35b-a3b-base`, defaulting `MODEL_ROOT="$HOME/models"`).
- **Stock-Parity SWE-bench Runner & Teardown Patch (`swebench/`):**
  - Stock-parity `max` config ([`swebench/mini_local.yaml`](swebench/mini_local.yaml)), clean Linux `uname` + try/finally teardown patch ([`swebench/host_mini_swe_try_finally.patch`](swebench/host_mini_swe_try_finally.patch)), and `COMMAND_TIMEOUT` (`300` Disclosed Track-2 default; `60` for strict Track-1 stock parity) in [`swebench/run_swebench.sh`](swebench/run_swebench.sh) with unit tests.
- **Complete Upstream Attribution ([`CREDITS.md`](CREDITS.md) & [`NOTICE`](NOTICE)):**
  - Comprehensive Apache-2.0 / MIT / BSD attribution covering TensorFold (`ashhart` & `jschmied`), MiaAI-Lab (`0001`–`0050`), Thinking Machines Lab, Blackfrost AI, Inco AI, z-lab, Qwen Team, RadixArk, Scale AI, Laude Institute, Princeton `mini-swe-agent`, `xgrammar`/`dlpack`/`picojson`, `libjpeg-turbo`, `libwebp`, Zig, and verified research papers.
- **Verified Benchmarks:**
  - **SWE-bench Pro V2 `HARD-51` Record (`DUNNO Minimal max`):** **`39/51 (76.47%)`** (`39/49 = 79.59%` solvable excluding `teleport-7744f72c` and `flipt-c188284f` uncached Go modules in stock `no-network` containers; `14/15 = 93.3%` Stratified-15; `51/51` shared=fresh parity; `0` infra fails; `96.14%` KV hit; explicitly disclosing `command_timeout=300s` + `210K` stale-reasoning compaction vs. Claude Sonnet 5.5 stock `60s` `36/51`).
  - **Apple Silicon M5 Max Metal 3-Way Evaluation (Serial Consensus Mode `PROXY_MINIMAL_MODE=0`, `0 B` SSD writes):** `Inkling-2-Mini-Derisked` **`70/72 (97.22%)`** General-72 (`46/48` + `24/24` unseen-24) & Mia `CORE6` `4/6` (`31/38 = 81.6%` total, **`4/5 = 31/32 = 96.9%`** agentic-5); `Qwen4-35B-A3B` Base **`71/72 (98.61%)`** & `CORE6` `2/6` (`33/38`); `Cyber-Frost-35B` **`68/72 (94.44%)`** & `CORE6` `2/6` (`29/38`).

### Changed & Removed
- **DUNNO Proxy (`proxy/dunno_proxy.py`, 128 unit tests):**
  - Defaulted `PROXY_MINIMAL_MODE=1` (`CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `PRESUBMIT_SPEC_CRITIQUE=0`, `BG_DETACH_PENALTY=0`, `DISABLE_STUCK_QUORUM=1`, `ALLOW_ARBITER=0`); opt in to full 4-tier consensus via `PROXY_MINIMAL_MODE=0` or `--consensus-mode`.
  - Standardized `DUNNO Minimal (max, 210K)` across `rtx5090/`, `rtx6000/`, `colab/`, and `mac-metal/` with `DUNNO_*` env vars, uniform `T=1.0` (`0069` OFF), and `--prompt-cache-disk` OFF (`0 B` inference SSD writes).
- **Zero-Leftover Cleanup:** Removed superseded legacy builders (`build_v6h.sh`, `build_v6p.sh`), retired legacy proxies (`consensus_v5_proxy.py`, `verify_proxy.py`, `verify_proxy_v34.py` and their tests), obsolete `colab/switch_g4_arm.sh`, and orphaned legacy charts.

---

## Pre-1.0.0 Development Lineage (Historical Reference)

- **SM120 Optimization Stack (`0062`–`0080`, excl. `0064`):** Hybrid Suffix-Lookup + DFlash2 speculation (`+36.7%`–`+40.7%` codebase edit speed, `6/6` SHA-256 bit-exact), opt-in persistent NVMe KV cache with 8-thread `pread` (`10.89×` faster than 160K cold prefill at `4.9 GB/s`), verified SM120 fused kernels (`SLIDING_V2`, `CONV_V2`, `QKV_V2`, `COMBINE_V2`, `321.1 tok/s` `n=1` on RTX 5090, `597.5 tok/s` `n=4` on RTX PRO 6000), self-healing CUDA graph cache (`0075`, `0` `GraphNotPermitted`), soft think landing (`0070`+`0078`), native `reasoning_effort="auto"` (`0079`, `99.97%` live `auto ↔ max` KV cache hit), and Zig stream slice test fix (`0080`, `2,875 / 2,875` Zig tests passing).
- **Shared-KV & Paged Host Spill Foundation (`0054`–`0061`):** Shared KV pool, two-stage soft thinking landing, `32K` warn cap + native logprobs, 2,048-token paged global KV with host RAM spill + decode-end snapshotting (`37/51 = 72.55%` on RTX 5090), mixed BF16 full-attention KV, async pinned DMA + hot-slot VRAM residency, 256-entry LRU wide CUDA-graph cache + SM120 split-K scaling, and SM120 DFlash2 cost profiles.
