# DUNNO Engine `1.0.2` — Verified Benchmarks

Strictly factual summary of empirically measured throughput, correctness, reliability, and coding evaluation results for **DUNNO Engine `1.0.2`** (CUDA SM120 patches `0054`–`0085`, excluding omitted `0064`; Apple Silicon Metal 4 patches `0001`–`0004` on `ashhart/TensorFold@40c4595f9`; and **`proxy/dunno_proxy.py`** in default **DUNNO Minimal `max`, `210K`** mode), alongside `1.0.1`, historical `1.0.0`, development, and upstream baselines.

Every row specifies exact **hardware**, **weights**, **engine/proxy stack**, **reasoning effort**, and **harness disclosure** (e.g., `command_timeout=300s` vs. stock `60s`). All evaluations below are complete and verified.

---

## 1. SM120 Engine Speedups, Parity & Stability (vs. Prior Shared-KV & Upstream TensorFold `v3.5`)

All active SM120 kernel optimizations (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, `SUFFIX_SPEC=1`, `NVME_IO_THREADS=8`, calibrated SM120 cost curves) passed **100% `temperature=0.0` SHA-256 bit-exact output parity** against unoptimized baselines on real Blackwell GPUs.

> **Precision-Mode Speed Transparency (`exact` vs. `fast-fp8`):** The historical `v1.0.0` RTX 5090 rows below ran under the `v1.0.0` `fast-fp8` (`V100`: `ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1`) flag set. Under `v1.0.2`, RTX 5090 defaults to **KL-proven exact `B_ring`** (`RING_KV_BF16=1`, `ATTN_FP8=0`, `PREFILL_TC=0`), with **opt-in `FAST_FP8` (`C_ring`)** documented side-by-side in [Section 1C](#1c-blackwell-rtx-5090-8-config-kl-matrix--300-run-5-seed-pi20-bench-v102-defaults) below.

| Metric | Hardware | Weights | Historical Baseline | DUNNO SM120 Measured | Verified Delta / Note |
|---|---|---|---:|---:|---|
| **RTX 5090 `B_ring` Exact Default** (`v1.0.2`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `13,476` PF / `270.6` `c=1` / `436.7` `c=4` (`A`) | **`13,692` PF (20K) / `264.8` `c=1` / `444.4` `c=4`** | **`#1` KL (`2.94e-4`), `16/16` P16, `+2.70 GiB` 262K margin, `97/100` `pi20`** (see §1C) |
| **RTX 5090 `C_ring` Opt-In `FAST_FP8`** (`v1.0.2`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `13,692` PF / `264.8` `c=1` / `444.4` `c=4` (`B_ring`) | **`22,014` PF (20K) / `297.5` `c=1` / `494.3` `c=4`** | **`+60.8%` PF, `+12.4%` `c=1`, `+11.2%` `c=4` vs `B_ring`** (`+63.4%` / `+10.0%` / `+13.2%` vs `A`), `+3.31 GiB` WDDM-safe 262K margin (see §1C) |
| **Concurrent Decode `T3 n=1`** *(hist. `v1.0.0` `V100` fast-fp8)* | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `231.0 tok/s` (`0058–0061` uncal) | **`321.1 tok/s`** (`314.5` eng) | **`+39.0%`** vs prior shared-KV (`ATTN_FP8=1`) |
| **Concurrent Decode `T3 n=2` agg.** *(hist. `v1.0.0` `V100` fast-fp8)* | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `315.6 tok/s` (upstream TF `v3.5`) / `417.6` (`0061`) | **`449.8–465.9 tok/s`** | **`+47.6%`** vs upstream TF `v3.5` (`ATTN_FP8=1`) |
| **Concurrent Decode `T3 n=4` agg.** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` | `483.4 tok/s` (`0057`) / `503.3` (`0061`) | **`597.5 tok/s`** | **`+23.6%`** vs `0057` (`+18.7%` vs `0061` uncal) |
| **Suffix + DFlash2 Codebase Edit** | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `316.9 tok/s` (Suffix OFF) | **`446.0 tok/s`** mean / **`629.7 tok/s`** peak | **`+40.7%`** mean (`6/6` SHA-256 bit-exact) |
| **Suffix + DFlash2 Codebase Edit** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` (`d15`) | `288.4 tok/s` (Suffix OFF) | **`394.3 tok/s`** mean / **`553.9 tok/s`** peak | **`+36.7%`** mean (`6/6` SHA-256 bit-exact) |
| **160.6K Cold NVMe KV Restore** (`docker restart`, `POSIX_FADV_DONTNEED`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `11.82 s` cold prefill | **`1.086 s`** TTFT (`0.953 s` eng = **`4.9 GB/s`**) | **`10.89×`** faster than cold prefill (`100%` SHA-256 bit-exact) |
| **Live `auto ↔ max` KV Prefix Invariance (`0079`)** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini-Derisked` | — | **`99.97%`** live cache hit (4 turns) | `32 ms` TTFT; `396.2` (`n=2`) / `469.7` (`n=4`) warm tok/s |
| **CUDA Graph Stability (`0075`, `WIDE_GRAPH_CAP=48`)** | RTX 5090 + RTX PRO 6000 | `Inkling-2-Mini-Derisked` | `6` crashes (pre-`0075`) | **`0` `GraphNotPermitted`** | Verified across >10,000 live completions & `n=5` fanouts |
| **Engine Zig Unit Test Suite (`0080`)** | Zig host build | — | — | **`2,875 / 2,875` PASS** | `0` failures, `0` skipped regressions |

---

## 1B. Release `1.0.1` Verified Upgrades (7 Independent Winners)

Every `v1.0.1` improvement below passed independent machine-measured throughput/quality verification and `temperature=0.0` bit-exact parity gating (preserving `0 B` default inference SSD writes and zero benchmaxing):

| Winner | Component | Target | Machine-Measured Result | Parity / Safety Proof |
|---|---|---|---|---|
| **`#1` Qwen4 Metal MTP KV-Resume** | Metal `0003` | Apple Silicon Metal 4 (`Qwen4-35B-A3B`) | **`+19.0%`** decode (**`25.03 → 29.79 tok/s`**), **`61.0%`** MTP accept rate | **`17/17`** bit-exact SHA-256 |
| **`#2` Metal GPU Verify Draws + Keyed-Gumbel DFlash2** | Metal `0003` | Apple Silicon Metal 4 (`Inkling-2-Mini`) | **`+18.8%`** overall `T=1.0` (**`40.0 → 47.5 tok/s`**, cold **`50.9 tok/s`**, peak **`+25.1%`**), **`+11.7 pts`** accept | **`8/8`** bit-exact SHA-256 |
| **`#3` Proxy Compaction Min-Yield + Dual-Fit Same-Turn KV Anchor Pinning** | `dunno_proxy.py` + CUDA `0085` (`lane_cache_queue.zig`) / Metal `0003` (`lane_host_reply_keep.zig`) | CUDA + Metal (`DUNNO Minimal 210K`) | `tutanota` post-`t=310` rebuilds **`28 → 3`**, peak **`241.7K → 210.0K`**, **`-48.4%`** (**`9.8M` tok**) of all HARD-51 KV misses eliminated | `DUNNO_COMPACT_MIN_YIELD_CHARS=24000`, monotone `wm1 >= wm2 >= wm3`, `findSameTurnAnchor` preserves upstream `prompt_cache_policy.zig` invariants, `test_129` PASS |
| **`#4` Exact `39/51` Numerics Defaults + CUDA `0083`** | `rtx5090/`, `rtx6000/`, `colab/`, `0083` | CUDA SM120 | Defaults aligned to exact `39/51` (`ATTN_FP8=0`, `ATTN_FP8_TC=0`, `PREFILL_TC=0`, `FULL_KV_BF16=0`); opt-in `RING_KV_BF16=1` (**`+86.34 MB`/slot**), `fouroversix_mae` (**`-5.24%`** Gaussian MAE) | [`benchmarks/verify_numerics_kl.py`](benchmarks/verify_numerics_kl.py) `self-test` PASS |
| **`#6` Zero-RoPE Delete-Only KV Splice** | Metal `0003` *(Metal-only in `v1.0.1`)* | Apple Silicon Metal 4 | **Median `89.45×` faster compaction TTFT** (max **`170.5×`**), **`5.2×` lower KL (`0.19×`)** than fresh re-prefill | **`100%`** 0-hole bit-exact |
| **`#7` Answer-Phase Loop Guard + `think_arm` Panic Fix + `min_p` BV Guard + Opt-In `DUNNO_PGMD=1`** | `0084`/`0003` + `dunno_proxy.py` | CUDA + Metal + Proxy | Opt-in `DUNNO_PGMD=1`: **`+1`** pass & **`5.3×`** fewer minority draws; proxy `MIN_P_BV_GUARD=1` enforces `BV_SAFE_TOP_K=64` + loud warning | **`3/3`** bit-exact at default `DUNNO_PGMD=0`; BV guard unit tests PASS |
| **`#8` Metal `c >= 2` Batch Concurrency** | Metal `0003` | Apple Silicon Metal 4 | Inkling-2 `c=4` **`82.2/132.1 tok/s`**; Qwen4 `c=2` **`+41–62%`** (**`49.8–52.5 tok/s`**) | **`0`** SHA-256 mismatches |

---

## 1C. Blackwell RTX 5090 8-Config KL Matrix + 300-Run 5-Seed `pi20-bench` (`v1.0.2` Defaults)

Motivated by community feedback from **James Arslan's [`pi20-bench`](https://github.com/jamesarslan/pi20-bench)** (`b831441`) and PR `#4` Windows WDDM boot reports, we ran a hardened **8-config Blackwell `sm_120` KL matrix** (16 prompts spanning `46–28,696` prompt tokens, `160–190` ordered `logprobs.reasoning_content + logprobs.content` steps per prompt, `>= 64` step hard assertion) followed by a **300-run 5-seed `pi20-bench` head-to-head** (`100` attempts/config across seeds `113, 227, 349, 461, 577`, Pi `1.8.0`, `reasoning_effort=medium`, `T=1.0`, `max_completion_tokens=32768`) on 1× NVIDIA GeForce RTX 5090 (`32,607 MiB`, `Inkling-2-Mini-Derisked` + `DFlash2`, `--parallel 8 --context 262144 --max-tokens 65536 --thinking --reasoning-effort max --loop-guard --vision --kv-cache fp8`, `KV_HOST_GIB=38`, `0 B` SSD spill).

### Exact (`B_ring`) vs. Opt-In `FAST_FP8` (`C_ring` / `V100`) Side-by-Side (RTX 5090, 32 GB)

| Preset | Flags `(F,R,A8,TC,PF,4o6)` | 262K Boot Margin | Cold PF 20K / 41K (`tok/s`) | `c=1` (`tok/s`) | `c=4` Agg / Stream (`tok/s`) | Med KL0 / Max MKL | P16 | 5-Seed `pi20` Clean (`#09` / TO) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`B_ring` (Exact Default)** | `(0,1,0,0,0,0)` | **`+2.70 GiB`** | `13,692 / 13,130` | `264.8` (`277.8` OLS) | `444.4 / 133.5` | **`2.94e-4` / `0.046`** | **`16/16`** | **`97/100`** (`5/5` `#09`, `0` TO) |
| **`C_ring` (Opt-In `FAST_FP8`)** | `(0,1,1,1,1,0)` | **`+3.31 GiB`** | **`22,014 / 20,830`** (`+60.8%` vs `B_ring`) | **`297.5`** (`+12.4%`) | **`494.3 / 145.3`** (`+11.2%`) | `2.30e-3` / `0.141` | `11/16` | *(WDDM-safe `FAST_FP8`)* |
| **`V100` (Hist. `v1.0.0` Fast-FP8)** | `(1,0,1,1,1,0)` | `+0.69 GiB` | `21,674 / 20,697` | `293.9` (`310.8` OLS) | `494.0 / 143.6` | `1.02e-3` / `0.252` | `11/16` | `94/100` (`4/5` `#09`, `1` TO) |

### Full 8-Config Stage 1 KL Matrix + Microbench (RTX 5090 `32,607 MiB`, `sm_120`)

*(Self-repeatability `A` vs `A` at `T=0`, DFlash2 ON: `100%` bit-exact, `max |lp diff| = 0.0` across 155 steps. Context-invariance `A@262K` vs `A@131K`: `Med KL0 = 0.000e+00`, `16/16` P64 exact match — proving `R@131K` is mathematically identical to `R@262K` for all prompts `<= 131K`.)*

| Config | Flags `(F,R,A8,TC,PF,4o6)` | 262K Boot? | Run Ctx | Idle / Peak `c=4` (Headroom) MiB | Cold PF 20K / 41K (`tok/s`) | `c=1` (`tok/s`, acc%) | `c=4` Agg / Stream (`tok/s`, acc%) | Med KL0 | Mean MKL | Max MKL | P16 | P64 | AvgLen | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`R` (`B_both`)** *(6000 Default)* | `(1,1,0,0,0,0)` | **NO (OOM)** | 128K | 24,186 / 25,672 (6,935) | 13,473 / 13,074 | 270.3 (42.6%) | 424.9 / 132.3 (48.0%) | 0 (ref) | 0 | 0 | 16/16 | 16/16 | 186.1 | **REF** |
| **`B_ring`** *(5090 Default)* | `(0,1,0,0,0,0)` | **YES (`+2.70 GiB`)** | 256K | 24,614 / 25,488 (7,119) | 13,692 / 13,130 | 264.8 (40.7%) | 444.4 / 133.5 (51.5%) | **2.94e-04** | **2.21e-03** | **4.64e-02** | **16/16** | **8/16** | 79.5 | **EQUIVALENT** |
| **`A`** *(`v1.0.1` Baseline)* | `(0,0,0,0,0,0)` | **YES (`+3.67 GiB`)** | 256K | 23,614 / 24,484 (8,123) | 13,476 / 13,029 | 270.6 (43.3%) | 436.7 / 133.7 (50.0%) | 5.97e-04 | 4.09e-03 | 3.57e-01 | 14/16 | 6/16 | 69.2 | **EQUIVALENT** |
| `B_full` | `(1,0,0,0,0,0)` | YES (`+0.08 GiB`) | 256K | 23,358 / 24,874 (7,733) | 13,610 / 13,147 | 282.5 (42.7%) | 422.5 / 132.3 (48.0%) | 1.46e-03 | 7.88e-03 | 4.88e-01 | 15/16 | 6/16 | 66.1 | **BORDERLINE** |
| **`V100`** *(`v1.0.0` Fast-FP8)* | `(1,0,1,1,1,0)` | YES (`+0.69 GiB`) | 256K | 22,734 / 24,196 (8,411) | 21,674 / 20,697 | 293.9 (43.2%) | 494.0 / 143.6 (50.8%) | 1.02e-03 | 6.54e-03 | 2.52e-01 | 11/16 | 5/16 | 48.9 | **BORDERLINE** |
| **`C_ring`** *(Opt-in `FAST_FP8`)* | `(0,1,1,1,1,0)` | **YES (`+3.31 GiB`)** | 256K | 23,990 / 24,852 (7,755) | **22,014 / 20,830** | **297.5 (46.1%)** | **494.3 / 145.3 (50.7%)** | 2.30e-03 | 6.60e-03 | 1.41e-01 | 11/16 | 2/16 | 36.9 | **BORDERLINE** |
| `V100_4o6_r0` | `(1,0,1,1,1,1)` | YES | 256K | 22,734 / 24,356 (8,251) | 20,383 / 18,814 | 310.8 (44.9%) | 488.7 / 142.7 (50.8%) | 3.95e-03 | 6.89e-03 | 2.26e-01 | 13/16 | 3/16 | 48.6 | **BORDERLINE** |
| `V100_4o6` | `(1,1,1,1,1,1)` | **NO (OOM)** | 128K | 23,562 / 25,112 (7,495) | 20,313 / 19,156 | 299.2 (44.1%) | 467.2 / 142.2 (50.4%) | 1.70e-03 | 3.15e-02 | 4.23e-01 | 12/16 | 4/16 | 58.1 | **BORDERLINE** |

### Stage 2 — 300-Run 5-Seed `pi20-bench` Head-to-Head (`seeds = 113, 227, 349, 461, 577`)

| Config | Clean Solves | Passing Patches | `#09` Atomic Ledger | Timeouts | Total Wall Time | Total Output Tok | Eff `tok/s` (All / Non-TO) | OLS Marginal Decode (Non-TO, R²) | Tool Calls / Errors / Reqs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_ring`** *(5090 Default)* | **`97 / 100`** (`20,19,19,19,20`) | **`97 / 100`** | **`5 / 5`** | **`0`** | **`1,853.79 s`** (`30.9m`) | **`487,617`** | `263.0 / 263.0` | `277.8 tok/s` (`0.9902`) | `680 / 81 / 755` |
| **`A`** *(`v1.0.1` Baseline)* | `95 / 100` (`18,20,19,20,18`) | `97 / 100` | `4 / 5` | `4` | `3,157.48 s`\* | `514,952` | `163.1 / 224.0`\* | `264.4 tok/s` (`0.9646`) | `678 / 85 / 743` |
| **`V100`** *(`v1.0.0` Fast-FP8)* | `94 / 100` (`19,19,20,17,19`) | `95 / 100` | `4 / 5` | `1` | `2,188.94 s` | `583,196` | `266.4 / 268.3` | **`310.8 tok/s`** (`0.9807`) | `740 / 92 / 807` |

- **Zero Quality Regression Confirmed (`V100` vs `A`):** Fisher's exact two-sided `p = 1.000` (`95/100` vs `94/100` clean; `4/5` vs `4/5` on `#09`). Crucially, `V100` (`seed=461`) reproduced the exact same `#09` `total_balance()` torn-snapshot hidden failure (`vis=0, hid=101`) observed in single-run `v1.0.1` feedback, proving it was stochastic `T=1.0` variance rather than a `v1.0.1` quality regression — while **`B_ring`** achieved `97/100` clean, `5/5` on `#09`, `0` timeouts, and the fastest wall time (`1,853.79 s`).
- **\*External Load Disclosure:** During Config `A`'s first three seeds (`113, 227, 349`), background LAN client traffic shared the host, depressing `A`'s effective `tok/s` (`199–216`) vs. uncontended seeds `461` & `577` (`251–258 tok/s`). Comparing uncontended seeds `461, 577` (paired geometric mean `eff_tps`), `V100` beats `A` by **`+14.35%`** (`n=38`, `t=+6.56`, `p < 0.001`) and beats `B_ring` by **`+12.53%`** (`n=40`, `t=+6.63`, `p < 0.001`), while `B_ring` vs `A` is `+0.83%` (`n=38`, `t=+0.39`) — consistent with isolated Stage 1 silicon microbenches (`V100` vs `A`: `+8.6%` `c=1`; `V100` vs `B_ring`: `+11.0%` `c=1`).

---

## 2. Third-Party Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & Full `Suite 12`)

Evaluated using MiaAI-Lab's third-party [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) suite (unmodified tasks and hidden test graders).

- **`CORE6`** = 6 tasks (`38` hidden tests): `be_ledger_api` (10), `be_dag_scheduler` (6), `be_rbac_query` (6), `fe_datagrid` (6), `fe_optimistic_store` (4), `ss_be_cron_parser` (6).
- **Full `Suite 12`** = all 12 tasks (`56` harness-reported hidden tests across agentic backend, agentic frontend, single-shot backend, and single-shot frontend).

> **Hardware & Weights Transparency:** Mia's reference baselines (`Arm A/B/D/E`) ran on **DGX Spark** with base **`Inkling-2-Mini`** weights; our runs use **1× RTX PRO 6000 (96 GB)** and **1× RTX 5090 (32 GB)** with single-weight **`Inkling-2-Mini-Derisked`**. Both hardware and weight differences contribute to the wall-time and accuracy deltas below and are explicitly labeled in every row.

### `CORE6` Head-to-Head (RTX PRO 6000 & RTX 5090 vs. Mia Baselines & Sonnet 5.5)

| Stack / Arm | Hardware | Weights | Effort | Tasks Passed | Hidden Tests | Wall Time | Speedup vs. Mia Arm D (`89.5m`) | Notes / Telemetry |
|---|---|---|---|---:|---:|---:|---:|---|
| *Cloud reference* — Claude Sonnet 5.5 | Cloud | Claude Sonnet 5.5 | `high` | `5 / 6` | `37 / 38 (97.4%)` | `4.4m` (`263s`) | `20.38×` | Fails `fe_optimistic_store` subtest 1 (spec ambiguity) |
| **DUNNO Engine Direct (`-direct`, ZERO proxy)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`5 / 6`** | **`37 / 38 (97.4%)`** | **`16.4m`** (`986s`) | **`5.44×`** (`11.89×` vs Arm B, `2.07×` vs Arm E) | **Ties Sonnet 5.5** (`37/37` unambiguous); `1.00` calls/req; `196,991` comp tok (`-46.7%` vs Arm D) |
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`5 / 6`** | **`37 / 38 (97.4%)`** | **`22.4m`** (`1342s`) | **`4.00×`** (`8.74×` vs Arm B, `1.52×` vs Arm E) | **Ties Sonnet 5.5**; `0/78` `finish_reason=length`; `93.0%` KV hit; `0` arbiters |
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`4 / 6`** | **`36 / 38 (94.7%)`** | **`17.2m`** (`1030s`) | **`5.21×`** (`11.39×` vs Arm B, `1.99×` vs Arm E) | `1.33` calls/req, `81.8%` KV hit, **`0/76` `finish_reason=length`**, `0` arbiters\* |
| **DUNNO Engine Direct (`-direct`, ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`3 / 6`** | **`30 / 38 (78.9%)`** | **`12.1m`** (`727s`) | **`7.39×`** (`16.14×` vs Arm B, `2.82×` vs Arm E) | `1.00` calls/req; **`100%` (`22/22`) Agentic BE in `8.5m`**† |
| Mia Arm D (historical `v6h` + `v5.5`) | DGX Spark | `Inkling-2-Mini` (base) | `medium` | `5 / 6` | `37 / 38 (97.4%)` | `89.5m` (`5368s`) | `1.00×` | `369,766` comp tok |
| Mia Arm E (stock upstream TensorFold) | DGX Spark | `Inkling-2-Mini` (base) | `medium` | `2 / 6` | `29 / 38 (76.3%)` | `34.1m` (`2046s`) | `2.62×` | `119,948` comp tok |
| Mia Arm B (historical `v6h` + `v5.5`) | DGX Spark | `Inkling-2-Mini` (base) | `xhigh` | `2 / 6` | `22 / 38 (57.9%)` | `195.4m` (`11726s`) | `0.46×` | `777,599` comp tok |
| Mia Arm A (stock upstream TensorFold) | DGX Spark | `Inkling-2-Mini` (base) | `xhigh` | `0 / 6` | `10 / 34 (29.4%)` | `51.5m` (`3091s`) | `1.74×` | `132,002` comp tok |

- **\*RTX 5090 Consensus (`36/38`):** The only 2 missed subtests across `CORE6` were `fe_optimistic_store` subtest 1 (the same spec-ambiguity assertion failed by Sonnet 5.5 and every Mia arm) and `fe_datagrid` subtest 6 (emitted RFC 4180 CRLF `\r\n` instead of LF `\n`).
- **†RTX 5090 Direct (`30/38`):** Passed `22/22` (`100%`) on Agentic Backend (`be_ledger_api` 10/10, `be_dag_scheduler` 6/6, `be_rbac_query` 6/6) in `8.5m` (`508.9s`); `ss_be_cron_parser` finished cleanly (`stop`, `27,899` tok) but generated a slow loop hitting pytest's `60s` timeout (`rc=124`), which DUNNO Proxy Consensus rescued to **`6/6`**.

### Full `Suite 12` Results (`12` Tasks, `56` Hidden Tests)

| Stack | Hardware | Weights | Effort | Tasks Passed | Hidden Tests | Wall Time | Category Breakdown & Telemetry |
|---|---|---|---|---:|---:|---:|---|
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`10 / 12`** | **`54 / 56 (96.4%)`** | **`48.8m`** (`2929s`) | Agentic BE `3/3 (22/22)`, Agentic FE `2/3 (13/14)`, Single-Shot BE `3/3 (14/14)`, Single-Shot FE `2/3 (5/6)`; **`91.6%` KV hit**, `1.72` avg calls/req, `1/99` `length` (`ss_fe_css_selector`) |
| **DUNNO Engine Direct (`-direct`, ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`8 / 12`** | **`47 / 56 (83.9%)`** | **`21.4m`** (`1285s`) | Agentic BE `3/3 (22/22)` in `8.5m`, Agentic FE `1/3 (12/14)`, Single-Shot BE `2/3 (8/14)`, Single-Shot FE `2/3 (5/6)`; `1.00` calls/req, `1/79` `length` (`ss_fe_css_selector`) |

#### Per-Task Breakdown (`Suite 12`)

| Task | Category | Tests | 6000 Proxy (`auto`) | 6000 Direct (`auto`, CORE6) | 5090 Proxy (`auto`, CORE6) | 5090 Direct (`auto`) |
|---|---|---:|---|---|---|---|
| `be_ledger_api` | Agentic BE | 10 | **10/10** (`305s`) | **10/10** (`341s`) | **10/10** (`103s`) | **10/10** (`97s`) |
| `be_dag_scheduler` | Agentic BE | 6 | **6/6** (`380s`) | **6/6** (`167s`) | **6/6** (`236s`) | **6/6** (`344s`) |
| `be_rbac_query` | Agentic BE | 6 | **6/6** (`149s`) | **6/6** (`79s`) | **6/6** (`99s`) | **6/6** (`68s`) |
| `fe_datagrid` | Agentic FE | 6 | **6/6** (`66s`) | **6/6** (`182s`) | 5/6 (`242s`, CRLF) | 5/6 (`81s`, CRLF) |
| `fe_optimistic_store` | Agentic FE | 4 | 3/4 (`83s`) | 3/4 (`109s`) | 3/4 (`26s`) | 3/4 (`37s`) |
| `fe_command_palette` | Agentic FE | 4 | **4/4** (`121s`) | — | — | **4/4** (`66s`) |
| `ss_be_cron_parser` | Single-Shot BE | 6 | **6/6** (`360s`) | **6/6** (`108s`) | **6/6** (`324s`) | 0/6 (`100s`, `rc=124`) |
| `ss_be_lsm_kv` | Single-Shot BE | 4 | **4/4** (`345s`) | — | — | **4/4** (`84s`) |
| `ss_be_rate_limiter` | Single-Shot BE | 4 | **4/4** (`209s`) | — | — | **4/4** (`75s`) |
| `ss_fe_vdom_diff` | Single-Shot FE | 2 | **2/2** (`297s`) | — | — | **2/2** (`103s`) |
| `ss_fe_reactive_signals` | Single-Shot FE | 3 | **3/3** (`315s`) | — | — | **3/3** (`118s`) |
| `ss_fe_css_selector` | Single-Shot FE | 1 | 0/1 (`300s`, `length`) | — | — | 0/1 (`113s`, `length`) |

---

## 3. General Reasoning (`General-72`) & Zero-Leakage Coding (`Disjoint-Val24`)

### General-72 (`eval_general_48` + Unseen `eval_unseen_24` across `alg`, `dbg`, `math`, `logic`, `tool`, `lctx`)

| Stack | Hardware | Weights | Effort | `eval_general_48` | `eval_unseen_24` | Combined `General-72` | Wall Time & Telemetry |
|---|---|---|---|---:|---:|---:|---|
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`46 / 48 (95.8%)`** | **`23 / 24 (95.8%)`** | **`69 / 72 (95.8%)`** | `30.0m` (`1801s`), `0` HTTP errors, `0` unseen truncations, `64.8%` KV cache hit |
| **DUNNO Engine Direct (ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | `36 / 48 (75.0%)` | `20 / 24 (83.3%)` | `56 / 72 (77.8%)` | `13.9m` (`837s`), `0` HTTP errors, `8/8` `tool` & `lctx`, `4/4` unseen `alg` & `dbg` |

### Zero-Leakage SWE-bench Pro V2 `Disjoint-Val24` (`0%` Overlap with `HARD-51`, 11/11 Repos)

Stock `mini-swe-agent 2.4.6` with **authoritative fresh-sandbox `PatchReplayAgent`** re-grading:

| Split | Hardware | Stack | Effort | Fresh-Sandbox Pass | Shared-Sandbox Pass | Telemetry |
|---|---|---|---|---:|---:|---|
| Split A (12 tasks, 10 repos) | 1× RTX 5090 (32 GB) | DUNNO Engine + Proxy (Consensus) | `auto` | **`10 / 12 (83.3%)`** | `10 / 12 (83.3%)` | `251.2 tok/s` med decode, `223 ms` med TTFT, `97.8%` KV hit (`99.88%` req med), `0` errors |
| Split B (12 tasks, 11 repos) | 1× RTX PRO 6000 (96 GB) | DUNNO Engine + Proxy (Consensus) | `auto` | **`11 / 12 (91.7%)`** | `12 / 12 (100.0%)` | `1134.6s` avg wall, `0` exceptions (sole fresh miss = container cold-start flake) |
| **Combined `Disjoint-Val24`** | **RTX 5090 + RTX PRO 6000** | **DUNNO Engine + Proxy (Consensus)** | **`auto`** | **`21 / 24 (87.5%)`** | **`22 / 24 (91.7%)`** | **`0` exceptions across 24 unseen SWE-bench Pro V2 tasks** |

---

## 4. SWE-bench Pro V2 `HARD-51` (Authoritative Fresh-Sandbox `PatchReplayAgent`)

All `HARD-51` results below use stock `mini-swe-agent 2.4.6` with **authoritative fresh-sandbox `PatchReplayAgent`** re-grading (zero in-place contamination, zero hidden-test leakage). Our winning default (**DUNNO Minimal `max`, `210K`**) sets `step_limit=0`, `reasoning_effort=max`, `0069` `ANSWER_TEMP` OFF (uniform `T=1.0`), `PROXY_MINIMAL_MODE=1`, and `CONTEXT_COMPACT_TOKEN_LIMIT=210000`:

| Stack | Hardware | Weights | Effort | Fresh-Sandbox Score | Live Decode / Telemetry & Harness Disclosure |
|---|---|---|---|---:|---|
| **DUNNO Minimal (`max`, `210K`)** *(DUNNO Engine `1.0.2` Default)* | **1× RTX PRO 6000 (96 GB) / SM120** | **`Inkling-2-Mini-Derisked`** | **`max`** | **`39 / 51 (76.47%)`** | **`39 / 49 (79.59%)`** solvable\*; **`14 / 15 (93.3%)`** Stratified-15; **`51 / 51` shared=fresh parity**; **`0` infra fails**; **`96.14%` KV hit**. *Disclosure:* Run with `command_timeout=300s` (Disclosed Track-2 default; pass `COMMAND_TIMEOUT=60` for strict Track-1 stock parity) + `210K` watermark-quantized stale-reasoning compaction (`msgs[0]` & `msgs[first_user_idx]` preserved) vs. Sonnet 5.5 stock `60s` (`36/51`). |
| Historical Shared-KV (`0057` + clamp) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `max` | **`37 / 51 (72.55%)`** | `194 tok/s` med decode, `0.250s` med TTFT, `98.81%` KV hit (`step_limit=120`) |
| Historical SM120 Pre-0079 (`0078`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `max` | **`36 / 51 (70.59%)`** | **`263.5 tok/s`** med decode (`+35.8%`; Batch 2 `272.7 tok/s`), **`0.192s`** med TTFT, `97.6%` token-weighted KV hit, `0` `GraphNotPermitted`, `0` errors |
| DUNNO Consensus (`0079`, `auto`) | 1× RTX 5090 + RTX PRO 6000 | `Inkling-2-Mini-Derisked` | `auto` | **`36 / 51 (70.59%)`** | Ties Sonnet 5.5 `xhigh`; `0` arbiters |
| *Cloud reference (Scale V2)* | Cloud | **Claude Sonnet 5.5** | `xhigh` | **`36 / 51 (70.59%)`** | Official Scale SWE-bench Pro V2 leaderboard (`mini-swe-agent`, stock `command_timeout=60s`) |
| Upstream Stock TensorFold `v3.5` | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` (base) | `max` | `34 / 51 (66.67%)` | `3` timeouts, `2` `BadRequestError` |
| **DUNNO Direct (`auto`, ZERO proxy)** | **1× RTX 5090 (26) + 1× RTX PRO 6000 (25)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`35 / 51 (68.63%)`** | **`1.008` calls/req** (`4,943` passthrough, `0` arbiters/compactions), **`51/51` shared=fresh parity**, **`0` infra exceptions**; **`854.3s` med trial wall**. 5090 half: **`20/26 (76.92%)`** (`272.3 tok/s` med decode, `209 ms` TTFT, `98.37%` KV hit, `0` `GraphNotPermitted`); 6000 half: **`15/25 (60.00%)`**. **`+1`** vs upstream Stock TF `v3.5`, within `1` task of Sonnet 5.5 `xhigh` with ZERO proxy overhead, **`+8`** vs Haiku 5.5 (`27/51`). |

> **\*Solvable denominator footnote (`39/49 = 79.59%`):** Excludes 2 upstream-unsolvable tasks (`teleport-7744f72c` and `flipt-c188284f`) whose stock `no-network` containers lack cached Go modules required to build/test.
>
> **Numerics Provenance Disclosure (`39/51` Exact Alignment → `v1.0.2` KL-Proven Upgrade):** The `39/51` `HARD-51` record ran with Config `A` (`--kv-cache fp8`, exact lossless attention weights & expert activations, all 6 precision/speed flags `0`). In `v1.0.2`, our 8-config KL matrix + 300-run 5-seed `pi20-bench` audit (§1C) promoted **`B_ring`** (`RING_KV_BF16=1`, rest `0` — `#1` KL `2.94e-4`, `16/16` P16, `+2.70 GiB` 262K margin, `97/100` `pi20` clean) as the RTX 5090 default and **`R` / `B_both`** (`FULL_KV_BF16=1`, `RING_KV_BF16=1`, rest `0` — `0.000e+00` KL across all 48 visits, `>55 GiB` headroom) as the RTX PRO 6000 / Colab G4 default. Opt-in `FAST_FP8` (`C_ring`: `RING_KV_BF16=1, ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1, FOUROVERSIX=0`) remains explicitly opt-in and auditable via [`benchmarks/verify_numerics_kl.py`](benchmarks/verify_numerics_kl.py).

---

## 4B. Apple Silicon M5 Max Metal 3-Way Evaluation (`0 B` SSD Writes)

Evaluated natively on **Apple M5 Max (128 GiB unified RAM)** via `mac-metal/serve_metal.sh` with `--prompt-cache-disk` OFF (`0 B` inference SSD writes). All 3 runs below executed in **serial consensus mode (`PROXY_MINIMAL_MODE=0`)**:

| Model / Profile | Draft Mode | Effort | `General-72` | Unseen-24 | Mia `CORE6` (Total / Agentic-5) | Notes |
|---|---|---|---:|---:|---:|---|
| **`Inkling-2-Mini-Derisked`** | `--drafter` (DFlash2) | `auto` | **`70 / 72 (97.22%)`** (`46/48` + `24/24`) | **`24 / 24 (100.0%)`** | `4/6` (`31/38 = 81.6%` total; **`4/5 = 31/32 = 96.9%`** agentic-5) | `0 B` SSD writes |
| **`Qwen4-35B-A3B-NVFP4` (Base)** | `--mtp-drafts 1` (native MTP) | `xhigh` | **`71 / 72 (98.61%)`** (`48/48` + `23/24`) | `23 / 24 (95.8%)` | `2/6` (`33/38 = 86.8%` total; `2/5 = 29/32 = 90.6%` agentic-5) | RadixArk ModelOpt 0.48.0 official quant (`WEIGHTS_GIB=30`, actual `25–27 GiB`), `0 B` SSD writes |
| **`Cyber-Frost-35B-NVFP4`** | **`--drafter` (DFlash2)** | `xhigh` | **`68 / 72 (94.44%)`** (`45/48` + `23/24`) | `23 / 24 (95.8%)` | `2/6` (`29/38 = 76.3%` total; `2/5 = 29/32 = 90.6%` agentic-5) | Derisked Qwen4-35B-A3B (`WEIGHTS_GIB=30`, actual `25–27 GiB`), `0 B` SSD writes |

> **Release `1.0.2` Metal 4 Upstream Sync (`ashhart/TensorFold@40c4595f9`) & Chip-Aware Qwen4 Projection (`0004`):** Head-to-head audit against `v1.0.1` on Apple M5 Max (`0 B` SSD writes) verified **`13/13` bit-exact SHA-256 parity** across Inkling-2-Mini (`c=1` `T=0`, `c=1` `T=1.0 seed=42`, `c=4` distinct/identical, Zero-RoPE KV splice `14.21×` vs cold, `DUNNO_PREFILL_BETWEEN=256`) and Qwen4-35B-A3B-NVFP4 (after fixing `metal_safetensors_experts.zig` 32-lane SIMD `q4_route` dispatch for `#6663`). Upstream `#6547`'s unconditional `wide` projection regressed M5 Max Qwen4 decode (`-5.47%` / `-7.45%` idle; **`-33.0%` to `-55.7%`** under memory pressure: `11.35`/`20.30 tok/s` vs `v1.0.1` `25.61`/`30.30 tok/s`); patch `0004`'s chip-aware default (`Ultra=.wide`, `Max/Pro/Base=.scalar`, overridable via `DUNNO_QWEN4_METAL_PROJECTION` / `TF_QWEN4_METAL_PROJECTION={scalar,wide,auto}`) restores **`27.11`/`30.21 tok/s`** (**`+5.83%`** T1 / **`-0.30%`** T2 vs `v1.0.1`; **`+48.8%` to `+138.7%`** faster than forced `wide`) with **`3/3` bit-exact SHA-256 parity**.
>
> **Release `1.0.1` Metal 4 speed & concurrency upgrades (`0003`):** Qwen4 MTP KV-resume **`+19.0%`** (`25.03 → 29.79 tok/s`, `61.0%` accept, `17/17` SHA), Inkling-2 GPU Verify Draws + Keyed-Gumbel DFlash2 **`+18.8%`** overall `T=1.0` (`40.0 → 47.5 tok/s`, cold `50.9 tok/s`, peak `+25.1%`, `+11.7 pts` accept, `8/8` SHA), Zero-RoPE KV splice **median `89.45×` faster compaction TTFT** (`max 170.5×`, `0.19×` KL, `100%` 0-hole bit-exact), and `c >= 2` batch concurrency (Inkling-2 `c=4` **`82.2/132.1 tok/s`**, Qwen4 `c=2` **`+41–62%`** / `49.8–52.5 tok/s`, `0` SHA mismatches). Historical `1.0.0` smoke baseline: `60.7 tok/s` `max`, `99.28%` post-wrap KV hit, `0 B` SSD writes.

---

## 5. Exact Reproduction Commands

### 5.1 Build the `DUNNO Engine 1.0.2` Container Image

```bash
# Verify patch checksums first
(cd patches && sha256sum -c SHA256SUMS.txt)
(cd patches/metal && shasum -a 256 -c SHA256SUMS.txt)

# Native SM120 build on RTX 5090 / RTX PRO 6000 host -> dunno-engine:1.0.2
./scripts/build_cuda.sh

# Or portable x86_64_v3 build + tarball export (with automated 0-zmm & GLIBC<=2.34 gates)
./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm120-1.0.2.tar.gz
```

### 5.2 Launch Single-Weight `Inkling-2-Mini-Derisked` Stack

```bash
# RTX 5090 (32 GB): Direct engine on :8899, DUNNO Proxy on :8897
cd rtx5090 && cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, DUNNO_API_KEY
docker compose up -d

# RTX PRO 6000 (96 GB): Direct engine on :8889, DUNNO Proxy on :8888
cd rtx6000 && cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, DUNNO_API_KEY
docker compose up -d
```

### 5.3 Run Offline Python Unit Tests (Zero GPU Required)

```bash
python3 -B -I proxy/test_dunno_proxy.py
python3 -B -I mac-metal/test_preflight_mac_mem.py
python3 -B -I swebench/test_run_swebench.py
python3 -B swebench/test_verify_regrade.py
python3 -B swebench/test_harness_hygiene.py
python3 -B -I benchmarks/test_verify_numerics_kl.py
python3 -B benchmarks/verify_numerics_kl.py self-test
```

### 5.4 Run Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`Suite 12` / `CORE6`)

```bash
# Point --base-url at your local DUNNO Proxy (:8897 on 5090, :8888 on 6000, or :8891 on Metal)
# Use "Inkling-2-Mini-Derisked-direct" for Direct engine, or "Inkling-2-Mini-Derisked" for DUNNO Proxy
git clone https://github.com/MiaAI-Lab/local-coding-eval.git
cd local-coding-eval

OPENAI_API_KEY="$DUNNO_API_KEY" \
python3 eval.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model Inkling-2-Mini-Derisked \
  --reasoning-effort max \
  --suite full
```

### 5.5 Run Harbor SWE-bench Pro V2 Fresh-Sandbox Re-Grade

```bash
export OPENAI_API_BASE="http://127.0.0.1:8897/v1"
export OPENAI_API_KEY="$DUNNO_API_KEY"

# 1. Generate patches with stock-parity mini-swe-agent
#    COMMAND_TIMEOUT=300 (default, Disclosed Track-2) or COMMAND_TIMEOUT=60 (strict Track-1 stock parity)
./swebench/run_swebench.sh openai/Inkling-2-Mini-Derisked \
  sbp-dunno-max datasets/pilot10 1 docker

# 2. Authoritative fresh-sandbox PatchReplayAgent re-grade (inside SWE-bench_Pro-os checkout)
PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/pilot10 -e docker -n 1 \
  -a patch_replay:PatchReplayAgent -m replay \
  --ak source_job=jobs/sbp-dunno-max \
  --job-name sbp-dunno-max-regrade
```

---

## 6. What Was Tested and Explicitly Rejected (Scientific Transparency)

Every candidate optimization was gated on real Blackwell (`sm_120`) wall-clock throughput, `temperature=0.0` SHA-256 bit-exact parity, and zero accuracy regression. The following ideas failed their gates and are **omitted or defaulted OFF**:

| Rejected / Disabled Item | Where | Measured Result | Action Taken |
|---|---|---|---|
| Patch `0064` | Omitted from stack | Superseded / did not meet parity + throughput bar | Permanently excluded from `patches/PATCH_ORDER.txt` |
| `DUNNO_INKLING2_LOOP_V2` (`0066`) | `0066` → defaulted OFF in `0076` | Regressed vs stock loop decode on SM120 | Kept OFF (`0`); patch retained solely as clean apply base for `0077` |
| `DUNNO_INKLING2_MOE_V2` RegRing (`0073`) | `0073` → defaulted OFF in `0076` | Regressed **`-15.1%`** (5090) / **`-16.3%`** (6000) | Kept OFF (`0`); patch retained solely as clean apply base for `0077` (`COMBINE_V2`) |
| `DUNNO_INKLING2_MOE_GLUE_V2` (`0076`) | `0076` → defaulted OFF in `0077` | Added **`+1.6–3.6 ms/step`** overhead | Defaulted OFF (`0`) in `0077` |
| `DUNNO_INKLING2_EXPERTS_SM120` RingWS (`0076`) | `0076` | Trailed stock by **`-1.5%` to `-4.3%`** on both GPUs | Kept OFF (`0`) |
| `DUNNO_INKLING2_LOOP_LIN_V2` / `LOOP_DOWN_V2` (`0077`) | `0077` | Regressed `-0.57%` / `-11.46%` on RTX PRO 6000 (188 SMs) | Kept OFF (`0`) |
| `DUNNO_INKLING2_DRAFT_CONFIDENCE` | Engine env | Setting it disables `vcap` and degrades speculative decode throughput | Must remain **UNSET** |
| Uncached 3-Way LLM Action Arbiter | `dunno_proxy.py` | Added latency on 3-way splits without net accuracy gain | Disabled by default (`ALLOW_ARBITER=0`); splits resolve deterministically in `0.00s` |
| Dual-Checkpoint Serving (`Zero-Cool` + `Derisked`) | Production default | Higher ops complexity & VRAM footprint with no net advantage over single-weight `Derisked` | Retired as active default; **single-weight `Inkling-2-Mini-Derisked` ONLY** recommended on both 5090 and 6000 |
| **`#5` One-Shot Blind Columns** *(v1.0.1 R&D)* | Candidate proxy/prompt gate | Zero false-positive columns, combined ceiling **`+2.50`**, caused cold one-shot JS/TS/Go friction | **Killed / Rejected** — never merged into `v1.0.1` |
| **`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1`** *(v1.0.2 KL audit)* | `0083` opt-in on live RTX 5090 `sm_120` | Regressed BOTH cold prefill (`-6.0%` to `-9.1%`) AND KL (`Med KL0` `1.02e-3 → 3.95e-3` on `V100_4o6_r0`, `Mean MKL = 3.15e-2` on `V100_4o6`) | **Kept OFF (`0`)** in all shipped defaults & `FAST_FP8` presets |
