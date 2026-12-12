# Credits & Upstream Attribution

**DUNNO** (**Deep Unified Neural Network Optimizer**) is proudly built upon and forks **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** and the TensorFold contributors, alongside **[Mia (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)**'s Blackwell (`sm_120`) patch foundation and a remarkable open-source ecosystem of kernel engineers, model creators, benchmark maintainers, and researchers.

DUNNO's own engine patches (`0054`–`0085`, excluding omitted `0064`), Apple Silicon Metal extensions (`0001`–`0004`), OpenAI-compatible DUNNO Proxy (`proxy/dunno_proxy.py`), Docker/Compose & Metal launch stacks, Colab controller, benchmark suites, and documentation are released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for complete third-party legal notices.

---

## 1. Foundational Upstream Projects & Authors

- **[TensorFold](https://github.com/ashhart/TensorFold)** — created by **Ash Hart** ([GitHub `@ashhart`](https://github.com/ashhart) · [X `@ashxhart`](https://x.com/ashxhart)) and the TensorFold contributors (Apache-2.0; pre-`0.6.0` retains MIT). The Zig/CUDA/Metal inference engine, lane scheduler, drafter interface, and model family architecture at the core of DUNNO:
  - **CUDA SM120 Fork Base:** **[Jürgen Schmied (`@jschmied`)](https://github.com/jschmied)** — `jschmied/TensorFold` PR [#4441](https://github.com/ashhart/TensorFold/pull/4441) ("C4" Inkling-2-Mini CUDA engine, pinned commit `dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568`, TensorFold `1.3.2`), plus Mini attention shapes (#4364), NVFP4/MXFP8 core experts (#4365), and lead-branch serving fixes (#4640).
  - **Apple Silicon Metal Fork Base:** `ashhart/TensorFold` commit `40c4595f9ee24e8da9daaad814eddf4c75c4ae85` (upgraded in `v1.0.2` from `ee3be612b94dc719e30a7c5faacfc18cd97d3955`), built with core Metal & Qwen4/Inkling contributors including **BlivionIaG** ([`BlivionIaG`](https://github.com/BlivionIaG)), **Seth For Privacy** ([`sethforprivacy`](https://github.com/sethforprivacy)), **Kevin Gilbertson** ([`gilby`](https://github.com/gilby)), **Anders Jensen-Waud** ([`ajensenwaud`](https://github.com/ajensenwaud)), **akol1** ([`akol1`](https://github.com/akol1)), **BobClawblaw**, **Aakaash Jaju (`aakaash9`)**, **Joshua Warren (`joshuaswarren`)**, **Grant Overton**, **Nipale-ai**, and the wider TensorFold contributor roll (`docs/credits.md` preserved inside built containers).
- **[Mia (`MiaAI-Lab` / Mia's AI Lab)](https://github.com/MiaAI-Lab)** ([X `@MiaAI_lab`](https://x.com/MiaAI_lab)) — original creator of the **[Inkling-2-Mini RTX PRO 6000](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold)** (pinned ref `43aa991`, patches `0001`–`0050`, Apache-2.0) and **[DGX Spark](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)** recipes (`v1`–`v3.5`), plus the third-party **[`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval)** benchmark suite (`CORE6` & `Suite 12`).
- **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** — creators of the base **Inkling-2-Mini** looped MoE architecture & checkpoint (`17.6B` total / `5.4B` active, 262K context, ModelOpt NVFP4/MXFP8 + bundled DSpark MTP).
- **[Blackfrost AI / Blackfrost Research](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks)** ([X `@Blackfrost_SI`](https://x.com/Blackfrost_SI)) — `Inkling-2-Mini-Derisked`, `Zero-Cool-Mini`, `Cyber-Frost-35B` (`BF16`/`FP8`/`NVFP4`/`DFlash2`), and independent SWE-bench Pro V2 SGLang replication & SHA-256 trace verification.
- **[Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** & **[z-lab](https://github.com/z-lab/dflash)** — **DFlash** (`z-lab/dflash`, MIT) and **DFlash 2** (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0) block-diffusion speculative decoding.
- **[Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen/Qwen4-35B-A3B)** & **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — `Qwen4-35B-A3B` (`qwen4_moe`, Apache-2.0) and official ModelOpt `v0.48.0` `Qwen4-35B-A3B-NVFP4` quantization (Apache-2.0).

---

## 2. Upstream Patch, Kernel & Ecosystem Contributors

Carried through TensorFold and MiaAI-Lab's `0001`–`0050` patch series:

- **Anders Jensen-Waud ([`ajensenwaud`](https://github.com/ajensenwaud)):** Inkling-2 reasoning/text/tool-call parser (PR #4124, patch `0004`), CUDA attention/core kernels (#4125, #4126), and DSpark drafter kernels (#4128).
- **professorpalmer ([`kintsugi-method`](https://github.com/professorpalmer/kintsugi-method/)):** Stray tool-call rescue when requests supply no tools (patch `0050`).
- **SvangenStudios:** Grammar leak fix (PR #28, adapted in patch `0017`).
- **tonyd2wild ([`Inkling-2-Mini-NVFP4-DGX-Spark`](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), Apache-2.0):** NVFP4 draft-head quantization (`fp4Of`) and landing-table calibration (adapted in patch `0018`).
- **plotarmordev ([`plotarmordev`](https://github.com/plotarmordev)):** Fused prompt loop `gate_prep`, direct consumer-plane attention stores, and 8,192-row prompt chunks (patches `0028`–`0029`).
- **knapcio ([`Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark), MIT):** Hot-vocabulary bitmap (`inkling2-mini-hot-r2.json`, FR-Spec) and single-GPU speed levers (patches `0031`–`0042`).
- **Andy Shu ([`@blaesus`](https://github.com/blaesus)):** [`dsgb10`](https://github.com/blaesus/dsgb10) / [`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (MIT) lossless 12-bit `bf16x` tiled LM head weight coding (patch `0042`).
- **Basalt ([`jesdga95/basalt`](https://github.com/jesdga95/basalt)):** Blackwell `sm_120` prefill and chunking inspiration.
- **Broader Upstream Code Inspirations Preserved in TensorFold (`THIRD_PARTY_NOTICES.md`):**
  - **Apple MLX / `mlx-lm`** (MIT), **`mlx-vlm`** (Prince Canuma & Neywa-Labs, MIT), **Hugging Face `transformers` & `tokenizers`** (Apache-2.0), **vLLM** (Apache-2.0), **SGLang** (Apache-2.0), **ExLlamaV3** (MIT), **Kindling AI `exlr8`** (MIT/Apache-2.0), **`ggml` / `llama.cpp`** (MIT), **b12x RoCEnante** (Luke Alonso, Apache-2.0), **Cortheon** (Ash Hart, MIT), **TensorFold Web** (Stephane Rogeau `@Stephane-Eden`, Apache-2.0), **PyTorch** (BSD-3-Clause), **Pillow** (MIT-CMU), **`avx_mathfun.h`** (zlib), and **`mlx-omarchy`** (Joshua Warren, MIT).

---

## 3. Compiled Build, Runtime & Container Dependencies

| Component | Version / Pin | License | Role |
|---|---|---|---|
| **[Zig](https://ziglang.org)** | `0.17.0` (SHA-256 verified) | **MIT** | Build-stage compiler for engine, CUDA fatbins, and grammar bridge |
| **[xgrammar](https://github.com/mlc-ai/xgrammar)** | `v0.2.8` (`97787376faee`) | **Apache-2.0** | Compiled from source into `libtfgrammar.so` for constrained decoding |
| **[dlpack](https://github.com/dmlc/dlpack)** | Bundled via `xgrammar` | **Apache-2.0** | Tensor interface headers compiled into `libtfgrammar.so` |
| **[picojson](https://github.com/kazuho/picojson)** | Bundled via `xgrammar` | **BSD-2-Clause** | JSON parser headers compiled into `libtfgrammar.so` |
| **[libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo)** | `3.1.4.1` (`libturbojpeg.so.0*`) | **IJG / BSD-3-Clause / zlib** | Native vision JPEG decoding inside CUDA container & tarball |
| **[libwebp](https://storage.googleapis.com/downloads.webmproject.org/releases/webp/)** | `1.6.0` (`libwebpdecoder.so.3*`) | **BSD-3-Clause** | Native vision WebP decoding inside CUDA container & tarball |
| **NVIDIA CUDA Base Images** | `nvidia/cuda:13.3.1-{devel,runtime}-ubuntu24.04` | **NVIDIA SLA** | CUDA build and runtime container base |
| **Python Official Image** | `python:3.12-slim` | **PSF License** | Zero-dependency stdlib container base for `dunno_proxy.py` |

---

## 4. What DUNNO Adds (`patches/0054`–`0085`, Metal Fork & DUNNO Proxy)

- **CUDA SM120 Foundation & Optimization Stack (`patches/0054`–`0061` + 23 ordered patches `0062`, `0063`, `0065`–`0085`; omitted `0064`):**
  - Shared-KV pool (`0054`), two-stage soft thinking landing (`0055`, `0070`, `0078`), `32K` warn cap + zero-cost DFlash2 logprobs (`0056`), 2,048-token paged global KV with host RAM spill & decode-end snapshotting (`0057`), mixed BF16 full-attention KV (`0058`), async pinned DMA + hot-slot VRAM residency (`0059`), 256-entry LRU wide CUDA-graph cache + SM120 split-K scaling (`0060`), and calibrated SM120 speculative cost curves (`0061`).
  - Hybrid Suffix-Lookup + DFlash2 speculation (`0062`, `0072`), opt-in persistent NVMe KV cache with 8-thread `pread` (`0063`, `0072`), verified SM120 fused decode/prefill kernels (`0065`–`0077`: `SLIDING_V2`, `CONV_V2`, `QKV_V2`, `COMBINE_V2`, dynamic `PROMPT_ROWS`), self-healing CUDA graph cache (`0075`), native `reasoning_effort="auto"` (`0079`), Zig slice unit-test fix (`0080`), clean `0055`/`0079` KV prefix preservation + general tool-call wrap + internal chosen-token NLL (`0081`), `DUNNO` rebrand + `DUNNO_*` environment bridge (`0082`), BF16 sliding-ring KV + `fouroversix_mae` opt-ins (`0083`), answer-phase loop guard + `think_arm` fix + opt-in `DUNNO_PGMD` (`0084`), and dual-fit same-turn KV anchor pinning + `dunno_env.zig` cleanup (`0085`).
- **Apple Silicon Metal Unified Stack (`mac-metal/`, `patches/metal/0001`–`0004`):**
  - Metal `qwen4_moe` NVFP4/Block-FP8 + `inkling2` adaptive effort, suffix+DFlash2 speculation, persistent NVMe KV support (OFF by default), clean KV prefix hygiene, MTP KV-resume, GPU verify draws + keyed-Gumbel DFlash2, Zero-RoPE delete-only KV splice, `c >= 2` batch concurrency, 32-lane SIMD `q4_route` dispatch (`#6663`), chip-aware Qwen4 projection default (`Ultra=wide`, `Max/Pro/Base=scalar`), native launcher (`mac-metal/serve_metal.sh`), macOS Memory Preflight (`mac-metal/preflight_mac_mem.py`), and declarative model profiles.
- **DUNNO Proxy (`proxy/dunno_proxy.py` + 139 offline tests):**
  - 100% Python 3 stdlib multi-model & multi-platform proxy (`5090`, `6000`, `colab`, `mac-metal`) featuring DUNNO Minimal (`210K` watermark-quantized stale-reasoning compaction, `0 B` SSD writes) as default and opt-in 4-tier Quorum-2 consensus with anti-loop escape & `run_python` verification.
- **Turnkey Packaging & Verification:**
  - Single-command RTX 5090 / RTX PRO 6000 Docker Compose stacks, reproducible `scripts/build_cuda.sh` with automated `0-zmm` & `GLIBC<=2.34` portability gates, Google Colab G4 controller (`colab/dunno-colab`), and SWE-bench Pro V2 runner & fresh-sandbox re-grade verifiers (`swebench/`).

---

## 5. Models & Speculative Drafters (Downloaded Separately; Never Bundled)

| Model / Drafter | Hugging Face Repository | Author / Org | License / Terms |
|---|---|---|---|
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Thinking Machines Lab | Apache-2.0 + [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) |
| **Inkling-2-Mini-Derisked** | [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) | Blackfrost AI | Per upstream Thinking Machines release terms |
| **Zero-Cool-Mini** | [`Blackfrost-Research/Zero-Cool-Mini`](https://huggingface.co/Blackfrost-Research/Zero-Cool-Mini) | Blackfrost Research | Per upstream Thinking Machines release terms |
| **Inkling-2-Mini-DFlash2** | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | Inco AI | Apache-2.0 (follows `z-lab/dflash`, MIT) |
| **Qwen4-35B-A3B** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Qwen Team (Alibaba Cloud) | Apache-2.0 |
| **Qwen4-35B-A3B-NVFP4** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | RadixArk | Apache-2.0 |
| **Cyber-Frost-35B (`NVFP4`/`FP8`/`BF16`)** | [`Blackfrost-AI/Cyber-Frost-35B-NVFP4`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-NVFP4) | Blackfrost AI | Apache-2.0 |
| **Cyber-Frost-35B-DFlash2** | [`Blackfrost-AI/Cyber-Frost-35B-DFlash2`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2) | Blackfrost AI | Upstream HF model card terms |

---

## 6. Evaluation Harnesses & Benchmarks

- **[Scale AI `SWE-bench_Pro-os`](https://github.com/scaleapi/SWE-bench_Pro-os)** (**MIT**, Copyright © 2026 Scale AI, Inc.): Primary software engineering benchmark (`HARD-51`, `Disjoint-Val24`, `PatchReplayAgent` fresh-sandbox verifier). Our `swebench/host_mini_swe_try_finally.patch` patches its `v2/tooling/host_mini_swe.py`.
- **[Laude Institute `Harbor`](https://github.com/laude-institute/harbor)** (**Apache-2.0**): Sandboxed evaluation orchestrator.
- **[Princeton / SWE-agent `mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent)** (**MIT**, Kilian Lieret & Carlos E. Jimenez): Stock-parity agent loop.
- **[MiaAI-Lab `local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval):** Third-party `CORE6` and `Suite 12` coding benchmark (run unmodified, never vendored).
- **[James Arslan `pi20-bench`](https://github.com/jamesarslan/pi20-bench):** Multi-language agentic coding benchmark & feedback (`b831441`) that motivated the 8-config Blackwell KL matrix, the 300-run 5-seed `pi20-bench` head-to-head audit, and `v1.0.2`'s KL-proven `B_ring` exact default + `C_ring` `FAST_FP8` preset split.
- **[Blackfrost-Benchmarks](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks):** Independent SGLang replication & SHA-256 trace verification.

---

## 7. Research Papers & Algorithmic Inspirations

### Implemented in Production DUNNO Engine & Proxy
1. **DFlash:** Jian Chen, Yesheng Liang, Zhijian Liu, *"DFlash: Block Diffusion for Flash Speculative Decoding"*, **ICML 2026** ([`z-lab/dflash`](https://github.com/z-lab/dflash), MIT).
2. **DFlash 2:** Inco AI, *"DFlash 2: Keep Drafting Parallel"*, August 2026 ([`inco.ai/blog/dflash2`](https://inco.ai/blog/dflash2/), Apache-2.0).
3. **Block Verification:** Sun et al., *"Block Verification Accelerates Speculative Decoding"*, **ICLR 2025** (patches `0033`, `0041`, `0081`).
4. **FR-Spec:** Zhao et al. (2025), frequency-ranked speculative vocabulary drafting (patch `0032` via `knapcio`).
5. **Prompt / Suffix-Lookup Speculative Decoding:** Hybrid n-gram suffix lookup with neural DFlash2 fallback (patches `0062`, `0072`).
6. **Looped Transformers & Block Attention Residuals:** Thinking Machines Lab's `inkling2_loop` architecture.
7. **Confidence-Weighted Consensus / DeepConf:** Logprob-weighted confidence scoring and early-stopping Quorum-2 consensus (opt-in mode in `proxy/dunno_proxy.py`).
8. **MoE Offloading & Subgraph Residency (via upstream TensorFold):** Re-implements published techniques from **EdgeMoE**, **MoE-Infinity**, **Fiddler**, and **Fate**.

### Experimental Research Inspirations (Not Active in Default Production Serving)
9. **Weight-Space Programming (WSP):** Justin Bennington, Nikki Kaelar, Spencer Lee, Mitchell Edwards, Kojin Glick, Cilvia Danks, *"Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B"*, **Concept Country**, Working Paper v1, November 2026 ([`conceptcountry/weight-space-programming`](https://github.com/conceptcountry/weight-space-programming), Apache-2.0).
10. **Representation & MoE Steering Literature:** Arditi et al. (2024, directional ablation), Lee et al. (ICLR 2025, *CAST: Conditional Activation Steering*), *SEAL* (`arXiv:2504.07986`), Fayyaz et al. (ICLR 2026, *SteerMoE* & RICE), and CodeT execution-guided verification.
