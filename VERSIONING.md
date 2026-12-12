# Versioning Policy

**DUNNO** (**Deep Unified Neural Network Optimizer**) follows **[Semantic Versioning 2.0.0](https://semver.org/)** (`MAJOR.MINOR.PATCH`), starting at **`1.0.0`** as the first unified DUNNO release across NVIDIA RTX 5090 (32 GB), NVIDIA RTX PRO 6000 Blackwell (96 GB), Google Colab G4, and Apple Silicon Metal 4.

---

## Single Source of Truth

The root [`VERSION`](./VERSION) file contains the exact release version on a single line (e.g., `1.0.2`) and is the **only** place where the release number is authoritatively defined. Every shipped artifact derives from `VERSION`:

| Artifact | Derived Format | Example (`VERSION=1.0.2`) |
|---|---|---|
| **Git release tag** | `vX.Y.Z` | `v1.0.2` |
| **CUDA Docker image** (`scripts/build_cuda.sh`, `rtx5090/`, `rtx6000/`) | `dunno-engine:X.Y.Z` | `dunno-engine:1.0.2` |
| **Portable Colab / bare-metal tarball** (`scripts/build_cuda.sh`, `colab/`) | `dunno-engine-sm120-X.Y.Z.tar.gz` | `dunno-engine-sm120-1.0.2.tar.gz` |
| **Proxy `/health` endpoint** (`proxy/dunno_proxy.py`) | `"release": "X.Y.Z"`, `"version": "dunno-proxy/X.Y.Z"`, `"git_sha"` | `"release": "1.0.2"`, `"version": "dunno-proxy/1.0.2"` |
| **Changelog heading** (`CHANGELOG.md`) | `## [X.Y.Z] — YYYY-MM-DD` | `## [1.0.2] — 2026-12-12` |

> **Internal patch sequence numbers vs. release versions:** Files under `patches/` (`0054`–`0085`, excluding `0064`, atop upstream MiaAI-Lab `0001`–`0050`) and `patches/metal/` (`0001`–`0004`) keep monotonic 4-digit patch numbers strictly for upstream TensorFold build lineage and deterministic `git apply` ordering. They are **not** user-facing release versions.

---

## SemVer Bump Rules

- **`MAJOR` (`X.0.0`)** — Breaking changes to serving defaults, API contracts, compose/env schemas, supported model families, or required runtime/driver minimums (e.g., switching default served model family or removing a supported endpoint/flag).
- **`MINOR` (`X.Y.0`)** — Backward-compatible new features, capabilities, or platform/model additions (e.g., adding a new `mac-metal` model profile, new opt-in proxy mode, or new SM120/Metal performance patch that preserves existing defaults).
- **`PATCH` (`X.Y.Z`)** — Backward-compatible bug fixes, engine hygiene fixes, security hardening, test additions, and documentation/benchmark corrections that do not change public interfaces or defaults.

---

## Release Checklist

1. **Bump `VERSION`:** Update root [`VERSION`](./VERSION) to `X.Y.Z` (and sync default `IMAGE=dunno-engine:X.Y.Z` in `rtx5090/` and `rtx6000/` compose/env templates).
2. **Update `CHANGELOG.md`:** Add a dated `## [X.Y.Z] — YYYY-MM-DD` section summarizing user-facing changes, engine patch lineage, and verified benchmark/parity updates.
3. **Run full verification suite:**
   ```bash
   (cd patches && sha256sum -c SHA256SUMS.txt)
   (cd patches/metal && shasum -a 256 -c SHA256SUMS.txt)
   python3 -B -I proxy/test_dunno_proxy.py
   python3 -B -I mac-metal/test_preflight_mac_mem.py
   python3 -B -I swebench/test_run_swebench.py
   python3 -B swebench/test_verify_regrade.py
   python3 -B swebench/test_harness_hygiene.py
   python3 -B -I benchmarks/test_verify_numerics_kl.py
   python3 -B benchmarks/verify_numerics_kl.py self-test
   ```
   plus `bash -n` on all shell scripts and `docker compose config -q` on `rtx5090/` and `rtx6000/`.
4. **Independent 2-lane review:** Have two independent review lanes verify diff correctness, zero-benchmax compliance, portability gates (`0-zmm` & `GLIBC<=2.34` on portable `x86_64_v3` builds), and `0 B` default inference SSD writes.
5. **Tag & release:** Once merged to the release branch and approved, create an annotated git tag matching `VERSION`:
   ```bash
   git tag -a "v$(cat VERSION)" -m "Release v$(cat VERSION)"
   ```
