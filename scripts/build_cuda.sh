#!/usr/bin/env bash
# Reproducible Docker + portable tarball builder for DUNNO (Deep Unified Neural Network Optimizer) — CUDA SM120.
#
# Built on upstream TensorFold (by Ash Hart & Jürgen Schmied) + MiaAI-Lab patches (0001..0050)
# + DUNNO SM120 optimization, branding & v1.0.1 patch stack (0054..0085).
#
# Reads the single-source SemVer from root VERSION (default: 1.0.2).
# Assembles:
#   1. Upstream TensorFold (PR #4441 C4, pinned commit dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568)
#   2. Upstream MiaAI-Lab patches 0001..0050 (pinned UPSTREAM_RECIPE_REF=43aa991 unless --upstream-patches-dir is set)
#   3. Local foundation patches 0054..0061 (Shared KV, Paged Host RAM Offload, Mixed Full-Layer BF16 KV,
#      Async DMA + Hot-Slot KV, Decode Graph LRU + SM120 zcap, DFlash2 SM120 cost profiles)
#   4. Local SM120 optimization, DUNNO rebrand & v1.0.1 patch stack (ordered via patches/PATCH_ORDER.txt:
#      0062, 0063, 0065..0085 — rejected 0064 omitted):
#      Suffix-Lookup + DFlash2 hybrid spec, NVMe persistent KV cache + multi-threaded pread,
#      SM120 SLIDING_V2 / CONV_V2 / QKV_V2 / COMBINE_V2 kernels, self-healing CUDA graph cache (0075),
#      two-phase answer temperature (0069 — OFF by default), soft think landing (0070 + 0078),
#      native reasoning_effort="auto" (0079), Zig stream unit-test fix (0080), clean auto KV prefix
#      preservation + general tool-call wrap + internal chosen-token NLL (0081), DUNNO rebrand +
#      DUNNO_* environment bridge (0082), opt-in BF16 sliding rings + fouroversix_mae (0083),
#      answer-phase loop guard + think_arm panic fix + opt-in DUNNO_PGMD=1 (0084), and
#      dual-fit same-turn KV anchor pinning (findSameTurnAnchor in lane_cache_queue.zig keepDecoded) +
#      dunno_env.zig prefix wildcard cleanup (0085)
#   5. Vision codecs (libjpeg-turbo 3.1.4.1 + libwebp 1.6.0) and xgrammar v0.2.8.
#      For portable builds (--cpu x86_64_v3 or --export-tarball), pins glibc 2.34 via Zig target
#      `${ZIG_ARCH}-linux-gnu.2.34` and enforces automated 0-zmm & GLIBC<=2.34 gates across all shipped ELFs.
#
# Usage:
#   ./scripts/build_cuda.sh                                        # local native build -> dunno-engine:<VERSION>
#   ./scripts/build_cuda.sh --cpu native --tag dunno-engine:1.0.2
#   ./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball       # portable build + ./dunno-engine-sm120-<VERSION>.tar.gz
#   ./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm120-1.0.2.tar.gz
#
# Options:
#   --cpu <target>               Zig CPU target (default: native; use x86_64_v3 for portable/Colab binaries)
#   --tag <image:tag>            Docker image tag (default: dunno-engine:<VERSION>)
#   --sm <arch>                  CUDA SM architecture (default: 120 for RTX 5090 & RTX PRO 6000 Blackwell)
#   --export-tarball [path]      Also export /opt/dunno as a portable .tar.gz (default: ./dunno-engine-sm<SM>-<VERSION>.tar.gz)
#   --upstream-patches-dir <dir> Reuse an existing local directory containing upstream 0001..0050 *.patch files
#   --no-cache                   Pass --no-cache to docker build
#   -h, --help                   Show this help message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_PATCHES_DIR="$REPO_ROOT/patches"
RELEASE_VERSION="1.0.2"
if [[ -f "$REPO_ROOT/VERSION" ]]; then
  _v="$(tr -d '[:space:]' < "$REPO_ROOT/VERSION")"
  [[ -n "$_v" ]] && RELEASE_VERSION="$_v"
fi

# --- Pinned upstream build constants (verified against CUDA 13.3.1 + Zig 0.17.0) ---
UPSTREAM_ENGINE_REPO="${UPSTREAM_ENGINE_REPO:-https://github.com/jschmied/TensorFold.git}"
UPSTREAM_ENGINE_REF="${UPSTREAM_ENGINE_REF:-dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568}"
UPSTREAM_RECIPE_REPO="${UPSTREAM_RECIPE_REPO:-https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold.git}"
UPSTREAM_RECIPE_REF="${UPSTREAM_RECIPE_REF:-43aa991}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG="${XGRAMMAR_TAG:-v0.2.8}"
XGRAMMAR_REF="${XGRAMMAR_REF:-97787376faee5ed8466cfad57c99855e4ce2f6aa}"
CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
UBUNTU="${UBUNTU:-ubuntu24.04}"
BUILD_BASE_IMAGE="${BUILD_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU}}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}}"
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"

# --- CLI defaults ---
ZIG_CPU="${ZIG_CPU:-native}"
CPU_EXPLICIT=0
TAG="${IMAGE:-dunno-engine:${RELEASE_VERSION}}"
SM="${SM:-120}"
EXPORT_TARBALL=0
TARBALL_PATH=""
UPSTREAM_PATCHES_DIR="${UPSTREAM_PATCHES_DIR:-}"
NO_CACHE=0

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

log() { printf '\033[1;36m[dunno-build]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[dunno-build] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

while (( $# > 0 )); do
  case "$1" in
    --cpu)
      [[ $# -ge 2 ]] || die "--cpu requires a value (e.g., native or x86_64_v3)"
      ZIG_CPU="$2"; CPU_EXPLICIT=1; shift 2 ;;
    --tag)
      [[ $# -ge 2 ]] || die "--tag requires an image:tag value"
      TAG="$2"; shift 2 ;;
    --sm)
      [[ $# -ge 2 ]] || die "--sm requires a numeric CUDA arch (e.g., 120)"
      SM="$2"; shift 2 ;;
    --export-tarball)
      EXPORT_TARBALL=1
      if (( $# >= 2 )) && [[ "$2" != --* ]]; then
        TARBALL_PATH="$2"; shift 2
      else
        shift 1
      fi ;;
    --upstream-patches-dir)
      [[ $# -ge 2 ]] || die "--upstream-patches-dir requires a directory path"
      UPSTREAM_PATCHES_DIR="$2"; shift 2 ;;
    --no-cache)
      NO_CACHE=1; shift 1 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      die "Unknown argument: $1 (run with --help for usage)" ;;
  esac
done

if [[ "$EXPORT_TARBALL" == 1 && "$CPU_EXPLICIT" == 0 && "$ZIG_CPU" == "native" ]]; then
  log "Portable tarball requested without explicit --cpu; switching ZIG_CPU to x86_64_v3"
  ZIG_CPU="x86_64_v3"
fi
if [[ "$EXPORT_TARBALL" == 1 && -z "$TARBALL_PATH" ]]; then
  TARBALL_PATH="$REPO_ROOT/dunno-engine-sm${SM}-${RELEASE_VERSION}.tar.gz"
fi

PORTABLE_BUILD=0
if [[ "$EXPORT_TARBALL" == 1 || "$ZIG_CPU" == "x86_64_v3" ]]; then
  PORTABLE_BUILD=1
fi

# --- Host architecture -> pinned Zig release SHA-256 ---
HOST_ARCH="$(uname -m)"
case "$HOST_ARCH" in
  x86_64|amd64)
    ZIG_ARCH="x86_64"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    ;;
  aarch64|arm64)
    ZIG_ARCH="aarch64"
    ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
    ;;
  *)
    die "Unsupported host architecture: $HOST_ARCH (expected x86_64 or aarch64)" ;;
esac

command -v docker >/dev/null || die "docker is required"
command -v git >/dev/null || die "git is required"
docker info >/dev/null 2>&1 || die "cannot talk to Docker daemon (is Docker running and accessible?)"
[[ -d "$LOCAL_PATCHES_DIR" ]] || die "Local patches directory not found: $LOCAL_PATCHES_DIR"
if [[ -f "$LOCAL_PATCHES_DIR/SHA256SUMS.txt" ]]; then
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$LOCAL_PATCHES_DIR" && sha256sum -c SHA256SUMS.txt >/dev/null)
  else
    (cd "$LOCAL_PATCHES_DIR" && shasum -a 256 -c SHA256SUMS.txt >/dev/null)
  fi
fi

CTX="$(mktemp -d "${TMPDIR:-/tmp}/dunno-engine-build.XXXXXX")"
trap 'rm -rf -- "$CTX"' EXIT
mkdir -p "$CTX/patches"

# --- 1. Fetch pinned upstream MiaAI-Lab patches 0001..0050 ---
if [[ -n "$UPSTREAM_PATCHES_DIR" ]]; then
  [[ -d "$UPSTREAM_PATCHES_DIR" ]] || die "Upstream patches directory not found: $UPSTREAM_PATCHES_DIR"
  log "Copying upstream patches from $UPSTREAM_PATCHES_DIR ..."
  cp -- "$UPSTREAM_PATCHES_DIR"/00[0-4][0-9]-*.patch "$UPSTREAM_PATCHES_DIR"/0050-*.patch "$CTX/patches/" 2>/dev/null || \
    cp -- "$UPSTREAM_PATCHES_DIR"/*.patch "$CTX/patches/"
else
  log "Cloning pinned upstream MiaAI-Lab patches (0001..0050 @ ${UPSTREAM_RECIPE_REF}) from $UPSTREAM_RECIPE_REPO ..."
  git clone -q --no-checkout "$UPSTREAM_RECIPE_REPO" "$CTX/upstream-recipe"
  git -C "$CTX/upstream-recipe" checkout -q --detach "$UPSTREAM_RECIPE_REF"
  resolved_recipe_sha="$(git -C "$CTX/upstream-recipe" rev-parse HEAD)"
  case "$resolved_recipe_sha" in
    "${UPSTREAM_RECIPE_REF}"*) ;;
    *) die "Upstream recipe checkout mismatch: expected prefix ${UPSTREAM_RECIPE_REF}, got ${resolved_recipe_sha}" ;;
  esac
  cp -- "$CTX/upstream-recipe/patches"/*.patch "$CTX/patches/"
  rm -rf -- "$CTX/upstream-recipe"
fi

# --- 2. Overlay local foundation (0054..0061) + ordered SM120 & DUNNO stack (patches/PATCH_ORDER.txt: 0062..0085, excl. 0064) ---
PATCH_ORDER_FILE="$LOCAL_PATCHES_DIR/PATCH_ORDER.txt"
[[ -f "$PATCH_ORDER_FILE" ]] || die "Missing patch manifest: $PATCH_ORDER_FILE"
ORDERED_PATCHES=()
while IFS= read -r p; do
  [[ -n "$p" ]] && ORDERED_PATCHES+=("$p")
done < <(awk '!/^[[:space:]]*(#|$)/ { print $2 }' "$PATCH_ORDER_FILE")
(( ${#ORDERED_PATCHES[@]} > 0 )) || die "No ordered patches found in $PATCH_ORDER_FILE"
if [[ "$RELEASE_VERSION" != "1.0.0" ]]; then
  for req_num in 0083 0084 0085; do
    if ! printf '%s\n' "${ORDERED_PATCHES[@]}" | grep -q "^${req_num}-"; then
      die "Release ${RELEASE_VERSION} requires CUDA patch ${req_num}-*.patch in $PATCH_ORDER_FILE (add ${req_num}-*.patch into patches/, update patches/PATCH_ORDER.txt & regenerate patches/SHA256SUMS.txt)."
    fi
  done
fi
log "Adding local engine patches (0054..0061 + ${#ORDERED_PATCHES[@]} ordered patches from PATCH_ORDER.txt) from $LOCAL_PATCHES_DIR ..."
cp -- "$LOCAL_PATCHES_DIR"/005[4-9]-*.patch "$LOCAL_PATCHES_DIR"/006[0-1]-*.patch "$CTX/patches/"
for p in "${ORDERED_PATCHES[@]}"; do
  [[ "$p" != 0064-* ]] || die "Rejected patch 0064 must never appear in $PATCH_ORDER_FILE"
  [[ -f "$LOCAL_PATCHES_DIR/$p" ]] || die "Missing required patch: $LOCAL_PATCHES_DIR/$p"
  cp -- "$LOCAL_PATCHES_DIR/$p" "$CTX/patches/$p"
done

# Include DUNNO repo attribution files for bundling into /opt/dunno/share/doc/dunno
mkdir -p "$CTX/dunno-docs"
for doc in LICENSE NOTICE CREDITS.md VERSION; do
  [[ -f "$REPO_ROOT/$doc" ]] && cp -- "$REPO_ROOT/$doc" "$CTX/dunno-docs/$doc"
done

PATCH_COUNT="$(find "$CTX/patches" -maxdepth 1 -name '*.patch' | wc -l | tr -d ' ')"
if command -v sha256sum >/dev/null 2>&1; then
  PATCHES_HASH="$(LC_ALL=C cat "$CTX"/patches/*.patch | sha256sum | cut -c1-12)"
else
  PATCHES_HASH="$(LC_ALL=C cat "$CTX"/patches/*.patch | shasum -a 256 | cut -c1-12)"
fi
log "Assembled $PATCH_COUNT patches (release=$RELEASE_VERSION, sha256=$PATCHES_HASH): tail=$(ls "$CTX/patches" | tail -n 3 | tr '\n' ' ')"

# --- 3. Build multi-stage Docker image ---
NOCACHE_ARGS=()
[[ "$NO_CACHE" == 1 ]] && NOCACHE_ARGS=(--no-cache)

log "Building $TAG (release=$RELEASE_VERSION, upstream TensorFold@${UPSTREAM_ENGINE_REF:0:12}, Zig $ZIG_VERSION/$ZIG_ARCH, sm_$SM, cpu=$ZIG_CPU, portable=$PORTABLE_BUILD, patches=$PATCHES_HASH) ..."
t0=$(date +%s)
DOCKER_BUILDKIT=1 docker build --progress=plain "${NOCACHE_ARGS[@]}" -t "$TAG" \
  --build-arg BUILD_BASE_IMAGE="$BUILD_BASE_IMAGE" \
  --build-arg RUNTIME_BASE_IMAGE="$RUNTIME_BASE_IMAGE" \
  --build-arg UPSTREAM_ENGINE_REPO="$UPSTREAM_ENGINE_REPO" \
  --build-arg UPSTREAM_ENGINE_REF="$UPSTREAM_ENGINE_REF" \
  --build-arg SM="$SM" \
  --build-arg NATIVE_FP_DECODE="$NATIVE_FP_DECODE" \
  --build-arg ZIG_CPU="$ZIG_CPU" \
  --build-arg PORTABLE_BUILD="$PORTABLE_BUILD" \
  --build-arg RELEASE_VERSION="$RELEASE_VERSION" \
  --build-arg ZIG_VERSION="$ZIG_VERSION" \
  --build-arg ZIG_ARCH="$ZIG_ARCH" \
  --build-arg ZIG_SHA256="$ZIG_SHA256" \
  --build-arg XGRAMMAR_REPO="$XGRAMMAR_REPO" \
  --build-arg XGRAMMAR_TAG="$XGRAMMAR_TAG" \
  --build-arg XGRAMMAR_REF="$XGRAMMAR_REF" \
  --build-arg PATCHES_HASH="$PATCHES_HASH" \
  -f - "$CTX" <<'DOCKERFILE'
ARG BUILD_BASE_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
ARG RUNTIME_BASE_IMAGE=nvidia/cuda:13.3.1-runtime-ubuntu24.04

FROM ${BUILD_BASE_IMAGE} AS toolchain
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils binutils && \
    rm -rf /var/lib/apt/lists/*
ARG ZIG_VERSION
ARG ZIG_ARCH
ARG ZIG_SHA256
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version

FROM toolchain AS codecs
ARG ZIG_CPU=native
ARG ZIG_ARCH=x86_64
ARG PORTABLE_BUILD=0
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake make nasm && \
    rm -rf /var/lib/apt/lists/* && \
    CMAKE_CC_ARGS=(); \
    if [ "${PORTABLE_BUILD}" = "1" ]; then \
      printf '#!/bin/sh\nexec /opt/zig/zig cc -target %s-linux-gnu.2.34 -mcpu=%s "$@"\n' "${ZIG_ARCH}" "${ZIG_CPU}" > /usr/local/bin/zig-cc-portable && \
      chmod +x /usr/local/bin/zig-cc-portable && \
      CMAKE_CC_ARGS=(-DCMAKE_C_COMPILER=/usr/local/bin/zig-cc-portable); \
    fi && \
    mkdir -p /opt/codecs/lib /opt/codecs/doc && \
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" && \
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp && \
    cmake -S /tmp/libjpeg-turbo-3.1.4.1 -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release "${CMAKE_CC_ARGS[@]}" -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)" && \
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* /opt/codecs/lib/ && \
    cp /tmp/libjpeg-turbo-3.1.4.1/LICENSE.md /opt/codecs/doc/libjpeg-turbo-LICENSE.md && \
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz" && \
    tar -xzf /tmp/libwebp.tar.gz -C /tmp && \
    cmake -S /tmp/libwebp-1.6.0 -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release "${CMAKE_CC_ARGS[@]}" -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF && \
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)" && \
    cp -a /tmp/build-webp/libwebpdecoder.so.3* /opt/codecs/lib/ && \
    cp /tmp/libwebp-1.6.0/COPYING /opt/codecs/doc/libwebp-BSD-3-Clause.txt && \
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg /tmp/libwebp* /tmp/build-webp

FROM toolchain AS build
ARG UPSTREAM_ENGINE_REPO
ARG UPSTREAM_ENGINE_REF
RUN git init -q /src && cd /src && git remote add origin "${UPSTREAM_ENGINE_REPO}" && \
    git fetch -q --depth 1 origin "${UPSTREAM_ENGINE_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${UPSTREAM_ENGINE_REF}"
COPY patches /opt/dunno-patches
RUN cd /src && \
    for p in /opt/dunno-patches/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done
ARG SM=120
ARG NATIVE_FP_DECODE=1
ARG ZIG_CPU=native
ARG ZIG_ARCH=x86_64
ARG PORTABLE_BUILD=0
ARG RELEASE_VERSION=1.0.2
RUN --mount=type=cache,id=dunno-zig-global,target=/root/.cache/zig \
    cd /src && \
    NFP_FLAG=""; if [ "${NATIVE_FP_DECODE}" = "1" ]; then NFP_FLAG="-Dnative-fp-decode=true"; fi && \
    TARGET_FLAG=""; if [ "${PORTABLE_BUILD}" = "1" ]; then TARGET_FLAG="-Dtarget=${ZIG_ARCH}-linux-gnu.2.34"; fi && \
    /opt/zig/zig build -Dversion="${RELEASE_VERSION}" -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" ${TARGET_FLAG} -Dcpu="${ZIG_CPU}" ${NFP_FLAG} -Doptimize=fast --prefix /opt/dunno \
      -j"$(nproc)" fatbins native && \
    if [ -x /opt/dunno/native/bin/dunno ]; then \
      ln -sf /opt/dunno/native/bin/dunno /opt/dunno/native/bin/tensorfold-native; \
    elif [ -x /opt/dunno/native/bin/tensorfold-native ]; then \
      mv /opt/dunno/native/bin/tensorfold-native /opt/dunno/native/bin/dunno; \
      ln -sf /opt/dunno/native/bin/dunno /opt/dunno/native/bin/tensorfold-native; \
    else \
      echo "ERROR: expected /opt/dunno/native/bin/dunno after zig build" >&2; exit 1; \
    fi
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN --mount=type=cache,id=dunno-zig-global,target=/root/.cache/zig \
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /src && \
    TARGET_FLAG=""; if [ "${PORTABLE_BUILD}" = "1" ]; then TARGET_FLAG="-Dtarget=${ZIG_ARCH}-linux-gnu.2.34"; fi && \
    /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar ${TARGET_FLAG} -Dcpu="${ZIG_CPU}" -Doptimize=ReleaseFast --prefix /opt/dunno -j"$(nproc)" && \
    test -s /opt/dunno/native/lib/libtfgrammar.so && \
    mkdir -p /opt/dunno/share/doc/dunno/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/dunno/share/doc/dunno/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/dunno/share/doc/dunno/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/dunno/share/doc/dunno/LICENSES-grammar/dlpack-Apache-2.0.txt && \
    if [ -f /opt/xgrammar/3rdparty/picojson/LICENSE ]; then \
      cp /opt/xgrammar/3rdparty/picojson/LICENSE /opt/dunno/share/doc/dunno/LICENSES-grammar/picojson-BSD-2-Clause.txt; \
    else \
      pjh="$(find /opt/xgrammar -name 'picojson.h' -print -quit || true)"; \
      if [ -n "$pjh" ]; then \
        sed -n '1,/\*\//p' "$pjh" > /opt/dunno/share/doc/dunno/LICENSES-grammar/picojson-BSD-2-Clause.txt; \
      fi; \
    fi
COPY --from=codecs /opt/codecs/lib/ /opt/dunno/native/lib/
COPY --from=codecs /opt/codecs/doc/ /opt/dunno/share/doc/dunno/LICENSES-codecs/
# Automated portability verification on portable builds (--cpu x86_64_v3 / --export-tarball):
#   1. max GLIBC <= 2.34 across all shipped ELFs (never fails local --cpu native glibc 2.39 builds)
#   2. 0 AVX-512 zmm instructions across all shipped ELFs (checking objdump exit status cleanly)
RUN set -euo pipefail; \
    if [ "${PORTABLE_BUILD}" = "1" ]; then \
      for elf in \
        /opt/dunno/native/bin/dunno \
        /opt/dunno/native/lib/libtfgrammar.so \
        /opt/dunno/native/lib/libturbojpeg.so.0.* \
        /opt/dunno/native/lib/libwebpdecoder.so.3.*; do \
        test -f "$elf" || continue; \
        readelf_out="$(readelf -V "$elf")"; \
        max_glibc="$(printf '%s\n' "$readelf_out" | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' | sort -Vu | tail -n 1 || true)"; \
        if [ -n "$max_glibc" ]; then \
          ver="${max_glibc#GLIBC_}"; \
          if [ "$(printf '%s\n2.34\n' "$ver" | sort -V | tail -n 1)" != "2.34" ]; then \
            echo "ERROR: $elf requires $max_glibc (> GLIBC_2.34)" >&2; exit 1; \
          fi; \
        fi; \
        zmm_cnt=0; \
        if [ "${ZIG_CPU}" = "x86_64_v3" ]; then \
          objdump -d "$elf" > /tmp/elf.dis; \
          zmm_cnt="$(grep -cE '\bzmm[0-9]+\b' /tmp/elf.dis || true)"; \
          rm -f /tmp/elf.dis; \
          if [ "$zmm_cnt" -ne 0 ]; then \
            echo "ERROR: $elf contains $zmm_cnt AVX-512 zmm instructions (expected 0 for x86_64_v3)" >&2; exit 1; \
          fi; \
        fi; \
        echo "ELF portability OK: $elf (max_glibc=${max_glibc:-none}, zmm=${zmm_cnt})"; \
      done; \
    else \
      echo "Local native build (PORTABLE_BUILD=0): skipping x86_64_v3/GLIBC<=2.34 portability gate"; \
    fi
# Preserve upstream TensorFold licenses, notices & credits alongside DUNNO attribution
RUN mkdir -p /opt/dunno/share/doc/dunno/upstream-tensorfold && cd /src && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md docs/credits.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/dunno/share/doc/dunno/upstream-tensorfold/ || exit 1; fi; done
COPY dunno-docs/ /opt/dunno/share/doc/dunno/

FROM ${RUNTIME_BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/dunno /opt/dunno
RUN ln -sf /opt/dunno/native/bin/dunno /usr/local/bin/dunno && \
    ln -sf /usr/local/bin/dunno /usr/local/bin/tensorfold-native && \
    dunno --version
ARG PATCHES_HASH
ARG SM=120
ARG RELEASE_VERSION=1.0.2
LABEL org.opencontainers.image.title="DUNNO" \
      org.opencontainers.image.description="Deep Unified Neural Network Optimizer — CUDA SM120 inference engine (forked from TensorFold)" \
      org.opencontainers.image.version="${RELEASE_VERSION}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      dunno.release="${RELEASE_VERSION}" \
      dunno.patches="${PATCHES_HASH}" \
      dunno.kernels="embedded" \
      dunno.sm="${SM}"
ENV CUDA_CACHE_PATH=/cache/nv
WORKDIR /workspace
DOCKERFILE

elapsed=$(( $(date +%s) - t0 ))
log "Built $TAG in ${elapsed}s; verifying 0081..0085 symbols inside image ..."
docker run --rm --network none --entrypoint sh "$TAG" -c '
  set -e
  ver_out="$(dunno --version)"
  echo "  version: $ver_out"
  printf "%s\n" "$ver_out" | grep -qF "dunno ${1} "
  for sym in \
    TF_INKLING2_SHARED_KV \
    TF_INKLING2_FULL_KV_BF16 \
    TF_INKLING2_RING_KV_BF16 \
    TF_INKLING2_SUFFIX_SPEC \
    TF_INKLING2_KV_DISK_DIR \
    TF_INKLING2_SLIDING_V2 \
    TF_INKLING2_CONV_V2 \
    TF_INKLING2_COMBINE_V2 \
    TF_INKLING2_WIDE_GRAPH_CAP \
    TF_INKLING2_ADAPTIVE_TEMPLATE_EFFORT \
    DUNNO_PGMD \
    "or the next tool call" \
    "Deep Unified Neural Network Optimizer"; do
    cnt=$(grep -a -cF "$sym" /opt/dunno/native/bin/dunno || true)
    echo "  symbol $sym: $cnt"
    test "$cnt" -gt 0
  done
  test -s /opt/dunno/native/lib/libtfgrammar.so
' _ "$RELEASE_VERSION"

# --- 4. Optional portable tarball export (for bare-metal / Google Colab G4) ---
if [[ "$EXPORT_TARBALL" == 1 ]]; then
  mkdir -p "$(dirname "$TARBALL_PATH")"
  log "Exporting /opt/dunno from $TAG -> $TARBALL_PATH ..."
  docker run --rm --network none --entrypoint tar "$TAG" -czf - -C / opt/dunno > "$TARBALL_PATH"
  tar -tzf "$TARBALL_PATH" | grep -q '^opt/dunno/native/bin/dunno$' || die "Tarball missing dunno binary"
  log "Exported portable tarball: $TARBALL_PATH ($(du -h "$TARBALL_PATH" | awk '{print $1}'))"
fi

log "Done! Image $TAG (release $RELEASE_VERSION) is ready."
