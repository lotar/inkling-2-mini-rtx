#!/usr/bin/env bash
# ==============================================================================
# DUNNO Engine (Deep Unified Neural Network Optimizer) — Apple Silicon Metal 4 Builder
#
# Reproducibly builds the native macOS arm64 `dunno` Metal binary from scratch:
#   1. Clones pinned upstream ashhart/TensorFold @ 40c4595f9ee24e8da9daaad814eddf4c75c4ae85
#   2. Verifies SHA-256 checksums of patches/metal/SHA256SUMS.txt
#   3. Applies patches/metal/PATCH_ORDER.txt (0001..0004, incl. 0003 speed/KV-safety & 0004 Qwen4 chip-aware projection) cleanly in order
#   4. Builds `zig build native -Doptimize=ReleaseFast -Dversion=<VERSION>`
#   5. Verifies `dunno --version` and installs `dunno` + compat symlink `tensorfold-native`
#      into `mac-metal/bin/` (auto-discovered by `mac-metal/serve_metal.sh`)
#
# Zero inference SSD writes (`--prompt-cache-disk` remains OFF by default).
# Usage:
#   ./scripts/build_metal.sh
#   ./scripts/build_metal.sh --install-dir /usr/local/bin
#   ./scripts/build_metal.sh --zig /path/to/zig --work-dir /tmp/dunno-metal-build
#   ./scripts/build_metal.sh --dry-run-patches   # verify clone + SHA-256 + git apply only
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_DIR="${REPO_ROOT}/patches/metal"

if [[ -f "${REPO_ROOT}/VERSION" ]]; then
  RELEASE_VERSION="$(tr -d ' \t\r\n' < "${REPO_ROOT}/VERSION")"
else
  RELEASE_VERSION="1.0.2"
fi

UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/ashhart/TensorFold.git}"
UPSTREAM_REF="${UPSTREAM_REF:-40c4595f9ee24e8da9daaad814eddf4c75c4ae85}"
REQUIRED_ZIG_PREFIX="0.17."
INSTALL_DIR="${INSTALL_DIR:-${REPO_ROOT}/mac-metal/bin}"
WORK_DIR="${WORK_DIR:-}"
ZIG_BIN="${ZIG_BIN:-}"
KEEP_WORK_DIR=0
DRY_RUN_PATCHES=0

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --install-dir DIR    Where to install \`dunno\` + \`tensorfold-native\` symlink (default: mac-metal/bin)
  --zig PATH           Explicit path to Zig 0.17.x binary (auto-detects PATH and ~/.local/opt/zig-0.17.*)
  --work-dir DIR       Build working directory (default: temp dir, cleaned on exit unless --keep-work-dir)
  --keep-work-dir      Keep the patched build source directory after finishing
  --dry-run-patches    Clone pinned upstream, verify SHA-256, apply patches, then exit without compiling
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-dir) INSTALL_DIR="$2"; shift 2 ;;
    --zig) ZIG_BIN="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; KEEP_WORK_DIR=1; shift 2 ;;
    --keep-work-dir) KEEP_WORK_DIR=1; shift ;;
    --dry-run-patches) DRY_RUN_PATCHES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[build_metal] ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# 1. Host sanity checks
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "[build_metal] ERROR: scripts/build_metal.sh requires macOS on Apple Silicon (Darwin arm64). Detected: $(uname -s) $(uname -m)" >&2
  exit 1
fi

for cmd in git shasum xcrun; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[build_metal] ERROR: Required tool '$cmd' not found (install Xcode Command Line Tools: xcode-select --install)." >&2
    exit 1
  fi
done

if [[ "$DRY_RUN_PATCHES" -eq 0 ]]; then
  if ! xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    echo "[build_metal] ERROR: Apple Metal shader compiler ('xcrun metal') not found. Install full Xcode or Metal Toolchain (xcodebuild -downloadComponent MetalToolchain)." >&2
    exit 1
  fi
fi

# 2. Locate Zig 0.17.x
find_zig() {
  if [[ -n "$ZIG_BIN" ]]; then
    printf '%s\n' "$ZIG_BIN"
    return 0
  fi
  local cand
  for cand in \
    "$(command -v zig 2>/dev/null || true)" \
    "$HOME/.local/opt/zig-0.17.0/zig" \
    "/opt/homebrew/bin/zig"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      if "$cand" version 2>/dev/null | grep -q "^${REQUIRED_ZIG_PREFIX}"; then
        printf '%s\n' "$cand"
        return 0
      fi
    fi
  done
  return 1
}

if [[ "$DRY_RUN_PATCHES" -eq 0 ]]; then
  if ! ZIG_BIN="$(find_zig)"; then
    echo "[build_metal] ERROR: Zig ${REQUIRED_ZIG_PREFIX}x not found." >&2
    echo "  Install Zig 0.17.0 for macOS arm64 (https://ziglang.org/download/) and re-run with --zig /path/to/zig" >&2
    exit 1
  fi
  ZIG_VER="$("$ZIG_BIN" version)"
  echo "[build_metal] Using Zig ${ZIG_VER} (${ZIG_BIN})"
fi

# 3. Verify Metal patch manifest SHA-256 checksums
echo "[build_metal] Verifying patches/metal/SHA256SUMS.txt..."
(cd "${PATCH_DIR}" && shasum -a 256 -c SHA256SUMS.txt)

# 4. Prepare working directory & clone pinned upstream TensorFold
if [[ -z "$WORK_DIR" ]]; then
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/dunno-metal-build.XXXXXX")"
fi
cleanup() {
  if [[ "$KEEP_WORK_DIR" -eq 0 && -n "$WORK_DIR" && -d "$WORK_DIR" ]]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

SRC_DIR="${WORK_DIR}/tensorfold-src"
rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"

echo "[build_metal] Fetching pinned upstream TensorFold (${UPSTREAM_REF:0:12})..."
git -C "$SRC_DIR" init -q
git -C "$SRC_DIR" remote add origin "$UPSTREAM_URL"
git -C "$SRC_DIR" fetch --depth 1 origin "$UPSTREAM_REF"
git -C "$SRC_DIR" checkout -q FETCH_HEAD

ACTUAL_REF="$(git -C "$SRC_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_REF" != "$UPSTREAM_REF" ]]; then
  echo "[build_metal] ERROR: Upstream commit mismatch (got ${ACTUAL_REF}, expected ${UPSTREAM_REF})." >&2
  exit 1
fi

# 5. Apply patches/metal/PATCH_ORDER.txt in strict order (0001..0004 for v1.0.2+)
METAL_PATCH_ORDER="${PATCH_DIR}/PATCH_ORDER.txt"
if [[ ! -f "$METAL_PATCH_ORDER" ]]; then
  echo "[build_metal] ERROR: Missing ${METAL_PATCH_ORDER}" >&2
  exit 1
fi
METAL_PATCHES=()
while IFS= read -r pname; do
  [[ -n "$pname" ]] && METAL_PATCHES+=("$pname")
done < <(awk '!/^[[:space:]]*(#|$)/ { print $2 }' "$METAL_PATCH_ORDER")
if (( ${#METAL_PATCHES[@]} == 0 )); then
  echo "[build_metal] ERROR: No patches listed in ${METAL_PATCH_ORDER}" >&2
  exit 1
fi
if [[ "$RELEASE_VERSION" != "1.0.0" ]]; then
  if ! printf '%s\n' "${METAL_PATCHES[@]}" | grep -qxF "0003-dunno-v101-metal-speed-kv-safety.patch"; then
    echo "[build_metal] ERROR: Release ${RELEASE_VERSION} requires 0003-dunno-v101-metal-speed-kv-safety.patch in ${METAL_PATCH_ORDER} (add 0003-dunno-v101-metal-speed-kv-safety.patch into patches/metal/, update patches/metal/PATCH_ORDER.txt & regenerate patches/metal/SHA256SUMS.txt)." >&2
    exit 1
  fi
fi
if [[ "$RELEASE_VERSION" != "1.0.0" && "$RELEASE_VERSION" != "1.0.1" ]]; then
  if ! printf '%s\n' "${METAL_PATCHES[@]}" | grep -qxF "0004-dunno-v102-qwen4-metal-chip-projection.patch"; then
    echo "[build_metal] ERROR: Release ${RELEASE_VERSION} requires 0004-dunno-v102-qwen4-metal-chip-projection.patch in ${METAL_PATCH_ORDER}." >&2
    exit 1
  fi
fi
for pname in "${METAL_PATCHES[@]}"; do
  p="${PATCH_DIR}/${pname}"
  if [[ ! -f "$p" ]]; then
    echo "[build_metal] ERROR: Missing Metal patch ${p}" >&2
    exit 1
  fi
  echo "[build_metal] Applying ${pname}..."
  git -C "$SRC_DIR" apply "$p"
done
echo "[build_metal] All ${#METAL_PATCHES[@]} Metal patches applied cleanly."

if [[ "$DRY_RUN_PATCHES" -eq 1 ]]; then
  echo "[build_metal] --dry-run-patches complete."
  exit 0
fi

# 6. Build ReleaseFast native Metal binary with single-source VERSION
echo "[build_metal] Building DUNNO Engine ${RELEASE_VERSION} (ReleaseFast, Metal 4)..."
(cd "$SRC_DIR" && "$ZIG_BIN" build native -Doptimize=ReleaseFast -Dversion="${RELEASE_VERSION}")

BUILT_BIN="${SRC_DIR}/zig-out/native/bin/dunno"
if [[ ! -x "$BUILT_BIN" ]]; then
  echo "[build_metal] ERROR: Expected binary not found at ${BUILT_BIN}" >&2
  exit 1
fi

# 7. Verify version string, branding & v1.0.1/v1.0.2 (0003/0004) symbols before installing
VER_OUT="$("$BUILT_BIN" --version 2>&1 || true)"
echo "[build_metal] Built binary version: ${VER_OUT}"
if ! printf '%s\n' "$VER_OUT" | grep -qF "dunno ${RELEASE_VERSION} "; then
  echo "[build_metal] ERROR: Version check failed (expected 'dunno ${RELEASE_VERSION} ', got '${VER_OUT}')" >&2
  exit 1
fi
if [[ "$RELEASE_VERSION" != "1.0.0" ]]; then
  for sym in TF_INK2_KV_SPLICE DUNNO_PGMD; do
    cnt="$(strings "$BUILT_BIN" | grep -cF "$sym" || true)"
    echo "[build_metal] Symbol ${sym}: ${cnt}"
    if [[ "$cnt" -le 0 ]]; then
      echo "[build_metal] ERROR: Expected v1.0.1 (0003) symbol '${sym}' missing from ${BUILT_BIN}" >&2
      exit 1
    fi
  done
fi
if [[ "$RELEASE_VERSION" != "1.0.0" && "$RELEASE_VERSION" != "1.0.1" ]]; then
  for sym in TF_QWEN4_METAL_PROJECTION; do
    cnt="$(strings "$BUILT_BIN" | grep -cF "$sym" || true)"
    echo "[build_metal] Symbol ${sym}: ${cnt}"
    if [[ "$cnt" -le 0 ]]; then
      echo "[build_metal] ERROR: Expected v1.0.2 (0004) symbol '${sym}' missing from ${BUILT_BIN}" >&2
      exit 1
    fi
  done
fi

# 8. Install binary, compat symlink, and upstream notices
mkdir -p "$INSTALL_DIR"
cp -f "$BUILT_BIN" "${INSTALL_DIR}/dunno"
chmod +x "${INSTALL_DIR}/dunno"
ln -sf "dunno" "${INSTALL_DIR}/tensorfold-native"

# Copy built Metal dylibs (e.g., libtfgrammar.dylib) if produced beside binary
for dylib in "${SRC_DIR}/zig-out/native/lib/"*.dylib "${SRC_DIR}/zig-out/native/bin/"*.dylib; do
  if [[ -f "$dylib" ]]; then
    cp -f "$dylib" "${INSTALL_DIR}/"
  fi
done

echo "[build_metal] Installed:"
echo "  Binary:         ${INSTALL_DIR}/dunno"
echo "  Compat symlink: ${INSTALL_DIR}/tensorfold-native -> dunno"
echo "  Next step:      MODEL_ROOT=/path/to/models ./mac-metal/serve_metal.sh start inkling2-mini-derisked"
