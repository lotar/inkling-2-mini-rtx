#!/usr/bin/env bash
# Run SWE-bench Pro V2 (HostMiniSweAgent + local Docker or Modal) against any OpenAI-compatible DUNNO endpoint.
#
# Apple Silicon note:
#   SWE-bench Pro V2 task images are linux/amd64 while Harbor's egress sidecar builds natively (linux/arm64).
#   For ENV_TYPE=docker on arm64 Macs, this wrapper automatically pre-pulls missing task images with
#   `docker pull --platform linux/amd64` and then runs Harbor without DOCKER_DEFAULT_PLATFORM so both
#   containers start cleanly.
#
# From the DUNNO checkout, set SWEBENCH_ROOT to your SWE-bench Pro checkout.
# If installed under its local_configs/ directory, the wrapper infers that root.
# Command timeout (passed to HostMiniSweAgent as --ak command_timeout=<sec>):
#   COMMAND_TIMEOUT=300 (default): Disclosed Track-2 default (prevents 60s compile/test kills on heavy builds;
#     used for the verified 39/51 = 76.47% HARD-51 record — always disclose alongside stock 60s numbers!).
#   COMMAND_TIMEOUT=60: Strict Track-1 stock parity (exact Scale SWE-bench Pro V2 default command_timeout=60s).
#
# Examples (after setting SWEBENCH_ROOT):
#   # 1) Disclosed Track-2 default (COMMAND_TIMEOUT=300):
#   OPENAI_API_BASE=http://127.0.0.1:8888/v1 OPENAI_API_KEY=... \
#     ./swebench/run_swebench.sh openai/Inkling-2-Mini-Derisked sbp-dunno-max datasets/hard51 2 docker
#
#   # 2) Strict Track-1 stock parity (COMMAND_TIMEOUT=60):
#   COMMAND_TIMEOUT=60 OPENAI_API_BASE=http://127.0.0.1:8888/v1 OPENAI_API_KEY=... \
#     ./swebench/run_swebench.sh openai/Inkling-2-Mini-Derisked sbp-dunno-stock60 datasets/hard51 2 docker
#
#   # 3) Authoritative fresh-sandbox re-grade (from the SWE-bench Pro checkout):
#   PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/hard51 -e docker -n 2 \
#     -a patch_replay:PatchReplayAgent -m replay --ak source_job=jobs/sbp-dunno-max --job-name sbp-dunno-max-regrade
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)"
ROOT="${SWEBENCH_ROOT:-$SCRIPT_DIR/..}"
MODEL="${1:?Usage: $0 <litellm_model e.g. openai/Inkling-2-Mini-Derisked> <job_name> [dataset_dir=datasets/hard51] [concurrency=2] [env=docker] [extra harbor args...]}"
JOB_NAME="${2:?Missing job_name}"
DATASET="${3:-datasets/hard51}"
CONC="${4:-2}"
ENV_TYPE="${5:-docker}"
shift $(( $# >= 5 ? 5 : $# ))

if [[ ! -f "$ROOT/v2/tooling/host_mini_swe.py" ]]; then
  echo "Set SWEBENCH_ROOT to the SWE-bench Pro V2 checkout containing v2/tooling/host_mini_swe.py (checked $ROOT)." >&2
  exit 1
fi
CDPATH= cd -- "$ROOT"
ROOT="$(pwd -P)"
if [[ ! -x "$ROOT/.venv/bin/harbor" ]]; then
  echo "Install Harbor in $ROOT/.venv before launching the pilot (see the DUNNO README)." >&2
  exit 1
fi
if [[ ! -f "$SCRIPT_DIR/mini_local.yaml" ]]; then
  echo "Expected mini_local.yaml beside the wrapper in $SCRIPT_DIR." >&2
  exit 1
fi

_is_patched_host_mini_swe() {
  local f="$1"
  [[ -f "$f" ]] \
    && grep -q "wall_time_limit_seconds" "$f" \
    && grep -q "sandbox.cancel" "$f" \
    && grep -q "finally:" "$f"
}

AGENT_SPEC=""
if [[ -n "${HOST_MINI_SWE_MODULE:-}" ]]; then
  AGENT_SPEC="${HOST_MINI_SWE_MODULE}:HostMiniSweAgent"
elif _is_patched_host_mini_swe "$ROOT/v2/tooling/host_mini_swe_patched.py"; then
  AGENT_SPEC="host_mini_swe_patched:HostMiniSweAgent"
elif _is_patched_host_mini_swe "$ROOT/v2/tooling/host_mini_swe.py"; then
  AGENT_SPEC="host_mini_swe:HostMiniSweAgent"
elif [[ "${ALLOW_UNPATCHED_HOST_MINI_SWE:-0}" == "1" ]]; then
  echo "[swebench-pro] WARNING: running unpatched host_mini_swe.py because ALLOW_UNPATCHED_HOST_MINI_SWE=1" >&2
  AGENT_SPEC="host_mini_swe:HostMiniSweAgent"
else
  echo "ERROR: $ROOT/v2/tooling/host_mini_swe.py is unpatched (missing DUNNO try/finally + wall_time_limit_seconds + sandbox.cancel patch)." >&2
  echo "Apply the patch first: git -C \"$ROOT\" apply \"$SCRIPT_DIR/host_mini_swe_try_finally.patch\"" >&2
  echo "(Or set ALLOW_UNPATCHED_HOST_MINI_SWE=1 to explicitly bypass this safety gate.)" >&2
  exit 1
fi

export OPENAI_API_BASE="${OPENAI_API_BASE:?Set OPENAI_API_BASE (e.g. http://127.0.0.1:8888/v1)}"
export OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
export PYTHONPATH="$ROOT/v2/tooling:${PYTHONPATH:-}"
COMMAND_TIMEOUT="${COMMAND_TIMEOUT:-300}"
unset DOCKER_DEFAULT_PLATFORM || true

YAML_SHA256="$(
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$SCRIPT_DIR/mini_local.yaml" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$SCRIPT_DIR/mini_local.yaml" | awk '{print $1}'
  else
    python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$SCRIPT_DIR/mini_local.yaml"
  fi
)"
echo "[swebench-pro] agent=$AGENT_SPEC command_timeout=$COMMAND_TIMEOUT concurrency=$CONC env=$ENV_TYPE yaml_sha256=${YAML_SHA256:0:16} prompt_cache_disk=OFF" >&2

# Pre-pull linux/amd64 task images when running local Docker on arm64 Macs
if [ "$ENV_TYPE" = "docker" ] && [ "$(uname -m)" = "arm64" ]; then
  # Collect requested -i <id> args if any; otherwise all tasks in $DATASET
  IDS=()
  prev=""
  for a in "$@"; do
    if [ "$prev" = "-i" ] || [ "$prev" = "--task-name" ]; then
      IDS+=("$a")
    fi
    prev="$a"
  done
  if [ "${#IDS[@]}" -eq 0 ]; then
    while IFS= read -r d; do
      IDS+=("$(basename "$d")")
    done < <(find "$DATASET" -mindepth 1 -maxdepth 1 -type d | sort)
  fi
  for id in "${IDS[@]}"; do
    img="ghcr.io/scaleapi/swe-bench_pro-v2:${id}"
    if ! docker image inspect "$img" >/dev/null 2>&1; then
      echo "[swebench-pro] pre-pulling linux/amd64 image: $img"
      docker pull --platform linux/amd64 "$img"
    fi
  done
fi

exec "$ROOT/.venv/bin/harbor" run \
  -p "$DATASET" \
  -e "$ENV_TYPE" \
  -n "$CONC" \
  -a "$AGENT_SPEC" \
  -m "$MODEL" \
  --ak "config_file=$SCRIPT_DIR/mini_local.yaml" \
  --ak "command_timeout=$COMMAND_TIMEOUT" \
  --job-name "$JOB_NAME" \
  "$@"
