#!/usr/bin/env python3
"""DUNNO Proxy (dunno_proxy.py) — Deep Unified Neural Network Optimizer Multi-Model Adaptive Effort & Anti-Loop Proxy.

Unifies the battle-tested transport, resilience, adaptive reasoning effort, and consensus layers
across 1x RTX 5090 (32 GB), 1x RTX PRO 6000 (96 GB), and Apple Silicon Metal (`--profile mac-metal`)
for Inkling-2-Mini, Qwen 4 MoE (e.g. Cyber-Frost-35B / Qwen4-35B-A3B), and generic OpenAI backends
with ZERO external dependencies (100% Python 3 standard library) and ZERO benchmark/repo/task-specific heuristics.

Key Capabilities:
  1. CLI, Hardware & Model-Profile Support (`--profile 5090|6000|mac-metal`,
     `--model-profile auto|inkling2|qwen4_moe|generic`, `--backend`, `--secondary-backend`, `--engine-has-0079`,
     `--minimal-mode`, plus environment variable overrides for every tunable knob):
     - `BackendCapabilities`: declarative per-model capability profile (`has_0079`, `supports_thinking_budget`,
       `supports_answer_max`, `chars_per_token`, role-aware `resolve_effort()`, and self-learning HTTP 400
       effort-enum fallback so `max -> xhigh -> high` or effort stripping happens automatically without 400 loops).
     - `--profile mac-metal`: Apple Silicon unified-memory defaults (`:8891 -> :8890`, `CONSENSUS_N=2`,
       `CONSENSUS_MAX_PARALLEL=1`, `NONTOOL_CONSENSUS_N=2`, `NONTOOL_PARALLEL_ESCALATE=0`,
       `PRESUBMIT_CRITIQUE_MAX_TOKENS=16384`, `UPSTREAM_TIMEOUT_S=1200.0`) preventing Metal multi-stream
       bandwidth collapse while keeping `5090` and `6000` profiles 100% unchanged.
  2. KV-Prefix-Safe 4-Tier Turn Router + Anti-Loop Escape (Agent/Tool Mode):
     - CRITICAL KV INVARIANT: Never flips rendered chat-template `reasoning_effort` mid-conversation.
       * When `engine_has_0079=1`: `0079` locks the `"auto"` chat template to the server's max/deep template effort,
         so `"auto"` and deep effort (`max` on Inkling2, `xhigh` on Qwen4 MoE) render bit-exact identical prompts.
         - Routine exploration / read turns (Tier 0, >=2 assistant turns): `reasoning_effort="auto"` with
           `ADAPTIVE_FLOOR_EXPLORE` (1024) `adaptive_min_budget` (only attached when resolved effort is `"auto"`).
         - Hard/critical turns (`DEEP_TURN_MAX_EFFORT=1`, `DEEP_EFFORT_TIERS=initial_plan,edit,post_error,consec_error,tier2_critical,presubmit`):
           actuates deep effort (`caps.resolve_effort("agent_deep")` / `"critique_deep"`) bypassing `"auto"` early-exit gates;
           when `DEEP_TURN_MAX_EFFORT=0`, uses `reasoning_effort="auto"` with dynamic `adaptive_min_budget` floors.
       * When `engine_has_0079=0` (backends without native 0079 / Qwen4 MoE / generic): sends constant model-appropriate
         `reasoning_effort` (`max` on Inkling2, `xhigh` on Qwen4 MoE) on ALL agent turns and varies
         `thinking_budget` when supported (Tier 0: 1024, Tier 1: 4096, Tier 2-3: TOOL_THINK_BUDGET).
     - Anti-Loop Escape (`DISABLE_STUCK_QUORUM=1`, `ANTI_REPEAT_ON_STUCK=1` default): NEVER runs majority-vote
       Quorum-2 on `stuck_repeated_cmd_or_error`, `consecutive_poll_loop`, `interleaved_poll_loop`, or
       `late_trajectory_wrapup` (preventing p -> 3p^2 - 2p^3 mode amplification). Runs clean N=1 first and,
       ONLY on repeats, samples non-sharpened escape candidates strictly preferring valid non-repeating actions.
     - Detached background launch penalty defaults OFF (`BG_DETACH_PENALTY=0`, opt-in e.g. `0.30`).
  3. Tier 3 Pre-Submit Spec-vs-Diff Critique Gate:
     - Defaults OFF (`PRESUBMIT_SPEC_CRITIQUE=0`, `PRESUBMIT_AUDIT_ENABLE=0`) and remains cleanly opt-in
       for reproducibility (`PRESUBMIT_SPEC_CRITIQUE=1` auto-enables the Tier-3 gate).
  4. Minimal Pass-Through + 210K Quantized Compaction Mode (`PROXY_MINIMAL_MODE=1`, DEFAULT via `from_env()`):
     - Disables ALL consensus/Quorum-2 voting, ALL Tier-3 critique/audit, ALL forced-reasoning injection,
       and ALL proxy-side loop-guard intervention (preserving natural zero-reasoning fast reads), performing
       ONLY live-calibrated watermark-quantized context compaction near 210K tokens (`CONTEXT_COMPACT_TOKEN_LIMIT=210000`)
       preserving `msgs[0]` & `msgs[first_user_idx]` + transparent pass-through + KV-invariant effort handling
       + accurate telemetry. Opt in to full 4-tier consensus mode via `PROXY_MINIMAL_MODE=0` or `--consensus-mode`.
  5. Non-Tool / General Chat & Reasoning Mode:
     - Native `0079` `reasoning_effort="auto"` (or model-profile `nontool_fast -> nontool_esc`) + isolated `run_python`,
       with capability-gated `NONTOOL_LONGCTX_MIN_BUDGET=4096` floor on >=40K-char prompts.
  6. Battle-Tested Resilience & Telemetry Integrity:
     - Exact `reasoning_tokens` accounting (preserves genuine `0` reasoning-token turns without clobbering to `ctok`).
     - Deterministic `tools` & historical `tool_calls` canonicalization + JSON repair (including double-encoded args).
     - Inline `<think>...</think>` streaming fallback splitter when upstream omits `reasoning_content`.
     - Real-time SSE `LOOP_GUARD=1` rumination, content, unclosed `<tool_call>`, and per-index `tool_calls` args abort + capability-gated retry.
     - Live `usage.prompt_tokens`-calibrated, watermark-quantized KV-preserving `CONTEXT_COMPACT=1` compacting
       both bulky tool/user messages AND stale assistant `reasoning_content`, plus clamp-first universal HTTP 400 recovery.
     - DeepConf tail fallback, hollow-stream 1x retry, backend failover, and single-stream direct fallback.
"""

from __future__ import annotations

import argparse
import ast
from collections import OrderedDict, defaultdict
import concurrent.futures
import dataclasses
import hashlib
import hmac
import http.client
import http.server
import json
import math
import os
from pathlib import Path
import queue
import re
import resource
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


def _read_release_version() -> str:
    here = Path(__file__).resolve()
    for vpath in (here.parent / "VERSION", here.parent.parent / "VERSION"):
        try:
            if vpath.is_file():
                val = vpath.read_text(encoding="utf-8").strip()
                if val:
                    return val
        except Exception:
            pass
    return "1.0.2"


def _read_git_sha() -> Optional[str]:
    try:
        repo_root = Path(__file__).resolve().parent.parent
        r = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if r.returncode == 0:
            sha = r.stdout.strip()
            if sha:
                return sha
    except Exception:
        pass
    return None


RELEASE_VERSION = _read_release_version()
GIT_SHA = _read_git_sha()
PROXY_VERSION = f"dunno-proxy/{RELEASE_VERSION}"
PROXY_SHORT_VERSION = RELEASE_VERSION

_NO_QUORUM_TIER2_REASONS = frozenset({
    "stuck_repeated_cmd_or_error",
    "consecutive_poll_loop",
    "interleaved_poll_loop",
    "late_trajectory_wrapup",
})


# ---------------------------------------------------------------------------
# General-Purpose Patterns (100% Repo/Benchmark/Language-Agnostic)
# ---------------------------------------------------------------------------

EXPLICIT_EFFORTS = frozenset({"off", "none", "minimal", "low", "medium", "high", "xhigh", "max"})
AUTO_EFFORTS = frozenset({"auto", "default"})
KNOWN_EFFORT_ORDER = ("max", "xhigh", "high", "medium", "low", "minimal", "none", "off")
_OFF_EFFORTS = frozenset({"none", "off"})

_DIRECT_SUFFIX = "-direct"
_AUTO_SUFFIX = "-auto"
_CONSENSUS_SUFFIX = "-consensus"

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)
_BASH_FENCE_RE = re.compile(r"```(?:bash|sh|shell|zsh)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_PY_LANG_TAGS = frozenset({"python", "py", "python3"})
_PY_START_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+\w+\s*\(|class\s+\w+|import\s+\w+|from\s+[\w.]+\s+import\s+)",
    re.M,
)

_FA_RE = re.compile(r"(?im)^\s*FINAL_ANSWER\s*[:：]\s*(.+?)\s*$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*```", re.S)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")

_HEDGING_RE = re.compile(
    r"(?i)\b(?:"
    r"i(?:'m| am)\s+(?:not\s+(?:entirely\s+|completely\s+|fully\s+|100%\s+)?(?:sure|certain|confident)|unsure|uncertain)"
    r"|i\s+(?:cannot|can't)\s+(?:be\s+(?:sure|certain)|determine|confirm|verify)"
    r"|(?:hard|difficult)\s+to\s+(?:say|tell)\s+(?:for\s+sure|with\s+certainty)"
    r"|my\s+best\s+guess"
    r"|(?:this|that|it)\s+(?:might|may|could)\s+be\s+(?:wrong|incorrect)"
    r"|probably\s+(?:wrong|incorrect)"
    r"|unable\s+to\s+(?:verify|confirm|determine)"
    r")\b"
)

_NONZERO_EXIT_RE = re.compile(
    r"(?i)(?:"
    r"(?:return[_\s]?code|exit[_\s]?(?:code|status))\s*[:=]\s*(?:-?[1-9]\d*)"
    r"|\"(?:returncode|exit_code|exitCode)\"\s*:\s*(?:-?[1-9]\d*)"
    r"|exited\s+with\s+(?:code|status)\s+(?:-?[1-9]\d*)"
    r")"
)
_ZERO_EXIT_RE = re.compile(
    r"(?i)(?:"
    r"(?:return[_\s]?code|exit[_\s]?(?:code|status))\s*[:=]\s*0\b"
    r"|\"(?:returncode|exit_code|exitCode)\"\s*:\s*0\b"
    r"|exited\s+with\s+(?:code|status)\s+0\b"
    r")"
)
_STRICT_RC0_TEST_FAILURE_RE = re.compile(
    r"(?:"
    r"^FAILED\s+\S+"
    r"|^(?:===|---)\s*FAIL:\s+\S+"
    r"|^FAIL\t\S+"
    r"|^FAIL\s+\S+\.(?:test|spec)\.[A-Za-z0-9]+"
    r"|^\s*Tests:\s+(?:.*\b)?[1-9]\d*\s+failed\b"
    r"|^[ \t]*=+[ \t]*[1-9]\d*[ \t]+failed(?:,[ \t]+\d+[ \t]+passed)?[^\r\n]*=[ \t]*$"
    r"|^\s*FAILED\s+\((?:failures|errors)=[1-9]\d*"
    r"|^\s*[1-9]\d*\s+failing\b"
    r"|^Traceback \(most recent call last\):[\s\S]{0,1200}^AssertionError(?::|\s|$)"
    r")",
    re.M,
)
_HARD_FAILURE_RE = re.compile(
    r"(?:"
    r"\bFAILED\b"
    r"|\bFAIL:"
    r"|^FAIL\t"
    r"|^\s*FAIL\s+\S+"
    r"|\bAssertionError\b"
    r"|Traceback \(most recent call last\):"
    r"|\b[1-9]\d*\s+failed\b"
    r"|\b(?:TypeError|ValueError|KeyError|AttributeError|ImportError|ModuleNotFoundError|"
    r"SyntaxError|NameError|RuntimeError|IndexError|ZeroDivisionError|RecursionError|"
    r"FileNotFoundError|PermissionError|OSError|CalledProcessError|TimeoutError|"
    r"ReferenceError|RangeError|URIError|EvalError)\s*:"
    r"|UnhandledPromiseRejection"
    r"|\bSegmentation fault\b"
    r"|\bpanic:\s"
    r"|goroutine\s+\d+\s+\[running\]:"
    r"|\berror\s+TS\d+:"
    r"|\berror\[E\d+\]:"
    r"|\.go:\d+:\d+:\s+"
    r"|:\d+:\d+:\s+error:\s"
    r"|\bfatal error:"
    r"|\bcompilation failed\b"
    r"|\bbuild failed\b"
    r"|\bERROR:\s"
    r"|\bERR!\s"
    r")",
    re.M,
)
_SOFT_ERROR_RE = re.compile(
    r"(?i)(?:"
    r"\berror\s*:"
    r"|\bno such file or directory\b"
    r"|\bcommand not found\b"
    r"|\bpermission denied\b"
    r"|\binvalid (?:argument|syntax|json|parameter|option)\b"
    r"|\bexception\b"
    r")"
)

_SUBMIT_MARKER_RE = re.compile(
    r"(?:COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT|SUBMIT_FINAL_OUTPUT)",
    re.I,
)
_SUBMIT_TOOL_RE = re.compile(r"(?i)^(?:submit|complete_task|finish|final_answer)$")

_POLL_CMD_RE = re.compile(
    r"(?is)^\s*(?:"
    r"sleep\s+\d+(?:\.\d+)?(?:\s*(?:&&|;|\|\|)\s*.*)?"
    r"|(?:while\s+.*sleep\s+\d+.*)"
    r"|(?:(?:ps|jobs|pgrep|kill\s+-0)\b.*&&\s*sleep\s+\d+)"
    r")$"
)
_SLEEP_ANY_RE = re.compile(r"(?i)(?:^|[;&|]\s*)sleep\s+\d+")
_BG_AMP_RE = re.compile(r"(?<![<>&|])&(?![>&])")
_BG_DETACH_LAUNCH_RE = re.compile(r"(?i)(?:(?:^|[;&|]\s*)(?:nohup|setsid)\b|\bdisown\b)")
_BG_AFTER_WAIT_KILL_RE = re.compile(r"(?i)(?:^|[;&|\s])(?:wait|kill)\b")
_TMP_PATH_RE = re.compile(r"/(?:var/)?tmp/[^\s|&;'\"]+")
_CLI_USAGE_ERR_RE = re.compile(
    r"(?i)(?:unrecognized arguments?:|unknown flag:|flag provided but not defined|command not found|invalid option --|error:\s+no such option)"
)

_EDIT_TOOL_NAME_RE = re.compile(
    r"(?i)(?:edit|write|patch|replace|modify|update|create|delete|remove|apply|insert|rename|move|save|commit)"
)
_READ_TOOL_NAME_RE = re.compile(
    r"(?i)(?:read|view|get|list|ls|find|search|grep|glob|cat|head|tail|inspect|stat|show|open|outline|status|diff|log)"
)
_PRESUBMIT_NUDGE_MARKERS = (
    "PRE-SUBMIT REVIEW REJECTED",
    "Before submitting, verify these untested/contradicted requirements:",
)
_SHELL_EDIT_CMD_RE = re.compile(
    r"(?i)(?:"
    r"\bsed\s+-[a-z]*i\b"
    r"|\bperl\s+-[a-z]*i"
    r"|\btee\s+(?:-a\s+)?[^\s|&;]+"
    r"|\bpatch\s+-"
    r"|\bapply_patch\b"
    r"|\bgit\s+(?:apply|commit|checkout|reset|revert|am|cherry-pick|mv|rm)\b"
    r"|(?<![-\w])(?:mv|cp|rm|mkdir|touch|chmod|ln)\s+"
    r"|\bgo\s+mod\s+(?:edit|tidy)\b"
    r"|(?:^|[^0-9>&])>>?\s*(?!/dev/null\b)[A-Za-z0-9_./~$-]"
    r")"
)
_CODE_EDIT_CMD_RE = re.compile(
    r"(?i)(?:"
    r"\bcat\s*<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?\s*>>?"
    r"|open\s*\([^)]*,\s*(?:mode\s*=\s*)?['\"][rbtU]*[wax+][rbtU]*['\"]"
    r"|\.write_text\s*\(|\.write_bytes\s*\(|\.writelines\s*\("
    r")"
)
_TMP_REDIRECT_RE = re.compile(r"(?:^|(?<=[^0-9>&]))>>?[ \t]*/(?:var/)?tmp/[^\s|&;]+")
_TMP_TEE_RE = re.compile(r"(?i)\btee(?:\s+-a)?\s+/(?:var/)?tmp/[^\s|&;]+")
_EDIT_CMD_RE = re.compile(
    r"(?i)(?:"
    r"\bsed\s+-[a-z]*i\b"
    r"|\bperl\s+-[a-z]*i"
    r"|\btee\s+(?:-a\s+)?[^\s|&;]+"
    r"|\bcat\s*<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?\s*>>?"
    r"|\bpatch\s+-"
    r"|\bapply_patch\b"
    r"|\bgit\s+(?:apply|commit|checkout|reset|revert|am|cherry-pick|mv|rm)\b"
    r"|(?<![-\w])(?:mv|cp|rm|mkdir|touch|chmod|ln)\s+"
    r"|\bgo\s+mod\s+(?:edit|tidy)\b"
    r"|open\s*\([^)]*,\s*(?:mode\s*=\s*)?['\"][rbtU]*[wax+][rbtU]*['\"]"
    r"|\.write_text\s*\(|\.write_bytes\s*\(|\.writelines\s*\("
    r"|(?:^|[^0-9>&])>>?\s*(?!/dev/null\b)[A-Za-z0-9_./~$-]"
    r")"
)
_TEST_CMD_RE = re.compile(
    r"(?i)(?:^|[;&|]\s*|&&\s*|\|\|\s*)(?:(?:[A-Z_][A-Z0-9_]*=[^\s]+\s+)*)(?:timeout\s+\S+\s+)?(?:"
    r"(?:python3?|uv\s+run|poetry\s+run|pipenv\s+run)\s+(?:-m\s+)?(?:pytest|unittest|nose|doctest)"
    r"|pytest\b|py\.test\b|tox\b|nox\b|rspec\b|bundle\s+exec\s+rspec\b|ctest\b|jest\b|vitest\b|mocha\b|ginkgo\b|phpunit\b"
    r"|go\s+(?:test|build|vet)\b"
    r"|cargo\s+(?:test|check|build)\b"
    r"|dotnet\s+(?:test|build)\b"
    r"|(?:npm|yarn|pnpm|bun)\s+(?:(?:--cwd\s+\S+|workspace\s+\S+)\s+)*(?:run\s+)?(?:test[^\s]*|jest|vitest|mocha|build|check|typecheck|tsc|lint)\b"
    r"|npx\s+(?:jest|vitest|tsc|mocha|eslint)\b"
    r"|node\s+(?:--test\b|test\b)"
    r"|make\s+(?:test|check|build)\b"
    r"|(?:mvn|gradle|\./gradlew)\s+(?:test|check|build)\b"
    r"|(?:python3?|node|sh|bash)\s+[^\s]*(?:test|verify|check|repro)[^\s]*"
    r")"
)
_READ_CMD_RE = re.compile(
    r"(?i)^\s*(?:(?:[A-Z_][A-Z0-9_]*=[^\s]+\s+)*)(?:"
    r"ls|ll|cat|head|tail|nl|sed\s+-n|grep|egrep|fgrep|rg|ag|ack|find|fd|wc|pwd|which|whereis|"
    r"file|stat|tree|awk|cut|sort|uniq|tr|env|printenv|id|uname|df|du|ps|jobs|echo|"
    r"git\s+(?:status|log|diff|show|branch|rev-parse|ls-files|grep|blame)"
    r")\b"
)
_SEARCH_CMD_RE = re.compile(
    r"(?i)^\s*(?:(?:[A-Z_][A-Z0-9_]*=[^\s]+\s+)*)(?:"
    r"rg|grep|egrep|fgrep|ag|ack|find|fd|git\s+(?:grep|log|diff|show|blame)"
    r")\b"
)

_DIRTY_SHIM_RE = re.compile(
    r"(?i)(?:"
    r"replace\s+[^\s]+=['\"]?/tmp/"
    r"|-replace\s+[^\s]+=['\"]?/tmp/"
    r"|ln\s+-s[f]?\s+/tmp/"
    r"|/tmp/(?:shim|stub|fake)"
    r"|\bgo\s+work\s+(?:init|use|edit)\b"
    r"|(?:>>?|tee\s+(?:-a\s+)?|touch\s+|open\s*\([^)]*['\"])[^\n]*\bgo\.work\b"
    r"|\bGOWORK\s*="
    r"|third_party/[^\s]*(?:shim|stub|fake)"
    r"|(?:mkdir\s+-p|>>?|tee\s+(?:-a\s+)?|cp\s+[^\n]+|mv\s+[^\n]+|open\s*\([^)]*['\"])[^\n]*\bthird_party/"
    r")"
)

_TRANSIENT_ERR_RE = re.compile(
    r"(?:GraphNotPermitted|round failed|streams?\s+fail|hollow stream|without choices|"
    r"empty upstream stream|upstream stream failed|upstream failed|connection reset|"
    r"broken pipe|remote end closed|bad gateway|service unavailable|internal server error)",
    re.I,
)
_UNSUPPORTED_0079_RE = re.compile(
    r"(?:reasoning_effort|adaptive_min_budget|unknown.*effort|invalid.*effort|\"auto\"|'auto')",
    re.I,
)
_UNSUPPORTED_EFFORT_RE = re.compile(
    r"(?:reasoning_effort|invalid.*effort|unknown.*effort|unsupported.*effort|"
    r"effort.*(?:must be|expected one of|not (?:a )?valid|invalid|unsupported)|"
    r"extra inputs are not permitted.*reasoning_effort)",
    re.I,
)
_EFFORT_FIELD_FORBIDDEN_RE = re.compile(
    r"(?:extra inputs are not permitted.*reasoning_effort|"
    r"unknown (?:field|parameter|argument).*reasoning_effort|"
    r"reasoning_effort.*(?:not supported|unsupported field|unexpected keyword))",
    re.I,
)
_EFFORT_ENUM_CLAUSE_RE = re.compile(
    r"(?:must be|expected one of|allowed(?: values)?(?: are|:)?|valid(?: values)?(?: are|:)?|one of)\s*[:=]?\s*([^\n.;]+)",
    re.I,
)

_CTX_MAX_REPLY_RE = re.compile(
    r"(?:request at most (\d+) reply tokens|"
    r"can only afford (\d+) (?:completion |output )?tokens|"
    r"at most (\d+) (?:completion|output) tokens)",
    re.I,
)
_CTX_OVERFLOW_RE = re.compile(
    r"(?:leaves no room for a reply|exceeds the context window|context_length_exceeded|"
    r"maximum context length is \d+ tokens|"
    r"input length \d+ exceeds max(?:imum)? context length|"
    r"exceeds the available context size|"
    r"'max_tokens' or 'max_completion_tokens' is too large)",
    re.I,
)
_CTX_MAX_LEN_RE = re.compile(
    r"(?:maximum context length is (\d+) tokens|"
    r"max(?:imum)? context length(?: is| of)? (\d+)|"
    r"available context size(?:\s*\((\d+)\)|\s+of\s+(\d+)))",
    re.I,
)
_CTX_PROMPT_TOK_RE = re.compile(
    r"(?:(?:rendered prompt|prompt) has (\d+) tokens|"
    r"your request has (\d+) input tokens|"
    r"\((\d+) in the messages,|"
    r"input length (\d+) exceeds|"
    r"request \((\d+) tokens\) exceeds)",
    re.I,
)

_PY_TOOL_ADDENDUM = (
    "\n\n[TOOL AVAILABLE: run_python]\n"
    "You have an isolated `run_python` tool (Python 3 stdlib; 15-second timeout). "
    "Use `run_python` whenever exact numerical computation, combinatorics, logic verification, "
    "or testing code against edge cases helps. Keep tool usage concise (1-4 scripts). "
    "When verified, STOP calling tools and output ONLY your clean final answer in the exact "
    "format requested by the user."
)
_PY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute a self-contained Python 3 script in an isolated sandbox (15s timeout, no network) "
                "and return stdout/stderr."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete Python 3 script to execute."}
                },
                "required": ["code"],
            },
        },
    }
]

_ACTION_ARBITER_SYS = (
    "You are an impartial software-engineering action arbiter. You receive the user's task, "
    "recent execution context, and numbered candidate next actions (Candidate 1, Candidate 2, ...) "
    "that disagreed. Pick the single safest, most effective, non-repeating next action that makes "
    "real progress toward a clean, verified solution. End your response with a single line: CHOICE: <number>."
)

_PRESUBMIT_SPEC_CRITIQUE_SYS = (
    "You are an independent, adversarial pre-submission spec-vs-diff code critic. "
    "You have NO tools available. NEVER output `<tool_call>`, XML tool markup, or function calls — "
    "respond in plain text / Markdown only.\n"
    "You receive ONLY: (1) the original user request / problem statement, "
    "(2) the observed code diffs or edited snippets (with automated verification flags), and "
    "(3) the observed test / verification outputs from tool history.\n"
    "Audit the proposed edits strictly against every explicit requirement and edge case stated in "
    "the user's request — do NOT invent speculative nitpicks or style preferences.\n"
    "Produce a concise structured checklist (JSON object OR numbered lines) mapping each explicit requirement "
    "and edge case from the user's request to one of: VERIFIED, UNVERIFIED, or CONTRADICTED.\n"
    "Also check: (a) whether relevant tests/builds ran AFTER the final edit, "
    "(b) whether any temporary/shim artifacts (`/tmp/` shims, unrequested `third_party/` stubs, `go.work` overrides) remain, and "
    "(c) if the diff modified or deleted assertions in an existing test file, whether that test edit is explicitly "
    "requested by the specification or is weakening an existing test to mask a production-code regression (REJECT if it masks a regression).\n"
    "End with a plain final verdict line (no Markdown bold/headings around VERDICT):\n"
    "  - If all explicit requirements and edge cases are reasonably satisfied and verified, output:\n"
    "VERDICT: APPROVE\n"
    "  - ONLY if 1-3 concrete explicit requirements or edge cases are UNVERIFIED or CONTRADICTED "
    "(or edits are unverified / existing tests were weakened to mask a bug / dirty shims remain), output:\n"
    "VERDICT: REJECT: <concise 1-line summary>\n"
    "Optionally include ONE safe ```bash ... ``` verification command."
)

_PRESUBMIT_AUDIT_SYS = (
    "You are an independent, conservative pre-submission code & verification auditor. "
    "You have NO tools available. NEVER output `<tool_call>`, XML tool markup, or function calls — "
    "respond in plain text only.\n"
    "You receive the original user request, automated verification signals, actual code diffs/edit commands, "
    "and recent test/verification outputs right before the agent submits its final solution.\n"
    "Audit ONLY three strictly general criteria:\n"
    "  (a) Does the actual code diff/edits cover every explicit requirement and edge case in the user's request "
    "(without weakening existing unit test assertions to mask a regression)?\n"
    "  (b) Were relevant tests/builds (e.g., pytest, go test, yarn jest, npm test, cargo test, unittest, node test, make test) "
    "actually executed and passing AFTER the final file edit?\n"
    "  (c) Is the workspace/diff clean with zero leftover temporary/shim artifacts (`/tmp/` shims, unrequested `third_party/` stubs, `go.work` overrides, debug test files)?\n"
    "Do NOT invent speculative nitpicks or style preferences. You MUST output an explicit plain verdict on the first line (no Markdown bold/headings):\n"
    "  - If everything is reasonably satisfied and verified, or you cannot point to a concrete actionable gap, output ONLY:\n"
    "VERDICT: APPROVE\n"
    "  - ONLY if you identify a concrete, indisputable unverified edit, weakened test, dirty/shim artifact, or missing requirement/edge case, output:\n"
    "VERDICT: INTERCEPT: <one-line concrete reason>\n"
    "followed by ONE safe, concrete bash command inside a ```bash ... ``` block to verify or fix it."
)

_POLL_BREAKER_MSG = (
    "The previous turns already polled a background process; do not run another sleep/poll command — "
    "either wait synchronously in one command, inspect concrete error output, or take the next productive step."
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _parse_float_list(raw: str, default: Tuple[float, ...]) -> Tuple[float, ...]:
    vals: List[float] = []
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return tuple(vals) if vals else default


def _parse_str_list(raw: Optional[str], default: Tuple[str, ...]) -> Tuple[str, ...]:
    if raw is None:
        return default
    vals = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    return tuple(vals)


_DEFAULT_DEEP_EFFORT_TIERS: Tuple[str, ...] = (
    "initial_plan",
    "edit",
    "post_error",
    "consec_error",
    "tier2_critical",
    "presubmit",
)


def _env_opt_bool(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_opt_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _env_opt_int(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def infer_model_profile(hint: str) -> Optional[str]:
    """Infer declarative model profile from model id / name / backend metadata."""
    low = (hint or "").strip().lower()
    if not low:
        return None
    if any(tok in low for tok in ("qwen4", "qwen-4", "qwen_4", "cyber-frost", "cyber_frost", "cyberfrost")):
        return "qwen4_moe"
    if any(tok in low for tok in ("inkling", "zero-cool", "zero_cool", "zerocool")):
        return "inkling2"
    return None


def parse_allowed_efforts_from_400(raw_txt: str) -> Optional[Tuple[str, ...]]:
    """Extract allowed `reasoning_effort` enum values from an HTTP 400/422 error message."""
    txt = raw_txt or ""
    if not txt:
        return None
    if _EFFORT_FIELD_FORBIDDEN_RE.search(txt):
        return ()
    clauses = _EFFORT_ENUM_CLAUSE_RE.findall(txt)
    search_pool = clauses if clauses else [txt]
    for clause in search_pool:
        found: List[str] = []
        for tok in re.findall(r"\b(?:auto|off|none|minimal|low|medium|high|xhigh|max)\b", clause.lower()):
            if tok not in found:
                found.append(tok)
        if len(found) >= 2:
            return tuple(found)
    return None


# ---------------------------------------------------------------------------
# Backend Capabilities & Model Profiles
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class BackendCapabilities:
    """Declarative capability profile for a single inference backend/model."""

    model_profile: str = "inkling2"  # "inkling2", "qwen4_moe", "generic"
    has_0079: bool = True
    supports_adaptive_min_budget: bool = True
    supports_thinking_budget: bool = True
    supports_answer_max: bool = True
    supports_logprobs: bool = True
    supports_split_reasoning_logprobs: bool = True
    chars_per_token: float = 3.2
    supported_efforts: Tuple[str, ...] = ("auto", "none", "minimal", "low", "medium", "high", "xhigh", "max")
    effort_map: Dict[str, Optional[str]] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.effort_map:
            self.effort_map = self._default_effort_map()

    def _default_effort_map(self) -> Dict[str, Optional[str]]:
        if self.model_profile == "qwen4_moe":
            if self.has_0079:
                return {
                    "agent": "auto",
                    "agent_deep": "xhigh",
                    "nontool_fast": "auto",
                    "nontool_esc": "auto",
                    "critique": "auto",
                    "critique_deep": "xhigh",
                    "arbiter": "xhigh",
                    "direct_auto_fallback": "xhigh",
                }
            return {
                "agent": "xhigh",
                "agent_deep": "xhigh",
                "nontool_fast": "xhigh",
                "nontool_esc": "xhigh",
                "critique": "xhigh",
                "critique_deep": "xhigh",
                "arbiter": "xhigh",
                "direct_auto_fallback": "xhigh",
            }
        if self.model_profile == "generic":
            return {
                "agent": "high",
                "agent_deep": "high",
                "nontool_fast": "high",
                "nontool_esc": "high",
                "critique": "high",
                "critique_deep": "high",
                "arbiter": "high",
                "direct_auto_fallback": "high",
            }
        # inkling2 default
        if self.has_0079:
            return {
                "agent": "auto",
                "agent_deep": "max",
                "nontool_fast": "auto",
                "nontool_esc": "auto",
                "critique": "auto",
                "critique_deep": "max",
                "arbiter": "max",
                "direct_auto_fallback": "max",
            }
        return {
            "agent": "max",
            "agent_deep": "max",
            "nontool_fast": "low",
            "nontool_esc": "max",
            "critique": "max",
            "critique_deep": "max",
            "arbiter": "max",
            "direct_auto_fallback": "max",
        }

    def resolve_effort(self, role: str, requested: Optional[str] = None) -> Optional[str]:
        """Resolve a logical role or requested effort to a valid backend effort string (or None to strip)."""
        if not self.supported_efforts:
            return None
        allowed = set(self.supported_efforts)
        cand = (requested or "").strip().lower()
        if not cand:
            cand = (self.effort_map.get(role) or "").strip().lower()
        if not cand:
            cand = "auto" if self.has_0079 else ("xhigh" if self.model_profile == "qwen4_moe" else "max")
        if cand == "auto" and not self.has_0079:
            cand = (self.effort_map.get("direct_auto_fallback") or ("xhigh" if self.model_profile == "qwen4_moe" else "max"))
        if cand in allowed:
            return cand
        # Ordered fallback ladders preserving semantics without 400 loops
        if cand in _OFF_EFFORTS:
            for alt in ("none", "off"):
                if alt in allowed:
                    return alt
            return None
        if cand in ("low", "minimal"):
            ladder = ("low", "minimal", "medium", "high", "xhigh", "max")
        elif cand == "medium":
            ladder = ("medium", "high", "low", "xhigh", "max")
        elif cand == "high":
            ladder = ("high", "xhigh", "max", "medium", "low")
        elif cand == "xhigh":
            ladder = ("xhigh", "high", "max", "medium", "low")
        else:
            # "auto", "max", or unknown high tier -> step down max -> xhigh -> high -> medium -> low
            ladder = ("max", "xhigh", "high", "medium", "low", "minimal")
        for alt in ladder:
            if alt in allowed:
                return alt
        for alt in self.supported_efforts:
            if alt not in _OFF_EFFORTS:
                return alt
        return None

    def apply_400_enum_learning(self, raw_txt: str, rejected_effort: Optional[str]) -> Optional[str]:
        """Update supported_efforts from an upstream HTTP 400/422 error and return a remapped effort (or None)."""
        rej = (rejected_effort or "").strip().lower()
        parsed = parse_allowed_efforts_from_400(raw_txt)
        if parsed is not None:
            self.supported_efforts = parsed
            if "auto" not in parsed:
                self.has_0079 = False
                self.supports_adaptive_min_budget = False
        elif rej:
            if rej == "auto":
                self.has_0079 = False
                self.supports_adaptive_min_budget = False
            self.supported_efforts = tuple(e for e in self.supported_efforts if e != rej)
        self.effort_map = self._default_effort_map()
        if not self.supported_efforts:
            self.supports_adaptive_min_budget = False
            return None
        if rej == "auto":
            return self.resolve_effort("agent")
        return self.resolve_effort("agent", requested=rej if rej and rej in self.supported_efforts else None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_profile": self.model_profile,
            "has_0079": self.has_0079,
            "supports_adaptive_min_budget": self.supports_adaptive_min_budget,
            "supports_thinking_budget": self.supports_thinking_budget,
            "supports_answer_max": self.supports_answer_max,
            "supports_logprobs": self.supports_logprobs,
            "supports_split_reasoning_logprobs": self.supports_split_reasoning_logprobs,
            "chars_per_token": round(self.chars_per_token, 3),
            "supported_efforts": list(self.supported_efforts),
            "agent_effort": self.resolve_effort("agent"),
        }


def build_backend_capabilities(
    *,
    model_profile: str,
    has_0079: bool,
    supports_thinking_budget: Optional[bool] = None,
    supports_answer_max: Optional[bool] = None,
    chars_per_token: Optional[float] = None,
    effort_override: str = "",
) -> BackendCapabilities:
    mp = (model_profile or "inkling2").strip().lower()
    if mp not in ("inkling2", "qwen4_moe", "generic"):
        mp = "inkling2"

    if mp == "qwen4_moe":
        eff_tb = True if supports_thinking_budget is None else bool(supports_thinking_budget)
        eff_amax = False if supports_answer_max is None else bool(supports_answer_max)
        eff_cpt = 2.7 if chars_per_token is None else float(chars_per_token)
        sup_effs: Tuple[str, ...] = (
            ("auto", "none", "minimal", "low", "medium", "high", "xhigh", "max")
            if has_0079
            else ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        )
    elif mp == "generic":
        eff_tb = False if supports_thinking_budget is None else bool(supports_thinking_budget)
        eff_amax = False if supports_answer_max is None else bool(supports_answer_max)
        eff_cpt = 3.0 if chars_per_token is None else float(chars_per_token)
        sup_effs = ("none", "low", "medium", "high", "xhigh", "max")
    else:
        eff_tb = True if supports_thinking_budget is None else bool(supports_thinking_budget)
        eff_amax = (has_0079 if supports_answer_max is None else bool(supports_answer_max))
        eff_cpt = 3.2 if chars_per_token is None else float(chars_per_token)
        sup_effs = (
            ("auto", "none", "minimal", "low", "medium", "high", "xhigh", "max")
            if has_0079
            else ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        )

    caps = BackendCapabilities(
        model_profile=mp,
        has_0079=bool(has_0079),
        supports_adaptive_min_budget=(bool(has_0079) and mp != "generic"),
        supports_thinking_budget=eff_tb,
        supports_answer_max=eff_amax,
        supports_logprobs=(mp != "qwen4_moe"),
        supports_split_reasoning_logprobs=(mp not in ("generic", "qwen4_moe")),
        chars_per_token=max(1.5, min(6.0, eff_cpt)),
        supported_efforts=sup_effs,
    )
    ov = (effort_override or "").strip().lower()
    if ov:
        if ov in ("strip", "unset"):
            caps.supported_efforts = ()
            caps.effort_map = {k: None for k in caps.effort_map}
            caps.supports_adaptive_min_budget = False
        else:
            if ov not in caps.supported_efforts:
                caps.supported_efforts = tuple(list(caps.supported_efforts) + [ov])
            for k in list(caps.effort_map.keys()):
                caps.effort_map[k] = ov
            if ov != "auto":
                caps.supports_adaptive_min_budget = False
    return caps


# ---------------------------------------------------------------------------
# Configuration & Thread-Safe Metrics
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class DunnoProxyConfig:
    bind: str = "127.0.0.1"
    port: Optional[int] = None
    profile: str = "5090"  # "5090", "6000", or "mac-metal"
    model_profile: str = "auto"  # "auto", "inkling2", "qwen4_moe", or "generic"
    backend: Optional[str] = None
    backend_name: str = ""
    backend_model: str = ""
    secondary_backend: str = ""
    secondary_backend_name: str = ""
    secondary_backend_model: str = ""
    engine_has_0079: str = "auto"  # "0", "1", or "auto"
    supports_thinking_budget: Optional[bool] = None
    supports_answer_max: Optional[bool] = None
    chars_per_token: Optional[float] = None
    default_effort_override: str = ""
    api_key: str = ""
    upstream_api_key: str = ""
    default_auto_effort: bool = True

    # 4-Tier Agentic Turn Router knobs
    tier0_budget: int = 1024
    tier1_budget: int = 4096
    tier2_min_budget: int = 8192
    tool_think_budget: int = 20480
    tool_answer_max: int = 8192
    tier0_suppress_deepconf: bool = True
    tier1_escalate_rtok: int = 16000
    late_turn_threshold: int = 92

    # 2A: Universal Dynamic Effort Floor Escalation (0079 adaptive_min_budget), Deep-Turn Actuation & Optional min_p
    adaptive_floor_explore: int = 1024
    adaptive_floor_edit: int = 12288
    adaptive_floor_error: int = 20480
    adaptive_floor_consec_error: int = 32768
    adaptive_floor_presubmit: Optional[int] = None
    deep_turn_max_effort: bool = True
    deep_effort_tiers: Tuple[str, ...] = _DEFAULT_DEEP_EFFORT_TIERS
    thinking_min_p: float = 0.0  # 0.0 = disabled / passthrough caller min_p
    min_p_bv_guard: bool = True  # enforce top_k in 1..64 + warn when min_p>0 or top_p<1 so Block Verification is never silently disabled
    bv_safe_top_k: int = 64  # max mini_bv.law_k (1..64) applied by min_p_bv_guard

    # Consensus & Scoring knobs
    consensus_n_5090: Optional[int] = None
    consensus_max_parallel: Optional[int] = None  # 0 = full parallel; 1 = serial Metal lanes
    consensus_temps: Tuple[float, ...] = (0.6, 0.7, 0.8)
    quorum_cancel: bool = True
    disable_stuck_quorum: bool = True
    anti_repeat_on_stuck: bool = True
    stuck_escape_n: int = 2
    allow_arbiter: bool = False
    dc_mean_thr: float = -1.05
    dc_tail_thr: float = -1.20
    dc_beta: float = 5.0
    primary_tie_margin: float = 0.05
    anti_repeat_penalty: float = 0.05
    anti_poll_penalty: float = 0.05
    active_poll_penalty: float = 0.01
    bg_detach_penalty: float = 0.0  # 0.0 = disabled (opt-in e.g. 0.30)
    anti_micro_read_penalty: float = 0.20
    forward_progress_edit_boost: float = 1.25
    forward_progress_verify_boost: float = 1.25
    forward_progress_search_boost: float = 1.12
    forward_progress_new_file_boost: float = 1.15
    forward_progress_wider_slice_boost: float = 1.08
    poll_loop_breaker: bool = True
    poll_breaker_budget: int = 1024
    arbiter_budget: int = 3072
    arbiter_max_tokens: int = 4096

    # Tier 3 Pre-Submit Adversarial Audit & Spec-vs-Diff Critique Gate (default OFF; opt-in)
    presubmit_audit_enable: Optional[bool] = None
    presubmit_spec_critique: bool = False
    presubmit_spec_max_intercepts: int = 2
    presubmit_max_intercepts: int = 2
    presubmit_hard_max_intercepts: int = 4
    presubmit_audit_budget: int = 4096
    presubmit_audit_max_tokens: int = 6144
    presubmit_critique_max_tokens: Optional[int] = None
    presubmit_cache_max: int = 2048

    # Non-Tool / General Chat & Reasoning knobs
    nontool_dual_gated: bool = True
    nontool_py_tool: bool = True
    nontool_py_max_turns: int = 6
    nontool_py_timeout_s: int = 15
    nontool_longctx_chars: int = 40000
    nontool_longctx_min_budget: int = 4096
    nontool_fast_rtok_5090: int = 4096
    nontool_fast_rtok_6000: int = 9216
    nontool_low_conf_thr: float = -0.55
    nontool_consensus_n: Optional[int] = None
    nontool_parallel_escalate: Optional[bool] = None

    # Minimal Mode (pure passthrough + 210K quantized context compaction + telemetry ONLY)
    proxy_minimal_mode: bool = False

    # Resilience & Transport knobs
    loop_guard: bool = True
    context_compact: bool = True
    context_compact_ratio: float = 0.92
    context_compact_trigger_tokens: int = 0  # 0 = auto (210000 in minimal mode, else ratio * context_window)
    context_compact_step: int = 8
    context_compact_min_yield_chars: int = 24000
    compact_structured: bool = True
    compact_delete_only: bool = False
    small_cap_think_guard: bool = True
    context_window: int = 262144
    upstream_retry_once: bool = True
    sse_early_headers_sec: Optional[float] = None
    upstream_timeout_s: Optional[float] = None
    verbose: bool = True

    def __post_init__(self) -> None:
        raw_profile = str(self.profile or "5090").strip().lower()
        if raw_profile in ("metal", "mac_metal", "mac-metal"):
            raw_profile = "mac-metal"
        if raw_profile not in ("5090", "6000", "mac-metal"):
            raw_profile = "5090"
        self.profile = raw_profile

        raw_mp = str(self.model_profile or "auto").strip().lower()
        if raw_mp in ("qwen4", "qwen4-moe", "qwen4_moe", "cyber-frost", "cyber_frost"):
            raw_mp = "qwen4_moe"
        elif raw_mp in ("inkling", "inkling2", "inkling-2"):
            raw_mp = "inkling2"
        elif raw_mp not in ("auto", "inkling2", "qwen4_moe", "generic"):
            raw_mp = "auto"
        self.model_profile = raw_mp

        is_metal = self.profile == "mac-metal"
        if self.port is None:
            self.port = 8891 if is_metal else (8888 if self.profile == "6000" else 8897)
        if not self.backend:
            self.backend = (
                "http://127.0.0.1:8890"
                if is_metal
                else ("http://127.0.0.1:8889" if self.profile == "6000" else "http://127.0.0.1:8899")
            )
        self.backend = self.backend.rstrip("/")
        self.secondary_backend = (self.secondary_backend or "").strip().rstrip("/")
        self._explicit_backend_name = bool(self.backend_name)
        if not self.backend_name:
            if self.model_profile == "qwen4_moe":
                self.backend_name = "Qwen4-35B-A3B"
            else:
                self.backend_name = "Inkling-2-Mini-Derisked"
        if not self.secondary_backend_name:
            self.secondary_backend_name = "Inkling-2-Mini-Derisked"
        self.engine_has_0079 = str(self.engine_has_0079 if self.engine_has_0079 is not None else "auto").strip().lower()
        if self.engine_has_0079 not in ("0", "1", "auto"):
            self.engine_has_0079 = "auto"

        if self.consensus_n_5090 is None:
            self.consensus_n_5090 = 2 if is_metal else 3
        self.consensus_n_5090 = max(2, int(self.consensus_n_5090))

        if self.consensus_max_parallel is None:
            self.consensus_max_parallel = 1 if is_metal else 0
        self.consensus_max_parallel = max(0, int(self.consensus_max_parallel))

        if self.nontool_consensus_n is None:
            self.nontool_consensus_n = 2 if is_metal else 3
        self.nontool_consensus_n = max(2, int(self.nontool_consensus_n))

        if self.nontool_parallel_escalate is None:
            self.nontool_parallel_escalate = False if is_metal else True

        if self.presubmit_critique_max_tokens is None:
            self.presubmit_critique_max_tokens = 16384

        if self.adaptive_floor_presubmit is None:
            self.adaptive_floor_presubmit = 12288 if is_metal else 32768
        self.adaptive_floor_presubmit = max(256, int(self.adaptive_floor_presubmit))

        if self.sse_early_headers_sec is None:
            self.sse_early_headers_sec = 10.0 if is_metal else 15.0

        if self.upstream_timeout_s is None:
            self.upstream_timeout_s = 1200.0 if is_metal else 600.0

        self.stuck_escape_n = max(1, int(self.stuck_escape_n))
        if self.presubmit_audit_enable is None:
            self.presubmit_audit_enable = bool(self.presubmit_spec_critique)
        else:
            self.presubmit_audit_enable = bool(self.presubmit_audit_enable)
        self.context_compact_trigger_tokens = max(0, int(self.context_compact_trigger_tokens))
        self.context_compact_min_yield_chars = max(1, int(self.context_compact_min_yield_chars))

    @property
    def has_dual_checkpoint(self) -> bool:
        return bool(self.profile == "6000" and self.secondary_backend)

    @property
    def default_chars_per_token(self) -> float:
        if self.chars_per_token is not None:
            return max(1.5, min(6.0, float(self.chars_per_token)))
        if self.model_profile == "qwen4_moe":
            return 2.7
        if self.model_profile == "generic":
            return 3.0
        return 3.2

    @property
    def effective_compact_token_limit(self) -> int:
        ratio_lim = int(self.context_window * self.context_compact_ratio)
        if self.context_compact_trigger_tokens > 0:
            return min(ratio_lim, int(self.context_compact_trigger_tokens))
        if self.proxy_minimal_mode:
            return min(ratio_lim, 210000)
        return ratio_lim

    @property
    def effective_compact_hard_overflow_tokens(self) -> int:
        """Hard-overflow safety ceiling (~250K on 262,144 window) above which min-yield pinning yields to safety."""
        tok_lim = self.effective_compact_token_limit
        safety_margin = min(12144, max(256, self.context_window // 20))
        hard_cap = min(int(self.context_window * 0.954), max(tok_lim + 1, self.context_window - safety_margin))
        return max(tok_lim + 1, min(self.context_window, hard_cap))

    @property
    def context_compact_char_limit(self) -> int:
        return int(self.effective_compact_token_limit * self.default_chars_per_token)

    @property
    def nontool_fast_rtok(self) -> int:
        return self.nontool_fast_rtok_6000 if self.profile == "6000" else self.nontool_fast_rtok_5090

    @classmethod
    def from_env(cls, overrides: Optional[Dict[str, Any]] = None) -> "DunnoProxyConfig":
        e = os.environ.get
        profile_raw = str((overrides or {}).get("profile") or e("DUNNO_PROXY_PROFILE") or e("PROXY_PROFILE", "5090")).strip().lower()
        if profile_raw in ("metal", "mac_metal", "mac-metal"):
            profile_raw = "mac-metal"
        is_metal = profile_raw == "mac-metal"
        default_port = "8891" if is_metal else ("8888" if profile_raw == "6000" else "8897")
        default_backend = (
            "http://127.0.0.1:8890"
            if is_metal
            else ("http://127.0.0.1:8889" if profile_raw == "6000" else "http://127.0.0.1:8899")
        )
        raw_backend = e("BACKEND") or e("UPSTREAM") or e("UPSTREAM_A") or default_backend
        raw_secondary = e("SECONDARY_BACKEND") or e("UPSTREAM_B") or ""

        cons_n_env = e("CONSENSUS_N") or (e("CONSENSUS_N_METAL") if is_metal else None) or e("CONSENSUS_N_5090")
        cons_n = max(2, int(cons_n_env)) if cons_n_env else (2 if is_metal else 3)
        cons_par_env = _env_opt_int("CONSENSUS_MAX_PARALLEL")
        cons_par = cons_par_env if cons_par_env is not None else (1 if is_metal else 0)
        nontool_n_env = _env_opt_int("NONTOOL_CONSENSUS_N")
        nontool_n = max(2, nontool_n_env) if nontool_n_env is not None else (2 if is_metal else 3)
        nontool_par_env = _env_opt_bool("NONTOOL_PARALLEL_ESCALATE")
        nontool_par = nontool_par_env if nontool_par_env is not None else (False if is_metal else True)
        presubmit_crit_env = _env_opt_int("PRESUBMIT_CRITIQUE_MAX_TOKENS")
        presubmit_crit = presubmit_crit_env if presubmit_crit_env is not None else 16384
        floor_presub_env = _env_opt_int("ADAPTIVE_FLOOR_PRESUBMIT")
        floor_presub = max(256, floor_presub_env) if floor_presub_env is not None else (12288 if is_metal else 32768)
        sse_early_env = _env_opt_float("SSE_EARLY_HEADERS_SEC")
        sse_early = sse_early_env if sse_early_env is not None else (10.0 if is_metal else 15.0)
        up_timeout_env = _env_opt_float("UPSTREAM_TIMEOUT_S")
        up_timeout = up_timeout_env if up_timeout_env is not None else (1200.0 if is_metal else 600.0)

        compact_limit_raw = e("CONTEXT_COMPACT_TOKEN_LIMIT")
        if compact_limit_raw is None or not str(compact_limit_raw).strip():
            compact_limit_raw = e("CONTEXT_COMPACT_TRIGGER_TOKENS", "0")
        compact_min_yield_raw = e("DUNNO_COMPACT_MIN_YIELD_CHARS")
        if compact_min_yield_raw is None or not str(compact_min_yield_raw).strip():
            compact_min_yield_raw = e("CONTEXT_COMPACT_MIN_YIELD_CHARS", "24000")

        kwargs: Dict[str, Any] = dict(
            bind=e("BIND", "127.0.0.1"),
            port=int(e("PORT", default_port)),
            profile=profile_raw,
            model_profile=e("MODEL_PROFILE", "auto"),
            backend=raw_backend,
            backend_name=(e("BACKEND_NAME") or e("UPSTREAM_A_NAME") or "").strip(),
            backend_model=(e("BACKEND_MODEL") or e("UPSTREAM_A_MODEL") or "").strip(),
            secondary_backend=raw_secondary,
            secondary_backend_name=(e("SECONDARY_BACKEND_NAME") or e("UPSTREAM_B_NAME") or "").strip(),
            secondary_backend_model=(e("SECONDARY_BACKEND_MODEL") or e("UPSTREAM_B_MODEL") or "").strip(),
            engine_has_0079=e("ENGINE_HAS_0079", "auto"),
            supports_thinking_budget=_env_opt_bool("SUPPORTS_THINKING_BUDGET"),
            supports_answer_max=_env_opt_bool("SUPPORTS_ANSWER_MAX"),
            chars_per_token=_env_opt_float("CHARS_PER_TOKEN"),
            default_effort_override=(e("DEFAULT_EFFORT_OVERRIDE") or "").strip(),
            api_key=(e("DUNNO_API_KEY") or e("DUNNO_PROXY_API_KEY") or e("TENSORFOLD_API_KEY") or e("UNIFIED_PROXY_API_KEY") or "").strip(),
            upstream_api_key=(e("UPSTREAM_API_KEY") or "").strip(),
            default_auto_effort=_env_bool("DEFAULT_AUTO_EFFORT", True),
            tier0_budget=int(e("TIER0_BUDGET", "1024")),
            tier1_budget=int(e("TIER1_BUDGET", "4096")),
            tier2_min_budget=int(e("TIER2_MIN_BUDGET", "8192")),
            tool_think_budget=int(e("TOOL_THINK_BUDGET", "20480")),
            tool_answer_max=int(e("TOOL_ANSWER_MAX", "8192")),
            tier0_suppress_deepconf=_env_bool("TIER0_SUPPRESS_DEEPCONF", True),
            tier1_escalate_rtok=int(e("TIER1_ESCALATE_RTOK", "16000")),
            late_turn_threshold=int(e("LATE_TURN_THRESHOLD", "92")),
            adaptive_floor_explore=max(256, int(e("ADAPTIVE_FLOOR_EXPLORE", "1024"))),
            adaptive_floor_edit=max(256, int(e("ADAPTIVE_FLOOR_EDIT", "12288"))),
            adaptive_floor_error=max(256, int(e("ADAPTIVE_FLOOR_ERROR", "20480"))),
            adaptive_floor_consec_error=max(256, int(e("ADAPTIVE_FLOOR_CONSEC_ERROR", "32768"))),
            adaptive_floor_presubmit=floor_presub,
            deep_turn_max_effort=_env_bool("DEEP_TURN_MAX_EFFORT", True),
            deep_effort_tiers=_parse_str_list(e("DEEP_EFFORT_TIERS"), _DEFAULT_DEEP_EFFORT_TIERS),
            thinking_min_p=max(0.0, min(1.0, float(e("THINKING_MIN_P", "0.0")))),
            min_p_bv_guard=_env_bool("MIN_P_BV_GUARD", True),
            bv_safe_top_k=max(1, min(64, int(e("BV_SAFE_TOP_K", "64")))),
            consensus_n_5090=cons_n,
            consensus_max_parallel=cons_par,
            consensus_temps=_parse_float_list(e("CONSENSUS_TEMPS", "0.6,0.7,0.8"), (0.6, 0.7, 0.8)),
            quorum_cancel=_env_bool("QUORUM_CANCEL", True),
            disable_stuck_quorum=_env_bool("DISABLE_STUCK_QUORUM", True),
            anti_repeat_on_stuck=_env_bool("ANTI_REPEAT_ON_STUCK", True),
            stuck_escape_n=max(1, int(e("STUCK_ESCAPE_N", "2"))),
            allow_arbiter=_env_bool("ALLOW_ARBITER", False),
            dc_mean_thr=float(e("DC_MEAN_THR", "-1.05")),
            dc_tail_thr=float(e("DC_TAIL_THR", "-1.20")),
            dc_beta=float(e("DC_BETA", "5.0")),
            primary_tie_margin=float(e("PRIMARY_TIE_MARGIN", "0.05")),
            anti_repeat_penalty=float(e("ANTI_REPEAT_PENALTY", "0.05")),
            anti_poll_penalty=float(e("ANTI_POLL_PENALTY", "0.05")),
            active_poll_penalty=float(e("ACTIVE_POLL_PENALTY", "0.01")),
            bg_detach_penalty=float(e("BG_DETACH_PENALTY", "0")),
            anti_micro_read_penalty=float(e("ANTI_MICRO_READ_PENALTY", "0.20")),
            forward_progress_edit_boost=float(e("FORWARD_PROGRESS_EDIT_BOOST", "1.25")),
            forward_progress_verify_boost=float(e("FORWARD_PROGRESS_VERIFY_BOOST", "1.25")),
            forward_progress_search_boost=float(e("FORWARD_PROGRESS_SEARCH_BOOST", "1.12")),
            forward_progress_new_file_boost=float(e("FORWARD_PROGRESS_NEW_FILE_BOOST", "1.15")),
            forward_progress_wider_slice_boost=float(e("FORWARD_PROGRESS_WIDER_SLICE_BOOST", "1.08")),
            poll_loop_breaker=_env_bool("POLL_LOOP_BREAKER", True),
            poll_breaker_budget=max(256, int(e("POLL_BREAKER_BUDGET", "1024"))),
            arbiter_budget=int(e("ARBITER_BUDGET", "3072")),
            arbiter_max_tokens=int(e("ARBITER_MAX_TOKENS", "4096")),
            presubmit_spec_critique=_env_bool("PRESUBMIT_SPEC_CRITIQUE", False),
            presubmit_audit_enable=(
                _env_bool("PRESUBMIT_AUDIT_ENABLE", False)
                if e("PRESUBMIT_AUDIT_ENABLE") is not None
                else None
            ),
            presubmit_spec_max_intercepts=max(0, int(e("PRESUBMIT_SPEC_MAX_INTERCEPTS", "2"))),
            presubmit_max_intercepts=max(0, int(e("PRESUBMIT_MAX_INTERCEPTS", "2"))),
            presubmit_hard_max_intercepts=max(0, int(e("PRESUBMIT_HARD_MAX_INTERCEPTS", "4"))),
            presubmit_audit_budget=int(e("PRESUBMIT_AUDIT_BUDGET", "4096")),
            presubmit_audit_max_tokens=int(e("PRESUBMIT_AUDIT_MAX_TOKENS", "6144")),
            presubmit_critique_max_tokens=presubmit_crit,
            presubmit_cache_max=max(64, int(e("PRESUBMIT_CACHE_MAX", "2048"))),
            nontool_dual_gated=_env_bool("NONTOOL_DUAL_GATED", True),
            nontool_py_tool=_env_bool("NONTOOL_PY_TOOL", True),
            nontool_py_max_turns=max(2, int(e("NONTOOL_PY_MAX_TURNS", "6"))),
            nontool_py_timeout_s=max(2, int(e("NONTOOL_PY_TIMEOUT_S", "15"))),
            nontool_longctx_chars=int(e("NONTOOL_LONGCTX_CHARS", "40000")),
            nontool_longctx_min_budget=max(0, int(e("NONTOOL_LONGCTX_MIN_BUDGET", "4096"))),
            nontool_fast_rtok_5090=int(e("NONTOOL_FAST_RTOK_5090", "4096")),
            nontool_fast_rtok_6000=int(e("NONTOOL_FAST_RTOK_6000", "9216")),
            nontool_low_conf_thr=float(e("NONTOOL_LOW_CONF_THR", "-0.55")),
            nontool_consensus_n=nontool_n,
            nontool_parallel_escalate=nontool_par,
            proxy_minimal_mode=(
                _env_bool("DUNNO_PROXY_MINIMAL_MODE", True)
                if e("DUNNO_PROXY_MINIMAL_MODE") is not None
                else _env_bool("PROXY_MINIMAL_MODE", True)
            ),
            loop_guard=_env_bool("LOOP_GUARD", True),
            context_compact=_env_bool("CONTEXT_COMPACT", True),
            context_compact_ratio=float(e("CONTEXT_COMPACT_RATIO", "0.92")),
            context_compact_trigger_tokens=max(0, int(compact_limit_raw)),
            context_compact_step=max(2, int(e("CONTEXT_COMPACT_STEP", "8"))),
            context_compact_min_yield_chars=max(1, int(compact_min_yield_raw)),
            compact_structured=_env_bool("DUNNO_COMPACT_STRUCTURED", True),
            compact_delete_only=_env_bool("DUNNO_COMPACT_DELETE_ONLY", False),
            small_cap_think_guard=_env_bool("DUNNO_SMALL_CAP_THINK_GUARD", True),
            context_window=int(e("CONTEXT_WINDOW", "262144")),
            upstream_retry_once=_env_bool("UPSTREAM_RETRY_ONCE", True),
            sse_early_headers_sec=sse_early,
            upstream_timeout_s=up_timeout,
            verbose=(
                _env_bool("DUNNO_PROXY_VERBOSE", True)
                if e("DUNNO_PROXY_VERBOSE") is not None
                else _env_bool("UNIFIED_PROXY_VERBOSE", True)
            ),
        )
        if overrides:
            for k, v in overrides.items():
                if v is not None and k in kwargs:
                    kwargs[k] = v
        return cls(**kwargs)


class DunnoMetrics:
    """Thread-safe JSON metrics exposed on GET /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self.total_requests = 0
        self.agent_requests = 0
        self.nontool_requests = 0
        self.passthrough_requests = 0
        self.minimal_mode_requests = 0
        self.tier_counts: Dict[str, int] = {"tier0": 0, "tier1": 0, "tier2": 0, "tier3": 0}
        self.adaptive_floor_counts: Dict[str, int] = {"1024": 0, "12288": 0, "20480": 0, "32768": 0}
        self.deep_effort_escalations = 0
        self.post_error_escalations = 0
        self.tier0_deepconf_suppressed = 0
        self.tier0_hollow_retries = 0
        self.escalations_by_reason: Dict[str, int] = defaultdict(int)
        self.quorum2_early_cancels = 0
        self.stuck_quorum_bypassed = 0
        self.stuck_anti_repeat_escapes = 0
        self.dual_fast_agreements = 0
        self.dual_escalations = 0
        self.arbiter_calls = 0
        self.presubmit_audits = 0
        self.presubmit_approvals = 0
        self.presubmit_intercepts = 0
        self.presubmit_cap_bypasses = 0
        self.presubmit_bypass_blocked_failed_test = 0
        self.presubmit_bypass_blocked_no_prod_edit = 0
        self.presubmit_spec_critiques = 0
        self.presubmit_spec_approvals = 0
        self.presubmit_spec_rejects = 0
        self.anti_repeat_penalties = 0
        self.anti_poll_penalties = 0
        self.bg_detach_penalties = 0
        self.duplicate_micro_read_penalties = 0
        self.forward_progress_boosts = 0
        self.poll_loop_breaks = 0
        self.loop_guard_aborts = 0
        self.content_loop_guard_aborts = 0
        self.context_compactions = 0
        self.context_compaction_reuses = 0
        self.context_compaction_pins = 0
        self.hollow_retries = 0
        self.direct_fallbacks = 0
        self.backend_failovers = 0
        self.py_escape_hatches = 0
        self.nontool_fast_hits = 0
        self.nontool_escalations = 0
        self.upstream_calls_primary = 0
        self.upstream_calls_secondary = 0
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.completion_tokens_total = 0
        self.reasoning_tokens_total = 0
        self.zero_reasoning_turns = 0
        self.winner_sources: Dict[str, int] = defaultdict(int)

    def inc(self, field: str, delta: int = 1) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + delta)

    def inc_map(self, map_name: str, key: str, delta: int = 1) -> None:
        with self._lock:
            d = getattr(self, map_name)
            d[key] = d.get(key, 0) + delta

    def add_usage(self, ptok: int, cached: int, ctok: int, rtok: int) -> None:
        with self._lock:
            self.prompt_tokens_total += max(0, int(ptok))
            self.cached_tokens_total += max(0, int(cached))
            self.completion_tokens_total += max(0, int(ctok))
            self.reasoning_tokens_total += max(0, int(rtok))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            total_calls = self.upstream_calls_primary + self.upstream_calls_secondary
            avg_calls = round(total_calls / self.total_requests, 4) if self.total_requests else 0.0
            cache_ratio = (
                round(self.cached_tokens_total / self.prompt_tokens_total, 4)
                if self.prompt_tokens_total > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "agent_requests": self.agent_requests,
                "nontool_requests": self.nontool_requests,
                "passthrough_requests": self.passthrough_requests,
                "minimal_mode_requests": self.minimal_mode_requests,
                "tier_counts": dict(self.tier_counts),
                "adaptive_floor_counts": dict(self.adaptive_floor_counts),
                "deep_effort_escalations": self.deep_effort_escalations,
                "post_error_escalations": self.post_error_escalations,
                "tier0_deepconf_suppressed": self.tier0_deepconf_suppressed,
                "tier0_hollow_retries": self.tier0_hollow_retries,
                "escalations_by_reason": dict(sorted(self.escalations_by_reason.items())),
                "quorum2_early_cancels": self.quorum2_early_cancels,
                "stuck_quorum_bypassed": self.stuck_quorum_bypassed,
                "stuck_anti_repeat_escapes": self.stuck_anti_repeat_escapes,
                "dual_fast_agreements": self.dual_fast_agreements,
                "dual_escalations": self.dual_escalations,
                "arbiter_calls": self.arbiter_calls,
                "presubmit_audits": self.presubmit_audits,
                "presubmit_approvals": self.presubmit_approvals,
                "presubmit_intercepts": self.presubmit_intercepts,
                "presubmit_cap_bypasses": self.presubmit_cap_bypasses,
                "presubmit_bypass_blocked_failed_test": self.presubmit_bypass_blocked_failed_test,
                "presubmit_bypass_blocked_no_prod_edit": self.presubmit_bypass_blocked_no_prod_edit,
                "presubmit_spec_critiques": self.presubmit_spec_critiques,
                "presubmit_spec_approvals": self.presubmit_spec_approvals,
                "presubmit_spec_rejects": self.presubmit_spec_rejects,
                "anti_repeat_penalties": self.anti_repeat_penalties,
                "anti_poll_penalties": self.anti_poll_penalties,
                "bg_detach_penalties": self.bg_detach_penalties,
                "duplicate_micro_read_penalties": self.duplicate_micro_read_penalties,
                "forward_progress_boosts": self.forward_progress_boosts,
                "poll_loop_breaks": self.poll_loop_breaks,
                "loop_guard_aborts": self.loop_guard_aborts,
                "content_loop_guard_aborts": self.content_loop_guard_aborts,
                "context_compactions": self.context_compactions,
                "context_compaction_reuses": self.context_compaction_reuses,
                "context_compaction_pins": self.context_compaction_pins,
                "hollow_retries": self.hollow_retries,
                "direct_fallbacks": self.direct_fallbacks,
                "backend_failovers": self.backend_failovers,
                "py_escape_hatches": self.py_escape_hatches,
                "nontool_fast_hits": self.nontool_fast_hits,
                "nontool_escalations": self.nontool_escalations,
                "upstream_calls_primary": self.upstream_calls_primary,
                "upstream_calls_secondary": self.upstream_calls_secondary,
                "upstream_calls_total": total_calls,
                "avg_calls_per_req": avg_calls,
                "prompt_tokens_total": self.prompt_tokens_total,
                "cached_tokens_total": self.cached_tokens_total,
                "cache_hit_ratio": cache_ratio,
                "completion_tokens_total": self.completion_tokens_total,
                "reasoning_tokens_total": self.reasoning_tokens_total,
                "zero_reasoning_turns": self.zero_reasoning_turns,
                "winner_sources": dict(sorted(self.winner_sources.items())),
                "uptime_s": round(time.time() - self._started_at, 2),
            }


class BoundedInterceptTracker:
    """Thread-safe LRU-bounded per-conversation Tier-3 intercept counter (hard cap prevents traps)."""

    def __init__(self, maxsize: int = 2048) -> None:
        self._lock = threading.Lock()
        self._maxsize = max(32, int(maxsize))
        self._counts: "OrderedDict[str, int]" = OrderedDict()

    def get(self, key: str) -> int:
        with self._lock:
            val = self._counts.get(key, 0)
            if key in self._counts:
                self._counts.move_to_end(key)
            return val

    def increment(self, key: str) -> int:
        with self._lock:
            val = self._counts.get(key, 0) + 1
            self._counts[key] = val
            self._counts.move_to_end(key)
            while len(self._counts) > self._maxsize:
                self._counts.popitem(last=False)
            return val


class BoundedWatermarkTracker:
    """Thread-safe LRU-bounded per-conversation monotonic nested compaction watermark tracker.

    Stores nested per-level watermarks `(wm1, wm2, wm3)` satisfying `wm1 >= wm2 >= wm3 >= 0`,
    each pinned to quantized multiples (e.g. 8 messages) so consecutive turns send the bit-exact
    same compacted prefix until another block yielding >= `context_compact_min_yield_chars` accrues.
    """

    def __init__(self, maxsize: int = 2048) -> None:
        self._lock = threading.Lock()
        self._maxsize = max(32, int(maxsize))
        self._state: "OrderedDict[str, Tuple[int, int, int]]" = OrderedDict()

    @staticmethod
    def _active_pass(wm1: int, wm2: int, wm3: int) -> int:
        if wm3 > 0:
            return 3
        if wm2 > 0:
            return 2
        if wm1 > 0:
            return 1
        return 0

    def get_levels(self, key: str) -> Tuple[int, int, int]:
        with self._lock:
            val = self._state.get(key, (0, 0, 0))
            if key in self._state:
                self._state.move_to_end(key)
            return val

    def update_levels(self, key: str, wm1: int, wm2: int = 0, wm3: int = 0) -> Tuple[int, int, int]:
        with self._lock:
            o1, o2, o3 = self._state.get(key, (0, 0, 0))
            n3 = max(o3, max(0, int(wm3)))
            n2 = max(o2, max(0, int(wm2)), n3)
            n1 = max(o1, max(0, int(wm1)), n2)
            new_val = (n1, n2, n3)
            self._state[key] = new_val
            self._state.move_to_end(key)
            while len(self._state) > self._maxsize:
                self._state.popitem(last=False)
            return new_val

    def get(self, key: str) -> Tuple[int, int]:
        wm1, wm2, wm3 = self.get_levels(key)
        return wm1, self._active_pass(wm1, wm2, wm3)

    def update(self, key: str, watermark: int, pass_level: int) -> Tuple[int, int]:
        wm = max(0, int(watermark))
        pl = int(pass_level)
        wm1, wm2, wm3 = self.update_levels(
            key,
            wm1=wm if pl >= 1 else 0,
            wm2=wm if pl >= 2 else 0,
            wm3=wm if pl >= 3 else 0,
        )
        return wm1, self._active_pass(wm1, wm2, wm3)


class PendingWatermarkCommit:
    """Deferred atomic watermark update committed strictly after upstream HTTP 200 success."""

    def __init__(
        self,
        *,
        fp: str,
        levels: Tuple[int, int, int],
        prev_levels: Tuple[int, int, int],
        freed: int,
        compacted_count: int,
        inc_freed: int,
    ) -> None:
        self.fp = fp
        self.levels = levels
        self.prev_levels = prev_levels
        self.freed = int(freed)
        self.compacted_count = int(compacted_count)
        self.inc_freed = int(inc_freed)
        self._lock = threading.Lock()
        self.committed = False

    def commit(self, state: "RuntimeState") -> bool:
        with self._lock:
            if self.committed:
                return False
            self.committed = True
        wm1, wm2, wm3 = self.levels
        state.compaction_watermarks.update_levels(self.fp, wm1, wm2, wm3)
        state.metrics.inc("context_compactions", 1)
        state.log(
            f"context-compact: freed {self.freed} chars (+{self.inc_freed} inc) across {self.compacted_count} old messages "
            f"(watermarks=({wm1},{wm2},{wm3}))"
        )
        return True


def commit_pending_watermark(
    state: "RuntimeState", pending: Optional[PendingWatermarkCommit]
) -> bool:
    if pending is None:
        return False
    return pending.commit(state)


class BoundedTokenCalibrationTracker:
    """Thread-safe LRU-bounded live prompt-token calibration tracker (tokenizer-independent)."""

    def __init__(self, maxsize: int = 2048, default_cpt: float = 3.2) -> None:
        self._lock = threading.Lock()
        self._maxsize = max(32, int(maxsize))
        self._default_cpt = max(1.5, min(6.0, float(default_cpt)))
        self._ema_cpt: Optional[float] = None
        self._conv: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()  # fp -> (est_chars, actual_prompt_tokens)

    def set_default_cpt(self, cpt: float) -> None:
        with self._lock:
            self._default_cpt = max(1.5, min(6.0, float(cpt)))

    def effective_cpt(self) -> float:
        with self._lock:
            return self._ema_cpt if self._ema_cpt is not None else self._default_cpt

    def record(self, fp: str, est_chars: int, prompt_tokens: int) -> None:
        if est_chars <= 0 or prompt_tokens <= 0:
            return
        with self._lock:
            if fp:
                self._conv[fp] = (int(est_chars), int(prompt_tokens))
                self._conv.move_to_end(fp)
                while len(self._conv) > self._maxsize:
                    self._conv.popitem(last=False)
            if prompt_tokens >= 256 and est_chars >= 512:
                obs = max(1.5, min(6.0, float(est_chars) / float(prompt_tokens)))
                if self._ema_cpt is None:
                    self._ema_cpt = obs
                else:
                    self._ema_cpt = 0.75 * self._ema_cpt + 0.25 * obs

    def estimate_tokens(self, fp: str, cur_chars: int) -> Tuple[int, float]:
        with self._lock:
            cpt = self._ema_cpt if self._ema_cpt is not None else self._default_cpt
            prev = self._conv.get(fp) if fp else None
            if prev is not None:
                self._conv.move_to_end(fp)
        if prev is not None:
            prev_chars, prev_toks = prev
            if prev_toks > 0 and cur_chars >= prev_chars:
                delta_toks = int((cur_chars - prev_chars) / cpt)
                return prev_toks + delta_toks, cpt
        return int(cur_chars / cpt), cpt


class RuntimeState:
    """Holds config, backend capabilities, metrics, intercept tracker, compaction watermarks, and token calibration."""

    def __init__(self, cfg: DunnoProxyConfig) -> None:
        self.cfg = cfg
        self.metrics = DunnoMetrics()
        self.intercepts = BoundedInterceptTracker(maxsize=cfg.presubmit_cache_max)
        self.spec_intercepts = BoundedInterceptTracker(maxsize=cfg.presubmit_cache_max)
        self.compaction_watermarks = BoundedWatermarkTracker(maxsize=cfg.presubmit_cache_max)
        self._cap_lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._learned_logprobs_unsupported = False
        self._has_0079: Optional[bool] = (
            True if cfg.engine_has_0079 == "1" else (False if cfg.engine_has_0079 == "0" else None)
        )
        self._probed_0079 = self._has_0079 is not None
        self._probed_profile = cfg.model_profile != "auto"

        initial_mp = cfg.model_profile
        if initial_mp == "auto":
            hint = infer_model_profile(cfg.backend_model) or (
                infer_model_profile(cfg.backend_name) if getattr(cfg, "_explicit_backend_name", False) else None
            )
            if hint is not None:
                initial_mp = hint
                self._probed_profile = True
            else:
                initial_mp = "inkling2"

        initial_0079 = (
            self._has_0079
            if self._has_0079 is not None
            else (initial_mp == "inkling2")
        )
        self.caps: BackendCapabilities = build_backend_capabilities(
            model_profile=initial_mp,
            has_0079=initial_0079,
            supports_thinking_budget=cfg.supports_thinking_budget,
            supports_answer_max=cfg.supports_answer_max,
            chars_per_token=cfg.chars_per_token,
            effort_override=cfg.default_effort_override,
        )
        self.token_calibration = BoundedTokenCalibrationTracker(
            maxsize=cfg.presubmit_cache_max,
            default_cpt=self.caps.chars_per_token,
        )

    def log(self, *args: Any) -> None:
        if self.cfg.verbose:
            print(time.strftime("%H:%M:%S"), f"[dunno-proxy:{self.cfg.profile}]", *args, flush=True)

    def _rebuild_caps_locked(self, model_profile: str, has_0079: bool) -> None:
        prev_efforts = self.caps.supported_efforts
        same_profile = self.caps.model_profile == model_profile
        self.caps = build_backend_capabilities(
            model_profile=model_profile,
            has_0079=has_0079,
            supports_thinking_budget=self.cfg.supports_thinking_budget,
            supports_answer_max=self.cfg.supports_answer_max,
            chars_per_token=self.cfg.chars_per_token,
            effort_override=self.cfg.default_effort_override,
        )
        if same_profile and len(prev_efforts) < len(self.caps.supported_efforts):
            self.caps.supported_efforts = prev_efforts
        if self._learned_logprobs_unsupported:
            self.caps.supports_logprobs = False
            self.caps.supports_split_reasoning_logprobs = False
        self.token_calibration.set_default_cpt(self.caps.chars_per_token)

    def ensure_capabilities(self, request_model: str = "") -> BackendCapabilities:
        """Auto-detect model profile (`inkling2`/`qwen4_moe`/`generic`) and 0079 support once."""
        with self._cap_lock:
            if self._probed_profile and self._has_0079 is not None:
                return self.caps

        with self._probe_lock:
            with self._cap_lock:
                need_profile = not self._probed_profile
                need_0079 = self._has_0079 is None
                cur_mp = self.caps.model_profile
                if not need_profile and not need_0079:
                    return self.caps

            detected_mp: Optional[str] = None
            if need_profile and request_model:
                detected_mp = infer_model_profile(request_model)

            health_0079: Optional[bool] = None
            health_mp: Optional[str] = None
            if need_0079 or (need_profile and detected_mp is None):
                health_0079, health_mp = self._probe_backend_metadata()

            with self._cap_lock:
                cur_mp = self.caps.model_profile
                final_mp = detected_mp or health_mp or cur_mp
                resolved_profile_now = (detected_mp is not None) or (health_mp is not None) or bool(request_model)
                if not self._probed_profile and resolved_profile_now:
                    self._probed_profile = True

                if self._has_0079 is None:
                    if health_0079 is not None:
                        self._has_0079 = health_0079
                        self._probed_0079 = True
                    elif resolved_profile_now or self._probed_profile:
                        # Do NOT optimistically send `reasoning_effort="auto"` to Qwen4/generic engines!
                        self._has_0079 = False if final_mp in ("qwen4_moe", "generic") else True
                        self._probed_0079 = True
                elif (
                    self.cfg.engine_has_0079 == "auto"
                    and health_0079 is None
                    and final_mp in ("qwen4_moe", "generic")
                    and cur_mp != final_mp
                ):
                    # Never leave an earlier optimistic has_0079=True latched after discovering qwen4_moe/generic
                    self._has_0079 = False
                    self._probed_0079 = True

                effective_0079 = (
                    bool(self._has_0079)
                    if self._has_0079 is not None
                    else (False if final_mp in ("qwen4_moe", "generic") else self.caps.has_0079)
                )
                if final_mp != self.caps.model_profile or effective_0079 != self.caps.has_0079:
                    self._rebuild_caps_locked(final_mp, effective_0079)
                    self.log(
                        f"capabilities resolved: model_profile={self.caps.model_profile} "
                        f"has_0079={int(self.caps.has_0079)} agent_effort={self.caps.resolve_effort('agent')} "
                        f"thinking_budget={int(self.caps.supports_thinking_budget)} cpt={self.caps.chars_per_token}"
                    )
                return self.caps

    def engine_has_0079(self) -> bool:
        caps = self.ensure_capabilities()
        return caps.has_0079

    def resolve_effort(self, role: str, requested: Optional[str] = None) -> Optional[str]:
        caps = self.ensure_capabilities()
        return caps.resolve_effort(role, requested=requested)

    def mark_0079_unsupported(self, raw_txt: str = "") -> Optional[str]:
        with self._cap_lock:
            changed = self._has_0079 is not False or self.caps.has_0079
            self._has_0079 = False
            self._probed_0079 = True
            self.caps.has_0079 = False
            self.caps.supports_adaptive_min_budget = False
            if raw_txt:
                remapped = self.caps.apply_400_enum_learning(raw_txt, "auto")
            else:
                self.caps.supported_efforts = tuple(e for e in self.caps.supported_efforts if e != "auto")
                self.caps.effort_map = self.caps._default_effort_map()
                remapped = self.caps.resolve_effort("agent")
            if changed:
                self.log(
                    f"0079 auto-detect: upstream rejected 'auto' effort -> falling back to KV-safe "
                    f"effort={remapped!r} (thinking_budget={int(self.caps.supports_thinking_budget)})"
                )
            return remapped

    def mark_logprobs_unsupported(self) -> None:
        with self._cap_lock:
            changed = self.caps.supports_logprobs or self.caps.supports_split_reasoning_logprobs
            self._learned_logprobs_unsupported = True
            self.caps.supports_logprobs = False
            self.caps.supports_split_reasoning_logprobs = False
            if changed:
                self.log("logprobs auto-detect: upstream rejected 'logprobs' -> disabling implicit logprobs=True")

    def learn_effort_from_400(self, raw_txt: str, rejected_effort: Optional[str]) -> Optional[str]:
        with self._cap_lock:
            remapped = self.caps.apply_400_enum_learning(raw_txt, rejected_effort)
            if not self.caps.has_0079:
                self._has_0079 = False
                self._probed_0079 = True
            self.log(
                f"effort auto-learn: upstream rejected {rejected_effort!r} -> "
                f"allowed={list(self.caps.supported_efforts)} remapped={remapped!r}"
            )
            return remapped

    def record_prompt_tokens(
        self,
        body: Dict[str, Any],
        usage_obj: Optional[Dict[str, Any]],
        attempt_id: str = "",
    ) -> None:
        if not isinstance(usage_obj, dict) or not isinstance(body, dict):
            return
        ptok = int(usage_obj.get("prompt_tokens") or 0)
        if ptok <= 0:
            return
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return
        fp = conversation_fingerprint(msgs, attempt_id=attempt_id)
        est_chars = estimate_prompt_chars(body)
        self.token_calibration.record(fp, est_chars, ptok)

    def _probe_backend_metadata(self) -> Tuple[Optional[bool], Optional[str]]:
        has_0079: Optional[bool] = None
        mp: Optional[str] = None
        hdrs: Dict[str, str] = {}
        probe_key = self.cfg.upstream_api_key or self.cfg.api_key
        if probe_key:
            hdrs["Authorization"] = f"Bearer {probe_key}"

        try:
            req = urllib.request.Request(self.cfg.backend + "/health", headers=hdrs, method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                obj = json.loads(resp.read())
                if isinstance(obj, dict):
                    for k in ("has_0079", "adaptive_effort", "dunno_adaptive_effort"):
                        if k in obj:
                            has_0079 = bool(obj[k])
                            break
                    for mk in ("model_profile", "model_type", "family", "architecture", "model", "served_name"):
                        if isinstance(obj.get(mk), str) and obj[mk]:
                            inferred = infer_model_profile(obj[mk])
                            if inferred:
                                mp = inferred
                                break
        except Exception:
            pass

        if mp is None and self.cfg.model_profile == "auto":
            try:
                req_m = urllib.request.Request(self.cfg.backend + "/v1/models", headers=hdrs, method="GET")
                with urllib.request.urlopen(req_m, timeout=1.5) as resp_m:
                    mobj = json.loads(resp_m.read())
                    if isinstance(mobj, dict) and isinstance(mobj.get("data"), list):
                        for item in mobj["data"]:
                            if isinstance(item, dict) and isinstance(item.get("id"), str):
                                inferred = infer_model_profile(item["id"])
                                if inferred:
                                    mp = inferred
                                    break
            except Exception:
                pass
        return has_0079, mp

    def _probe_0079_capability(self) -> bool:
        has_0079, mp = self._probe_backend_metadata()
        if has_0079 is not None:
            return has_0079
        eff_mp = mp or self.caps.model_profile
        if eff_mp in ("qwen4_moe", "generic"):
            return False
        # Optimistic default for Inkling2: runtime 400 fallback automatically flips to False if backend lacks 0079
        return True


# ---------------------------------------------------------------------------
# Generic Helpers: Canonicalization, Compaction, Error / Hollow Classification
# ---------------------------------------------------------------------------

def _extract_reasoning_tokens(usage: Any, reasoning_text: str, ctok: int) -> int:
    """Extract exact reasoning_tokens without clobbering genuine 0-token turns to ctok."""
    if isinstance(usage, dict):
        cdet = usage.get("completion_tokens_details")
        if isinstance(cdet, dict) and cdet.get("reasoning_tokens") is not None:
            try:
                return max(0, int(cdet["reasoning_tokens"]))
            except (TypeError, ValueError):
                pass
        if usage.get("reasoning_tokens") is not None:
            try:
                return max(0, int(usage["reasoning_tokens"]))
            except (TypeError, ValueError):
                pass
    return 0 if not (reasoning_text or "").strip() else max(0, int(ctok))


def _err_summary(obj: Any, max_len: int = 240) -> str:
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type") or err.get("code") or json.dumps(err, ensure_ascii=False)
            return re.sub(r"\s+", " ", str(msg)).strip()[:max_len]
        if err is not None:
            return re.sub(r"\s+", " ", str(err)).strip()[:max_len]
    try:
        return re.sub(r"\s+", " ", json.dumps(obj, ensure_ascii=False)).strip()[:max_len]
    except Exception:
        return re.sub(r"\s+", " ", str(obj)).strip()[:max_len]


def _base_model_name(mname: str) -> Tuple[str, Optional[str]]:
    """Strip known proxy suffixes. Returns (base_model, suffix_or_none)."""
    s = str(mname or "")
    for suf in (_DIRECT_SUFFIX, _AUTO_SUFFIX, _CONSENSUS_SUFFIX):
        if s.endswith(suf):
            return s[: -len(suf)], suf
    return s, None


def _msg_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def text_of(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        txt = _msg_text(m)
        if txt:
            parts.append(f"[{m.get('role', 'user')}]\n{txt}")
    return "\n\n".join(parts)


def _sanitize_attempt_id(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    return s[:128]


def _extract_attempt_id(headers: Any = None, body: Optional[Dict[str, Any]] = None) -> str:
    """Extract opaque attempt ID from `X-Dunno-Attempt-Id` header or transport metadata (never prompt text)."""
    if headers is not None:
        hdr = None
        if hasattr(headers, "get"):
            hdr = headers.get("X-Dunno-Attempt-Id") or headers.get("x-dunno-attempt-id")
        aid = _sanitize_attempt_id(hdr)
        if aid:
            return aid
    if isinstance(body, dict):
        aid = _sanitize_attempt_id(body.get("dunno_attempt_id"))
        if aid:
            return aid
        eb = body.get("extra_body")
        if isinstance(eb, dict):
            aid = _sanitize_attempt_id(eb.get("attempt_id") or eb.get("dunno_attempt_id"))
            if aid:
                return aid
    return ""


def _strip_proxy_meta(body: Dict[str, Any]) -> Dict[str, Any]:
    """Strip proxy-only transport fields before forwarding upstream so prompt/request remains clean."""
    if not isinstance(body, dict):
        return body
    has_top = "dunno_attempt_id" in body
    eb = body.get("extra_body")
    has_eb = isinstance(eb, dict) and ("attempt_id" in eb or "dunno_attempt_id" in eb)
    if not has_top and not has_eb:
        return body
    cleaned = dict(body)
    cleaned.pop("dunno_attempt_id", None)
    if has_eb:
        neb = {k: v for k, v in eb.items() if k not in ("attempt_id", "dunno_attempt_id")}
        if neb:
            cleaned["extra_body"] = neb
        else:
            cleaned.pop("extra_body", None)
    return cleaned


def conversation_fingerprint(messages: List[Dict[str, Any]], attempt_id: str = "") -> str:
    """Stable fingerprint of a conversation based solely on first system + first user message.

    When `attempt_id` is provided (via `X-Dunno-Attempt-Id`), namespaces mutable proxy state
    as `<fp24>::<attempt_id>` without ever mutating prompt tokens (preserving 100% KV prefix sharing).
    """
    sys_txt = ""
    user_txt = ""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "system" and not sys_txt:
            sys_txt = _msg_text(m)[:8000]
        elif role == "user" and not user_txt:
            user_txt = _msg_text(m)[:8000]
        if sys_txt and user_txt:
            break
    blob = f"SYS:{sys_txt}\n---\nUSR:{user_txt}".encode("utf-8", "replace")
    fp = hashlib.sha256(blob).hexdigest()[:24]
    aid = _sanitize_attempt_id(attempt_id)
    return f"{fp}::{aid}" if aid else fp


def _is_hollow_completion(obj: Any) -> Tuple[bool, str]:
    if not isinstance(obj, dict):
        return True, "non-dict completion payload"
    if isinstance(obj.get("error"), dict) or obj.get("object") == "error":
        return True, f"embedded error payload: {_err_summary(obj, 160)}"
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return True, "missing or empty choices"
    ch0 = choices[0] or {}
    msg = ch0.get("message") or {}
    has_content = bool(msg.get("content"))
    has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
    has_tcs = bool(msg.get("tool_calls"))
    if not (has_content or has_reasoning or has_tcs):
        fin = ch0.get("finish_reason")
        ctok = (obj.get("usage") or {}).get("completion_tokens") or 0
        return True, f"hollow 0-token completion (ctok={ctok}, finish_reason={fin})"
    return False, ""


def _is_transient_failure(code: int, j: Any) -> bool:
    if code == 499:
        return False
    if code in (429, 500, 502, 503, 504):
        return True
    if code == 200:
        hollow, _ = _is_hollow_completion(j)
        return hollow
    if code in (401, 403, 404, 422):
        return False
    if code == 400 and _TRANSIENT_ERR_RE.search(_err_summary(j, 400)):
        return True
    return False


def _canon_obj(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _canon_obj(x[k]) for k in sorted(x.keys())}
    if isinstance(x, list):
        return [_canon_obj(v) for v in x]
    return x


def _strip_trailing_commas_outside_strings(s: str) -> str:
    """Remove trailing commas before `}` or `]` strictly outside JSON double-quoted strings."""
    out: List[str] = []
    n = len(s)
    i = 0
    in_str = False
    escaped = False
    while i < n:
        ch = s[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            if j < n and s[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def repair_tool_call_json(raw_args: Any) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse tool-call JSON arguments with light repair for double-encoded strings, fences, and trailing commas.

    Returns (parsed_dict_or_none, was_repaired).
    """
    if isinstance(raw_args, dict):
        return raw_args, False
    if not isinstance(raw_args, str):
        return None, False
    s = raw_args.strip()
    if not s:
        return {}, False
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, False
        # Double-encoded JSON string arguments (e.g. "\"{\\\"command\\\": \\\"ls\\\"}\"")
        if isinstance(obj, str):
            inner = obj.strip()
            for _ in range(2):
                if not inner:
                    return {}, True
                sub_parsed, _ = repair_tool_call_json(inner)
                if isinstance(sub_parsed, dict):
                    return sub_parsed, True
                try:
                    nxt = json.loads(inner)
                except Exception:
                    break
                if isinstance(nxt, dict):
                    return nxt, True
                if isinstance(nxt, str):
                    inner = nxt.strip()
                else:
                    break
        return None, False
    except Exception:
        pass
    # Light safe repair: strip surrounding markdown fence and trailing commas outside quoted strings
    cand = s
    if cand.startswith("```"):
        cand = re.sub(r"^```(?:json)?\s*\n?", "", cand)
        cand = re.sub(r"\n?```\s*$", "", cand).strip()
    cand_no_trailing = _strip_trailing_commas_outside_strings(cand)
    try:
        obj = json.loads(cand_no_trailing)
        if isinstance(obj, dict):
            return obj, True
        if isinstance(obj, str):
            sub_parsed, _ = repair_tool_call_json(obj)
            if isinstance(sub_parsed, dict):
                return sub_parsed, True
    except Exception:
        pass
    return None, False


def canonicalize_request(body: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Deterministically stabilize KV-prefix-sensitive fields (tools schema + historical tool_call args)."""
    if not isinstance(body, dict):
        return body, False
    changed = False
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        canon_tools = [_canon_obj(t) for t in tools]
        canon_tools.sort(
            key=lambda t: str((t.get("function") or {}).get("name") if isinstance(t, dict) else "")
        )
        if canon_tools != tools:
            body = dict(body)
            body["tools"] = canon_tools
            changed = True

    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        new_msgs = None
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            tcs = m.get("tool_calls")
            if not isinstance(tcs, list) or not tcs:
                continue
            new_tcs = None
            for j, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if isinstance(args, str):
                    parsed, _ = repair_tool_call_json(args)
                    if isinstance(parsed, dict):
                        canon_args = json.dumps(
                            parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                        )
                        if canon_args != args:
                            if new_tcs is None:
                                new_tcs = list(tcs)
                            ntc = dict(tc)
                            nfn = dict(fn)
                            nfn["arguments"] = canon_args
                            ntc["function"] = nfn
                            new_tcs[j] = ntc
            if new_tcs is not None:
                if new_msgs is None:
                    new_msgs = list(msgs)
                nm = dict(m)
                nm["tool_calls"] = new_tcs
                new_msgs[i] = nm
        if new_msgs is not None:
            if not changed:
                body = dict(body)
            body["messages"] = new_msgs
            changed = True
    return body, changed


def _msg_content_len(m: Dict[str, Any]) -> int:
    total = 0
    c = m.get("content")
    if isinstance(c, str):
        total += len(c)
    elif isinstance(c, list):
        for p in c:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                total += len(p["text"])
    r = m.get("reasoning_content") or m.get("reasoning")
    if isinstance(r, str):
        total += len(r)
    for tc in (m.get("tool_calls") or []):
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                total += len(fn["arguments"])
    return total


def estimate_prompt_chars(body: Dict[str, Any]) -> int:
    if not isinstance(body, dict):
        return 0
    total = sum(_msg_content_len(m) for m in (body.get("messages") or []) if isinstance(m, dict))
    if body.get("tools"):
        try:
            total += len(json.dumps(body["tools"], ensure_ascii=False))
        except Exception:
            pass
    return total


_COMPACT_LEVEL_SPECS: Dict[int, Tuple[int, int, int, int]] = {
    1: (3000, 1000, 800, 256),  # level 1: bulky tool/user outputs + stale assistant reasoning (>256 chars)
    2: (1200, 400, 300, 0),     # level 2: tighter tool/user outputs + all assistant reasoning
    3: (300, 200, 0, 0),        # level 3: tool calls intact + first 200 chars of tool/user output + all reasoning
}

_COMPACT_FAILURE_LINE_RE = re.compile(
    r"(?:AssertionError|Traceback \(most recent call last\)|^---\s*FAIL:|^FAIL\b|\bFAILED\b|\bERROR:|panic:|error\[E\d+\]|Expected:|Received:)",
    re.MULTILINE,
)


def _compact_str(s: str, min_len: int = 3000, head: int = 1000, tail: int = 800) -> Tuple[str, int]:
    if len(s) <= min_len:
        return s, 0
    head = max(0, int(head))
    tail = max(0, int(tail))
    removed = len(s) - (head + tail)
    if removed <= 100:
        return s, 0
    marker = f"\n...[compacted {removed} chars to stay within context window]...\n"
    new_s = (s[:head] + marker + s[-tail:]) if tail > 0 else (s[:head] + marker)
    return new_s, max(0, len(s) - len(new_s))


def _compact_str_delete_only(
    s: str,
    min_len: int = 3000,
    head: int = 1000,
    tail: int = 800,
    force_hard_overflow: bool = False,
) -> Tuple[str, int]:
    """Delete whole newline-delimited middle lines with ZERO inserted marker tokens (Zero-RoPE splice safe)."""
    if len(s) <= min_len:
        return s, 0
    head = max(0, int(head))
    tail = max(0, int(tail))
    if len(s) - (head + tail) <= 100:
        return s, 0

    nl_ends: List[int] = []
    pos = s.find("\n")
    while pos != -1:
        nl_ends.append(pos + 1)
        pos = s.find("\n", pos + 1)

    if not nl_ends:
        if not force_hard_overflow:
            return s, 0
        new_s = (s[:head] + s[-tail:]) if tail > 0 else s[:head]
        return new_s, max(0, len(s) - len(new_s))

    cut_start = -1
    for b in nl_ends:
        if b <= head:
            cut_start = b
        else:
            break
    if cut_start < 0:
        limit = len(s) - tail if tail > 0 else len(s)
        for b in nl_ends:
            if b < limit:
                cut_start = b
                break
    if cut_start < 0:
        return s, 0

    if tail > 0:
        target_tail = len(s) - tail
        cut_end = -1
        for b in nl_ends:
            if b >= target_tail and b > cut_start:
                cut_end = b
                break
        if cut_end < 0:
            for b in reversed(nl_ends):
                if b > cut_start:
                    cut_end = b
                    break
        if cut_end < 0 or (cut_end - cut_start) <= 100:
            return s, 0
        new_s = s[:cut_start] + s[cut_end:]
    else:
        if (len(s) - cut_start) <= 100:
            return s, 0
        new_s = s[:cut_start]

    return new_s, max(0, len(s) - len(new_s))


def _extract_failure_excerpt(text: str, max_chars: int = 240) -> str:
    """Deterministically extract up to 3 concise failure/assertion lines from dropped output."""
    if not text or not _COMPACT_FAILURE_LINE_RE.search(text):
        return ""
    matched: List[str] = []
    seen: Set[str] = set()
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s in seen:
            continue
        if _COMPACT_FAILURE_LINE_RE.search(s):
            seen.add(s)
            matched.append(s[:160])
    if not matched:
        return ""
    # Prefer the final failure/assertion summary lines (most diagnostic in pytest/go/jest/unittest)
    chosen = matched[-3:]
    excerpt = "\n".join(chosen)
    if len(excerpt) > max_chars:
        excerpt = excerpt[-max_chars:]
    return excerpt


def _find_top_level_str_field_spans(raw: str, target_keys: Set[str]) -> Dict[str, Tuple[int, int]]:
    """Locate exact raw character spans `(val_start, val_end)` for top-level JSON string fields."""
    spans: Dict[str, Tuple[int, int]] = {}
    dec = json.JSONDecoder()
    n = len(raw)
    i = 0
    while i < n and raw[i] in " \t\r\n":
        i += 1
    if i >= n or raw[i] != "{":
        return spans
    i += 1
    while i < n:
        while i < n and raw[i] in " \t\r\n":
            i += 1
        if i >= n or raw[i] == "}":
            break
        if raw[i] == ",":
            i += 1
            continue
        if raw[i] != '"':
            break
        try:
            key, next_i = dec.raw_decode(raw, i)
        except Exception:
            break
        i = next_i
        while i < n and raw[i] in " \t\r\n":
            i += 1
        if i >= n or raw[i] != ":":
            break
        i += 1
        while i < n and raw[i] in " \t\r\n":
            i += 1
        val_start = i
        try:
            val, val_end = dec.raw_decode(raw, val_start)
        except Exception:
            break
        if isinstance(key, str) and key in target_keys and isinstance(val, str):
            spans[key] = (val_start, val_end)
        i = val_end
    return spans


def _escaped_nl_ends_in_json_str(inner: str) -> List[int]:
    """Return offsets right after each unescaped `\\n` sequence inside a raw JSON string interior."""
    ends: List[int] = []
    pos = inner.find("\\n")
    while pos != -1:
        bs = 0
        k = pos - 1
        while k >= 0 and inner[k] == "\\":
            bs += 1
            k -= 1
        if (bs % 2) == 0:
            ends.append(pos + 2)
        pos = inner.find("\\n", pos + 2)
    return ends


def _safe_json_str_boundaries(inner: str) -> List[int]:
    """Return all valid character cut offsets inside a raw JSON string interior (never splitting escapes)."""
    out: List[int] = [0]
    i = 0
    n = len(inner)
    while i < n:
        if inner[i] == "\\":
            if i + 1 < n and inner[i + 1] == "u" and i + 6 <= n:
                i += 6
            else:
                i += 2
        else:
            i += 1
        if i <= n:
            out.append(i)
    return out


def _compact_structured_json_delete_only(
    s: str,
    min_len: int,
    head: int,
    tail: int,
    force_hard_overflow: bool = False,
) -> Optional[Tuple[str, int]]:
    """Pure delete-only compaction strictly inside raw JSON string values (0 inserted tokens, valid JSON)."""
    target_keys = {"output", "output_head", "output_tail"}
    spans = _find_top_level_str_field_spans(s, target_keys)
    if not spans:
        # Caller already verified `s` is a structured JSON dict (e.g. `returncode`-only or custom payload
        # key); return `(s, 0)` instead of `None` so `_compact_text_payload` never falls back to raw string
        # slicing that could corrupt JSON syntax.
        return s, 0
    cand = s
    changed = False
    for key, (val_start, val_end) in sorted(spans.items(), key=lambda kv: kv[1][0], reverse=True):
        if val_end - val_start < 2 or cand[val_start] != '"' or cand[val_end - 1] != '"':
            continue
        inner = cand[val_start + 1 : val_end - 1]
        eff_min = min_len if key == "output" else max(300, min_len // 2)
        if len(inner) <= eff_min:
            continue
        eff_head = head if key == "output" else (max(120, head // 2) if key == "output_head" else 0)
        eff_tail = tail if key == "output" else (max(120, tail // 2) if key == "output_tail" else 0)
        if len(inner) - (eff_head + eff_tail) <= 100:
            continue

        nl_ends = _escaped_nl_ends_in_json_str(inner)
        cut_start = -1
        cut_end = -1
        if nl_ends:
            if eff_head == 0:
                cut_start = 0
            else:
                for b in nl_ends:
                    if b <= eff_head:
                        cut_start = b
                    else:
                        break
                if cut_start < 0:
                    limit = len(inner) - eff_tail if eff_tail > 0 else len(inner)
                    for b in nl_ends:
                        if b < limit:
                            cut_start = b
                            break
            if cut_start >= 0:
                if eff_tail > 0:
                    target_tail = len(inner) - eff_tail
                    for b in nl_ends:
                        if b >= target_tail and b > cut_start:
                            cut_end = b
                            break
                    if cut_end < 0:
                        for b in reversed(nl_ends):
                            if b > cut_start:
                                cut_end = b
                                break
                else:
                    cut_end = len(inner)
        elif force_hard_overflow:
            bounds = _safe_json_str_boundaries(inner)
            cut_start = 0
            for b in bounds:
                if b <= eff_head:
                    cut_start = b
                else:
                    break
            if eff_tail > 0:
                target_tail = len(inner) - eff_tail
                cut_end = len(inner)
                for b in bounds:
                    if b >= target_tail and b > cut_start:
                        cut_end = b
                        break
            else:
                cut_end = len(inner)

        if cut_start < 0 or cut_end <= cut_start or (cut_end - cut_start) <= 100:
            continue
        next_cand = cand[: val_start + 1 + cut_start] + cand[val_start + 1 + cut_end :]
        try:
            parsed = json.loads(next_cand)
            if isinstance(parsed, dict):
                cand = next_cand
                changed = True
        except Exception:
            continue

    if not changed:
        return s, 0
    return cand, max(0, len(s) - len(cand))


def _compact_json_field_value(
    val: str,
    min_len: int,
    head: int,
    tail: int,
) -> Tuple[str, int]:
    """Compact one string field of a structured JSON observation while preserving failure excerpts."""
    if len(val) <= min_len:
        return val, 0
    head = max(0, int(head))
    tail = max(0, int(tail))
    removed = len(val) - (head + tail)
    if removed <= 100:
        return val, 0
    dropped = val[head : len(val) - tail] if tail > 0 else val[head:]
    kept_head = val[:head]
    kept_tail = val[-tail:] if tail > 0 else ""
    excerpt = _extract_failure_excerpt(dropped, max_chars=240)
    if excerpt and (excerpt in kept_head or (kept_tail and excerpt in kept_tail)):
        excerpt = ""
    marker = f"\n...[compacted {removed} chars to stay within context window]...\n"
    if tail > 0:
        if excerpt:
            cand = kept_head + marker + "[failure_excerpt]\n" + excerpt + "\n" + kept_tail
        else:
            cand = kept_head + marker + kept_tail
    else:
        if excerpt:
            cand = kept_head + marker + "[failure_excerpt]\n" + excerpt
        else:
            cand = kept_head + marker
    if len(cand) >= len(val):
        return _compact_str(val, min_len=min_len, head=head, tail=tail)
    return cand, max(0, len(val) - len(cand))


def _compact_structured_json_str(
    s: str,
    min_len: int = 3000,
    head: int = 1000,
    tail: int = 800,
    *,
    delete_only: bool = False,
    force_hard_overflow: bool = False,
) -> Optional[Tuple[str, int]]:
    """Detect structured JSON tool observations and compact only output string fields, keeping valid JSON."""
    if len(s) <= min_len:
        return None
    stripped = s.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    if not any(k in obj for k in ("output", "output_head", "output_tail", "returncode")):
        return None

    if delete_only:
        return _compact_structured_json_delete_only(
            s, min_len=min_len, head=head, tail=tail, force_hard_overflow=force_hard_overflow
        )

    new_obj = dict(obj)
    changed = False
    if isinstance(new_obj.get("output"), str) and len(new_obj["output"]) > min_len:
        nc, freed_f = _compact_json_field_value(new_obj["output"], min_len=min_len, head=head, tail=tail)
        if freed_f > 0:
            new_obj["output"] = nc
            changed = True
    else:
        sub_min = max(300, min_len // 2)
        if isinstance(new_obj.get("output_head"), str) and len(new_obj["output_head"]) > sub_min:
            nc_h, freed_h = _compact_json_field_value(
                new_obj["output_head"],
                min_len=sub_min,
                head=max(120, head // 2),
                tail=0,
            )
            if freed_h > 0:
                new_obj["output_head"] = nc_h
                changed = True
        if isinstance(new_obj.get("output_tail"), str) and len(new_obj["output_tail"]) > sub_min:
            if tail > 0:
                nc_t, freed_t = _compact_json_field_value(
                    new_obj["output_tail"],
                    min_len=sub_min,
                    head=0,
                    tail=max(120, tail // 2),
                )
            else:
                nc_t, freed_t = _compact_json_field_value(
                    new_obj["output_tail"],
                    min_len=sub_min,
                    head=min(200, max(120, head)),
                    tail=0,
                )
            if freed_t > 0:
                new_obj["output_tail"] = nc_t
                changed = True

    if not changed:
        return s, 0
    new_s = json.dumps(new_obj, ensure_ascii=False, separators=(",", ":"))
    freed = max(0, len(s) - len(new_s))
    if freed <= 0:
        return s, 0
    return new_s, freed


def _compact_text_payload(
    s: str,
    min_len: int,
    head: int,
    tail: int,
    *,
    structured: bool = True,
    delete_only: bool = False,
    force_hard_overflow: bool = False,
) -> Tuple[str, int]:
    if len(s) <= min_len:
        return s, 0
    if structured:
        res = _compact_structured_json_str(
            s,
            min_len=min_len,
            head=head,
            tail=tail,
            delete_only=delete_only,
            force_hard_overflow=force_hard_overflow,
        )
        if res is not None:
            return res
    if delete_only:
        return _compact_str_delete_only(
            s,
            min_len=min_len,
            head=head,
            tail=tail,
            force_hard_overflow=force_hard_overflow,
        )
    return _compact_str(s, min_len=min_len, head=head, tail=tail)


def _compact_single_message(
    m: Dict[str, Any],
    level: int,
    *,
    structured: bool = True,
    delete_only: bool = False,
    force_hard_overflow: bool = False,
) -> Tuple[Dict[str, Any], int]:
    """Deterministically compact a single message at level 1, 2, or 3 without mutating `m`."""
    if not isinstance(m, dict) or level <= 0:
        return m, 0
    min_len, head, tail, reas_min_len = _COMPACT_LEVEL_SPECS.get(min(3, max(1, int(level))), _COMPACT_LEVEL_SPECS[1])
    role = m.get("role")
    if role == "assistant":
        has_reas = any(
            isinstance(m.get(rk), str) and len(m[rk]) > reas_min_len
            for rk in ("reasoning_content", "reasoning")
        )
        if not has_reas:
            return m, 0
        before_len = _msg_content_len(m)
        nm = dict(m)
        has_other_payload = bool(nm.get("tool_calls")) or bool(
            (nm.get("content").strip() if isinstance(nm.get("content"), str) else nm.get("content"))
        )
        changed_r = False
        for rk in ("reasoning_content", "reasoning"):
            rv = nm.get(rk)
            if isinstance(rv, str) and len(rv) > reas_min_len:
                if has_other_payload:
                    nm.pop(rk, None)
                    changed_r = True
                else:
                    if delete_only:
                        nc_r, rf = _compact_str_delete_only(
                            rv,
                            min_len=max(256, reas_min_len),
                            head=100,
                            tail=80,
                            force_hard_overflow=force_hard_overflow,
                        )
                    else:
                        nc_r, rf = _compact_str(rv, min_len=max(256, reas_min_len), head=100, tail=80)
                    if rf > 0:
                        nm[rk] = nc_r
                        changed_r = True
        if changed_r:
            freed = max(0, before_len - _msg_content_len(nm))
            return nm, freed
        return m, 0
    if role not in ("tool", "user"):
        return m, 0
    c = m.get("content")
    if isinstance(c, str) and len(c) > min_len:
        nc, freed = _compact_text_payload(
            c,
            min_len=min_len,
            head=head,
            tail=tail,
            structured=structured,
            delete_only=delete_only,
            force_hard_overflow=force_hard_overflow,
        )
        if freed > 0:
            nm = dict(m)
            nm["content"] = nc
            return nm, freed
        return m, 0
    if isinstance(c, list):
        new_parts = None
        msg_freed = 0
        for j, part in enumerate(c):
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                txt = part["text"]
                if len(txt) > min_len:
                    ntxt, freed = _compact_text_payload(
                        txt,
                        min_len=min_len,
                        head=head,
                        tail=tail,
                        structured=structured,
                        delete_only=delete_only,
                        force_hard_overflow=force_hard_overflow,
                    )
                    if freed > 0:
                        if new_parts is None:
                            new_parts = list(c)
                        np = dict(part)
                        np["text"] = ntxt
                        new_parts[j] = np
                        msg_freed += freed
        if new_parts is not None:
            nm = dict(m)
            nm["content"] = new_parts
            return nm, msg_freed
    return m, 0


def _first_user_msg_idx(msgs: List[Dict[str, Any]]) -> int:
    return next(
        (
            idx
            for idx, m in enumerate(msgs)
            if isinstance(m, dict) and m.get("role") == "user" and bool(_msg_text(m))
        ),
        -1,
    )


def _apply_compaction_levels(
    msgs: List[Dict[str, Any]],
    wm1: int,
    wm2: int = 0,
    wm3: int = 0,
    *,
    structured: bool = True,
    delete_only: bool = False,
    force_hard_overflow: bool = False,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Deterministically apply nested monotone compaction watermarks `wm1 >= wm2 >= wm3 >= 0`.

    - msgs[1:e3] use level 3 (tool calls preserved; tool/user outputs compacted to first 200 chars; all reasoning dropped)
    - msgs[e3:e2] use level 2 (1200/400/300 tool/user; all reasoning dropped)
    - msgs[e2:e1] use level 1 (3000/1000/800 tool/user; reasoning > 256 dropped)
    - msgs[0], first_user_idx, and the most recent 8 messages stay 100% verbatim.
    """
    max_eligible = max(1, len(msgs) - 8)
    e1 = min(max(0, int(wm1)), max_eligible)
    e2 = min(max(0, int(wm2)), e1)
    e3 = min(max(0, int(wm3)), e2)
    if e1 <= 1:
        return list(msgs), 0, 0
    first_user_idx = _first_user_msg_idx(msgs)
    cur_msgs = list(msgs)
    freed_total = 0
    compacted_count = 0
    for i in range(1, e1):
        if i == first_user_idx:
            continue
        lvl = 3 if i < e3 else (2 if i < e2 else 1)
        nm, freed = _compact_single_message(
            cur_msgs[i],
            lvl,
            structured=structured,
            delete_only=delete_only,
            force_hard_overflow=force_hard_overflow,
        )
        if freed > 0:
            cur_msgs[i] = nm
            freed_total += freed
            compacted_count += 1
    return cur_msgs, freed_total, compacted_count


def _apply_compaction_range(
    msgs: List[Dict[str, Any]],
    watermark: int,
    pass_level: int = 1,
    *,
    structured: bool = True,
    delete_only: bool = False,
    force_hard_overflow: bool = False,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Backward-compatible single-watermark wrapper over `_apply_compaction_levels`."""
    wm = max(0, int(watermark))
    pl = max(1, int(pass_level))
    return _apply_compaction_levels(
        msgs,
        wm1=wm,
        wm2=wm if pl >= 2 else 0,
        wm3=wm if pl >= 3 else 0,
        structured=structured,
        delete_only=delete_only,
        force_hard_overflow=force_hard_overflow,
    )


def _quantized_watermarks(
    min_wm: int,
    max_eligible: int,
    step: int = 8,
    include_tail: bool = False,
) -> List[int]:
    """Return sorted candidate compaction watermarks snapped to multiples of `step` up to max_eligible.

    By default (`include_tail=False`), avoids appending unquantized `max_eligible` so normal proactive
    compaction never thrashes by 2 messages at the tail; falls back to `[max_eligible]` only when
    `include_tail=True` (hard overflow / 400 recovery) or when `min_wm == 0` and `max_eligible < step`.
    """
    if max_eligible <= 1:
        return []
    step = max(2, int(step))
    cands: List[int] = []
    first = max(step, ((max(0, min_wm) + step - 1) // step) * step)
    w = first
    while w <= max_eligible:
        cands.append(w)
        w += step
    if include_tail:
        if (not cands or cands[-1] < max_eligible) and max_eligible >= min_wm:
            cands.append(max_eligible)
    elif not cands and min_wm <= 0 and max_eligible > 1:
        cands.append(max_eligible)
    return cands


def compact_context(
    body: Dict[str, Any],
    state: RuntimeState,
    target_free: int = 48000,
    allow_second_pass: bool = True,
    min_yield_chars: Optional[int] = None,
    min_clear_chars: int = 0,
    include_tail: bool = False,
    *,
    attempt_id: str = "",
    commit: bool = True,
    pending_commits: Optional[List[PendingWatermarkCommit]] = None,
    base_levels: Optional[Tuple[int, int, int]] = None,
    force_hard_overflow: bool = False,
) -> Tuple[Dict[str, Any], int, int]:
    """Nested monotone watermark-quantized, min-yield-gated KV-prefix-preserving compaction.

    Preserves messages[0], first_user_idx, tools schema, and the most recent 8 messages 100% verbatim.
    Advances at most one quantized level frontier (`wm1 >= wm2 >= wm3`) per call, and ONLY when the
    incremental yield beyond the currently pinned view is >= `min_yield_chars` (default 24,000 chars).
    """
    if not state.cfg.context_compact or not isinstance(body, dict):
        return body, 0, 0
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, 0, 0

    max_eligible = len(msgs) - 8
    step = max(2, int(state.cfg.context_compact_step))
    fp = conversation_fingerprint(msgs, attempt_id=attempt_id)
    prev_wm1, prev_wm2, prev_wm3 = (
        base_levels if base_levels is not None else state.compaction_watermarks.get_levels(fp)
    )
    # Length-regression guard: a shorter trajectory (e.g. fresh attempt without X-Dunno-Attempt-Id)
    # MUST NEVER inherit a stale watermark beyond its eligible window.
    if prev_wm1 > max_eligible:
        prev_wm1, prev_wm2, prev_wm3 = 0, 0, 0

    structured = bool(state.cfg.compact_structured)
    delete_only = bool(state.cfg.compact_delete_only)
    base_msgs, base_freed, _ = _apply_compaction_levels(
        msgs,
        prev_wm1,
        prev_wm2,
        prev_wm3,
        structured=structured,
        delete_only=delete_only,
        force_hard_overflow=force_hard_overflow,
    )
    base_lens = [_msg_content_len(m) for m in base_msgs]
    first_user_idx = _first_user_msg_idx(msgs)

    eff_min_yield = max(
        1,
        int(state.cfg.context_compact_min_yield_chars if min_yield_chars is None else min_yield_chars),
    )
    eff_target_inc = max(eff_min_yield, int(target_free))
    eff_clear_inc = max(eff_min_yield, int(min_clear_chars))

    cur_e1 = min(prev_wm1, max_eligible)
    cur_e2 = min(prev_wm2, cur_e1)
    cur_e3 = min(prev_wm3, cur_e2)

    levels_to_try = [1, 2, 3] if allow_second_pass else [1]
    chosen_wms: Optional[Tuple[int, int, int]] = None
    chosen_inc = 0
    fallback_wms: Optional[Tuple[int, int, int]] = None
    fallback_inc = 0

    for lvl in levels_to_try:
        prev_l = prev_wm1 if lvl == 1 else (prev_wm2 if lvl == 2 else prev_wm3)
        cur_el = cur_e1 if lvl == 1 else (cur_e2 if lvl == 2 else cur_e3)
        start_min = (prev_l + 1) if prev_l > 0 else 0
        cands = _quantized_watermarks(start_min, max_eligible, step=step, include_tail=include_tail)
        if not cands:
            continue

        # Incremental O(len(msgs)) evaluation of advancing only level `lvl` from `cur_el` to each quantized candidate
        scan_start = max(1, cur_el)
        max_cand = cands[-1]
        running_inc = 0
        best_cand = 0
        best_inc = 0
        cand_idx = 0
        for i in range(scan_start, max_cand):
            if i != first_user_idx:
                nm, _ = _compact_single_message(
                    msgs[i],
                    lvl,
                    structured=structured,
                    delete_only=delete_only,
                    force_hard_overflow=force_hard_overflow,
                )
                delta = max(0, base_lens[i] - _msg_content_len(nm))
                running_inc += delta
            next_pos = i + 1
            while cand_idx < len(cands) and cands[cand_idx] <= next_pos:
                if running_inc > best_inc:
                    best_inc = running_inc
                    best_cand = cands[cand_idx]
                cand_idx += 1
                if best_inc >= eff_target_inc:
                    break
            if best_inc >= eff_target_inc:
                break
        # Handle any trailing candidate equal to scan_start (unlikely, guarded)
        while cand_idx < len(cands) and best_inc < eff_target_inc:
            if running_inc > best_inc:
                best_inc = running_inc
                best_cand = cands[cand_idx]
            cand_idx += 1

        if best_cand <= 0 or best_inc < eff_min_yield:
            continue

        if lvl == 1:
            cand_wms = (max(prev_wm1, best_cand), prev_wm2, prev_wm3)
        elif lvl == 2:
            cand_wms = (max(prev_wm1, best_cand), max(prev_wm2, best_cand), prev_wm3)
        else:
            n2 = max(prev_wm2, best_cand)
            cand_wms = (max(prev_wm1, n2), n2, max(prev_wm3, best_cand))

        if best_inc >= eff_clear_inc:
            chosen_wms = cand_wms
            chosen_inc = best_inc
            break
        if best_inc > fallback_inc:
            fallback_wms = cand_wms
            fallback_inc = best_inc

    if chosen_wms is None:
        chosen_wms = fallback_wms
        chosen_inc = fallback_inc

    if chosen_wms is None or chosen_inc < eff_min_yield:
        return body, 0, 0

    new_wm1, new_wm2, new_wm3 = chosen_wms
    chosen_msgs, chosen_freed, chosen_count = _apply_compaction_levels(
        msgs,
        new_wm1,
        new_wm2,
        new_wm3,
        structured=structured,
        delete_only=delete_only,
        force_hard_overflow=force_hard_overflow,
    )
    if chosen_freed <= base_freed:
        return body, 0, 0

    pending = PendingWatermarkCommit(
        fp=fp,
        levels=(new_wm1, new_wm2, new_wm3),
        prev_levels=(prev_wm1, prev_wm2, prev_wm3),
        freed=chosen_freed,
        compacted_count=chosen_count,
        inc_freed=chosen_freed - base_freed,
    )
    if commit:
        pending.commit(state)
    elif pending_commits is not None:
        pending_commits.append(pending)
    out = dict(body)
    out["messages"] = chosen_msgs
    return out, chosen_freed, chosen_count


def _first_match_int(pattern: re.Pattern, text: str) -> Optional[int]:
    m = pattern.search(text or "")
    if not m:
        return None
    for g in m.groups():
        if g is not None:
            try:
                return int(g)
            except ValueError:
                pass
    return None


def maybe_compact_proactive(
    body: Dict[str, Any],
    state: RuntimeState,
    *,
    attempt_id: str = "",
    commit: bool = True,
    pending_commits: Optional[List[PendingWatermarkCommit]] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Proactively compact above `effective_compact_token_limit` (210K in minimal mode or 92% of context_window)
    using live calibration, nested monotone KV watermarks (`wm1 >= wm2 >= wm3`), and min-yield pinning."""
    if not state.cfg.context_compact or not isinstance(body, dict):
        return body, False
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, False

    max_eligible = len(msgs) - 8
    tok_limit = state.cfg.effective_compact_token_limit
    hard_limit = state.cfg.effective_compact_hard_overflow_tokens
    est_chars = estimate_prompt_chars(body)
    fp = conversation_fingerprint(msgs, attempt_id=attempt_id)
    prev_wm1, prev_wm2, prev_wm3 = state.compaction_watermarks.get_levels(fp)
    # Length-regression guard: never apply stale watermarks from a longer trajectory to a shorter attempt!
    if prev_wm1 > max_eligible:
        prev_wm1, prev_wm2, prev_wm3 = 0, 0, 0

    structured = bool(state.cfg.compact_structured)
    delete_only = bool(state.cfg.compact_delete_only)

    # Fast path: never compacted and still below effective_compact_token_limit
    if prev_wm1 == 0:
        est_toks, eff_cpt = state.token_calibration.estimate_tokens(fp, est_chars)
        if est_toks <= tok_limit:
            return body, False
        char_limit = int(tok_limit * eff_cpt)
        over_chars = max(0, max(est_chars - char_limit, int((est_toks - tok_limit) * eff_cpt)))
        near_hard = est_toks >= hard_limit
        min_yield = 1 if near_hard else state.cfg.context_compact_min_yield_chars
        target = max(48000, over_chars + 48000)
        compacted, freed, _ = compact_context(
            body,
            state,
            target_free=target,
            allow_second_pass=True,
            min_yield_chars=min_yield,
            min_clear_chars=over_chars,
            include_tail=near_hard,
            attempt_id=attempt_id,
            commit=commit,
            pending_commits=pending_commits,
            base_levels=(0, 0, 0),
            force_hard_overflow=near_hard,
        )
        if freed > 0:
            return compacted, True
        state.metrics.inc("context_compaction_pins", 1)
        return body, False

    # Watermarks are already pinned for this conversation: re-apply them deterministically first
    # so turns t+1, t+2, ... send the BIT-EXACT SAME compacted prefix until another >=min_yield block accrues!
    reused_msgs, freed, _ = _apply_compaction_levels(
        msgs,
        prev_wm1,
        prev_wm2,
        prev_wm3,
        structured=structured,
        delete_only=delete_only,
    )
    reused_chars = max(0, est_chars - freed)
    est_toks_after, eff_cpt = state.token_calibration.estimate_tokens(fp, reused_chars)
    if est_toks_after <= tok_limit:
        if freed > 0:
            out = dict(body)
            out["messages"] = reused_msgs
            state.metrics.inc("context_compaction_reuses", 1)
            return out, True
        return body, False

    # Still above effective_compact_token_limit even with pinned watermarks -> try advancing a single
    # nested monotone watermark level if it yields >= min_yield_chars (or >= 1 char near hard overflow).
    over_chars = max(0, int((est_toks_after - tok_limit) * eff_cpt))
    near_hard = est_toks_after >= hard_limit
    min_yield = 1 if near_hard else state.cfg.context_compact_min_yield_chars
    target = max(48000, over_chars + 48000)
    compacted, adv_freed, _ = compact_context(
        body,
        state,
        target_free=target,
        allow_second_pass=True,
        min_yield_chars=min_yield,
        min_clear_chars=over_chars,
        include_tail=near_hard,
        attempt_id=attempt_id,
        commit=commit,
        pending_commits=pending_commits,
        base_levels=(prev_wm1, prev_wm2, prev_wm3),
        force_hard_overflow=near_hard,
    )
    if adv_freed > 0:
        return compacted, True
    # Below hard overflow and incremental yield < min_yield_chars: pin existing watermarks unchanged!
    state.metrics.inc("context_compaction_pins", 1)
    if freed > 0:
        out = dict(body)
        out["messages"] = reused_msgs
        state.metrics.inc("context_compaction_reuses", 1)
        return out, True
    return body, False


def clamp_reply_tokens_from_400(body: Dict[str, Any], raw_text: str, state: RuntimeState) -> Optional[Dict[str, Any]]:
    if not isinstance(body, dict):
        return None
    avail = _first_match_int(_CTX_MAX_REPLY_RE, raw_text or "")
    if avail is None:
        # Derive available reply tokens from vLLM/SGLang `maximum context length is N ... M input tokens`
        max_len = _first_match_int(_CTX_MAX_LEN_RE, raw_text or "")
        ptok = _first_match_int(_CTX_PROMPT_TOK_RE, raw_text or "")
        if max_len is not None and ptok is not None and max_len > ptok:
            avail = max_len - ptok
    if avail is None or avail < 64:
        return None
    cur_mt = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
    if cur_mt > 0 and cur_mt <= avail:
        return None
    clamped = dict(body)
    if "max_completion_tokens" in clamped:
        clamped["max_completion_tokens"] = avail
    if "max_tokens" in clamped or "max_completion_tokens" not in clamped:
        clamped["max_tokens"] = avail
    if "thinking_budget" in clamped and int(clamped["thinking_budget"] or 0) >= avail:
        clamped["thinking_budget"] = max(0, avail - 512)
    if "answer_max" in clamped and int(clamped["answer_max"] or 0) > avail:
        clamped["answer_max"] = avail
    state.log(f"context-clamp: clamped max_tokens {cur_mt or 'default'} -> {avail}")
    return clamped


def recover_from_400(
    body: Dict[str, Any],
    raw_text: str,
    state: RuntimeState,
    allow_compact: bool = True,
    *,
    attempt_id: str = "",
    commit: bool = True,
    pending_commits: Optional[List[PendingWatermarkCommit]] = None,
    orig_body: Optional[Dict[str, Any]] = None,
    base_levels: Optional[Tuple[int, int, int]] = None,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Recover from HTTP 400 context-window errors: ALWAYS try reply-token clamp FIRST before compaction.

    When compacting, always compacts from immutable `orig_body` (when supplied) so retries never
    double-compact already-compacted text.
    """
    if not isinstance(body, dict):
        return None, False
    txt = raw_text or ""
    avail = _first_match_int(_CTX_MAX_REPLY_RE, txt)
    max_len = _first_match_int(_CTX_MAX_LEN_RE, txt)
    ptok = _first_match_int(_CTX_PROMPT_TOK_RE, txt)
    if avail is None and max_len is not None and ptok is not None and max_len > ptok:
        avail = max_len - ptok
    is_overflow = bool(_CTX_OVERFLOW_RE.search(txt))
    if avail is None and not is_overflow:
        return None, False
    # Step 1 (KV-preserving): ALWAYS attempt reply-token clamping first!
    if avail is not None and avail >= 64:
        clamped = clamp_reply_tokens_from_400(body, txt, state)
        if clamped is not None:
            return clamped, False
    # Step 2 (fallback only if clamping wasn't applicable/sufficient): watermark-quantized compaction
    if allow_compact and state.cfg.context_compact and (is_overflow or (avail is not None and avail < 4096)):
        ctx_win = max_len if max_len else state.cfg.context_window
        eff_ptok = ptok if ptok else ((ctx_win - avail) if avail is not None else 0)
        target_free = max(64000, max(16384, eff_ptok - (ctx_win - 16384)) * 4) if eff_ptok > 0 else 64000
        compact_src = body
        if isinstance(orig_body, dict) and isinstance(orig_body.get("messages"), list):
            compact_src = dict(body)
            compact_src["messages"] = orig_body["messages"]
        compacted, freed, _ = compact_context(
            compact_src,
            state,
            target_free=target_free,
            allow_second_pass=True,
            min_yield_chars=1,
            include_tail=True,
            attempt_id=attempt_id,
            commit=commit,
            pending_commits=pending_commits,
            base_levels=base_levels,
            force_hard_overflow=True,
        )
        if freed > 0:
            return compacted, True
    return None, False


def _detect_reasoning_loop(reas_tail: str) -> bool:
    """Detect pathological repetition loops in a sliding window of reasoning, content, or tool args."""
    if not reas_tail or len(reas_tail) < 384:
        return False
    win = reas_tail[-3000:]
    if len(win) >= 1500:
        tail_b = win[-1500:].encode("utf-8", "ignore")
        if len(tail_b) >= 1500 and (len(zlib.compress(tail_b, 1)) / len(tail_b)) < 0.14:
            return True
    if len(win) >= 64 * 6:
        seen = set()
        limit = len(win) - 63
        for i in range(0, limit, 16):
            sub = win[i : i + 64]
            if sub in seen:
                continue
            seen.add(sub)
            if len("".join(sub.split())) < 32:
                continue
            if win.count(sub) >= 6:
                return True
    return False


_HEREDOC_START_RE = re.compile(
    r"(?:(?:^|[;&|]\s*)(?:cat|tee|sh|bash|zsh|python3?|node|perl|ruby|patch|apply_patch|git|env)\b[^\n]*<<-?[ \t]*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?"
    r"|<<-?[ \t]*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"](?:[ \t]*(?:>|>>|\||&&|;|$)))"
)


def _detect_structured_output_loop(tail: str, total_len: int) -> bool:
    """Stricter repetition detector for `content` and per-index `tool_calls` arguments.

    Avoids false triggers on normal unit test suites, JSON fixtures, comment banners, or Go/TS tables:
    requires total_len >= 6000, zlib ratio < 0.08 over last 3000B, OR >= 12 repeats of a 96-char slice
    with >= 48 alphanumeric characters inside the last 3000 chars.
    """
    if not tail or total_len < 6000 or len(tail) < 3000:
        return False
    win = tail[-3000:]
    tail_b = win.encode("utf-8", "ignore")
    if len(tail_b) >= 3000 and (len(zlib.compress(tail_b, 1)) / len(tail_b)) < 0.08:
        return True
    seen: Set[str] = set()
    limit = len(win) - 95
    for i in range(0, limit, 16):
        sub = win[i : i + 96]
        if sub in seen:
            continue
        seen.add(sub)
        if sum(1 for ch in sub if ch.isalnum()) < 48:
            continue
        if win.count(sub) >= 12:
            return True
    return False


def _count_unclosed_tool_calls_outside_code(full_text: str) -> Tuple[int, int]:
    """Count unclosed `<tool_call>` tags outside fenced code blocks and heredocs.

    Returns `(open_tc_delta, unclosed_tc_chars)`.
    """
    if "<tool_call>" not in (full_text or ""):
        return 0, 0
    in_fence = False
    heredoc_delim: Optional[str] = None
    open_cnt = 0
    close_cnt = 0
    unclosed_start: Optional[int] = None
    offset = 0
    for raw_line in full_text.splitlines(True):
        s = raw_line.strip()
        if heredoc_delim is not None:
            if s == heredoc_delim:
                heredoc_delim = None
            offset += len(raw_line)
            continue
        if s.startswith("```"):
            in_fence = not in_fence
            offset += len(raw_line)
            continue
        if not in_fence:
            hm = _HEREDOC_START_RE.search(raw_line)
            if hm:
                heredoc_delim = hm.group(1) or hm.group(2)
            pos = 0
            while True:
                i_open = raw_line.find("<tool_call>", pos)
                i_close = raw_line.find("</tool_call>", pos)
                if i_open == -1 and i_close == -1:
                    break
                if i_open != -1 and (i_close == -1 or i_open < i_close):
                    if open_cnt == close_cnt:
                        unclosed_start = offset + i_open
                    open_cnt += 1
                    pos = i_open + len("<tool_call>")
                else:
                    if close_cnt < open_cnt:
                        close_cnt += 1
                        if open_cnt == close_cnt:
                            unclosed_start = None
                    pos = i_close + len("</tool_call>")
        offset += len(raw_line)
    delta = max(0, open_cnt - close_cnt)
    unclosed_chars = (len(full_text) - unclosed_start) if (delta > 0 and unclosed_start is not None) else 0
    return delta, unclosed_chars


def _detect_content_loop(
    content_tail: str,
    total_content_len: int,
    open_tc_delta: int = 0,
    unclosed_tc_chars: int = 0,
) -> bool:
    """Detect pathological repetition loops or runaway unclosed `<tool_call>` output in `content`."""
    if open_tc_delta >= 6:
        return True
    if open_tc_delta > 0 and unclosed_tc_chars >= 24576:
        return True
    return _detect_structured_output_loop(content_tail, total_content_len)


def _tail_from_parts(parts: List[str], max_chars: int = 3000) -> str:
    buf: List[str] = []
    n = 0
    for p in reversed(parts):
        buf.append(p)
        n += len(p)
        if n >= max_chars:
            break
    s = "".join(reversed(buf))
    return s[-max_chars:] if len(s) > max_chars else s


# ---------------------------------------------------------------------------
# Upstream SSE Collection, Real-Time LOOP_GUARD & Instant CancelGroup
# ---------------------------------------------------------------------------

class CancelGroup:
    """Coordinates instant TCP socket teardown of straggler parallel upstream lanes."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._conns: Set[Any] = set()

    def is_set(self) -> bool:
        return self.event.is_set()

    def register(self, conn: Any) -> bool:
        with self._lock:
            if self.event.is_set():
                self._close_conn(conn)
                return False
            self._conns.add(conn)
            return True

    def unregister(self, conn: Any) -> None:
        with self._lock:
            self._conns.discard(conn)

    @staticmethod
    def _close_conn(conn: Any) -> None:
        try:
            s = getattr(conn, "sock", None)
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

    def cancel(self) -> None:
        with self._lock:
            self.event.set()
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            self._close_conn(conn)


def _open_conn(base_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        port = parsed.port or 443
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    base_path = parsed.path.rstrip("/")
    return conn, base_path


class _ThinkTagStreamSplitter:
    """Streaming fallback splitter for inline `<think>...</think>` when upstream omits `reasoning_content`.

    Zero-overhead passthrough as soon as non-`<think>` content appears or structured reasoning is seen.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._state = "init"  # "init" | "in_think" | "passthrough"
        self._buf = ""

    def disable(self) -> Tuple[str, str]:
        """Switch straight to passthrough (called when upstream emits native `reasoning_content`)."""
        if self._state == "passthrough":
            return "", ""
        out_r = ""
        out_c = ""
        if self._state == "init" and self._buf:
            out_c = self._buf
        elif self._state == "in_think" and self._buf:
            out_r = self._buf
        self._buf = ""
        self._state = "passthrough"
        return out_r, out_c

    def feed(self, chunk: str) -> Tuple[str, str]:
        """Feed a content delta; returns `(reasoning_piece, content_piece)`."""
        if not chunk:
            return "", ""
        if self._state == "passthrough":
            return "", chunk

        if self._state == "init":
            self._buf += chunk
            stripped = self._buf.lstrip()
            if not stripped:
                return "", ""
            if stripped.startswith(self._OPEN):
                after = stripped[len(self._OPEN) :]
                self._buf = ""
                self._state = "in_think"
                return self.feed(after) if after else ("", "")
            if self._OPEN.startswith(stripped):
                # Partial prefix of "<think>" across SSE chunks -> hold briefly
                return "", ""
            # Not a <think> block -> flush buffered text to content and passthrough forever
            out_c = self._buf
            self._buf = ""
            self._state = "passthrough"
            return "", out_c

        # self._state == "in_think"
        self._buf += chunk
        idx = self._buf.find(self._CLOSE)
        if idx != -1:
            r_part = self._buf[:idx]
            rest = self._buf[idx + len(self._CLOSE) :].lstrip("\r\n")
            self._buf = ""
            self._state = "passthrough"
            return r_part, rest
        # Keep trailing len(CLOSE)-1 chars in case "</think>" spans two SSE chunks
        keep = len(self._CLOSE) - 1
        if len(self._buf) > keep:
            emit_r = self._buf[:-keep]
            self._buf = self._buf[-keep:]
            return emit_r, ""
        return "", ""

    def flush(self) -> Tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        if self._state == "in_think":
            self._state = "passthrough"
            return rem, ""
        self._state = "passthrough"
        return "", rem


def _split_inline_think_message(msg: Dict[str, Any]) -> None:
    """In-place fallback split of `<think>...</think>` inside non-SSE JSON completion message."""
    if not isinstance(msg, dict):
        return
    if msg.get("reasoning_content") or msg.get("reasoning"):
        return
    content = msg.get("content")
    if not isinstance(content, str) or not content:
        return
    stripped = content.lstrip()
    if not stripped.startswith("<think>"):
        return
    body = stripped[len("<think>") :]
    idx = body.find("</think>")
    if idx != -1:
        r_txt = body[:idx]
        c_txt = body[idx + len("</think>") :].lstrip("\r\n")
        msg["reasoning_content"] = r_txt
        msg["content"] = c_txt
    else:
        msg["reasoning_content"] = body
        msg["content"] = ""


def upstream_stream_collect(
    base_url: str,
    path: str,
    body: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    *,
    is_secondary: bool = False,
    cancel_group: Optional[CancelGroup] = None,
    allow_loop_guard: bool = True,
    attempt_id: str = "",
    _orig_body: Optional[Dict[str, Any]] = None,
    _pending_commit: Optional[PendingWatermarkCommit] = None,
    _loop_retry: bool = False,
    _compact_retries: int = 0,
    _0079_retried: bool = False,
    _effort_retried: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    """Call an upstream `/v1/chat/completions` via SSE (or JSON fallback) with:
    - Instant socket cancellation (`CancelGroup`),
    - Real-time `LOOP_GUARD` rumination abort + 1x capability-gated retry,
    - Automatic 0079 fallback & self-learning HTTP 400 effort-enum fallback,
    - Inline `<think>...</think>` streaming fallback when upstream omits `reasoning_content`,
    - Prefix-preserving Context Compaction & 400 reply-token clamp (immutable retries + atomic 200 commit),
    - Hollow-stream & partial-JSON SSE EOF rejection (never returns HTTP 200 on truncated tool_calls).
    """
    if cancel_group is not None and cancel_group.is_set():
        return 499, {"cancelled": True}

    clean_body = _strip_proxy_meta(body)
    eff_orig_body = _strip_proxy_meta(_orig_body) if _orig_body is not None else clean_body
    req_body = dict(clean_body)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}

    state.metrics.inc("upstream_calls_secondary" if is_secondary else "upstream_calls_primary", 1)

    data = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
    hdrs = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "Connection": "close",
    }
    eff_auth = (f"Bearer {state.cfg.upstream_api_key}" if state.cfg.upstream_api_key else auth) or ""
    if eff_auth:
        hdrs["Authorization"] = eff_auth

    conn, base_path = _open_conn(base_url, state.cfg.upstream_timeout_s)
    loop_aborted = False
    loop_chars = 0
    loop_source = "reasoning"
    sse_error: Optional[Dict[str, Any]] = None
    try:
        conn.connect()
        if cancel_group is not None and not cancel_group.register(conn):
            return 499, {"cancelled": True}
        conn.request("POST", base_path + path, body=data, headers=hdrs)
        resp = conn.getresponse()
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()

        if status != 200:
            raw = resp.read()
            if cancel_group is not None:
                cancel_group.unregister(conn)
            conn.close()
            raw_txt = raw.decode("utf-8", "replace")
            # Runtime auto-fallback if upstream lacks 0079 adaptive effort support
            if (
                status in (400, 422)
                and not _0079_retried
                and (req_body.get("reasoning_effort") == "auto" or "adaptive_min_budget" in req_body)
                and _UNSUPPORTED_0079_RE.search(raw_txt)
            ):
                remapped = state.mark_0079_unsupported(raw_txt)
                fb = dict(body)
                min_b = fb.pop("adaptive_min_budget", None)
                if remapped is not None:
                    fb["reasoning_effort"] = remapped
                else:
                    fb.pop("reasoning_effort", None)
                if min_b is not None and "thinking_budget" not in fb and state.caps.supports_thinking_budget:
                    fb["thinking_budget"] = int(min_b)
                return upstream_stream_collect(
                    base_url,
                    path,
                    fb,
                    auth,
                    state,
                    is_secondary=is_secondary,
                    cancel_group=cancel_group,
                    allow_loop_guard=allow_loop_guard,
                    attempt_id=attempt_id,
                    _orig_body=eff_orig_body,
                    _pending_commit=_pending_commit,
                    _loop_retry=_loop_retry,
                    _compact_retries=_compact_retries,
                    _0079_retried=True,
                    _effort_retried=_effort_retried,
                )
            # Self-learning HTTP 400/422 effort-enum fallback (e.g. max -> xhigh -> high or strip)
            if (
                status in (400, 422)
                and not _effort_retried
                and "reasoning_effort" in req_body
                and _UNSUPPORTED_EFFORT_RE.search(raw_txt)
            ):
                rej_eff = str(req_body.get("reasoning_effort") or "")
                remapped = state.learn_effort_from_400(raw_txt, rej_eff)
                if remapped != rej_eff:
                    fb = dict(body)
                    fb.pop("adaptive_min_budget", None)
                    if remapped is not None:
                        fb["reasoning_effort"] = remapped
                    else:
                        fb.pop("reasoning_effort", None)
                    return upstream_stream_collect(
                        base_url,
                        path,
                        fb,
                        auth,
                        state,
                        is_secondary=is_secondary,
                        cancel_group=cancel_group,
                        allow_loop_guard=allow_loop_guard,
                        attempt_id=attempt_id,
                        _orig_body=eff_orig_body,
                        _pending_commit=_pending_commit,
                        _loop_retry=_loop_retry,
                        _compact_retries=_compact_retries,
                        _0079_retried=_0079_retried,
                        _effort_retried=True,
                    )
            if status == 400 and _compact_retries < 3:
                rec_pending: List[PendingWatermarkCommit] = []
                recovered, did_rec_compact = recover_from_400(
                    req_body,
                    raw_txt,
                    state,
                    allow_compact=(_compact_retries < 2),
                    attempt_id=attempt_id,
                    commit=False,
                    pending_commits=rec_pending,
                    orig_body=eff_orig_body,
                    base_levels=(_pending_commit.levels if _pending_commit is not None else None),
                )
                if recovered is not None:
                    next_pending = rec_pending[-1] if (did_rec_compact and rec_pending) else _pending_commit
                    return upstream_stream_collect(
                        base_url,
                        path,
                        recovered,
                        auth,
                        state,
                        is_secondary=is_secondary,
                        cancel_group=cancel_group,
                        allow_loop_guard=allow_loop_guard,
                        attempt_id=attempt_id,
                        _orig_body=eff_orig_body,
                        _pending_commit=next_pending,
                        _loop_retry=_loop_retry,
                        _compact_retries=_compact_retries + 1,
                        _0079_retried=_0079_retried,
                        _effort_retried=_effort_retried,
                    )
            try:
                err_obj = json.loads(raw)
            except Exception:
                err_obj = {"error": {"message": raw_txt[:500]}}
            return status, err_obj

        if "text/event-stream" not in ctype:
            raw = resp.read()
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and (
                isinstance(parsed.get("error"), dict) or parsed.get("object") == "error"
            ):
                sse_error = parsed
            else:
                if isinstance(parsed, dict) and isinstance(parsed.get("choices"), list) and parsed["choices"]:
                    _split_inline_think_message((parsed["choices"][0] or {}).get("message"))
                hollow, hreason = _is_hollow_completion(parsed)
                if hollow:
                    return 502, {"error": {"message": f"dunno proxy: {hreason}", "type": "hollow_stream"}}
                commit_pending_watermark(state, _pending_commit)
                if isinstance(parsed, dict):
                    state.record_prompt_tokens(req_body, parsed.get("usage"), attempt_id=attempt_id)
                return 200, parsed

        cid = None
        created = int(time.time())
        model = str(req_body.get("model") or "")
        role = "assistant"
        content_parts: List[str] = []
        content_len = 0
        last_content_loop_check = 0
        saw_tc_tag_in_content = False
        tc_prev_tail = ""
        reas_parts: List[str] = []
        reas_len = 0
        last_loop_check = 0
        tc_args_by_idx: Dict[int, Dict[str, Any]] = {}
        finish_reason = None
        usage_obj = None
        lp_content: List[Any] = []
        lp_reasoning: List[Any] = []
        tc_map: Dict[int, Dict[str, Any]] = {}
        think_splitter = _ThinkTagStreamSplitter()
        saw_native_reasoning = False
        saw_done = False
        malformed_sse_frames = 0

        def _append_reasoning_and_check_loop(piece: str) -> bool:
            nonlocal reas_len, last_loop_check, loop_aborted, loop_chars, loop_source
            if not piece:
                return False
            reas_parts.append(piece)
            reas_len += len(piece)
            if (
                allow_loop_guard
                and state.cfg.loop_guard
                and (not _loop_retry)
                and reas_len >= 1500
                and (reas_len - last_loop_check >= 256)
            ):
                last_loop_check = reas_len
                if _detect_reasoning_loop(_tail_from_parts(reas_parts, 3000)):
                    loop_aborted = True
                    loop_chars = reas_len
                    loop_source = "reasoning"
                    return True
            return False

        def _append_content_and_check_loop(piece: str) -> bool:
            nonlocal content_len, last_content_loop_check, saw_tc_tag_in_content, tc_prev_tail, loop_aborted, loop_chars, loop_source
            if not piece:
                return False
            content_parts.append(piece)
            content_len += len(piece)
            combined_tag_slice = tc_prev_tail + piece
            if "<tool_call>" in combined_tag_slice:
                saw_tc_tag_in_content = True
            tc_prev_tail = combined_tag_slice[-16:]
            if (
                allow_loop_guard
                and state.cfg.loop_guard
                and (not _loop_retry)
                and ((saw_tc_tag_in_content and content_len >= 256) or content_len >= 6000)
                and (content_len - last_content_loop_check >= 512)
            ):
                last_content_loop_check = content_len
                open_delta, unclosed_chars = (
                    _count_unclosed_tool_calls_outside_code("".join(content_parts))
                    if saw_tc_tag_in_content
                    else (0, 0)
                )
                if _detect_content_loop(
                    _tail_from_parts(content_parts, 3500),
                    content_len,
                    open_tc_delta=open_delta,
                    unclosed_tc_chars=unclosed_chars,
                ):
                    loop_aborted = True
                    loop_chars = content_len
                    loop_source = "unclosed_tool_call" if open_delta > 0 else "content"
                    return True
            return False

        while sse_error is None:
            if cancel_group is not None and cancel_group.is_set():
                return 499, {"cancelled": True}
            raw_line = resp.readline()
            if not raw_line:
                break
            if cancel_group is not None and cancel_group.is_set():
                return 499, {"cancelled": True}
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            try:
                ev = json.loads(payload)
            except Exception:
                malformed_sse_frames += 1
                continue
            if not isinstance(ev, dict):
                continue
            if isinstance(ev.get("error"), dict) or ev.get("object") == "error":
                sse_error = ev
                break
            if ev.get("id") and not cid:
                cid = str(ev["id"])
            if ev.get("created"):
                created = int(ev["created"])
            if ev.get("model"):
                model = str(ev["model"])
            if isinstance(ev.get("usage"), dict):
                usage_obj = ev["usage"]

            choices = ev.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0] or {}
            if ch0.get("finish_reason") is not None:
                finish_reason = ch0["finish_reason"]

            lp = ch0.get("logprobs")
            if isinstance(lp, dict):
                if isinstance(lp.get("content"), list):
                    lp_content.extend(lp["content"])
                r_lp = (
                    lp.get("reasoning_content")
                    if isinstance(lp.get("reasoning_content"), list)
                    else lp.get("reasoning")
                )
                if isinstance(r_lp, list):
                    lp_reasoning.extend(r_lp)

            delta = ch0.get("delta") or {}
            if delta.get("role"):
                role = str(delta["role"])
            r_delta = delta.get("reasoning_content")
            if r_delta is None:
                r_delta = delta.get("reasoning")
            if isinstance(r_delta, str) and r_delta:
                if not saw_native_reasoning:
                    saw_native_reasoning = True
                    dr, dc = think_splitter.disable()
                    if dc and _append_content_and_check_loop(dc):
                        break
                    if dr and _append_reasoning_and_check_loop(dr):
                        break
                if _append_reasoning_and_check_loop(r_delta):
                    break
            c_delta = delta.get("content")
            if isinstance(c_delta, str) and c_delta:
                if saw_native_reasoning:
                    if _append_content_and_check_loop(c_delta):
                        break
                else:
                    r_piece, c_piece = think_splitter.feed(c_delta)
                    if r_piece and _append_reasoning_and_check_loop(r_piece):
                        break
                    if c_piece and _append_content_and_check_loop(c_piece):
                        break
            tc_deltas = delta.get("tool_calls")
            if isinstance(tc_deltas, list):
                touched_idxs: Set[int] = set()
                for pos, tcd in enumerate(tc_deltas):
                    if not isinstance(tcd, dict):
                        continue
                    idx = int(tcd.get("index", pos))
                    entry = tc_map.get(idx)
                    if entry is None:
                        entry = {
                            "id": tcd.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": tcd.get("type") or "function",
                            "function": {"name": "", "arguments": ""},
                        }
                        tc_map[idx] = entry
                    else:
                        if tcd.get("id"):
                            entry["id"] = tcd["id"]
                        if tcd.get("type"):
                            entry["type"] = tcd["type"]
                    fn = tcd.get("function") or {}
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        entry["function"]["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                        arg_d = fn["arguments"]
                        entry["function"]["arguments"] += arg_d
                        slot = tc_args_by_idx.get(idx)
                        if slot is None:
                            slot = {"parts": [], "len": 0, "last_check": 0}
                            tc_args_by_idx[idx] = slot
                        slot["parts"].append(arg_d)
                        slot["len"] += len(arg_d)
                        touched_idxs.add(idx)
                if allow_loop_guard and state.cfg.loop_guard and (not _loop_retry):
                    for idx in touched_idxs:
                        slot = tc_args_by_idx[idx]
                        if slot["len"] >= 6000 and (slot["len"] - slot["last_check"] >= 512):
                            slot["last_check"] = slot["len"]
                            if _detect_structured_output_loop(_tail_from_parts(slot["parts"], 3500), slot["len"]):
                                loop_aborted = True
                                loop_chars = slot["len"]
                                loop_source = "tool_call_args"
                                break
                    if loop_aborted:
                        break

        if loop_aborted or sse_error is not None:
            CancelGroup._close_conn(conn)
        else:
            fl_r, fl_c = think_splitter.flush()
            if fl_r:
                reas_parts.append(fl_r)
            if fl_c:
                content_parts.append(fl_c)
            has_payload = bool(content_parts or reas_parts or tc_map)
            if not has_payload:
                return 502, {
                    "error": {
                        "message": f"dunno proxy: upstream SSE closed with 0 tokens (hollow stream, finish_reason={finish_reason})",
                        "type": "hollow_stream",
                    }
                }
            if tc_map:
                ordered_tcs = [tc_map[k] for k in sorted(tc_map.keys())]
                if finish_reason is None and not saw_done:
                    return 502, {
                        "error": {
                            "message": (
                                f"dunno proxy: upstream SSE closed before terminal finish_reason/[DONE] "
                                f"while streaming tool_calls (malformed_frames={malformed_sse_frames})"
                            ),
                            "type": "truncated_tool_call_stream",
                        }
                    }
                for tc_item in ordered_tcs:
                    tc_fn = tc_item.get("function") or {}
                    tc_name = str(tc_fn.get("name") or "").strip()
                    tc_raw_args = tc_fn.get("arguments")
                    parsed_tc_args, _ = repair_tool_call_json(tc_raw_args)
                    if (not tc_name) or (parsed_tc_args is None):
                        return 502, {
                            "error": {
                                "message": (
                                    f"dunno proxy: truncated or unparseable tool_call JSON in upstream SSE "
                                    f"(name={tc_name!r}, finish_reason={finish_reason}, saw_done={saw_done}, "
                                    f"malformed_frames={malformed_sse_frames})"
                                ),
                                "type": "truncated_tool_call_stream",
                            }
                        }
            elif finish_reason is None and not saw_done and malformed_sse_frames > 0:
                return 502, {
                    "error": {
                        "message": (
                            f"dunno proxy: upstream SSE ended prematurely with {malformed_sse_frames} malformed frame(s)"
                        ),
                        "type": "truncated_sse_stream",
                    }
                }
            msg: Dict[str, Any] = {"role": role, "content": "".join(content_parts)}
            if reas_parts:
                msg["reasoning_content"] = "".join(reas_parts)
            if tc_map:
                msg["tool_calls"] = [tc_map[k] for k in sorted(tc_map.keys())]
            choice_out: Dict[str, Any] = {
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason or ("tool_calls" if tc_map else "stop"),
            }
            if lp_content or lp_reasoning:
                lp_out: Dict[str, Any] = {}
                if lp_content:
                    lp_out["content"] = lp_content
                if lp_reasoning:
                    lp_out["reasoning_content"] = lp_reasoning
                choice_out["logprobs"] = lp_out
            out: Dict[str, Any] = {
                "id": cid or ("chatcmpl-" + uuid.uuid4().hex),
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [choice_out],
            }
            commit_pending_watermark(state, _pending_commit)
            if usage_obj is not None:
                out["usage"] = usage_obj
                state.record_prompt_tokens(req_body, usage_obj, attempt_id=attempt_id)
            return 200, out
    except Exception as e:
        if cancel_group is not None and cancel_group.is_set():
            return 499, {"cancelled": True}
        return 502, {"error": {"message": f"dunno proxy: upstream {base_url} failed: {e}", "type": "upstream_exception"}}
    finally:
        if cancel_group is not None:
            cancel_group.unregister(conn)
        try:
            conn.close()
        except Exception:
            pass

    if sse_error is not None:
        if _compact_retries < 3:
            rec_pending_sse: List[PendingWatermarkCommit] = []
            recovered, did_rec_compact_sse = recover_from_400(
                req_body,
                json.dumps(sse_error, ensure_ascii=False),
                state,
                allow_compact=(_compact_retries < 2),
                attempt_id=attempt_id,
                commit=False,
                pending_commits=rec_pending_sse,
                orig_body=eff_orig_body,
                base_levels=(_pending_commit.levels if _pending_commit is not None else None),
            )
            if recovered is not None:
                next_pending_sse = (
                    rec_pending_sse[-1] if (did_rec_compact_sse and rec_pending_sse) else _pending_commit
                )
                return upstream_stream_collect(
                    base_url,
                    path,
                    recovered,
                    auth,
                    state,
                    is_secondary=is_secondary,
                    cancel_group=cancel_group,
                    allow_loop_guard=allow_loop_guard,
                    attempt_id=attempt_id,
                    _orig_body=eff_orig_body,
                    _pending_commit=next_pending_sse,
                    _loop_retry=_loop_retry,
                    _compact_retries=_compact_retries + 1,
                    _0079_retried=_0079_retried,
                    _effort_retried=_effort_retried,
                )
        err_status = 400
        if isinstance(sse_error.get("error"), dict):
            st = sse_error["error"].get("status") or sse_error["error"].get("status_code")
            if isinstance(st, int) and 400 <= st <= 599:
                err_status = st
            elif _TRANSIENT_ERR_RE.search(_err_summary(sse_error, 400)):
                err_status = 502
        elif _TRANSIENT_ERR_RE.search(_err_summary(sse_error, 400)):
            err_status = 502
        return err_status, sse_error

    if loop_aborted:
        state.metrics.inc("loop_guard_aborts", 1)
        if loop_source != "reasoning":
            state.metrics.inc("content_loop_guard_aborts", 1)
        state.log(f"loop-guard: aborted runaway {loop_source} loop at {loop_chars} chars -> retrying bounded")
        if cancel_group is not None and cancel_group.is_set():
            return 499, {"cancelled": True}
        retry_body = dict(body)
        retry_body.pop("adaptive_min_budget", None)
        retry_body["seed"] = (uuid.uuid4().int & 0x7FFFFFFF) or 13
        if retry_body.get("temperature") is not None and float(retry_body.get("temperature") or 0.0) == 0.0:
            retry_body["temperature"] = 0.2
        mt = int(retry_body.get("max_tokens") or retry_body.get("max_completion_tokens") or 0)
        if loop_source != "reasoning" and mt > 16384:
            mt = 16384
            retry_body["max_tokens"] = mt
            retry_body.pop("max_completion_tokens", None)
        if state.caps.supports_thinking_budget:
            cur_tb = int(retry_body.get("thinking_budget") or 0)
            new_tb = min(cur_tb if cur_tb > 0 else 16384, 12288)
            if mt > 0:
                if mt <= 1024:
                    new_tb = min(max(128, mt // 2), max(128, mt - 128))
                elif new_tb >= mt:
                    new_tb = max(1024, mt - 1024)
            retry_body["thinking_budget"] = new_tb
            if state.caps.supports_answer_max:
                retry_body["answer_max"] = min(state.cfg.tool_answer_max, max(128, mt - new_tb) if mt > 0 else 8192)
            else:
                retry_body.pop("answer_max", None)
        else:
            retry_body.pop("thinking_budget", None)
            retry_body.pop("answer_max", None)
            bounded_mt = min(mt, 8192) if mt > 0 else 8192
            retry_body["max_tokens"] = bounded_mt
            retry_body.pop("max_completion_tokens", None)
        return upstream_stream_collect(
            base_url,
            path,
            retry_body,
            auth,
            state,
            is_secondary=is_secondary,
            cancel_group=cancel_group,
            attempt_id=attempt_id,
            _orig_body=eff_orig_body,
            _pending_commit=_pending_commit,
            _loop_retry=True,
            _compact_retries=_compact_retries,
            _0079_retried=_0079_retried,
            _effort_retried=_effort_retried,
        )

    return 502, {"error": {"message": "dunno proxy: empty upstream stream", "type": "hollow_stream"}}


def upstream_simple_get(base_url: str, path: str, auth: str, state: RuntimeState, timeout: float = 30.0) -> Tuple[int, Any]:
    hdrs: Dict[str, str] = {}
    eff_auth = (f"Bearer {state.cfg.upstream_api_key}" if state.cfg.upstream_api_key else auth) or ""
    if eff_auth:
        hdrs["Authorization"] = eff_auth
    req = urllib.request.Request(base_url + path, headers=hdrs, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": {"message": raw[:500].decode("utf-8", "replace")}}
    except Exception as e:
        return 502, {"error": {"message": f"dunno proxy: upstream GET failed: {e}"}}


# ---------------------------------------------------------------------------
# DeepConf, AST Syntax & Action Canonicalization
# ---------------------------------------------------------------------------

def _extract_lp_values(items: Any) -> List[float]:
    if not isinstance(items, list):
        return []
    vals: List[float] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        lp = it.get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0:
            vals.append(float(lp))
    return vals


def _extract_pre_think_close_lps(content_items: Any) -> Optional[List[float]]:
    """When split reasoning logprobs are absent, extract logprobs before `</think>` if present in token texts."""
    if not isinstance(content_items, list) or not content_items:
        return None
    buf = ""
    pre_vals: List[float] = []
    saw_close = False
    for it in content_items:
        if not isinstance(it, dict):
            continue
        tok = it.get("token")
        lp = it.get("logprob")
        if isinstance(tok, str):
            buf += tok
            if "</think>" in buf:
                saw_close = True
                break
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0:
            pre_vals.append(float(lp))
    return pre_vals if (saw_close and pre_vals) else None


def extract_deepconf_stats(ch: Dict[str, Any]) -> Dict[str, Optional[float]]:
    lp_obj = (ch or {}).get("logprobs")
    if not isinstance(lp_obj, dict):
        return {"r_mean": None, "r_tail512": None, "tail20": None, "p_ans": None}
    r_items = lp_obj.get("reasoning_content")
    if not isinstance(r_items, list):
        r_items = lp_obj.get("reasoning")
    r_vals = _extract_lp_values(r_items)
    c_items = lp_obj.get("content")
    c_vals = _extract_lp_values(c_items)

    r_mean: Optional[float] = None
    r_tail512: Optional[float] = None
    tail20: Optional[float] = None
    if r_vals:
        r_mean = round(sum(r_vals) / len(r_vals), 4)
        t512 = r_vals[-512:]
        r_tail512 = round(sum(t512) / len(t512), 4)
        k = max(1, math.ceil(len(r_vals) * 0.20))
        tail20 = round(sum(r_vals[-k:]) / k, 4)
    elif c_vals:
        # Fallback when split reasoning_content logprobs are absent: prefer pre-</think> tokens,
        # otherwise compute tail512 from the last 512 tokens of content logprobs (never collapse to r_mean).
        src = _extract_pre_think_close_lps(c_items) or c_vals
        r_mean = round(sum(src) / len(src), 4)
        t512 = src[-512:]
        r_tail512 = round(sum(t512) / len(t512), 4)
        k = max(1, math.ceil(len(src) * 0.20))
        tail20 = round(sum(src[-k:]) / k, 4)

    p_ans: Optional[float] = None
    if c_vals:
        tail_c = c_vals[-16:]
        p_ans = round(math.exp(sum(tail_c) / len(tail_c)), 4)

    return {"r_mean": r_mean, "r_tail512": r_tail512, "tail20": tail20, "p_ans": p_ans}


def _r_conf(c: Dict[str, Any]) -> Optional[float]:
    if c.get("r_mean") is not None and c.get("r_tail512") is not None:
        return 0.5 * (c["r_mean"] + c["r_tail512"])
    if c.get("r_mean") is not None:
        return c["r_mean"]
    return None


def check_python_code_syntax(content: str) -> Tuple[bool, Optional[str]]:
    if not content:
        return True, None
    if content.count("```") % 2 == 1:
        return False, "unclosed_code_fence"
    for lang, code in _CODE_FENCE_RE.findall(content):
        tag = (lang or "").strip().lower()
        is_py = tag in _PY_LANG_TAGS or (tag == "" and bool(_PY_START_RE.search(code)))
        if not is_py:
            continue
        stripped = code.strip()
        if not stripped:
            continue
        try:
            ast.parse(stripped)
        except SyntaxError as e:
            return False, f"SyntaxError: {e.msg}"
    return True, None


def _normalize_scalar(val: str) -> str:
    val = val.strip().rstrip(".").strip()
    m_box = re.match(r"^\\boxed\{(.+)\}$", val)
    if m_box:
        val = m_box.group(1).strip()
    val = val.strip("$").strip().replace(",", "")
    if len(val) == 1 and val.upper() in "ABCDEFGHIJ":
        return "L:" + val.upper()
    if re.fullmatch(r"-?\d+", val):
        return "I:" + str(int(val))
    return "S:" + re.sub(r"\s+", " ", val.lower())


def extract_vote_key(text: str) -> Optional[str]:
    if not text or not text.strip():
        return None
    ms = _FA_RE.findall(text)
    if ms:
        return _normalize_scalar(ms[-1])
    fences = _JSON_FENCE_RE.findall(text)
    if fences:
        try:
            obj = json.loads(fences[-1])
            if isinstance(obj, dict):
                return "J:" + json.dumps(obj, sort_keys=True)
        except Exception:
            pass
    tail = "\n".join(text.strip().splitlines()[-4:])
    bx = _BOXED_RE.findall(tail)
    if bx:
        return _normalize_scalar(bx[-1])
    return None


_SIMPLE_BASH_ARG_RE = re.compile(r"^[A-Za-z0-9_./:@%+,-]+$")
_SHELL_WORD_PAT = r'''(?:"(?:\\.|[^"\\])*"|'[^']*'|[^\s;&|]+)'''
_LEADING_CD_AND_RE = re.compile(rf"^[ \t]*cd(?:[ \t]+(?:-[LP][ \t]+)?{_SHELL_WORD_PAT})?[ \t]*(?:&&|;)[ \t]*(.+)$")
_BOILERPLATE_COMMENT_RE = re.compile(r"^[ \t]*#[^\r\n]*(?:\r?\n)+\s*(.+)$", re.S)
_BOILERPLATE_CD_RE = re.compile(rf"^[ \t]*cd(?:[ \t]+(?:-[LP][ \t]+)?{_SHELL_WORD_PAT})?[ \t]*(?:&&|;|\r?\n)\s*(.+)$", re.S)
_BOILERPLATE_PUSHD_RE = re.compile(rf"^[ \t]*pushd[ \t]+{_SHELL_WORD_PAT}(?:[ \t]*>[ \t]*/dev/null(?:[ \t]*2>&1)?)?[ \t]*(?:&&|;|\r?\n)\s*(.+)$", re.S)
_BOILERPLATE_SET_RE = re.compile(
    r"^[ \t]*set(?:[ \t]+(?:[-+][a-zA-Z]*o[ \t]+[A-Za-z0-9_][A-Za-z0-9_-]*|[-+][a-zA-Z]+))+[ \t]*(?:&&|;|\r?\n)\s*(.+)$",
    re.S,
)
_BOILERPLATE_EXPORT_RE = re.compile(rf"^[ \t]*(?:export|unset)(?:[ \t]+[A-Za-z_][A-Za-z0-9_]*(?:={_SHELL_WORD_PAT})?)+[ \t]*(?:&&|;|\r?\n)\s*(.+)$", re.S)
_BOILERPLATE_ENV_ASSIGN_RE = re.compile(
    rf"^[ \t]*(?:env[ \t]+(?:(?:-u[ \t]+[A-Za-z_][A-Za-z0-9_]*|-i|-0|--ignore-environment)[ \t]+)*)?(?:[A-Za-z_][A-Za-z0-9_]*={_SHELL_WORD_PAT}(?:[ \t]*(?:&&|;|\r?\n)\s*|[ \t]+(?![;&|])))+(.+)$",
    re.S,
)
_BOILERPLATE_TIMEOUT_RE = re.compile(
    r"^[ \t]*timeout(?:[ \t]+(?:-[sk][ \t]+\S+|--(?:signal|kill-after)(?:=[A-Za-z0-9_.-]+|[ \t]+\S+)|--(?:foreground|preserve-status|verbose)|-[a-jl-rt-zA-Z]))*[ \t]+\d+(?:\.\d+)?[smhd]?[ \t]+(.+)$",
    re.S,
)


def _strip_shell_boilerplate(cmd: str) -> str:
    """Iteratively strip leading shell setup prefixes (`cd`, `pushd`, `set`, `export`, `unset`, `timeout`, `VAR=val`)
    while preserving standalone setup commands and handling quoted paths/values safely."""
    s = (cmd or "").strip()
    if not s:
        return ""
    for _ in range(16):
        changed = False
        for pat in (
            _BOILERPLATE_COMMENT_RE,
            _BOILERPLATE_CD_RE,
            _BOILERPLATE_PUSHD_RE,
            _BOILERPLATE_SET_RE,
            _BOILERPLATE_EXPORT_RE,
            _BOILERPLATE_TIMEOUT_RE,
            _BOILERPLATE_ENV_ASSIGN_RE,
        ):
            m = pat.match(s)
            if m:
                rest = (m.group(1) or "").strip()
                if rest and rest != s:
                    s = rest
                    changed = True
                    break
        if not changed:
            break
    return s


def _normalize_bash_line(line: str) -> str:
    """Semantically normalize a single non-heredoc bash command line:
    - Strip trailing inline `# ...` comments outside quotes,
    - Collapse whitespace outside quotes,
    - Normalize single/double quotes on simple/literal arguments (preserving `$`/escapes),
    - Strip leading `cd <dir> && ` prefixes.
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return ""

    # 1. Strip trailing bash `# comment` outside quotes
    in_s = False
    in_d = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and not in_s:
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            continue
        if ch == "#" and not in_s and not in_d and (i == 0 or s[i - 1].isspace()):
            s = s[:i].rstrip()
            break
    if not s:
        return ""

    # 2. Collapse whitespace outside quotes & normalize quotes on simple/literal args
    out: List[str] = []
    i = 0
    n = len(s)
    prev_space = False
    while i < n:
        ch = s[i]
        if ch in ("'", '"'):
            q = ch
            j = i + 1
            closed = False
            while j < n:
                if q == '"' and s[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if s[j] == q:
                    closed = True
                    break
                j += 1
            if closed:
                inner = s[i + 1 : j]
                prev_space = False
                if _SIMPLE_BASH_ARG_RE.match(inner):
                    out.append(inner)
                elif not any(c in inner for c in ("$", "`", "\\", '"', "'", "!")):
                    out.append(f'"{inner}"')
                else:
                    out.append(s[i : j + 1])
                i = j + 1
                continue
            out.append(ch)
            prev_space = False
            i += 1
        elif ch.isspace():
            if out and not prev_space:
                out.append(" ")
                prev_space = True
            i += 1
        else:
            out.append(ch)
            prev_space = False
            i += 1

    norm = "".join(out).strip()
    # 3. Strip leading `cd <dir> && ` prefixes (keep bare `cd <dir>` intact)
    while True:
        m = _LEADING_CD_AND_RE.match(norm)
        if not m:
            break
        rest = m.group(1).strip()
        if not rest:
            break
        norm = rest
    return norm


def normalize_bash_command(cmd: str) -> str:
    """Semantically canonicalize bash commands so functionally equivalent commands form Quorum-2,
    while preserving edit/heredoc payloads distinctly."""
    if not isinstance(cmd, str):
        return ""
    stripped = cmd.strip()
    if not stripped:
        return ""
    if _SUBMIT_MARKER_RE.search(stripped):
        return "SUBMIT"
    if "<<" in stripped:
        # Preserve heredoc content intact (hash payload to keep key bounded & exact)
        lines = [ln.rstrip() for ln in stripped.splitlines()]
        body = "\n".join(lines).strip()
        return "EDIT_HEREDOC:" + hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()[:24]
    kept: List[str] = []
    for ln in stripped.splitlines():
        norm_ln = _normalize_bash_line(ln)
        if norm_ln:
            kept.append(norm_ln)
    joined = " ; ".join(kept)
    if len(joined) > 600:
        return joined[:200] + "#" + hashlib.sha256(joined.encode("utf-8", "replace")).hexdigest()[:20]
    return joined


def _is_presubmit_nudge_cmd(cmd: str) -> bool:
    if not cmd:
        return False
    return any(m in cmd for m in _PRESUBMIT_NUDGE_MARKERS)


def _strip_quotes_and_comments(cmd: str) -> str:
    """Strip single/double-quoted string bodies and unquoted `# ...` shell comments for safe shell-operator detection."""
    out: List[str] = []
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\" and i + 1 < n:
            out.append(" ")
            i += 2
            continue
        if ch == "'":
            out.append("''")
            j = cmd.find("'", i + 1)
            if j == -1:
                break
            i = j + 1
            continue
        if ch == '"':
            out.append('""')
            j = i + 1
            while j < n:
                if cmd[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if cmd[j] == '"':
                    j += 1
                    break
                j += 1
            i = j
            continue
        if ch == "#" and (i == 0 or cmd[i - 1].isspace()):
            nl = cmd.find("\n", i)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def classify_bash_command(cmd: str, tool_name: str = "") -> str:
    """Classify a general agent action into: submit | poll | edit | test | read | other."""
    tname = (tool_name or "").strip().lower()
    if tname and _SUBMIT_TOOL_RE.match(tname):
        return "submit"
    s = (cmd or "").strip()
    if s and _SUBMIT_MARKER_RE.search(s):
        return "submit"
    if s and _is_presubmit_nudge_cmd(s):
        return "other"
    if tname and _EDIT_TOOL_NAME_RE.search(tname) and tname not in ("bash", "shell", "sh", "run_command", "exec"):
        return "edit"
    if not s:
        if tname and _READ_TOOL_NAME_RE.search(tname):
            return "read"
        return "other"
    core = _strip_shell_boilerplate(s)
    unquoted_core = _strip_quotes_and_comments(core)
    is_test = bool(_TEST_CMD_RE.search(core))
    if is_test:
        # Redirecting/teeing test output strictly to `/tmp/` or `/var/tmp/` is NOT a repo edit!
        unquoted_for_edit = _TMP_TEE_RE.sub("", _TMP_REDIRECT_RE.sub("", unquoted_core))
    else:
        unquoted_for_edit = unquoted_core
    is_edit = bool(_SHELL_EDIT_CMD_RE.search(unquoted_for_edit) or _CODE_EDIT_CMD_RE.search(core))

    if (_POLL_CMD_RE.match(core) or _SLEEP_ANY_RE.search(unquoted_core)) and not is_edit and not is_test:
        return "poll"
    if is_edit:
        return "edit"
    if is_test:
        return "test"
    if _READ_CMD_RE.match(core):
        return "read"
    if tname and _READ_TOOL_NAME_RE.search(tname):
        return "read"
    return "other"


def extract_bash_from_message(msg: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], str]:
    """Extract (tool_name, command_str, kind) from an assistant message (tool_calls or text_bash)."""
    if not isinstance(msg, dict):
        return None, None, "other"
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        kinds: List[str] = []
        cmds: List[str] = []
        first_name: Optional[str] = None
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not first_name and name:
                first_name = name
            parsed, _ = repair_tool_call_json(fn.get("arguments"))
            cmd = ""
            if isinstance(parsed, dict):
                for key in ("command", "cmd", "script", "bash", "input"):
                    if isinstance(parsed.get(key), str) and parsed[key].strip():
                        cmd = parsed[key].strip()
                        break
            cmds.append(cmd)
            kinds.append(classify_bash_command(cmd, name))
        # Priority: submit > edit > test > poll > read > other
        for prio in ("submit", "edit", "test", "poll", "read"):
            if prio in kinds:
                idx = kinds.index(prio)
                return first_name, cmds[idx], prio
        return first_name, (cmds[0] if cmds else ""), "other"

    content = _msg_text(msg)
    if content:
        if _SUBMIT_MARKER_RE.search(content):
            return "text_bash", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "submit"
        blocks = _BASH_FENCE_RE.findall(content)
        if blocks:
            cmd = blocks[-1].strip()
            return "text_bash", cmd, classify_bash_command(cmd)
    return None, None, "other"


def canonicalize_tool_calls(tool_calls: Any) -> Tuple[bool, Optional[str], Optional[List[Dict[str, Any]]]]:
    """Validate, lightly repair JSON args if benign, and canonicalize OpenAI tool_calls.

    Returns (all_valid, action_key, repaired_tool_calls_or_none).
    """
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, None, None
    norm: List[Tuple[str, Any]] = []
    repaired_list: Optional[List[Dict[str, Any]]] = None
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            return False, None, None
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False, None, None
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return False, None, None
        parsed, was_repaired = repair_tool_call_json(fn.get("arguments"))
        if parsed is None:
            return False, None, None
        if was_repaired:
            if repaired_list is None:
                repaired_list = [dict(x) for x in tool_calls]
            ntc = dict(tc)
            nfn = dict(fn)
            nfn["arguments"] = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            ntc["function"] = nfn
            repaired_list[idx] = ntc

        # Normalize bash-like commands cleanly so whitespace/comment diffs merge
        norm_args: Any = parsed
        if name.strip().lower() in ("bash", "shell", "sh", "run_command", "exec"):
            cmd = None
            cmd_key = None
            for k in ("command", "cmd", "script"):
                if isinstance(parsed.get(k), str):
                    cmd = parsed[k]
                    cmd_key = k
                    break
            if cmd is not None and cmd_key is not None:
                if not cmd.strip():
                    return False, None, None
                ncmd = normalize_bash_command(cmd)
                if ncmd == "SUBMIT":
                    return True, "SUBMIT", repaired_list
                norm_args = dict(parsed)
                norm_args[cmd_key] = ncmd
        elif _SUBMIT_TOOL_RE.match(name.strip()):
            return True, "SUBMIT", repaired_list
        norm.append((name.strip(), norm_args))
    try:
        return True, "TC:" + json.dumps(norm, sort_keys=True, separators=(",", ":")), repaired_list
    except Exception:
        return False, None, None


# ---------------------------------------------------------------------------
# Agent Mode Detection & 4-Tier Turn Router (Purely General Signals)
# ---------------------------------------------------------------------------

def is_agent_mode(body: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect whether request is an agentic coding/tool loop vs non-tool chat.

    Returns (is_agent, output_format) where output_format in {'tool_calls', 'text_bash', 'chat'}.
    """
    tools = body.get("tools")
    if isinstance(tools, list) and len(tools) > 0 and body.get("tool_choice") != "none":
        return True, "tool_calls"

    msgs = body.get("messages") or []
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False, "chat"

    # Check if system/user prompt explicitly uses text-bash agent protocol (e.g. mini-swe-agent text mode)
    first_texts = " ".join(_msg_text(m) for m in msgs[:2] if isinstance(m, dict))
    if _SUBMIT_MARKER_RE.search(first_texts):
        return True, "text_bash"

    # Multi-turn fenced-bash assistant + returncode observation loop
    has_asst_bash = False
    has_rc_obs = False
    for m in msgs[1:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        txt = _msg_text(m)
        if role == "assistant" and _BASH_FENCE_RE.search(txt):
            has_asst_bash = True
        elif role in ("user", "tool") and (_ZERO_EXIT_RE.search(txt) or _NONZERO_EXIT_RE.search(txt)):
            has_rc_obs = True
    if has_asst_bash and has_rc_obs:
        return True, "text_bash"

    return False, "chat"


def _parse_returncode(text: str) -> Optional[int]:
    if not text:
        return None
    # Try JSON first (mini-swe-agent v2.4.6 sends {"returncode": 0, "output": "..."})
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                for k in ("returncode", "exit_code", "exitCode"):
                    if isinstance(obj.get(k), int):
                        return int(obj[k])
        except Exception:
            pass
    m_nz = _NONZERO_EXIT_RE.search(text)
    if m_nz:
        nums = re.findall(r"-?\d+", m_nz.group(0))
        if nums:
            return int(nums[-1])
        return 1
    if _ZERO_EXIT_RE.search(text):
        return 0
    return None


def _extract_obs_output(text: str) -> str:
    """Extract raw stdout/stderr body from JSON-wrapped tool observations (including output_head/output_tail)."""
    stripped = (text or "").strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                if isinstance(obj.get("output"), str):
                    return obj["output"]
                if isinstance(obj.get("output_head"), str) or isinstance(obj.get("output_tail"), str):
                    parts = [
                        p for p in (obj.get("output_head"), obj.get("output_tail"))
                        if isinstance(p, str) and p
                    ]
                    return "\n".join(parts)
                if isinstance(obj.get("stdout"), str) or isinstance(obj.get("stderr"), str):
                    parts = [
                        p for p in (obj.get("stdout"), obj.get("stderr"))
                        if isinstance(p, str) and p
                    ]
                    return "\n".join(parts)
                if isinstance(obj.get("content"), str):
                    return obj["content"]
        except Exception:
            pass
    return text or ""


def _is_hard_failure_obs(text: str, *, cmd_kind: str = "") -> bool:
    if not text:
        return False
    rc = _parse_returncode(text)
    if rc is not None and rc != 0:
        return True
    if rc == 0:
        if cmd_kind == "read":
            return False
        return bool(_STRICT_RC0_TEST_FAILURE_RE.search(_extract_obs_output(text)))
    return bool(_HARD_FAILURE_RE.search(_extract_obs_output(text)))


def _is_soft_error_obs(text: str, *, cmd_kind: str = "") -> bool:
    if not text or _is_hard_failure_obs(text, cmd_kind=cmd_kind):
        return False
    if _parse_returncode(text) == 0 and cmd_kind == "read":
        return False
    return bool(_SOFT_ERROR_RE.search(_extract_obs_output(text)))


def _error_signature(text: str, *, cmd_kind: str = "") -> Optional[str]:
    if not _is_hard_failure_obs(text, cmd_kind=cmd_kind) and not _is_soft_error_obs(text, cmd_kind=cmd_kind):
        return None
    body = _extract_obs_output(text)
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if _STRICT_RC0_TEST_FAILURE_RE.search(ln) or _HARD_FAILURE_RE.search(ln) or _SOFT_ERROR_RE.search(ln):
            return re.sub(r"\s+", " ", ln)[:160]
    return re.sub(r"\s+", " ", body.strip()[-160:])


def _norm_read_path(raw: str) -> str:
    p = (raw or "").strip().strip("'\"")
    while p.startswith("./"):
        p = p[2:]
    return p


def _is_ephemeral_log_path(path: str) -> bool:
    low = (path or "").strip().lower()
    if not low:
        return True
    return low.startswith("/tmp/") or low.startswith("/var/tmp/") or low.endswith(".log") or low.endswith(".out")


_SED_SLICE_RE = re.compile(
    r"""^sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*\s+|(?:-e\s+)?-n\s+)['"]?(\d+)(?:,(\d+))?p(?:;\d+q)?['"]?\s+([^\s|&;>]+)$"""
)
_PIPE_SED_SLICE_RE = re.compile(
    r"""^(?:cat|nl)\s+(?:-[a-zA-Z0-9]+\s+)*([^\s|&;>]+)\s*\|\s*sed\s+-n\s+['"]?(\d+)(?:,(\d+))?p(?:;\d+q)?['"]?$"""
)
_HEAD_SLICE_RE = re.compile(
    r"""^head(?:\s+(?:-n\s*(\d+)|-(\d+)))?\s+([^\s|&;>]+)$"""
)
_PIPE_HEAD_SLICE_RE = re.compile(
    r"""^(?:cat|nl)\s+(?:-[a-zA-Z0-9]+\s+)*([^\s|&;>]+)\s*\|\s*head(?:\s+(?:-n\s*(\d+)|-(\d+)))?$"""
)
_TAIL_HEAD_SLICE_RE = re.compile(
    r"""^tail\s+-n\s*\+(\d+)\s+([^\s|&;>]+)\s*\|\s*head(?:\s+(?:-n\s*(\d+)|-(\d+)))?$"""
)
_TAIL_SLICE_RE = re.compile(
    r"""^tail(?:\s+(?:-n\s*(\d+)|-(\d+)))?\s+([^\s|&;>]+)$"""
)
_PIPE_TAIL_SLICE_RE = re.compile(
    r"""^(?:cat|nl)\s+(?:-[a-zA-Z0-9]+\s+)*([^\s|&;>]+)\s*\|\s*tail(?:\s+(?:-n\s*(\d+)|-(\d+)))?$"""
)
_AWK_SLICE_RE = re.compile(
    r"""^awk\s+['"]NR\s*>=\s*(\d+)\s*&&\s*NR\s*<=\s*(\d+)[^'"]*['"]\s+([^\s|&;>]+)$"""
)
_FULL_READ_RE = re.compile(
    r"""^(?:cat|nl)\s+(?:-[a-zA-Z0-9]+\s+)*([^\s|&;><-]+[^\s|&;><]*)$"""
)


def parse_read_slice(cmd: str) -> Optional[Tuple[str, str, int, int]]:
    """Parse a shell read command into `(slice_kind, norm_path, start, end)`.

    `slice_kind` is one of:
      - `"range"`: line slice `[start, end]` (inclusive) via `sed -n`, `head`, `tail +S | head`, `awk`
      - `"tail"`: last `start` lines via `tail -n N`
      - `"full"`: full-file read `[1, 10**9]` via plain `cat` / `nl`
    Returns `None` for non-slice reads (search/git/ls/etc.).
    """
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    stripped_core = _strip_shell_boilerplate(cmd)
    if not stripped_core:
        return None
    # Reject compound multi-statement commands; handle single normalized line
    lines = [ln for ln in (_normalize_bash_line(x) for x in stripped_core.splitlines()) if ln]
    if len(lines) != 1:
        return None
    s = lines[0]
    if any(op in s for op in ("&&", "||", ";", ">", "<")):
        return None

    m = _SED_SLICE_RE.match(s)
    if m:
        st = int(m.group(1))
        en = int(m.group(2)) if m.group(2) else st
        return ("range", _norm_read_path(m.group(3)), min(st, en), max(st, en))

    m = _PIPE_SED_SLICE_RE.match(s)
    if m:
        st = int(m.group(2))
        en = int(m.group(3)) if m.group(3) else st
        return ("range", _norm_read_path(m.group(1)), min(st, en), max(st, en))

    m = _TAIL_HEAD_SLICE_RE.match(s)
    if m:
        st = max(1, int(m.group(1)))
        cnt = int(m.group(3) or m.group(4) or 10)
        return ("range", _norm_read_path(m.group(2)), st, st + max(1, cnt) - 1)

    m = _HEAD_SLICE_RE.match(s)
    if m:
        cnt = int(m.group(1) or m.group(2) or 10)
        return ("range", _norm_read_path(m.group(3)), 1, max(1, cnt))

    m = _PIPE_HEAD_SLICE_RE.match(s)
    if m:
        cnt = int(m.group(2) or m.group(3) or 10)
        return ("range", _norm_read_path(m.group(1)), 1, max(1, cnt))

    m = _AWK_SLICE_RE.match(s)
    if m:
        st, en = int(m.group(1)), int(m.group(2))
        return ("range", _norm_read_path(m.group(3)), min(st, en), max(st, en))

    m = _TAIL_SLICE_RE.match(s)
    if m:
        cnt = int(m.group(1) or m.group(2) or 10)
        return ("tail", _norm_read_path(m.group(3)), max(1, cnt), max(1, cnt))

    m = _PIPE_TAIL_SLICE_RE.match(s)
    if m:
        cnt = int(m.group(2) or m.group(3) or 10)
        return ("tail", _norm_read_path(m.group(1)), max(1, cnt), max(1, cnt))

    m = _FULL_READ_RE.match(s)
    if m and "|" not in s:
        return ("full", _norm_read_path(m.group(1)), 1, 10**9)

    return None


def _extract_structured_read_slice(msg: Dict[str, Any]) -> Optional[Tuple[str, str, int, int]]:
    """Extract read slice metadata from non-bash structured read tool calls (e.g., read_file/view_file)."""
    tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
    if not isinstance(tcs, list) or not tcs:
        return None
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip().lower()
        if not name or name in ("bash", "shell", "sh", "run_command", "exec") or not _READ_TOOL_NAME_RE.search(name):
            continue
        parsed, _ = repair_tool_call_json(fn.get("arguments"))
        if not isinstance(parsed, dict):
            continue
        path = None
        for pk in ("path", "file_path", "filepath", "filename", "file", "AbsolutePath", "Path"):
            if isinstance(parsed.get(pk), str) and parsed[pk].strip():
                path = _norm_read_path(parsed[pk])
                break
        if not path:
            continue
        start = parsed.get("start_line") or parsed.get("StartLine") or parsed.get("offset")
        end = parsed.get("end_line") or parsed.get("EndLine")
        limit = parsed.get("limit")
        if isinstance(start, int) and isinstance(end, int) and start >= 1 and end >= start:
            return ("range", path, start, end)
        if isinstance(start, int) and isinstance(limit, int) and start >= 1 and limit >= 1:
            return ("range", path, start, start + limit - 1)
        return ("full", path, 1, 10**9)
    return None


_TEST_FILTER_VALUE_FLAGS = frozenset({
    "-k", "-m", "-run", "--run", "-skip", "--skip", "-t",
    "--testnamepattern", "--test-name-pattern", "--testpathpattern", "--test-path-pattern",
    "--grep", "-g", "--filter", "--test-filter",
    "-ginkgo.focus", "--ginkgo.focus", "-ginkgo.skip", "--ginkgo.skip",
    "-test.run", "--test.run", "-test.skip", "--test.skip",
    "--ignore", "--ignore-glob", "--deselect", "--exclude", "-exclude",
})
_TEST_SKIP_VALUE_FLAGS = frozenset({
    "-o", "-c", "-p", "--rootdir", "--confcutdir", "--maxfail", "-n", "--dist",
    "--timeout", "--tb", "--cov", "--junitxml", "--log-cli-level", "-w",
    "-count", "--count", "-timeout", "-tags", "-ldflags", "-cpu", "-parallel",
    "--config", "--testtimeout", "--maxworkers", "--reporter", "--project",
    "--cwd", "--manifest-path", "--features", "--target", "-j", "--jobs",
    "--output-on-failure", "-b", "--basetemp",
})
_TEE_EXTRACT_RE = re.compile(r"""(?i)\btee(?:\s+-a)?\s+(?:"([^"]+)"|'([^']+)'|([^\s|&;]+))""")
_PY_OPEN_WRITE_ALL_RE = re.compile(r"""(?i)\bopen\s*\([^)]*,\s*(?:mode\s*=\s*)?['"][rbtU]*[wax+][rbtU]*['"]""")
_PY_OPEN_WRITE_LIT_RE = re.compile(r"""(?i)\bopen\s*\(\s*(?:['"]([^'"]+)['"]|Path\s*\(\s*['"]([^'"]+)['"]\s*\))\s*,\s*(?:mode\s*=\s*)?['"][rbtU]*[wax+][rbtU]*['"]""")
_PY_WRITE_METHOD_ALL_RE = re.compile(r"""(?i)\.(?:write_text|write_bytes|writelines)\s*\(""")
_PY_PATH_WRITE_LIT_RE = re.compile(r"""(?i)\bPath\s*\(\s*['"]([^'"]+)['"]\s*\)\.(?:write_text|write_bytes)\s*\(""")
_BG_SIMPLE_STMT_RE = re.compile(r"^(?:echo(?:\s|$)|[A-Za-z_][A-Za-z0-9_]*=\S+$)")
_ENV_ASSIGN_TOK_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_GIT_STASH_CMD_RE = re.compile(r"\bgit\s+stash\b")


def _is_trailing_bg_echo_only(tail: str) -> bool:
    """Strictly O(N) check whether tail after `&` only prints/captures PID (no `wait`/`kill`/real work)."""
    if not tail or not tail.strip():
        return True
    for part in re.split(r"[;\n]+", tail):
        s = part.strip()
        if not s:
            continue
        if not _BG_SIMPLE_STMT_RE.match(s):
            return False
    return True


def _is_bg_detach_launch(cmd: str) -> bool:
    """Return True if `cmd` launches a detached background job (`nohup ... &` or trailing `&` without `wait`/`kill`)."""
    if not cmd or not cmd.strip():
        return False
    unquoted = _strip_quotes_and_comments(_strip_heredoc_bodies(cmd))
    amp_matches = list(_BG_AMP_RE.finditer(unquoted))
    if not amp_matches:
        return False
    last_amp_tail = unquoted[amp_matches[-1].end() :].strip()
    if _BG_AFTER_WAIT_KILL_RE.search(last_amp_tail):
        return False
    if _BG_DETACH_LAUNCH_RE.search(unquoted):
        return True
    if _TMP_PATH_RE.search(unquoted):
        return True
    if _is_trailing_bg_echo_only(last_amp_tail):
        return True
    return False


def _strip_heredoc_bodies(cmd: str) -> str:
    """Strip lines inside shell heredoc bodies while preserving command header lines."""
    if "<<" not in (cmd or ""):
        return cmd or ""
    kept: List[str] = []
    heredoc_delim: Optional[str] = None
    for raw_line in (cmd or "").splitlines():
        s = raw_line.strip()
        if heredoc_delim is not None:
            if s == heredoc_delim:
                heredoc_delim = None
            continue
        kept.append(raw_line)
        hm = _HEREDOC_START_RE.search(raw_line)
        if hm:
            heredoc_delim = hm.group(1) or hm.group(2)
    return "\n".join(kept)


def _is_test_or_scratch_path(path: str) -> bool:
    p = _norm_read_path(path)
    if not p:
        return False
    if p.startswith("/tmp/") or p.startswith("/var/tmp/") or p in ("/tmp", "/var/tmp"):
        return True
    return bool(_TEST_FILE_PATH_RE.search(p))


def _extract_unquoted_redirect_targets(core: str) -> List[str]:
    """Extract target filenames of unquoted shell output redirects (`>` / `>>`), ignoring quoted `>` and fd dups."""
    targets: List[str] = []
    i = 0
    n = len(core)
    in_s = False
    in_d = False
    while i < n:
        ch = core[i]
        if ch == "\\" and not in_s and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            i += 1
            continue
        if not in_s and not in_d and ch == ">":
            if i + 1 < n and core[i + 1] == "&":
                i += 2
                continue
            j = i + 2 if (i + 1 < n and core[i + 1] == ">") else i + 1
            while j < n and core[j] in (" ", "\t"):
                j += 1
            if j >= n or core[j] == "&":
                i = j + 1
                continue
            if core[j] in ("'", '"'):
                q = core[j]
                k = j + 1
                while k < n:
                    if q == '"' and core[k] == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if core[k] == q:
                        break
                    k += 1
                tok = core[j + 1 : k]
                i = k + 1
            else:
                k = j
                while k < n and not core[k].isspace() and core[k] not in ("|", "&", ";"):
                    k += 1
                tok = core[j:k]
                i = k
            tok = tok.strip()
            if tok and tok != "/dev/null" and not tok.startswith("&"):
                p = _norm_read_path(tok)
                if p:
                    targets.append(p)
            continue
        i += 1
    return targets


def _extract_edit_target_paths(msg: Dict[str, Any], cmd: str) -> Optional[List[str]]:
    """Conservatively extract target file paths modified by an edit turn.

    Returns `None` if ANY edited target cannot be statically identified (e.g. `git apply`, `patch`,
    dynamic Python paths), so callers safely treat unknown edits as production edits.
    """
    paths: List[str] = []
    tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
    if isinstance(tcs, list):
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip().lower()
            if not name or name in ("bash", "shell", "sh", "run_command", "exec"):
                continue
            if _EDIT_TOOL_NAME_RE.search(name):
                raw_args = fn.get("arguments")
                arg_obj: Any = None
                if isinstance(raw_args, dict):
                    arg_obj = raw_args
                elif isinstance(raw_args, str):
                    try:
                        arg_obj = json.loads(raw_args)
                    except Exception:
                        arg_obj = None
                if not isinstance(arg_obj, dict):
                    return None
                tp = None
                for k in ("path", "file_path", "filename", "target_file", "file"):
                    v = arg_obj.get(k)
                    if isinstance(v, str) and v.strip():
                        tp = _norm_read_path(v)
                        break
                if not tp:
                    return None
                paths.append(tp)

    if cmd and cmd.strip():
        stripped_hd = _strip_heredoc_bodies(cmd)
        for seg in _split_shell_segments(stripped_hd):
            core = _strip_shell_boilerplate(seg)
            if not core:
                continue
            if "<<" in core:
                try:
                    hd_toks = shlex.split(core)
                except ValueError:
                    hd_toks = core.split()
                hd_prog = os.path.basename(hd_toks[0]).lower() if hd_toks else ""
                if hd_prog not in ("cat", "tee"):
                    return None
            if classify_bash_command(core) != "edit":
                continue
            seg_paths: List[str] = []
            unq_core = _strip_quotes_and_comments(core)
            if re.search(
                r"(?i)(?:\bgit\s+(?:apply|commit|checkout|reset|revert|am|cherry-pick)\b|\bpatch\s+-|\bapply_patch\b|\bgo\s+mod\s+(?:edit|tidy)\b)",
                unq_core,
            ):
                return None

            seg_paths.extend(_extract_inplace_edit_paths(core))
            seg_paths.extend(_extract_unquoted_redirect_targets(core))
            for m in _TEE_EXTRACT_RE.finditer(core):
                tgt = (m.group(1) or m.group(2) or m.group(3) or "").strip()
                if tgt and tgt != "/dev/null":
                    p = _norm_read_path(tgt)
                    if p:
                        seg_paths.append(p)

            try:
                toks = shlex.split(core)
            except ValueError:
                toks = []
            if toks:
                prog = os.path.basename(toks[0]).lower()
                if prog == "git" and len(toks) >= 2 and toks[1].lower() in ("mv", "rm"):
                    for a in toks[2:]:
                        if a == "--" or a.startswith("-"):
                            continue
                        p = _norm_read_path(a)
                        if p:
                            seg_paths.append(p)
                elif prog in ("rm", "touch", "mkdir", "mv", "cp", "ln", "chmod"):
                    pos: List[str] = []
                    after_dd = False
                    for a in toks[1:]:
                        if a == "--" and not after_dd:
                            after_dd = True
                            continue
                        if not after_dd and a.startswith("-"):
                            continue
                        pos.append(a)
                    if prog == "chmod" and len(pos) >= 2:
                        pos = pos[1:]
                    for a in pos:
                        p = _norm_read_path(a)
                        if p:
                            seg_paths.append(p)

            all_open_w = _PY_OPEN_WRITE_ALL_RE.findall(core)
            if all_open_w:
                lit_open_w = _PY_OPEN_WRITE_LIT_RE.findall(core)
                if len(lit_open_w) < len(all_open_w):
                    return None
                for g1, g2 in lit_open_w:
                    p = _norm_read_path(g1 or g2)
                    if p:
                        seg_paths.append(p)
            all_wmeth = _PY_WRITE_METHOD_ALL_RE.findall(core)
            if all_wmeth:
                lit_pw = _PY_PATH_WRITE_LIT_RE.findall(core)
                if len(lit_pw) < len(all_wmeth):
                    return None
                for g1 in lit_pw:
                    p = _norm_read_path(g1)
                    if p:
                        seg_paths.append(p)

            if not seg_paths:
                return None
            paths.extend(seg_paths)

    return paths if paths else None


def _is_test_or_scratch_only_edit(msg: Dict[str, Any], cmd: str) -> bool:
    """Return True ONLY when all statically identifiable targets of an edit are test or `/tmp/` scratch files."""
    paths = _extract_edit_target_paths(msg, cmd)
    if not paths:
        return False
    return all(_is_test_or_scratch_path(p) for p in paths)


def _strip_shell_redirs_for_test_parse(seg: str) -> str:
    """Quote-aware removal of shell redirections (`2>&1`, `> /tmp/x.log`, `2>/dev/null`, `&>/tmp/x`) before shlex parsing."""
    out: List[str] = []
    i = 0
    n = len(seg)
    in_s = False
    in_d = False
    while i < n:
        ch = seg[i]
        if ch == "\\" and not in_s and i + 1 < n:
            out.append(seg[i : i + 2])
            i += 2
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            out.append(ch)
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            out.append(ch)
            i += 1
            continue
        if not in_s and not in_d:
            if (
                (ch == "&" and i + 1 < n and seg[i + 1] == ">")
                or (ch in ("0", "1", "2") and i + 1 < n and seg[i + 1] == ">" and (i == 0 or seg[i - 1].isspace()))
            ):
                i += 1
                ch = ">"
            if ch == ">":
                out.append(" ")
                j = i + 2 if (i + 1 < n and seg[i + 1] in (">", "&")) else i + 1
                if i + 1 < n and seg[i + 1] == "&":
                    while j < n and (seg[j].isdigit() or seg[j] == "-"):
                        j += 1
                    i = j
                    continue
                while j < n and seg[j] in (" ", "\t"):
                    j += 1
                if j < n and seg[j] in ("'", '"'):
                    q = seg[j]
                    j += 1
                    while j < n:
                        if q == '"' and seg[j] == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if seg[j] == q:
                            j += 1
                            break
                        j += 1
                else:
                    while j < n and not seg[j].isspace() and seg[j] not in ("|", "&", ";"):
                        j += 1
                i = j
                continue
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _canon_filter_key(flag: str) -> str:
    k = (flag or "").strip().lower().lstrip("-")
    if k == "test-name-pattern":
        return "testnamepattern"
    if k == "test-path-pattern":
        return "testpathpattern"
    if k == "test-filter":
        return "filter"
    if k == "g":
        return "grep"
    if k == "p":
        return "pattern"
    return k


def _parse_single_test_segment(seg: str) -> Optional[Tuple[str, Tuple[str, ...], Dict[str, Set[str]]]]:
    """Parse a single test command segment into `(runner, targets_tuple, filters_dict)`."""
    core = _strip_shell_redirs_for_test_parse(_strip_shell_boilerplate(seg))
    if not core:
        return None
    try:
        toks = shlex.split(core)
    except ValueError:
        toks = core.split()
    if not toks:
        return None

    idx = 0
    while idx < len(toks):
        tok = toks[idx]
        if _ENV_ASSIGN_TOK_RE.match(tok):
            idx += 1
            continue
        b = os.path.basename(tok).lower()
        if b == "timeout" and idx + 1 < len(toks):
            idx += 1
            while idx < len(toks) and toks[idx].startswith("-"):
                idx += 2 if toks[idx] in ("-s", "-k", "--signal", "--kill-after") else 1
            idx += 1
            continue
        if b == "env":
            idx += 1
            while idx < len(toks):
                if toks[idx] in ("-u", "-C", "--unset", "--chdir"):
                    idx += 2
                elif toks[idx].startswith("-"):
                    idx += 1
                elif _ENV_ASSIGN_TOK_RE.match(toks[idx]):
                    idx += 1
                else:
                    break
            continue
        if b in ("xvfb-run", "nice", "stdbuf"):
            idx += 1
            while idx < len(toks) and toks[idx].startswith("-"):
                idx += 2 if toks[idx] in ("-n", "-s", "-o", "-e", "-i") else 1
            continue
        break
    if idx >= len(toks):
        return None

    prog = os.path.basename(toks[idx]).lower()
    rest = toks[idx + 1 :]
    runner = ""
    args: List[str] = []

    if prog in ("pytest", "py.test"):
        runner, args = "pytest", rest
    elif prog in ("python", "python3") or re.match(r"^python3\.\d+$", prog):
        if len(rest) >= 2 and rest[0] == "-m":
            mod = rest[1].lower()
            if mod in ("pytest", "unittest", "nose", "doctest"):
                runner, args = mod, rest[2:]
        elif rest and not rest[0].startswith("-"):
            if re.search(r"(?i)(?:test|verify|check|repro)", rest[0]):
                runner, args = "script_test", rest
    elif prog in ("uv", "poetry", "pipenv") and len(rest) >= 2 and rest[0] == "run":
        sub_cmd = " ".join(shlex.quote(t) for t in rest[1:])
        return _parse_single_test_segment(sub_cmd)
    elif prog in ("tox", "nox"):
        runner, args = "pytest", rest
    elif prog == "go" and rest and rest[0].lower() in ("test", "build", "vet"):
        runner, args = f"go_{rest[0].lower()}", rest[1:]
    elif prog == "cargo" and rest and rest[0].lower() in ("test", "check", "build"):
        runner, args = f"cargo_{rest[0].lower()}", rest[1:]
    elif prog in ("jest", "vitest", "mocha"):
        runner, args = "js_test", rest
    elif prog == "npx" and rest and rest[0].lower() in ("jest", "vitest", "mocha", "tsc", "eslint"):
        sub = rest[0].lower()
        runner, args = ("js_test" if sub in ("jest", "vitest", "mocha") else f"js_{sub}"), rest[1:]
    elif prog in ("npm", "yarn", "pnpm", "bun"):
        j = 0
        while j < len(rest) and rest[j] in ("--cwd", "workspace", "-C", "--prefix"):
            j += 2
        if j < len(rest) and rest[j] == "run":
            j += 1
        if j < len(rest):
            sub = rest[j].lower()
            if sub in ("test", "jest", "vitest", "mocha"):
                runner, args = "js_test", rest[j + 1 :]
            elif sub.startswith("test"):
                runner, args = f"js_{sub}", rest[j + 1 :]
            elif sub in ("build", "check", "typecheck", "tsc", "lint"):
                runner, args = f"js_{sub}", rest[j + 1 :]
    elif prog == "node":
        if rest and rest[0] in ("--test", "test"):
            runner, args = "js_test", rest[1:]
        elif rest and not rest[0].startswith("-") and re.search(r"(?i)(?:test|verify|check|repro)", rest[0]):
            runner, args = "script_test", rest
    elif prog == "rspec":
        runner, args = "rspec", rest
    elif prog == "bundle" and len(rest) >= 2 and rest[0] == "exec" and rest[1] == "rspec":
        runner, args = "rspec", rest[2:]
    elif prog in ("phpunit", "ctest", "ginkgo"):
        runner, args = prog, rest
    elif prog == "dotnet" and rest and rest[0].lower() in ("test", "build"):
        runner, args = f"dotnet_{rest[0].lower()}", rest[1:]
    elif prog == "make" and rest and rest[0].lower() in ("test", "check", "build"):
        runner, args = f"make_{rest[0].lower()}", rest[1:]
    elif prog in ("mvn", "gradle", "gradlew") and rest:
        runner, args = "jvm_test", rest
    elif prog in ("sh", "bash") and rest and not rest[0].startswith("-") and re.search(r"(?i)(?:test|verify|check|repro)", rest[0]):
        runner, args = "script_test", rest

    if not runner:
        return None

    targets: List[str] = []
    filters: Dict[str, Set[str]] = {}
    j = 0
    after_dd = False
    while j < len(args):
        a = args[j]
        if a == "--" and not after_dd:
            if not runner.startswith("js_"):
                after_dd = True
            j += 1
            continue
        if after_dd:
            if runner == "cargo_test":
                if not a.startswith("-"):
                    filters.setdefault("pos", set()).add(a)
                elif a == "--exact":
                    filters.setdefault("exact", set()).add("1")
            else:
                if not a.startswith("-"):
                    targets.append(a)
            j += 1
            continue
        al = a.lower()
        if al == "--exact":
            filters.setdefault("exact", set()).add("1")
            j += 1
            continue
        if runner == "unittest":
            if j == 0 and al == "discover":
                j += 1
                continue
            if al in ("-p", "--pattern"):
                val = args[j + 1] if j + 1 < len(args) else ""
                filters.setdefault("pattern", set()).add(val.strip())
                j += 2
                continue
            if al in ("-s", "--start-directory"):
                val = args[j + 1] if j + 1 < len(args) else ""
                if val.strip():
                    targets.append(val.strip())
                j += 2
                continue
            if al in ("-t", "--top-level-directory"):
                j += 2
                continue
        if runner == "ctest" and a in ("-R", "-E"):
            val = args[j + 1] if j + 1 < len(args) else ""
            filters.setdefault(a, set()).add(val.strip())
            j += 2
            continue
        if runner == "pytest" and a == "-r":
            if j + 1 < len(args) and not args[j + 1].startswith("-") and "/" not in args[j + 1] and not args[j + 1].endswith(".py"):
                j += 2
            else:
                j += 1
            continue
        if "=" in a and a.startswith("-"):
            fk, fv = a.split("=", 1)
            fkl = fk.lower()
            if runner == "unittest" and fkl in ("-p", "--pattern"):
                filters.setdefault("pattern", set()).add(fv.strip())
            elif runner == "unittest" and fkl in ("-s", "--start-directory"):
                if fv.strip():
                    targets.append(fv.strip())
            elif fkl in _TEST_FILTER_VALUE_FLAGS or (runner == "ctest" and fk in ("-R", "-E")):
                filters.setdefault(_canon_filter_key(fk) if runner != "ctest" else fk, set()).add(fv.strip())
            elif runner == "cargo_test" and fkl in ("-p", "--package", "--test", "--bin"):
                targets.append(f"{fkl}={fv.strip()}")
            j += 1
            continue
        if runner in ("pytest", "unittest") and len(a) > 2 and a[:2] in ("-k", "-m"):
            filters.setdefault(_canon_filter_key(a[:2]), set()).add(a[2:].strip())
            j += 1
            continue
        if al in _TEST_FILTER_VALUE_FLAGS:
            val = args[j + 1] if j + 1 < len(args) else ""
            filters.setdefault(_canon_filter_key(al), set()).add(val.strip())
            j += 2
            continue
        if runner == "cargo_test" and al in ("-p", "--package", "--test", "--bin"):
            val = args[j + 1] if j + 1 < len(args) else ""
            if val:
                targets.append(f"{al}={val.strip()}")
            j += 2
            continue
        if al in _TEST_SKIP_VALUE_FLAGS:
            j += 2
            continue
        if a.startswith("-"):
            j += 1
            continue
        if runner == "cargo_test" and "/" not in a and not a.endswith(".rs"):
            filters.setdefault("pos", set()).add(a)
        else:
            targets.append(a)
        j += 1

    return runner, tuple(targets), filters


def _parse_test_cmd_signatures(cmd: str) -> List[Tuple[str, Tuple[str, ...], Dict[str, Set[str]]]]:
    sigs: List[Tuple[str, Tuple[str, ...], Dict[str, Set[str]]]] = []
    for seg in _split_shell_segments(_strip_heredoc_bodies(cmd or "")):
        core = _strip_shell_boilerplate(seg)
        if not core or not _TEST_CMD_RE.search(core):
            continue
        sig = _parse_single_test_segment(core)
        if sig is not None:
            sigs.append(sig)
    return sigs


def _is_ephemeral_test_cmd(cmd: str) -> bool:
    """Return True if a test command only invokes temporary `/tmp/` or `/var/tmp/` scratch script(s)."""
    sigs = _parse_test_cmd_signatures(cmd)
    if not sigs:
        return False
    for runner, targets, _ in sigs:
        if runner != "script_test" or not targets:
            return False
        if not all(t.startswith("/tmp/") or t.startswith("/var/tmp/") for t in targets):
            return False
    return True


def _norm_test_target(t: str) -> Tuple[str, str, bool]:
    """Normalize a test target into `(base_path, node_id, is_recursive_go)`."""
    raw = (t or "").strip().strip("'\"")
    if "::" in raw:
        path_part, node_part = raw.split("::", 1)
    else:
        path_part, node_part = raw, ""
        m_ln = re.match(r"^(.+\.[A-Za-z0-9]+):(\d+)$", path_part)
        if m_ln:
            path_part, node_part = m_ln.group(1), f":{m_ln.group(2)}"
    is_rec = path_part == "..." or path_part.endswith("/...") or path_part == "./..."
    if is_rec:
        path_part = path_part[:-3].rstrip("/")
    while path_part.startswith("./"):
        path_part = path_part[2:]
    path_part = path_part.rstrip("/")
    if path_part == ".":
        path_part = ""
    return path_part, node_part, is_rec


def _target_covers(broader: str, narrower: str, *, runner: str = "") -> bool:
    """Return True if test target `broader` runs a superset of (or equals) test target `narrower`."""
    if broader == narrower:
        return True
    b_path, b_node, b_rec = _norm_test_target(broader)
    n_path, n_node, n_rec = _norm_test_target(narrower)
    if runner.startswith("go_") and not b_rec:
        return (not n_rec) and (b_path == n_path) and (b_node == n_node)
    if b_path == "" and not b_node:
        if n_rec and not b_rec:
            return False
        return True
    if n_rec and not b_rec:
        return False
    if b_node:
        return b_path == n_path and (n_node == b_node or n_node.startswith(b_node + "::"))
    if b_path == n_path:
        return True
    if runner == "unittest" and n_path.startswith(b_path + "."):
        return True
    return n_path.startswith(b_path + "/")


def _test_sig_supersedes(
    pass_sig: Tuple[str, Tuple[str, ...], Dict[str, Set[str]]],
    fail_sig: Tuple[str, Tuple[str, ...], Dict[str, Set[str]]],
) -> bool:
    p_run, p_tgts, p_flts = pass_sig
    f_run, f_tgts, f_flts = fail_sig
    if not p_run or p_run != f_run:
        return False
    for fk, p_vals in p_flts.items():
        if fk not in f_flts or not p_vals.issubset(f_flts[fk]):
            return False
    if not p_tgts:
        if p_run.startswith("go_") and any(_norm_test_target(ft)[0] != "" or _norm_test_target(ft)[2] for ft in f_tgts):
            return False
        return True
    if not f_tgts:
        return any(
            (_norm_test_target(pt)[0] == "" and not _norm_test_target(pt)[1] and (not p_run.startswith("go_") or _norm_test_target(pt)[2]))
            for pt in p_tgts
        )
    return all(any(_target_covers(pt, ft, runner=p_run) for pt in p_tgts) for ft in f_tgts)


def _test_cmd_supersedes(pass_cmd: str, fail_cmd: str) -> bool:
    """Return True if passing test command `pass_cmd` cleanly re-ran (or ran a superset of) `fail_cmd`."""
    if not pass_cmd or not fail_cmd:
        return False
    if normalize_bash_command(pass_cmd) == normalize_bash_command(fail_cmd):
        return True
    p_sigs = _parse_test_cmd_signatures(pass_cmd)
    f_sigs = _parse_test_cmd_signatures(fail_cmd)
    if not p_sigs or not f_sigs:
        return False
    return all(any(_test_sig_supersedes(ps, fs) for ps in p_sigs) for fs in f_sigs)


@dataclasses.dataclass
class TurnSignals:
    tier: int  # 0, 1, or 2 (3 is triggered post-gen on submit candidate)
    tier_name: str  # "tier0", "tier1", "tier2"
    reason: str
    assistant_turns: int
    last_rc: Optional[int]
    has_hard_fail: bool
    has_soft_error: bool
    has_clean_exit: bool
    has_edit_in_history: bool
    verified_since_last_edit: bool
    dirty_shim_flag: bool
    last_cmd_kind: str
    consecutive_poll_turns: int
    recent_poll_turns: int
    recent_fail_streak: int
    repeated_cmd_or_error: bool
    last_failed_cmds: Set[str]
    prior_read_cmds_since_edit: Set[str] = dataclasses.field(default_factory=set)
    prior_line_slices_since_edit: Dict[str, List[Tuple[int, int]]] = dataclasses.field(default_factory=dict)
    prior_tail_reads_since_edit: Dict[str, int] = dataclasses.field(default_factory=dict)
    prior_files_inspected: Set[str] = dataclasses.field(default_factory=set)
    has_git_diff_in_history: bool = False
    unresolved_failed_test_cmd: str = ""
    has_prior_intercept_in_history: bool = False
    prod_edits_since_last_intercept: int = 0
    last_norm_cmd: str = ""


def classify_agent_turn(messages: List[Dict[str, Any]], cfg: DunnoProxyConfig) -> TurnSignals:
    """Classify an agentic conversation turn into Tier 0, Tier 1, or Tier 2 using 100% general signals."""
    assistant_turns = 0
    has_edit_in_history = False
    verified_since_last_edit = False
    dirty_shim_flag = False
    has_git_diff_in_history = False
    last_cmd_kind = "none"
    cmd_history: List[Tuple[str, str]] = []  # (norm_cmd, kind)
    cmds_since_last_edit: List[str] = []
    last_failed_cmds: Set[str] = set()
    prior_read_cmds_since_edit: Set[str] = set()
    prior_line_slices_since_edit: Dict[str, List[Tuple[int, int]]] = {}
    prior_tail_reads_since_edit: Dict[str, int] = {}
    prior_files_inspected: Set[str] = set()
    obs_entries: List[Tuple[str, str]] = []  # (combined_obs_text, cmd_kind)
    err_sigs: List[Optional[str]] = []
    unresolved_failed_tests: List[Tuple[str, str]] = []  # [(norm_cmd, raw_cmd)]
    has_prior_intercept_in_history = False
    prod_edits_since_last_intercept = 0

    msgs = messages or []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if not isinstance(m, dict):
            i += 1
            continue
        role = m.get("role")
        if role == "assistant":
            assistant_turns += 1
            _, cmd, kind = extract_bash_from_message(m)
            last_cmd_kind = kind
            norm_cmd = normalize_bash_command(cmd or "")
            cmd_history.append((norm_cmd, kind))
            msg_content_txt = _msg_text(m)
            if _is_presubmit_nudge_cmd(msg_content_txt) or _is_presubmit_nudge_cmd(cmd or ""):
                has_prior_intercept_in_history = True
                prod_edits_since_last_intercept = 0
            if cmd and (not _is_presubmit_nudge_cmd(cmd)) and _DIRTY_SHIM_RE.search(cmd):
                dirty_shim_flag = True
            if kind == "edit":
                has_edit_in_history = True
                verified_since_last_edit = False
                if has_prior_intercept_in_history and not _is_test_or_scratch_only_edit(m, cmd or ""):
                    prod_edits_since_last_intercept += 1
                # An intervening code edit changes repo state: clear stale failed-cmd & micro-read trackers
                # so legitimate re-tests and post-edit re-reads are NEVER falsely penalized!
                last_failed_cmds.clear()
                prior_read_cmds_since_edit.clear()
                prior_line_slices_since_edit.clear()
                prior_tail_reads_since_edit.clear()
                cmds_since_last_edit.clear()
            elif norm_cmd:
                cmds_since_last_edit.append(norm_cmd)

            # Gather immediately following observation(s)
            j = i + 1
            obs_chunk: List[str] = []
            while j < len(msgs):
                nm = msgs[j]
                if not isinstance(nm, dict):
                    j += 1
                    continue
                nrole = nm.get("role")
                if nrole == "tool" or (nrole == "user" and assistant_turns >= 1 and j == i + 1):
                    obs_chunk.append(_msg_text(nm))
                    j += 1
                    if nrole == "user":
                        break
                else:
                    break
            if obs_chunk:
                combined = "\n".join(obs_chunk)
                obs_entries.append((combined, kind))
                fail = _is_hard_failure_obs(combined, cmd_kind=kind)
                err_sigs.append(_error_signature(combined, cmd_kind=kind))
                if cmd and _GIT_DIFF_CMD_RE.search(cmd) and ("diff --git" in combined or "@@" in combined or "+++" in combined):
                    has_git_diff_in_history = True
                if fail and norm_cmd and norm_cmd != "SUBMIT":
                    last_failed_cmds.add(norm_cmd)
                if cmd and (kind == "test" or _parse_test_cmd_signatures(cmd)):
                    rc_v = _parse_returncode(combined)
                    obs_body = _extract_obs_output(combined)
                    test_fail = _is_hard_failure_obs(combined, cmd_kind="test")
                    test_soft = _is_soft_error_obs(combined, cmd_kind="test")
                    if test_fail:
                        is_cli_typo = (rc_v in (126, 127)) or bool(_CLI_USAGE_ERR_RE.search(obs_body))
                        is_timeout_no_fail = (
                            (rc_v in (-1, 124, 137) or "command timed out" in combined.lower())
                            and not bool(_STRICT_RC0_TEST_FAILURE_RE.search(obs_body))
                        )
                        is_stash_probe = bool(_GIT_STASH_CMD_RE.search(_strip_quotes_and_comments(cmd)))
                        if (
                            (not is_cli_typo)
                            and (not is_timeout_no_fail)
                            and (not is_stash_probe)
                            and (not _is_ephemeral_test_cmd(cmd))
                        ):
                            unresolved_failed_tests = [
                                (fn, fr) for (fn, fr) in unresolved_failed_tests if fn != norm_cmd
                            ]
                            unresolved_failed_tests.append((norm_cmd, cmd.strip()))
                    elif (not test_soft) and (rc_v is None or rc_v == 0):
                        unresolved_failed_tests = [
                            (fn, fr)
                            for (fn, fr) in unresolved_failed_tests
                            if not _test_cmd_supersedes(cmd, fr)
                        ]
                if kind == "read" and not fail:
                    if norm_cmd:
                        prior_read_cmds_since_edit.add(norm_cmd)
                    sl = parse_read_slice(cmd or "") or _extract_structured_read_slice(m)
                    if sl is not None:
                        sl_kind, sl_path, sl_s, sl_e = sl
                        if sl_path:
                            prior_files_inspected.add(sl_path)
                        if sl_kind in ("range", "full"):
                            prior_line_slices_since_edit.setdefault(sl_path, []).append((sl_s, sl_e))
                        elif sl_kind == "tail":
                            prior_tail_reads_since_edit[sl_path] = max(
                                prior_tail_reads_since_edit.get(sl_path, 0), sl_s
                            )
                if kind == "test" and not fail and not _is_soft_error_obs(combined, cmd_kind=kind):
                    rc_v = _parse_returncode(combined)
                    if rc_v is None or rc_v == 0:
                        if has_edit_in_history:
                            verified_since_last_edit = True
                        if dirty_shim_flag and rc_v == 0:
                            # Clean build/test alone doesn't erase /tmp shim red flag!
                            pass
            i = j if j > i + 1 else i + 1
        else:
            i += 1

    last_obs, last_obs_kind = obs_entries[-1] if obs_entries else ("", "")
    last_rc = _parse_returncode(last_obs) if last_obs else None
    has_hard_fail = _is_hard_failure_obs(last_obs, cmd_kind=last_obs_kind)
    has_soft_error = _is_soft_error_obs(last_obs, cmd_kind=last_obs_kind)
    has_clean_exit = bool(
        last_obs
        and not has_hard_fail
        and not has_soft_error
        and (last_rc == 0 or _ZERO_EXIT_RE.search(last_obs) or bool(last_obs.strip()))
    )

    # Consecutive trailing poll/sleep turns & total polls in last 8 assistant turns (catches interleaved loops!)
    consecutive_poll_turns = 0
    for _, kind in reversed(cmd_history):
        if kind == "poll":
            consecutive_poll_turns += 1
        else:
            break
    recent_poll_turns = sum(1 for _, kind in cmd_history[-8:] if kind == "poll")

    # Consecutive trailing failure observations
    recent_fail_streak = 0
    for txt, okind in reversed(obs_entries):
        if _is_hard_failure_obs(txt, cmd_kind=okind):
            recent_fail_streak += 1
        else:
            break

    # Repeated command (since last edit) or repeated error across last 2-3 turns
    recent_cmds = [c for c in cmds_since_last_edit[-3:] if c]
    repeated_cmd = len(recent_cmds) >= 2 and (len(recent_cmds) != len(set(recent_cmds)))
    recent_errs = [e for e in err_sigs[-3:] if e]
    repeated_err = len(recent_errs) >= 2 and (len(recent_errs) != len(set(recent_errs)))
    repeated_cmd_or_error = repeated_cmd or repeated_err

    # --- Tier 2 (Critical / High-Uncertainty -> Proactive Consensus) ---
    if has_hard_fail and has_edit_in_history:
        tier, tname, reason = 2, "tier2", "post_edit_failure"
    elif consecutive_poll_turns >= 2:
        tier, tname, reason = 2, "tier2", "consecutive_poll_loop"
    elif recent_poll_turns >= 2:
        tier, tname, reason = 2, "tier2", "interleaved_poll_loop"
    elif repeated_cmd_or_error:
        tier, tname, reason = 2, "tier2", "stuck_repeated_cmd_or_error"
    elif assistant_turns >= cfg.late_turn_threshold and has_edit_in_history:
        tier, tname, reason = 2, "tier2", "late_trajectory_wrapup"
    elif recent_fail_streak >= 2:
        tier, tname, reason = 2, "tier2", "consecutive_failures"
    # --- Tier 0 (Routine / Clean Inspection -> N=1 low floor, DeepConf suppressed) ---
    elif (
        assistant_turns >= 1
        and has_clean_exit
        and last_cmd_kind in ("read", "poll")
        and assistant_turns < cfg.late_turn_threshold
    ):
        tier, tname, reason = 0, "tier0", "clean_routine_inspection"
    # --- Tier 1 (Standard Investigation / Normal Edit / Turn 0) ---
    else:
        if assistant_turns == 0:
            reason = "initial_turn"
        elif last_cmd_kind == "edit":
            reason = "post_edit_clean"
        elif last_cmd_kind == "test":
            reason = "post_test_clean"
        elif has_hard_fail:
            reason = "pre_edit_failure"
        elif has_soft_error:
            reason = "soft_error"
        else:
            reason = "standard_turn"
        tier, tname = 1, "tier1"

    return TurnSignals(
        tier=tier,
        tier_name=tname,
        reason=reason,
        assistant_turns=assistant_turns,
        last_rc=last_rc,
        has_hard_fail=has_hard_fail,
        has_soft_error=has_soft_error,
        has_clean_exit=has_clean_exit,
        has_edit_in_history=has_edit_in_history,
        verified_since_last_edit=verified_since_last_edit,
        dirty_shim_flag=dirty_shim_flag,
        last_cmd_kind=last_cmd_kind,
        consecutive_poll_turns=consecutive_poll_turns,
        recent_poll_turns=recent_poll_turns,
        recent_fail_streak=recent_fail_streak,
        repeated_cmd_or_error=repeated_cmd_or_error,
        last_failed_cmds=last_failed_cmds,
        prior_read_cmds_since_edit=prior_read_cmds_since_edit,
        prior_line_slices_since_edit=prior_line_slices_since_edit,
        prior_tail_reads_since_edit=prior_tail_reads_since_edit,
        prior_files_inspected=prior_files_inspected,
        has_git_diff_in_history=has_git_diff_in_history,
        unresolved_failed_test_cmd=(unresolved_failed_tests[-1][1] if unresolved_failed_tests else ""),
        has_prior_intercept_in_history=has_prior_intercept_in_history,
        prod_edits_since_last_intercept=prod_edits_since_last_intercept,
        last_norm_cmd=(
            cmd_history[-1][0]
            if (cmd_history and cmd_history[-1][0] and cmd_history[-1][0] != "SUBMIT")
            else ""
        ),
    )


def compute_adaptive_floor(
    signals: Optional[TurnSignals],
    tier: int,
    cfg: DunnoProxyConfig,
) -> Tuple[int, str, bool]:
    """Compute universal dynamic 0079 `adaptive_min_budget` floor from domain-agnostic turn signals.

    Returns `(floor_tokens, reason, is_post_error)`:
      - Consecutive tool failures (>=2 in a row)  -> `adaptive_floor_consec_error` (default 32768, max)
      - Single post-error recovery turn           -> `adaptive_floor_error` (default 20480, xhigh)
      - Initial planning turn (<=1 asst turn)     -> `adaptive_floor_edit` (default 12288, high)
      - Code-edit / write turns or Tier-2 turns   -> `adaptive_floor_edit` (default 12288, high)
      - Routine exploration / read turns (Tier 0) -> `adaptive_floor_explore` (default 1024, auto)
    """
    if signals is not None:
        if signals.recent_fail_streak >= 2:
            return cfg.adaptive_floor_consec_error, "consec_error", True
        if signals.has_hard_fail:
            return cfg.adaptive_floor_error, "post_error", True
        if signals.assistant_turns <= 1:
            return cfg.adaptive_floor_edit, "initial_plan", False
        if signals.last_cmd_kind == "edit" or tier >= 2:
            return cfg.adaptive_floor_edit, ("edit" if signals.last_cmd_kind == "edit" else "tier2_critical"), False
        if tier == 0:
            return cfg.adaptive_floor_explore, "explore", False
        return cfg.adaptive_floor_edit, "standard_edit_floor", False

    if tier == 0:
        return cfg.adaptive_floor_explore, "explore", False
    return cfg.adaptive_floor_edit, "tier_override", False


def _is_deep_effort_turn(floor_reason: str, cfg: DunnoProxyConfig) -> bool:
    """Return True if this turn's floor reason qualifies for KV-safe deep-effort actuation."""
    if not cfg.deep_turn_max_effort:
        return False
    return (floor_reason or "").strip().lower() in cfg.deep_effort_tiers


_BV_GUARD_WARNED_KEYS: set = set()


def _guard_bv_sampling(req: Dict[str, Any], cfg: DunnoProxyConfig) -> None:
    """Block-Verification Guardrail (Fact 5): prevent silent BV fallback on min_p > 0 or top_p < 1.

    `mini_bv.zig` requires either full-vocabulary sampling (`top_k == 0`, `top_p == 1`, `min_p == 0`)
    OR `top_k in 1..64` (`mini_bv.law_k = 64`). Setting `min_p > 0` or `0 < top_p < 1` without
    `top_k in 1..64` silently disables Block Verification and falls back to the slower keyed race.
    When `cfg.min_p_bv_guard` is enabled (default True), emit a loud warning and enforce
    `top_k = cfg.bv_safe_top_k` (default 64) so Block Verification is NEVER silently disabled.
    """
    temp = req.get("temperature")
    if temp is not None:
        try:
            if float(temp) <= 0.0:
                return
        except (TypeError, ValueError):
            pass

    eff_min_p = 0.0
    if req.get("min_p") is not None:
        try:
            eff_min_p = float(req["min_p"])
        except (TypeError, ValueError):
            eff_min_p = 0.0

    eff_top_p = 1.0
    if req.get("top_p") is not None:
        try:
            eff_top_p = float(req["top_p"])
        except (TypeError, ValueError):
            eff_top_p = 1.0

    needs_bv_topk = (eff_min_p > 0.0) or (0.0 < eff_top_p < 1.0)
    if not needs_bv_topk:
        return

    raw_top_k = req.get("top_k")
    eff_top_k = 0
    if raw_top_k is not None:
        try:
            eff_top_k = int(raw_top_k)
        except (TypeError, ValueError):
            eff_top_k = 0

    if 1 <= eff_top_k <= 64:
        return

    safe_k = max(1, min(64, int(getattr(cfg, "bv_safe_top_k", 64))))
    guard_on = bool(getattr(cfg, "min_p_bv_guard", True))
    warn_key = (round(eff_min_p, 4), round(eff_top_p, 4), eff_top_k, guard_on, safe_k)
    if guard_on:
        req["top_k"] = safe_k
        if warn_key not in _BV_GUARD_WARNED_KEYS:
            _BV_GUARD_WARNED_KEYS.add(warn_key)
            print(
                f"[dunno-proxy] WARNING: min_p={eff_min_p} / top_p={eff_top_p} with top_k={eff_top_k} "
                f"would silently disable Inkling-2 DFlash2 Block Verification (mini_bv requires top_k in 1..64); "
                f"enforcing top_k={safe_k} to keep Block Verification active (set MIN_P_BV_GUARD=0 to disable).",
                file=sys.stderr,
                flush=True,
            )
    else:
        if warn_key not in _BV_GUARD_WARNED_KEYS:
            _BV_GUARD_WARNED_KEYS.add(warn_key)
            print(
                f"[dunno-proxy] WARNING: min_p={eff_min_p} / top_p={eff_top_p} with top_k={eff_top_k} "
                f"DISABLES Inkling-2 DFlash2 Block Verification (falling back to slower keyed race) because "
                f"MIN_P_BV_GUARD=0! Set top_k in 1..64 or MIN_P_BV_GUARD=1 to keep Block Verification active.",
                file=sys.stderr,
                flush=True,
            )


def _apply_thinking_min_p(req: Dict[str, Any], cfg: DunnoProxyConfig) -> None:
    """Forward caller's `min_p` cleanly, or inject `THINKING_MIN_P` when configured (> 0.0), then guard BV."""
    if cfg.thinking_min_p > 0.0:
        if req.get("min_p") is None:
            req["min_p"] = cfg.thinking_min_p
    else:
        if "min_p" in req and req["min_p"] is None:
            req.pop("min_p", None)
    _guard_bv_sampling(req, cfg)


def apply_kv_safe_effort(
    req: Dict[str, Any],
    tier: int,
    state: RuntimeState,
    signals: Optional[TurnSignals] = None,
    floor_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Apply KV-prefix-invariant reasoning effort & dynamic budget controls for an agent turn.

    CRITICAL KV INVARIANT:
    - With 0079 enabled: `0079` locks the `"auto"` chat template to the server's max/deep template effort,
      so `"auto"` and deep effort (`max` on Inkling2, `xhigh` on Qwen4 MoE, `high` on generic) render
      bit-exact identical prompts (~99% KV prefix hit).
      * When `DEEP_TURN_MAX_EFFORT=1` and the turn's floor reason is in `DEEP_EFFORT_TIERS`, resolves
        `caps.resolve_effort("agent_deep")` to bypass `"auto"` early-exit gates on hard/critical turns.
      * On routine Tier-0 `explore` reads (or when `DEEP_TURN_MAX_EFFORT=0` / `floor_override` is set),
        sends `caps.resolve_effort("agent")` (`"auto"`) with dynamic `adaptive_min_budget`.
    - With 0079 disabled (backends without native 0079 / Qwen4 MoE / generic): ALWAYS sends a constant
      model-resolved `reasoning_effort` (`max` on Inkling2, `xhigh` on Qwen4 MoE, or stripped on
      non-reasoning models) across all tiers, varying `thinking_budget` only when supported.
    """
    out = dict(req)
    cfg = state.cfg
    caps = state.ensure_capabilities(str(out.get("model") or ""))
    max_tok = int(out.get("max_tokens") or out.get("max_completion_tokens") or 0)
    out.pop("max_completion_tokens", None)
    if max_tok > 0:
        out["max_tokens"] = max_tok
    _apply_thinking_min_p(out, cfg)

    if caps.has_0079:
        out.pop("thinking_budget", None)
        floor, floor_reason, _ = compute_adaptive_floor(signals, tier, cfg)
        if floor_override is None and _is_deep_effort_turn(floor_reason, cfg):
            eff = caps.resolve_effort("agent_deep")
            if eff is not None:
                out["reasoning_effort"] = eff
            else:
                out.pop("reasoning_effort", None)
            if eff == "auto" and caps.supports_adaptive_min_budget:
                out["adaptive_min_budget"] = floor
            else:
                out.pop("adaptive_min_budget", None)
        else:
            eff = caps.resolve_effort("agent")
            if eff is not None:
                out["reasoning_effort"] = eff
            else:
                out.pop("reasoning_effort", None)
            if eff == "auto" and caps.supports_adaptive_min_budget:
                out["adaptive_min_budget"] = int(floor_override) if floor_override is not None else floor
            else:
                out.pop("adaptive_min_budget", None)
    else:
        eff = caps.resolve_effort("agent")
        if eff is not None:
            out["reasoning_effort"] = eff
        else:
            out.pop("reasoning_effort", None)
        out.pop("adaptive_min_budget", None)
        if caps.supports_thinking_budget:
            if tier == 0:
                tb = cfg.tier0_budget
            elif tier == 1:
                tb = cfg.tier1_budget
            else:
                tb = (
                    min(max_tok - cfg.tool_answer_max, cfg.tool_think_budget)
                    if max_tok >= 24576
                    else cfg.tool_think_budget
                )
            if max_tok > 0 and tb >= max_tok:
                tb = max(256, max_tok - 1024)
            out["thinking_budget"] = tb
            if caps.supports_answer_max:
                if "answer_max" not in out:
                    out["answer_max"] = min(cfg.tool_answer_max, max(512, max_tok - tb)) if max_tok > 0 else cfg.tool_answer_max
            else:
                out.pop("answer_max", None)
        else:
            out.pop("thinking_budget", None)
            out.pop("answer_max", None)
    return out


# ---------------------------------------------------------------------------
# Candidate Evaluation, Scoring, Quorum-2 & Action Arbiter
# ---------------------------------------------------------------------------

def _query_agent_candidate(
    *,
    source_name: str,
    base_url: str,
    model_override: str,
    is_secondary: bool,
    req_template: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    cancel_group: Optional[CancelGroup] = None,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
    attempt_id: str = "",
    orig_body: Optional[Dict[str, Any]] = None,
    pending_commit: Optional[PendingWatermarkCommit] = None,
) -> Dict[str, Any]:
    r = dict(req_template)
    if model_override:
        r["model"] = model_override
    if temperature is not None:
        r["temperature"] = temperature
    if seed is not None:
        r["seed"] = int(seed)
    if state.caps.supports_logprobs or caller_want_logprobs:
        r["logprobs"] = True
    else:
        r.pop("logprobs", None)

    code, j = upstream_stream_collect(
        base_url,
        "/v1/chat/completions",
        r,
        auth,
        state,
        is_secondary=is_secondary,
        cancel_group=cancel_group,
        attempt_id=attempt_id,
        _orig_body=orig_body,
        _pending_commit=pending_commit,
    )
    if code in (400, 422) and r.get("logprobs") and "logprob" in str(j).lower() and not caller_want_logprobs:
        state.mark_logprobs_unsupported()
        r.pop("logprobs", None)
        code, j = upstream_stream_collect(
            base_url,
            "/v1/chat/completions",
            r,
            auth,
            state,
            is_secondary=is_secondary,
            cancel_group=cancel_group,
            attempt_id=attempt_id,
            _orig_body=orig_body,
            _pending_commit=pending_commit,
        )
    if code != 200:
        return {"code": code, "j": j, "source": source_name, "is_secondary": is_secondary}

    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    cont = msg.get("content") or ""
    reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
    tcs = msg.get("tool_calls") or []
    fin = ch.get("finish_reason")
    u = j.get("usage") or {}
    ptok = int(u.get("prompt_tokens") or 0)
    ctok = int(u.get("completion_tokens") or 0)
    cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    rtok = _extract_reasoning_tokens(u, reas, ctok)

    dc = extract_deepconf_stats(ch)
    tc_valid, tc_key, repaired_tcs = canonicalize_tool_calls(tcs)
    if repaired_tcs is not None:
        j = json.loads(json.dumps(j))
        j["choices"][0]["message"]["tool_calls"] = repaired_tcs
        msg = j["choices"][0]["message"]
        tcs = repaired_tcs

    _, cmd_str, action_kind = extract_bash_from_message(msg)
    norm_cmd = normalize_bash_command(cmd_str or "")
    read_slice = parse_read_slice(cmd_str or "") or _extract_structured_read_slice(msg)
    is_submit = action_kind == "submit" or tc_key == "SUBMIT"

    if output_format == "tool_calls":
        if tc_valid:
            key = tc_key
            valid_action = True
        elif (not tcs) and cont.strip() and (not tools_required):
            key = "SUBMIT" if is_submit else ("TXT:" + re.sub(r"\s+", " ", cont.strip())[:400])
            valid_action = True
        else:
            key = None
            valid_action = False
    else:
        # text_bash agent format
        if is_submit:
            key = "SUBMIT"
            valid_action = True
        elif cmd_str and cmd_str.strip():
            key = "BASH:" + norm_cmd
            valid_action = True
        elif cont.strip():
            key = "TXT:" + re.sub(r"\s+", " ", cont.strip())[:400]
            valid_action = True
        else:
            key = None
            valid_action = False

    # Check inline python syntax if candidate has fenced python code
    syntax_ok, _ = check_python_code_syntax(cont) if cont else (True, None)
    capped = fin == "length"
    panic = "Budget reached" in reas
    natural = (fin in ("tool_calls", "stop")) and (not capped)
    uncertain = bool(
        (dc["r_mean"] is not None and dc["r_mean"] < state.cfg.dc_mean_thr)
        or (dc["r_tail512"] is not None and dc["r_tail512"] < state.cfg.dc_tail_thr)
    )

    return {
        "code": 200,
        "source": source_name,
        "is_secondary": is_secondary,
        "j": j,
        "ptok": ptok,
        "ctok": ctok,
        "cached_tokens": cached_tok,
        "rtok": rtok,
        "fin": fin,
        "content": cont,
        "reasoning": reas,
        "has_tcs": bool(tcs),
        "tc_valid": tc_valid,
        "valid_action": valid_action,
        "syntax_error": not syntax_ok,
        "key": key,
        "cmd": cmd_str or "",
        "norm_cmd": norm_cmd,
        "read_slice": read_slice,
        "action_kind": action_kind,
        "is_submit": is_submit,
        "natural": natural,
        "panic": panic,
        "capped": capped,
        "uncertain": uncertain,
        "r_mean": dc["r_mean"],
        "r_tail512": dc["r_tail512"],
        "tail20": dc["tail20"],
        "p_ans": dc["p_ans"],
        "weight": 0.0,
        "penalized": False,
        "penalty_reason": "",
        "progress_tag": "",
    }


def _is_range_covered(s: int, e: int, ranges: List[Tuple[int, int]]) -> bool:
    """Return True if `[s, e]` is wholly contained in the union of already-read line `ranges`."""
    if not ranges or s > e:
        return False
    merged: List[Tuple[int, int]] = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return any(a <= s and e <= b for a, b in merged)


def _is_duplicate_micro_read(
    cmd: str,
    norm_cmd: str,
    signals: TurnSignals,
    read_slice: Optional[Tuple[str, str, int, int]] = None,
) -> bool:
    """Return True if a read candidate duplicates an already-read file slice with no intervening edit."""
    sl = read_slice if read_slice is not None else parse_read_slice(cmd or "")
    if sl is not None:
        sl_kind, sl_path, sl_s, sl_e = sl
        if _is_ephemeral_log_path(sl_path):
            return False
        prior_ranges = signals.prior_line_slices_since_edit.get(sl_path) or []
        if sl_kind == "range":
            return _is_range_covered(sl_s, sl_e, prior_ranges)
        if sl_kind == "tail":
            if _is_range_covered(1, 10**9, prior_ranges):
                return True
            prev_tail = signals.prior_tail_reads_since_edit.get(sl_path, 0)
            return prev_tail >= sl_s
        if sl_kind == "full":
            return _is_range_covered(1, 10**9, prior_ranges)
    # Fallback for exact duplicate `sed -n` / `head` / `tail` command since last edit (non-ephemeral)
    if norm_cmd and norm_cmd in signals.prior_read_cmds_since_edit:
        low_cmd = (cmd or norm_cmd).lower()
        if any(tok in low_cmd for tok in ("/tmp/", "/var/tmp/", ".log")):
            return False
        if re.match(r"(?i)^(?:sed\s+-n|head\b|tail\b)", norm_cmd):
            return True
    return False


def _forward_progress_boost(
    c: Dict[str, Any],
    signals: TurnSignals,
    cfg: DunnoProxyConfig,
) -> Tuple[float, str]:
    """Domain-agnostic forward-progress multiplier for valid, non-penalized candidates."""
    kind = c.get("action_kind") or "other"
    cmd = c.get("cmd") or ""
    norm_cmd = c.get("norm_cmd") or ""

    if kind == "edit":
        if cmd and (not _is_presubmit_nudge_cmd(cmd)) and _DIRTY_SHIM_RE.search(cmd):
            return 0.50, "dirty_shim_edit"
        if signals.reason == "late_trajectory_wrapup" or signals.assistant_turns >= cfg.late_turn_threshold:
            return 1.0, "late_wrapup_edit_neutral"
        return cfg.forward_progress_edit_boost, "concrete_edit"

    if kind == "test":
        return cfg.forward_progress_verify_boost, "targeted_verify"

    if kind == "read":
        sl = c.get("read_slice") if c.get("read_slice") is not None else parse_read_slice(cmd)
        if sl is not None:
            sl_kind, sl_path, sl_s, sl_e = sl
            if sl_path and not _is_ephemeral_log_path(sl_path):
                if sl_path not in signals.prior_files_inspected:
                    return cfg.forward_progress_new_file_boost, "new_file_inspect"
                if sl_kind in ("range", "full"):
                    prior_ranges = signals.prior_line_slices_since_edit.get(sl_path) or []
                    if not _is_range_covered(sl_s, sl_e, prior_ranges):
                        return cfg.forward_progress_wider_slice_boost, "wider_or_new_slice"
                elif sl_kind == "tail":
                    if sl_s > signals.prior_tail_reads_since_edit.get(sl_path, 0):
                        return cfg.forward_progress_wider_slice_boost, "wider_or_new_slice"
        if cmd:
            core_first = _strip_shell_boilerplate(cmd)
            first_line = _normalize_bash_line(core_first.splitlines()[0] if core_first.splitlines() else core_first)
            if first_line and _SEARCH_CMD_RE.match(first_line):
                if not norm_cmd or norm_cmd not in signals.prior_read_cmds_since_edit:
                    return cfg.forward_progress_search_boost, "targeted_search"

    return 1.0, "neutral"


def _apply_agent_penalties_and_weights(
    cands: List[Dict[str, Any]],
    signals: TurnSignals,
    state: RuntimeState,
    output_format: str,
    *,
    record_metrics: bool = True,
) -> None:
    """Compute DeepConf weights with Anti-Repeat, Anti-Poll, Duplicate-Micro-Read, and Forward-Progress scoring."""
    cfg = state.cfg
    clean_confs = [
        _r_conf(c)
        for c in cands
        if c.get("valid_action") and c.get("natural") and (not c.get("panic")) and _r_conf(c) is not None
    ]
    max_rc = max(clean_confs) if clean_confs else None
    has_non_poll_alt = len(cands) >= 2 and any(
        c.get("valid_action") and (not c.get("syntax_error")) and c.get("action_kind") != "poll"
        for c in cands
    )
    has_non_bg_alt = len(cands) >= 2 and any(
        c.get("valid_action")
        and (not c.get("syntax_error"))
        and (not _is_bg_detach_launch(c.get("cmd") or ""))
        for c in cands
    )

    for c in cands:
        if not c.get("valid_action") or c.get("syntax_error"):
            c["weight"] = 0.001
            continue
        tc_mult = 1.0 if (output_format != "tool_calls" or c.get("tc_valid")) else 0.60
        if c.get("natural") and (not c.get("panic")):
            rc = _r_conf(c)
            dc_w = max(0.05, math.exp(cfg.dc_beta * (rc - max_rc))) if (rc is not None and max_rc is not None) else 1.0
            ans_mod = (0.85 + 0.15 * c["p_ans"]) if c.get("p_ans") is not None else 1.0
            base_w = dc_w * ans_mod * tc_mult
        elif c.get("natural") and c.get("panic"):
            base_w = 0.25 * tc_mult
        else:
            base_w = 0.10 * tc_mult

        # Anti-repeat penalty: penalize repeating an already-failed exact command (cleared after edits!),
        # AND when `anti_repeat_on_stuck=True`, also penalize repeating the immediately preceding command
        # on stuck/poll/wrapup routes (even if rc=0) so non-repeating actions strictly beat loop repeats!
        norm_cmd = c.get("norm_cmd") or ""
        is_failed_repeat = bool(norm_cmd and norm_cmd != "SUBMIT" and norm_cmd in signals.last_failed_cmds)
        is_stuck_prev_repeat = bool(
            cfg.anti_repeat_on_stuck
            and norm_cmd
            and norm_cmd != "SUBMIT"
            and signals.last_norm_cmd
            and norm_cmd == signals.last_norm_cmd
            and (signals.repeated_cmd_or_error or signals.reason in _NO_QUORUM_TIER2_REASONS)
        )
        if is_failed_repeat or is_stuck_prev_repeat:
            base_w *= cfg.anti_repeat_penalty
            if record_metrics and "anti_repeat" not in (c.get("penalty_reason") or ""):
                state.metrics.inc("anti_repeat_penalties", 1)
            c["penalized"] = True
            c["penalty_reason"] = (c.get("penalty_reason") + "+anti_repeat").lstrip("+")

        # Anti-poll penalty: penalize repetitive sleep/poll commands (>=1 prior poll in last 8 turns),
        # escalating from 0.05x to 0.01x when >=2 polls occurred; softly deprioritize poll when non-poll exists.
        if c.get("action_kind") == "poll":
            if signals.recent_poll_turns >= 1 or signals.consecutive_poll_turns >= 1:
                mult = cfg.active_poll_penalty if signals.recent_poll_turns >= 2 else cfg.anti_poll_penalty
                base_w *= mult
                if record_metrics and "anti_poll" not in (c.get("penalty_reason") or ""):
                    state.metrics.inc("anti_poll_penalties", 1)
                c["penalized"] = True
                c["penalty_reason"] = (c.get("penalty_reason") + "+anti_poll").lstrip("+")
            elif has_non_poll_alt:
                base_w *= 0.40
                c["progress_tag"] = "poll_soft_deprioritized"

        # Detached background launch penalty (default OFF: `BG_DETACH_PENALTY=0`; opt-in e.g. `0.30`):
        # When enabled (`0.0 < bg_detach_penalty < 1.0`), softly prefers foreground alternatives in
        # multi-candidate consensus; never blocks when all candidates agree on bg launch.
        if 0.0 < cfg.bg_detach_penalty < 1.0 and has_non_bg_alt and _is_bg_detach_launch(c.get("cmd") or ""):
            base_w *= cfg.bg_detach_penalty
            if record_metrics and "bg_detach" not in (c.get("penalty_reason") or ""):
                state.metrics.inc("bg_detach_penalties", 1)
            c["penalized"] = True
            c["penalty_reason"] = (c.get("penalty_reason") + "+bg_detach").lstrip("+")

        # 2C Duplicate micro-read penalty: penalize re-reading an already-inspected slice with no intervening edit
        if c.get("action_kind") == "read" and _is_duplicate_micro_read(
            c.get("cmd") or "", norm_cmd, signals, read_slice=c.get("read_slice")
        ):
            base_w *= cfg.anti_micro_read_penalty
            if record_metrics and "dup_micro_read" not in (c.get("penalty_reason") or ""):
                state.metrics.inc("duplicate_micro_read_penalties", 1)
            c["penalized"] = True
            c["penalty_reason"] = (c.get("penalty_reason") + "+dup_micro_read").lstrip("+")

        # 2C Domain-agnostic forward-progress preference for valid, non-penalized candidates
        if not c.get("penalized"):
            prog_mult, prog_tag = _forward_progress_boost(c, signals, cfg)
            if prog_mult != 1.0:
                base_w *= prog_mult
                if record_metrics and prog_mult > 1.0:
                    state.metrics.inc("forward_progress_boosts", 1)
                c["progress_tag"] = prog_tag

        c["weight"] = round(base_w, 6)


def _is_stuck_repeat_candidate(c: Dict[str, Any], signals: TurnSignals) -> bool:
    """Return True if candidate repeats the immediately preceding normalized command, a duplicate micro-read, or polls in a poll loop."""
    norm_cmd = c.get("norm_cmd") or ""
    if norm_cmd and norm_cmd != "SUBMIT":
        if signals.last_norm_cmd and norm_cmd == signals.last_norm_cmd:
            return True
        if norm_cmd in signals.last_failed_cmds:
            return True
    if (signals.consecutive_poll_turns >= 2 or signals.recent_poll_turns >= 2) and c.get("action_kind") == "poll":
        return True
    if c.get("action_kind") == "read" and _is_duplicate_micro_read(
        c.get("cmd") or "", norm_cmd, signals, read_slice=c.get("read_slice")
    ):
        return True
    return False


def _is_quorum_eligible(
    c: Dict[str, Any],
    signals: TurnSignals,
    cfg: Optional[DunnoProxyConfig] = None,
) -> bool:
    if not (c.get("valid_action") and c.get("natural") and (not c.get("panic")) and c.get("key") is not None):
        return False
    if c.get("syntax_error"):
        return False
    # Never let a penalized repeat/poll/duplicate-micro-read candidate trigger early Quorum-2 commit!
    norm_cmd = c.get("norm_cmd") or ""
    if norm_cmd and norm_cmd != "SUBMIT" and norm_cmd in signals.last_failed_cmds:
        return False
    anti_rep = True if cfg is None else bool(cfg.anti_repeat_on_stuck)
    if (
        anti_rep
        and norm_cmd
        and norm_cmd != "SUBMIT"
        and signals.last_norm_cmd
        and norm_cmd == signals.last_norm_cmd
        and (signals.repeated_cmd_or_error or signals.reason in _NO_QUORUM_TIER2_REASONS)
    ):
        return False
    if (signals.consecutive_poll_turns >= 1 or signals.recent_poll_turns >= 1) and c.get("action_kind") == "poll":
        return False
    if c.get("action_kind") == "read" and _is_duplicate_micro_read(
        c.get("cmd") or "", norm_cmd, signals, read_slice=c.get("read_slice")
    ):
        return False
    return True


def _run_action_arbiter(
    messages: List[Dict[str, Any]],
    cands: List[Dict[str, Any]],
    auth: str,
    base_model: str,
    state: RuntimeState,
) -> Optional[int]:
    """Isolated lightweight tie-breaker when consensus candidates split cleanly without Quorum-2."""
    valid_idxs = [i for i, c in enumerate(cands) if c.get("valid_action") and c.get("natural")]
    if len(valid_idxs) < 2:
        return None

    # Build bounded context (<10K chars)
    orig_task = ""
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            orig_task = _msg_text(m)[:3500]
            break
    tail_ctx_parts: List[str] = []
    for m in (messages or [])[-4:]:
        if isinstance(m, dict):
            role = m.get("role", "")
            txt = _msg_text(m)[:1200]
            if txt:
                tail_ctx_parts.append(f"[{role}] {txt}")

    parts = [f"USER TASK:\n{orig_task}\n\nRECENT CONTEXT:\n" + "\n".join(tail_ctx_parts) + "\n"]
    for pos, idx in enumerate(valid_idxs, 1):
        c = cands[idx]
        cmd_desc = c.get("cmd") or (c.get("content") or "")[:600]
        pen = f" [PENALIZED:{c['penalty_reason']}]" if c.get("penalized") else ""
        parts.append(f"=== CANDIDATE {pos} (source={c.get('source')}{pen}) ===\n{cmd_desc[:1500]}\n")
    parts.append(f"Select the single best next action. End with: CHOICE: <1..{len(valid_idxs)}>")

    arb_url = state.cfg.secondary_backend if state.cfg.has_dual_checkpoint else state.cfg.backend
    arb_is_sec = state.cfg.has_dual_checkpoint
    arb_model = (
        state.cfg.secondary_backend_model if (arb_is_sec and state.cfg.secondary_backend_model)
        else (state.cfg.backend_model or base_model)
    )
    caps = state.ensure_capabilities(arb_model)
    req: Dict[str, Any] = {
        "model": arb_model,
        "messages": [
            {"role": "system", "content": _ACTION_ARBITER_SYS},
            {"role": "user", "content": "\n".join(parts)},
        ],
        "max_tokens": state.cfg.arbiter_max_tokens,
        "temperature": 0.0,
    }
    arb_eff = caps.resolve_effort("arbiter")
    if arb_eff is not None:
        req["reasoning_effort"] = arb_eff
    if caps.supports_thinking_budget:
        req["thinking_budget"] = state.cfg.arbiter_budget
    state.metrics.inc("arbiter_calls", 1)
    code, j = upstream_stream_collect(arb_url, "/v1/chat/completions", req, auth, state, is_secondary=arb_is_sec)
    if code != 200 and arb_is_sec:
        # Failover to primary
        req["model"] = state.cfg.backend_model or base_model
        code, j = upstream_stream_collect(state.cfg.backend, "/v1/chat/completions", req, auth, state, is_secondary=False)
    if code != 200:
        return None
    txt = (((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    m = re.findall(r"(?i)CHOICE\s*[:：]\s*\*?\*?(?:CANDIDATE\s*)?(\d+)\b", txt)
    if m:
        num = int(m[-1])
        if 1 <= num <= len(valid_idxs):
            return valid_idxs[num - 1]
    return None


def _select_agent_winner(
    cands: List[Dict[str, Any]],
    signals: TurnSignals,
    messages: List[Dict[str, Any]],
    auth: str,
    base_model: str,
    state: RuntimeState,
    output_format: str,
    allow_arbiter: Optional[bool] = None,
) -> Tuple[Dict[str, Any], str]:
    """Select best agent candidate using penalized DeepConf weights, Quorum-2, and optional Arbiter.

    `allow_arbiter` defaults to `state.cfg.allow_arbiter` (`False` by default) so 3-way
    splits resolve in 0.00s via deterministic composite scoring without an extra LLM call.
    """
    _apply_agent_penalties_and_weights(cands, signals, state, output_format)
    eff_allow_arbiter = state.cfg.allow_arbiter if allow_arbiter is None else bool(allow_arbiter)

    by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, c in enumerate(cands):
        k = c["key"] if c.get("key") is not None else f"INVALID:{idx}"
        by_key[k].append(c)

    # Check if there is a non-penalized quorum (>=2)
    valid_quorums = [
        (k, grp)
        for k, grp in by_key.items()
        if not k.startswith("INVALID:") and len(grp) >= 2 and any(not c.get("penalized") for c in grp)
    ]
    if valid_quorums:
        valid_quorums.sort(
            key=lambda kv: (
                sum(1 for c in kv[1] if not c.get("penalized")),
                round(sum(c["weight"] for c in kv[1]), 6),
                len(kv[1]),
                max((_r_conf(c) for c in kv[1] if _r_conf(c) is not None), default=-9.9),
            ),
            reverse=True,
        )
        win_grp = valid_quorums[0][1]
        winner = max(
            win_grp,
            key=lambda c: (
                0 if c.get("penalized") else 1,
                1 if (c.get("valid_action") and c.get("natural")) else 0,
                c["weight"],
                _r_conf(c) if _r_conf(c) is not None else -9.9,
                -c["rtok"],
            ),
        )
        return winner, f"quorum:{len(win_grp)}/{len(cands)}"

    # No quorum: only invoke Action Arbiter if explicitly enabled (`ALLOW_ARBITER=1`)
    distinct_valid = [
        grp[0]
        for k, grp in by_key.items()
        if not k.startswith("INVALID:") and any(c.get("valid_action") and c.get("natural") and not c.get("penalized") for c in grp)
    ]
    if eff_allow_arbiter and len(distinct_valid) >= 3:
        arb_idx = _run_action_arbiter(messages, cands, auth, base_model, state)
        if arb_idx is not None:
            return cands[arb_idx], f"arbiter:{arb_idx + 1}/{len(cands)}"

    # 0.00s deterministic composite scoring (ZERO extra LLM call):
    # valid non-empty tool/bash action > non-poll > non-repeat > clean finish > non-penalized > higher logprob/weight > shorter reasoning
    def _det_score(c: Dict[str, Any]):
        valid = 1 if (c.get("valid_action") and not c.get("syntax_error")) else 0
        has_action = 1 if (c.get("has_tcs") or bool((c.get("cmd") or "").strip())) else 0
        non_poll = 0 if c.get("action_kind") == "poll" else 1
        non_repeat = 0 if ("anti_repeat" in (c.get("penalty_reason") or "")) else 1
        clean_finish = 1 if (c.get("natural") and not c.get("panic")) else 0
        non_penalized = 0 if c.get("penalized") else 1
        conf = _r_conf(c) if _r_conf(c) is not None else -9.9
        stop_ok = 1 if c.get("fin") in ("tool_calls", "stop") else 0
        return (
            valid,
            has_action,
            non_poll,
            non_repeat,
            clean_finish,
            non_penalized,
            c.get("weight", 0.0),
            conf,
            stop_ok,
            -c.get("rtok", 0),
        )

    winner = max(cands, key=_det_score)
    return winner, f"weighted:1/{len(cands)}"


# ---------------------------------------------------------------------------
# Tier 3 — General Pre-Submit Adversarial Audit & Verification Gate
# ---------------------------------------------------------------------------

def _detect_bash_tool_schema(tools: Any) -> Tuple[str, str]:
    """Inspect caller's `tools` list to find the exact bash/shell tool name and command parameter key."""
    if isinstance(tools, list):
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            name = str(fn.get("name") or "").strip()
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            if name.lower() in ("bash", "shell", "sh", "run_command", "exec", "terminal"):
                for k in ("command", "cmd", "script", "bash", "input"):
                    if k in props:
                        return name, k
                if props:
                    return name, next(iter(props.keys()))
                return name, "command"
        # Fallback to first tool if it has a command-like property
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            name = str(fn.get("name") or "").strip()
            props = (fn.get("parameters") or {}).get("properties") or {}
            for k in ("command", "cmd", "script"):
                if k in props:
                    return name, k
    return "bash", "command"


_GIT_DIFF_CMD_RE = re.compile(r"(?i)\bgit\s+(?:diff|show|status)\b")
_TEST_FILE_PATH_RE = re.compile(
    r"(?i)(?:(?:^|/)(?:tests?|specs?|__tests__)/|(?:^|/)test_[^/]+$|(?:_test|\.(?:test|spec))\.[A-Za-z0-9]+$)"
)
_DIFF_FILE_HDR_RE = re.compile(r"(?m)^diff --git a/(.+?) b/(.+?)$")
_STRUCTURED_EDIT_PATH_RE = re.compile(r"(?i)\b(?:edit_file|replace|modify_file|patch_file)\(([^)]+)\)")
_GIT_REF_TOKEN_RE = re.compile(r"^(?:HEAD(?:[~^]\d*)*|[0-9a-f]{7,40}|[A-Za-z0-9_./-]+\.\.\.?[A-Za-z0-9_./-]*)$")


def _split_shell_segments(cmd: str) -> List[str]:
    """Split a bash command string into segments on unquoted `&&`, `||`, `;`, `|`, and newlines."""
    segs: List[str] = []
    cur: List[str] = []
    in_s = False
    in_d = False
    esc = False
    i = 0
    n = len(cmd or "")
    while i < n:
        ch = cmd[i]
        if esc:
            cur.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_s:
            cur.append(ch)
            esc = True
            i += 1
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            cur.append(ch)
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            cur.append(ch)
            i += 1
            continue
        if not in_s and not in_d:
            if ch in (";", "\n"):
                seg = "".join(cur).strip()
                if seg:
                    segs.append(seg)
                cur = []
                i += 1
                continue
            if cmd[i : i + 2] in ("&&", "||"):
                seg = "".join(cur).strip()
                if seg:
                    segs.append(seg)
                cur = []
                i += 2
                continue
            if ch == "|":
                seg = "".join(cur).strip()
                if seg:
                    segs.append(seg)
                cur = []
                i += 1
                continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        segs.append(tail)
    return segs


def _is_full_repo_git_diff_cmd(cmd: str) -> bool:
    """Return True if `cmd` invokes a repo-wide `git diff` (no file/directory path filter)."""
    for seg in _split_shell_segments(_strip_shell_boilerplate(cmd or "")):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        if not toks:
            continue
        idx = 0
        if toks[idx] != "git":
            continue
        idx += 1
        while idx < len(toks) and toks[idx].startswith("-"):
            if toks[idx] in ("-C", "-c", "--git-dir", "--work-tree"):
                idx += 2
            else:
                idx += 1
        if idx >= len(toks) or toks[idx] != "diff":
            continue
        args = toks[idx + 1 :]
        pos_args: List[str] = []
        dd_paths: List[str] = []
        after_dd = False
        j = 0
        while j < len(args):
            a = args[j]
            if after_dd:
                dd_paths.append(a)
                j += 1
                continue
            if a == "--":
                after_dd = True
                j += 1
                continue
            if a in ("-U", "--unified", "-G", "-S", "-C", "-M", "-O", "--src-prefix", "--dst-prefix", "--output"):
                j += 2
                continue
            if a.startswith("-"):
                j += 1
                continue
            pos_args.append(a)
            j += 1
        if dd_paths:
            return False
        for pa in pos_args:
            if not _GIT_REF_TOKEN_RE.match(pa):
                return False
        return True
    return False


def _extract_inplace_edit_paths(ecmd: str) -> List[str]:
    """Extract target file paths from structured edits (`edit_file(path)`) and `sed -i` / `perl -i` commands."""
    paths: List[str] = []
    for m in _STRUCTURED_EDIT_PATH_RE.finditer(ecmd or ""):
        p = _norm_read_path(m.group(1))
        if p:
            paths.append(p)
    for seg in _split_shell_segments(ecmd or ""):
        core = _strip_shell_boilerplate(seg)
        if not core:
            continue
        try:
            toks = shlex.split(core)
        except ValueError:
            continue
        if not toks:
            continue
        prog = os.path.basename(toks[0]).lower()
        if prog == "sed":
            has_i = False
            has_expr = False
            pos_args: List[str] = []
            j = 1
            while j < len(toks):
                t = toks[j]
                if t == "--":
                    pos_args.extend(toks[j + 1 :])
                    break
                if t in ("-e", "-f", "--expression", "--file"):
                    has_expr = True
                    j += 2
                    continue
                if t.startswith("--in-place"):
                    has_i = True
                    j += 1
                    continue
                if t.startswith("-") and len(t) > 1:
                    if t == "-i" or re.match(r"^-[a-zA-Z]*i$", t):
                        has_i = True
                        if j + 1 < len(toks):
                            nxt = toks[j + 1]
                            if nxt == "" or (nxt.startswith(".") and "/" not in nxt and not nxt.startswith("./")):
                                j += 2
                                continue
                    elif re.match(r"^-[a-zA-Z]*i.+", t):
                        has_i = True
                    elif t.startswith("-e") or t.startswith("-f"):
                        has_expr = True
                    j += 1
                    continue
                pos_args.append(t)
                j += 1
            if has_i:
                file_args = pos_args if has_expr else pos_args[1:]
                for fa in file_args:
                    p = _norm_read_path(fa)
                    if p:
                        paths.append(p)
        elif prog == "perl":
            has_i = False
            has_expr = False
            pos_args = []
            j = 1
            while j < len(toks):
                t = toks[j]
                if t == "--":
                    pos_args.extend(toks[j + 1 :])
                    break
                if t in ("-e", "-E"):
                    has_expr = True
                    j += 2
                    continue
                if t in ("-I", "-M", "-m", "-x"):
                    j += 2
                    continue
                if t.startswith("-") and len(t) > 1:
                    flags = t[1:]
                    if "i" in flags:
                        has_i = True
                    if re.search(r"[eE]$", flags) and not flags.startswith("i."):
                        has_expr = True
                        j += 2
                        continue
                    j += 1
                    continue
                pos_args.append(t)
                j += 1
            if has_i:
                file_args = pos_args if has_expr else pos_args[1:]
                for fa in file_args:
                    p = _norm_read_path(fa)
                    if p:
                        paths.append(p)
    return paths


def _detect_modified_existing_test_files(
    full_diffs: List[Tuple[int, str, str, str]],
    edit_turns: List[Tuple[int, str, str, str]],
) -> List[str]:
    """Detect existing test files whose lines were modified/removed in `git diff` or in-place edits."""
    found: List[str] = []
    seen: Set[str] = set()
    saw_full_repo_diff = False
    for _, dcmd, _, raw_dobs in reversed(full_diffs):
        dobs = _extract_obs_output(raw_dobs)
        matches = list(_DIFF_FILE_HDR_RE.finditer(dobs))
        if not matches:
            continue
        for idx, m in enumerate(matches):
            path_b = m.group(2).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(dobs)
            section = dobs[start:end]
            if not _TEST_FILE_PATH_RE.search(path_b):
                continue
            header_win = section[:300]
            if "new file mode" in header_win or "--- /dev/null" in header_win:
                continue
            has_removed_line = any(
                ln.startswith("-") and not ln.startswith("---")
                for ln in section.splitlines()
            )
            if has_removed_line and path_b not in seen:
                seen.add(path_b)
                found.append(path_b)
        if _is_full_repo_git_diff_cmd(dcmd):
            saw_full_repo_diff = True
            break
    if not saw_full_repo_diff:
        for _, ecmd, _, _ in edit_turns:
            for p in _extract_inplace_edit_paths(ecmd or ""):
                if p and _TEST_FILE_PATH_RE.search(p) and p not in seen:
                    seen.add(p)
                    found.append(p)
    return found[:8]


def _summarize_nonbash_edit_call(msg: Dict[str, Any]) -> str:
    """Summarize structured non-bash edit tool calls (e.g. edit_file/write_file) for diff-aware critique."""
    tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
    if not isinstance(tcs, list):
        return ""
    parts: List[str] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name or name.lower() in ("bash", "shell", "sh", "run_command", "exec"):
            continue
        if not _EDIT_TOOL_NAME_RE.search(name):
            continue
        parsed, _ = repair_tool_call_json(fn.get("arguments"))
        if not isinstance(parsed, dict):
            parts.append(f"{name}(...)")
            continue
        path = ""
        for pk in ("path", "file_path", "filepath", "filename", "file", "TargetFile", "Path"):
            if isinstance(parsed.get(pk), str) and parsed[pk].strip():
                path = parsed[pk].strip()
                break
        snippet_bits: List[str] = []
        for sk in ("old_str", "old_string", "target", "TargetContent", "new_str", "new_string", "replacement", "ReplacementContent", "patch", "diff", "content", "CodeContent"):
            val = parsed.get(sk)
            if isinstance(val, str) and val.strip():
                snippet_bits.append(f"{sk}={val.strip()[:400]}")
        hdr = f"{name}({path})" if path else name
        if snippet_bits:
            parts.append(hdr + "\n" + "\n".join(snippet_bits[:2]))
        else:
            parts.append(hdr)
    return "\n".join(parts)


def _extract_turn_pairs(messages: List[Dict[str, Any]]) -> List[Tuple[int, str, str, str]]:
    """Extract ordered (turn_idx, cmd_or_text, kind, observation_text) pairs from agent conversation."""
    pairs: List[Tuple[int, str, str, str]] = []
    msgs = messages or []
    i = 0
    turn_idx = 0
    while i < len(msgs):
        m = msgs[i]
        if not isinstance(m, dict):
            i += 1
            continue
        if m.get("role") == "assistant":
            turn_idx += 1
            _, cmd, kind = extract_bash_from_message(m)
            action_txt = (cmd or "").strip()
            if not action_txt and kind == "edit":
                action_txt = _summarize_nonbash_edit_call(m)
            if not action_txt:
                action_txt = (_msg_text(m) or "").strip()
            j = i + 1
            obs_parts: List[str] = []
            while j < len(msgs):
                nm = msgs[j]
                if not isinstance(nm, dict):
                    j += 1
                    continue
                nrole = nm.get("role")
                if nrole == "tool" or (nrole == "user" and turn_idx >= 1 and j == i + 1):
                    obs_parts.append(_msg_text(nm))
                    j += 1
                    if nrole == "user":
                        break
                else:
                    break
            pairs.append((turn_idx, action_txt, kind, "\n".join(obs_parts).strip()))
            i = j if j > i + 1 else i + 1
        else:
            i += 1
    return pairs


def _has_real_code_edits(messages: List[Dict[str, Any]], signals: TurnSignals) -> bool:
    """Return True if the session has observed real code edits (edit tool/command or non-empty git diff)."""
    if signals.has_edit_in_history or signals.has_git_diff_in_history:
        return True
    for _, cmd, kind, obs in _extract_turn_pairs(messages or []):
        if kind == "edit":
            return True
        if cmd and _GIT_DIFF_CMD_RE.search(cmd) and ("diff --git" in obs or "@@" in obs or "+++" in obs):
            return True
    return False


def _build_presubmit_audit_prompt(
    messages: List[Dict[str, Any]],
    signals: TurnSignals,
    submit_cand: Dict[str, Any],
    *,
    spec_critique: bool = False,
    bypass_block_note: str = "",
) -> str:
    """Build a diff-aware, strictly bounded (~14K-16K chars) pre-submission prompt.

    Preserves the original user task prompt intact and extracts actual code diffs/edited snippets,
    observed test/verification outputs, and compact automated verification flags.
    When `spec_critique=True` (2B), omits noisy exploration turns and focuses the critic strictly
    on Spec vs Diff vs Test Outputs with a VERIFIED/UNVERIFIED/CONTRADICTED checklist.
    """
    orig_req = ""
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user":
            orig_req = _msg_text(m)[:6000]
            break

    pairs = _extract_turn_pairs(messages or [])
    edit_turns = [p for p in pairs if p[2] == "edit"]
    last_edit_turn = edit_turns[-1][0] if edit_turns else 0
    test_turns = [p for p in pairs if p[2] == "test"]
    tests_after_edit = [p for p in test_turns if p[0] > last_edit_turn]
    diff_turns = [p for p in pairs if _GIT_DIFF_CMD_RE.search(p[1]) and p[3]]
    dirty_cmds = [
        f"T{t}: {cmd[:240]}"
        for (t, cmd, _, _) in pairs
        if cmd and (not _is_presubmit_nudge_cmd(cmd)) and _DIRTY_SHIM_RE.search(cmd)
    ]
    full_diffs = [p for p in diff_turns if ("diff --git" in p[3] or "@@" in p[3] or "+++" in p[3])]
    modified_existing_tests = _detect_modified_existing_test_files(full_diffs, edit_turns)

    flags = [
        f"assistant_turns={signals.assistant_turns}",
        f"has_edit_in_history={signals.has_edit_in_history}",
        f"edit_count={len(edit_turns)}",
        f"verified_since_last_edit={signals.verified_since_last_edit}",
        f"unverified_edit={bool(signals.has_edit_in_history and not signals.verified_since_last_edit)}",
        f"tests_after_last_edit={len(tests_after_edit)}",
        f"has_git_diff_in_history={bool(diff_turns)}",
        f"modified_existing_test_files={bool(modified_existing_tests)}",
        f"dirty_shim_red_flag={signals.dirty_shim_flag}",
        f"has_unresolved_failed_test={bool(signals.unresolved_failed_test_cmd)}",
        f"prod_edits_since_last_intercept={signals.prod_edits_since_last_intercept}",
        f"last_returncode={signals.last_rc}",
    ]

    # 1. Actual code diffs & edit snippets (budget ~6,500 chars for spec critique, ~5,000 for legacy)
    diff_sections: List[str] = []
    diff_budget = 6500 if spec_critique else 5000
    diff_used = 0
    # Prefer the most recent substantial `git diff` output first
    last_diff_turn = 0
    if full_diffs:
        dt, dcmd, _, dobs = full_diffs[-1]
        last_diff_turn = dt
        snip = f"[T{dt} {dcmd[:120]}]\n{dobs[:4500 if spec_critique else 3500]}"
        diff_sections.append(snip)
        diff_used += len(snip)
    elif diff_turns:
        dt, dcmd, _, dobs = diff_turns[-1]
        last_diff_turn = dt
        snip = f"[T{dt} {dcmd[:120]}]\n{dobs[:1500]}"
        diff_sections.append(snip)
        diff_used += len(snip)

    # Add edit commands/snippets (prioritize edits after last git diff, or most recent edits if no git diff)
    edits_to_show = [p for p in edit_turns if p[0] > last_diff_turn] if last_diff_turn else edit_turns[-6:]
    if not edits_to_show and edit_turns:
        edits_to_show = edit_turns[-3:]
    for et, ecmd, _, eobs in reversed(edits_to_show):
        e_rc = _parse_returncode(eobs)
        rc_tag = f" rc={e_rc}" if e_rc is not None else ""
        snip = f"[T{et} EDIT{rc_tag}]\n{ecmd[:1200]}"
        if diff_used + len(snip) > diff_budget:
            rem = diff_budget - diff_used
            if rem >= 250:
                diff_sections.append(snip[:rem])
                diff_used += rem
            break
        diff_sections.append(snip)
        diff_used += len(snip)

    if not diff_sections:
        diff_sections.append("(No git diff or edit commands recorded in conversation.)")

    # 2. Observed test & verification outputs (budget ~3,500 chars)
    test_sections: List[str] = []
    test_budget = 3500 if spec_critique else 3200
    test_used = 0
    for tt, tcmd, _, tobs in reversed(test_turns[-5 if spec_critique else -4 :]):
        rel = "AFTER_LAST_EDIT" if tt > last_edit_turn else "BEFORE_LAST_EDIT"
        t_rc = _parse_returncode(tobs)
        obs_body = tobs if len(tobs) <= 900 else (tobs[:350] + "\n...[trimmed]...\n" + tobs[-500:])
        snip = f"[T{tt} TEST ({rel}, rc={t_rc})] {tcmd[:260]}\n{obs_body}"
        if test_used + len(snip) > test_budget:
            rem = test_budget - test_used
            if rem >= 200:
                test_sections.append(snip[:rem])
                test_used += rem
            break
        test_sections.append(snip)
        test_used += len(snip)
    test_sections.reverse()
    if not test_sections:
        test_sections.append("(No test/build command detected in conversation.)")

    dirty_block = ""
    if dirty_cmds:
        dirty_block = "\nDIRTY/SHIM RED-FLAG COMMANDS:\n" + "\n".join(dirty_cmds[-3:]) + "\n"

    test_mod_block = ""
    if modified_existing_tests:
        test_mod_block = (
            "\nMODIFIED EXISTING TEST FILES (VERIFY CAREFULLY):\n"
            + ", ".join(modified_existing_tests)
            + "\nExisting test file(s) had lines removed or rewritten. Explicitly verify whether each edit "
            "to existing tests is requested by the user specification OR weakens/alters an existing assertion "
            "to mask a regression in production code.\n"
        )

    bypass_block = f"\n{bypass_block_note.strip()}\n" if (bypass_block_note and bypass_block_note.strip()) else ""

    if spec_critique:
        return (
            f"ORIGINAL USER REQUEST:\n{orig_req}\n\n"
            f"AUTOMATED VERIFICATION SIGNALS:\n" + ", ".join(flags) + "\n"
            f"{dirty_block}{test_mod_block}{bypass_block}\n"
            f"OBSERVED CODE DIFFS & EDITED SNIPPETS:\n" + "\n\n".join(diff_sections) + "\n\n"
            f"OBSERVED TEST & VERIFICATION OUTPUTS:\n" + "\n\n".join(test_sections) + "\n\n"
            "Do NOT emit `<tool_call>` or XML tool markup. "
            "List each explicit requirement & edge case from the user request as VERIFIED, UNVERIFIED, or CONTRADICTED, "
            "then end with a plain final line: `VERDICT: APPROVE` or `VERDICT: REJECT: <concise reason>`."
        )

    # Legacy general audit includes brief recent turns tail
    recent_lines: List[str] = []
    tail_budget = 1400
    tail_used = 0
    for t_idx, cmd, kind, obs in pairs[-3:]:
        snip = f"[T{t_idx}:{kind}] {cmd[:240]}\n  obs: {obs[:240]}"
        if tail_used + len(snip) > tail_budget:
            break
        recent_lines.append(snip)
        tail_used += len(snip)

    sub_preview = (submit_cand.get("cmd") or submit_cand.get("content") or "")[:400]
    return (
        f"ORIGINAL USER REQUEST:\n{orig_req}\n\n"
        f"AUTOMATED VERIFICATION SIGNALS:\n" + ", ".join(flags) + "\n"
        f"{dirty_block}{test_mod_block}{bypass_block}\n"
        f"CODE DIFFS & EDIT COMMANDS:\n" + "\n\n".join(diff_sections) + "\n\n"
        f"RECENT TEST & VERIFICATION OUTPUTS:\n" + "\n\n".join(test_sections) + "\n\n"
        f"IMMEDIATE RECENT TURNS:\n" + "\n".join(recent_lines) + "\n\n"
        f"PROPOSED SUBMISSION ACTION:\n{sub_preview}\n\n"
        "Do NOT emit `<tool_call>` markup. Respond with `VERDICT: APPROVE` if ready to submit, or `VERDICT: INTERCEPT: <reason>` with ONE ```bash ... ``` verification/fix command."
    )


_STRAY_TOOL_CALL_CLOSED_RE = re.compile(r"(?is)<tool_call>.*?</tool_call>")
_STRAY_TOOL_CALL_UNCLOSED_RE = re.compile(
    r"(?is)<tool_call>.*?(?=\n[ \t]*(?:[#>*•\-]|\d+[.)])?[ \t]*(?:[*_`]*VERDICT\b|[*_`]*\[?(?:VERIFIED|UNVERIFIED|CONTRADICTED)\b)|$)"
)


def _strip_stray_tool_calls(text: str) -> str:
    """Remove any stray `<tool_call>` blocks (closed or unclosed) without erasing subsequent checklist/verdict lines."""
    s = _STRAY_TOOL_CALL_CLOSED_RE.sub("", text or "")
    s = _STRAY_TOOL_CALL_UNCLOSED_RE.sub("", s)
    return s.strip()


def _clean_md_line(line: str) -> str:
    """Strip Markdown heading, blockquote, and paired emphasis wrappers without mangling `__init__` / `**kwargs`."""
    s = (line or "").strip()
    s = re.sub(r"^(?:[>#]+\s*)+", "", s)
    # Preserve Markdown `* ` list bullets as `- ` before stripping emphasis markers
    if re.match(r"^\*[ \t]+", s):
        s = "- " + s[1:].lstrip()
    s = s.replace("`", "")
    # Paired bold/underline/italic emphasis ONLY (preserving Python `__init__` dunders and `**kwargs`!)
    s = re.sub(r"(?<!\w)\*\*(?!\s)([^\n*]+?)(?<!\s)\*\*(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)__(?![a-z][a-z0-9_]*__(?!\w))(?!\s)([^\n_]+?)(?<!\s)__(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)_(?!\s)([^\n_]+?)(?<!\s)_(?!\w)", r"\1", s)
    s = re.sub(r"(?<!\w)\*(?!\s)([^\n*]+?)(?<!\s)\*(?!\w)", r"\1", s)
    s = re.sub(r"^\*+[ \t]+", "", s)
    s = re.sub(r"[ \t]+\*+$", "", s)
    return s.strip()


_CHECKLIST_LINE_RE = re.compile(
    r"(?i)^(?:[-•]|\d+[.)])?\s*\[?\s*(VERIFIED|UNVERIFIED|CONTRADICTED)\s*\]?\s*(?:[:\-–—|]\s*|\s+)(.+)$"
)
_CHECKLIST_SUFFIX_RE = re.compile(
    r"(?i)^(?:[-•]|\d+[.)])\s*(.+?)\s*(?:[:\-–—|]\s*|\s+)\[\s*(UNVERIFIED|CONTRADICTED)\s*\](.*)$"
)
_CHECKLIST_TABLE_RE = re.compile(
    r"(?i)^\|\s*([^|]+?)\s*\|\s*\[?\s*(UNVERIFIED|CONTRADICTED)\s*\]?\s*(?:\|\s*([^|]*?)\s*)?\|?$"
)
_EXPLICIT_VERDICT_LINE_RE = re.compile(
    r"(?i)^(?:[-•]|\d+[.)])?\s*VERDICT\s*[:：\-–—]\s*(APPROVE|APPROVED|VERIFIED_OK|REJECT|REJECTED|INTERCEPT)\b(.*)$"
)
_INLINE_VERDICT_RE = re.compile(
    r"(?i)\bVERDICT\s*[:：]\s*(APPROVE|APPROVED|VERIFIED_OK|REJECT|REJECTED|INTERCEPT)\b(.*)$"
)
# Standalone verdict lines: NEVER match numbered/bulleted prose (`2. APPROVED tests do not cover...`)!
_STANDALONE_VERDICT_LINE_RE = re.compile(
    r"(?i)^(APPROVE|APPROVED|VERIFIED_OK|REJECT|REJECTED|INTERCEPT)(?:[.!]?$|(?:\s*[:：—–]\s*|\s+-\s+)(.*))$"
)
_FALLBACK_REJECT_RE = re.compile(r"\b(REJECT|REJECTED|INTERCEPT)\b")
_NEGATION_BEFORE_RE = re.compile(
    r"(?i)\b(?:not|no|never|nothing|neither|no\s+need|don't|do\s+not|cannot|can't|won't|would\s+not|should\s+not|shouldn't|without)(?:\s+[A-Za-z0-9_'-]+){0,4}\s*$"
)
_APPROVE_VS_REJECT_RE = re.compile(r"(?i)\bAPPROVE[D]?\s+(?:vs\.?|or|/)\s+REJECT(?:ED)?\b")
_AFFIRM_APPROVE_RE = re.compile(r"(?i)\b(?:APPROVE|APPROVED|READY\s+TO\s+SUBMIT|ALL\s+REQUIREMENTS\s+(?:ARE\s+)?VERIFIED)\b")


def _extract_critique_excerpt(cleaned_text: str, inline_reason: str, max_chars: int = 600) -> str:
    """Extract a concise, concrete excerpt of critic findings when structured checklist lines are absent."""
    no_fences = _BASH_FENCE_RE.sub("", cleaned_text or "")
    lines: List[str] = []
    for raw_ln in no_fences.splitlines():
        ln = _clean_md_line(raw_ln)
        if not ln or ln in ("---", "===", "```"):
            continue
        if _EXPLICIT_VERDICT_LINE_RE.match(ln):
            continue
        ms = _STANDALONE_VERDICT_LINE_RE.match(ln)
        if ms and not (ms.group(2) or "").strip():
            continue
        if re.match(r"(?i)^(?:checklist|summary|verdict)\s*:?$", ln):
            continue
        lines.append(re.sub(r"\s+", " ", ln))
    joined = " | ".join(lines).strip()
    if inline_reason and inline_reason.lower() not in joined.lower():
        combined = f"{inline_reason} — {joined}" if joined else inline_reason
    else:
        combined = joined or inline_reason
    combined = re.sub(r"\s+", " ", combined).strip()
    if len(combined) > max_chars:
        combined = combined[: max_chars - 3].rstrip() + "..."
    return combined


def _try_parse_critique_json(text: str) -> Optional[Dict[str, Any]]:
    """Try extracting a structured JSON critique dict from fenced or raw text."""
    candidates: List[str] = []
    for blk in _JSON_FENCE_RE.findall(text):
        candidates.append(blk.strip())
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    else:
        first_b = stripped.find("{")
        last_b = stripped.rfind("}")
        if first_b != -1 and last_b > first_b:
            candidates.append(stripped[first_b : last_b + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and any(k in obj for k in ("verdict", "decision", "checklist")):
                return obj
        except Exception:
            continue
    return None


def _parse_spec_critique_decision(text: str) -> Tuple[bool, str, Optional[str], List[str]]:
    """Parse Spec-vs-Diff critique or legacy audit text into `(should_intercept, reason, bash_cmd, gap_items)`."""
    if not text or not text.strip():
        return False, "empty_audit", None, []
    stripped = _strip_stray_tool_calls(text)
    if not stripped:
        return False, "empty_audit", None, []

    # 1. Try structured JSON critique first
    jobj = _try_parse_critique_json(stripped)
    if isinstance(jobj, dict):
        raw_v_full = str(jobj.get("verdict") or jobj.get("decision") or "").strip()
        raw_v_head, _, raw_v_tail = raw_v_full.partition(":")
        raw_v = raw_v_head.strip().upper()
        gaps: List[str] = []
        cl = jobj.get("checklist")
        if isinstance(cl, list):
            for item in cl:
                if not isinstance(item, dict):
                    continue
                st = str(item.get("status") or "").strip().upper()
                if st not in ("UNVERIFIED", "CONTRADICTED"):
                    continue
                req_txt = str(item.get("requirement") or item.get("item") or item.get("name") or "").strip()
                det_txt = str(item.get("detail") or item.get("reason") or item.get("note") or "").strip()
                if req_txt and det_txt and det_txt.lower() != req_txt.lower():
                    desc = f"[{st}] {req_txt} — {det_txt}"
                elif req_txt or det_txt:
                    desc = f"[{st}] {req_txt or det_txt}"
                else:
                    continue
                gaps.append(re.sub(r"\s+", " ", desc)[:180])
                if len(gaps) >= 3:
                    break
        if raw_v in ("APPROVE", "APPROVED", "VERIFIED_OK", "PASS"):
            return False, "approved", None, []
        if raw_v in ("REJECT", "REJECTED", "INTERCEPT", "FAIL") or (not raw_v and gaps):
            raw_cmd = str(jobj.get("command") or jobj.get("bash_command") or "").strip()
            if not raw_cmd:
                bash_blocks = _BASH_FENCE_RE.findall(stripped)
                raw_cmd = bash_blocks[-1].strip() if bash_blocks else ""
            if raw_cmd and _SUBMIT_MARKER_RE.search(raw_cmd):
                raw_cmd = ""
            nudge = str(jobj.get("nudge") or jobj.get("reason") or raw_v_tail or "").strip()
            if not gaps and not raw_cmd and not nudge:
                return False, "reject_without_gaps", None, []
            if not gaps and nudge:
                clean_nudge = re.sub(r"\s+", " ", nudge)[:240]
                gaps = [f"[UNVERIFIED] {clean_nudge}"]
            reason = re.sub(r"\s+", " ", nudge or "; ".join(gaps) or "pre-submit verification gap")[:220]
            return True, reason, (raw_cmd or None), gaps

    # 2. Parse line-based / suffix / table checklist items (Markdown-resilient)
    gap_items: List[str] = []
    verified_count = 0
    cleaned_lines = [_clean_md_line(ln) for ln in stripped.splitlines()]
    non_verified_lines: List[str] = []
    for ln in cleaned_lines:
        if not ln:
            continue
        mc = _CHECKLIST_LINE_RE.match(ln)
        if mc:
            st = mc.group(1).upper()
            desc = re.sub(r"\s+", " ", mc.group(2)).strip().strip("`*")
            if st == "VERIFIED":
                verified_count += 1
                continue
            non_verified_lines.append(ln)
            if st in ("UNVERIFIED", "CONTRADICTED") and desc and len(gap_items) < 3:
                gap_items.append(f"[{st}] {desc[:170]}")
            continue
        non_verified_lines.append(ln)
        ms = _CHECKLIST_SUFFIX_RE.match(ln)
        if ms:
            req_part = re.sub(r"\s+", " ", ms.group(1)).strip().strip("`*")
            st = ms.group(2).upper()
            tail_part = re.sub(r"^[\s:：\-–—|]+", "", ms.group(3) or "").strip().strip("`*")
            desc = f"{req_part} — {tail_part}" if (req_part and tail_part) else (req_part or tail_part)
            if desc and len(gap_items) < 3:
                gap_items.append(f"[{st}] {desc[:170]}")
            continue
        mt = _CHECKLIST_TABLE_RE.match(ln)
        if mt:
            req_part = re.sub(r"\s+", " ", mt.group(1)).strip()
            st = mt.group(2).upper()
            det_part = re.sub(r"\s+", " ", mt.group(3) or "").strip()
            if req_part.lower() not in ("requirement", "item", "criterion", "check") and len(gap_items) < 3:
                desc = f"{req_part} — {det_part}" if det_part else req_part
                gap_items.append(f"[{st}] {desc[:170]}")

    # 3. Extract verdict from Markdown-normalized lines (prefer explicit VERDICT: lines; last match wins)
    verdict_word = ""
    verdict_tail = ""
    verdict_source = ""
    exp_matches = []
    for ln in cleaned_lines:
        if not ln:
            continue
        mv = _EXPLICIT_VERDICT_LINE_RE.match(ln)
        if mv:
            exp_matches.append((mv.group(1).upper(), (mv.group(2) or "").strip()))
    if exp_matches:
        verdict_word, verdict_tail = exp_matches[-1]
        verdict_source = "explicit"
    else:
        inline_matches = []
        for ln in cleaned_lines:
            for mi in _INLINE_VERDICT_RE.finditer(ln):
                inline_matches.append((mi.group(1).upper(), (mi.group(2) or "").strip()))
        if inline_matches:
            verdict_word, verdict_tail = inline_matches[-1]
            verdict_source = "inline"
        else:
            st_matches = []
            for ln in cleaned_lines:
                if not ln:
                    continue
                ms = _STANDALONE_VERDICT_LINE_RE.match(ln)
                if ms:
                    st_matches.append((ms.group(1).upper(), (ms.group(2) or "").strip()))
            if st_matches:
                verdict_word, verdict_tail = st_matches[-1]
                verdict_source = "standalone"

    # Never let a standalone line silently approve over non-empty [UNVERIFIED]/[CONTRADICTED] gap_items!
    if verdict_word in ("APPROVE", "APPROVED", "VERIFIED_OK"):
        if verdict_source != "standalone" or not gap_items:
            return False, "approved", None, []
        verdict_word = ""
        verdict_tail = ""

    if verdict_word not in ("REJECT", "REJECTED", "INTERCEPT"):
        if gap_items:
            verdict_word = "REJECT"
        else:
            # Scan only non-[VERIFIED] lines; skip `APPROVE vs/or REJECT` comparisons and negated phrases;
            # also skip enum/state-machine mentions when ALL checklist items are VERIFIED and prose affirms approval!
            fb_text = "\n".join(non_verified_lines)
            if verified_count > 0 and _AFFIRM_APPROVE_RE.search(fb_text):
                return False, "approved", None, []
            fb_scrubbed = _APPROVE_VS_REJECT_RE.sub(" ", fb_text)
            fb_match = None
            for m in _FALLBACK_REJECT_RE.finditer(fb_scrubbed):
                prefix = fb_scrubbed[max(0, m.start() - 48) : m.start()]
                if not _NEGATION_BEFORE_RE.search(prefix):
                    fb_match = m
            if fb_match is not None:
                verdict_word = fb_match.group(1).upper()
                line_end = fb_scrubbed.find("\n", fb_match.end())
                verdict_tail = fb_scrubbed[fb_match.end() : (line_end if line_end != -1 else len(fb_scrubbed))].strip()
            else:
                return False, "no_intercept_signal", None, []

    bash_blocks = _BASH_FENCE_RE.findall(stripped)
    cmd = bash_blocks[-1].strip() if bash_blocks else ""
    if cmd and _SUBMIT_MARKER_RE.search(cmd):
        cmd = ""

    inline_reason = re.sub(r"^[\s:：\-–—*`]+", "", verdict_tail).strip().strip("*`")
    if not inline_reason:
        cleaned_joined = "\n".join(non_verified_lines)
        reason_m = re.search(
            r"(?i)(?:VERDICT\s*[:：]\s*)?(?:REJECTED|REJECT|INTERCEPT)\s*[:：\-–—]\s*(.+)",
            cleaned_joined,
        )
        if reason_m:
            inline_reason = reason_m.group(1).strip().strip("*`")

    if gap_items:
        reason = re.sub(r"\s+", " ", inline_reason or "; ".join(gap_items))[:220]
        return True, reason, (cmd or None), gap_items

    excerpt = _extract_critique_excerpt(stripped, inline_reason, max_chars=600)
    if cmd:
        reason = re.sub(r"\s+", " ", inline_reason or excerpt or "pre-submit verification gap")[:220]
        fb_gaps = [f"[UNVERIFIED] {excerpt}"] if excerpt else []
        return True, reason, cmd, fb_gaps
    if excerpt:
        reason = re.sub(r"\s+", " ", inline_reason or excerpt)[:220]
        return True, reason, None, [f"[UNVERIFIED] {excerpt}"]
    return False, "intercept_missing_cmd", None, []


def _parse_audit_decision(text: str) -> Tuple[bool, str, Optional[str]]:
    """Parse auditor text into `(should_intercept, reason, bash_cmd_or_none)`."""
    should_intercept, reason, cmd, _ = _parse_spec_critique_decision(text)
    if should_intercept and not cmd:
        return False, "intercept_missing_cmd", None
    return should_intercept, reason, cmd


def _synthesize_spec_nudge(
    gap_items: List[str],
    audit_reason: str,
    *,
    critique_excerpt: str = "",
) -> Tuple[str, str]:
    """Build an explicit actionable rejection nudge and a shell-safe rc=1 verification feedback command."""
    header = "PRE-SUBMIT REVIEW REJECTED — Do NOT submit yet. Verify and fix these concrete gaps:"
    footer = "Action required: address the findings above and run targeted verification tests before submitting."
    items = [re.sub(r"\s+", " ", it).strip()[:600] for it in (gap_items or []) if it and it.strip()][:3]
    if not items:
        clean_reason = re.sub(r"\s+", " ", (audit_reason or "").strip())[:240]
        clean_excerpt = re.sub(r"\s+", " ", (critique_excerpt or "").strip())[:600]
        if clean_excerpt and clean_reason and clean_reason.lower() not in clean_excerpt.lower():
            fallback_item = f"{clean_reason} — {clean_excerpt}"[:600]
        else:
            fallback_item = clean_excerpt or clean_reason or "Pre-submit verification found unresolved spec/test gaps."
        items = [f"[UNVERIFIED] {fallback_item}"]
    lines = [header] + [f"{idx}. {it}" for idx, it in enumerate(items, 1)] + [footer]
    nudge_text = "\n".join(lines)
    quoted_args = " ".join(shlex.quote(ln) for ln in lines)
    safe_cmd = f"printf '%s\\n' {quoted_args} && git diff --stat; printf '%s\\n' {shlex.quote(footer)} >&2; false"
    return nudge_text, safe_cmd


def _build_intercept_completion(
    *,
    orig_submit_j: Dict[str, Any],
    req_model: str,
    tools: Any,
    output_format: str,
    audit_reason: str,
    audit_cmd: Optional[str],
    gap_items: Optional[List[str]] = None,
    critique_excerpt: str = "",
) -> Dict[str, Any]:
    """Construct a format-safe OpenAI completion for an intercepted submit turn (NEVER empty content)."""
    out = json.loads(json.dumps(orig_submit_j))
    out["model"] = req_model
    ch0 = (out.get("choices") or [{}])[0]

    nudge_text, synth_cmd = _synthesize_spec_nudge(
        gap_items or [],
        audit_reason,
        critique_excerpt=critique_excerpt,
    )
    eff_cmd = (audit_cmd or "").strip() or synth_cmd

    if output_format == "tool_calls":
        tool_name, arg_key = _detect_bash_tool_schema(tools)
        args_json = json.dumps({arg_key: eff_cmd}, ensure_ascii=False, separators=(",", ":"))
        msg = {
            "role": "assistant",
            "content": nudge_text,
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": args_json},
                }
            ],
        }
        ch0["message"] = msg
        ch0["finish_reason"] = "tool_calls"
    else:
        msg = {
            "role": "assistant",
            "content": f"{nudge_text}\n\n```bash\n{eff_cmd}\n```",
        }
        ch0["message"] = msg
        ch0["finish_reason"] = "stop"

    out["choices"] = [ch0]
    return out


def run_presubmit_audit_gate(
    *,
    winner: Dict[str, Any],
    body: Dict[str, Any],
    signals: TurnSignals,
    output_format: str,
    auth: str,
    base_model: str,
    state: RuntimeState,
    meta_out: Optional[Dict[str, Any]] = None,
    attempt_id: str = "",
) -> Tuple[Dict[str, Any], str]:
    """Tier 3 Pre-Submit Adversarial Spec-vs-Diff Critique & Audit Gate.

    Returns `(final_completion_dict, audit_status)`.
    """
    cfg = state.cfg
    if meta_out is not None:
        meta_out.setdefault("presubmit_bypass_blocked_failed_test", False)
        meta_out.setdefault("presubmit_bypass_blocked_no_prod_edit", False)
    if not cfg.presubmit_audit_enable:
        return winner["j"], "disabled"

    state.metrics.inc_map("tier_counts", "tier3", 1)
    messages = body.get("messages") or []
    fp = conversation_fingerprint(messages, attempt_id=attempt_id)
    prior_intercepts = state.intercepts.get(fp)
    eff_hard_max = (
        0
        if cfg.presubmit_max_intercepts == 0
        else max(cfg.presubmit_max_intercepts, cfg.presubmit_hard_max_intercepts)
    )
    bypass_blocked_kind = ""
    bypass_block_note = ""
    if prior_intercepts >= cfg.presubmit_max_intercepts:
        if prior_intercepts < eff_hard_max and signals.unresolved_failed_test_cmd:
            bypass_blocked_kind = "failed_test"
            state.metrics.inc("presubmit_bypass_blocked_failed_test", 1)
            if meta_out is not None:
                meta_out["presubmit_bypass_blocked_failed_test"] = True
            failed_cmd_preview = re.sub(r"\s+", " ", signals.unresolved_failed_test_cmd).strip()[:240]
            extra_no_prod = (
                "\nAlso note: ZERO edits to non-test production source files occurred since the previous rejection."
                if (signals.has_prior_intercept_in_history and signals.prod_edits_since_last_intercept == 0)
                else ""
            )
            bypass_block_note = (
                "BYPASS BLOCKED — UNRESOLVED FAILED TEST COMMAND:\n"
                f"Previously failed test command has NOT been re-run cleanly to rc=0: `{failed_cmd_preview}`.{extra_no_prod}\n"
                "Respond `VERDICT: APPROVE` ONLY if this test failure is provably a pre-existing container/environment "
                "failure verified on clean `HEAD` and unrelated to the task. Otherwise respond "
                "`VERDICT: REJECT: <concrete root-cause fix needed>` naming the exact failing test command to fix "
                "and re-run cleanly (do NOT allow narrowing/filtering or skipping the failing test)."
            )
            state.log(
                f"tier3 presubmit: BLOCKED cap_bypass ({prior_intercepts}/{cfg.presubmit_max_intercepts}, "
                f"hard_max={eff_hard_max}) due to unresolved failed test -> forcing 2B re-audit ({failed_cmd_preview[:100]})"
            )
        elif (
            prior_intercepts < eff_hard_max
            and signals.has_prior_intercept_in_history
            and signals.prod_edits_since_last_intercept == 0
        ):
            bypass_blocked_kind = "no_prod_edit"
            state.metrics.inc("presubmit_bypass_blocked_no_prod_edit", 1)
            if meta_out is not None:
                meta_out["presubmit_bypass_blocked_no_prod_edit"] = True
            bypass_block_note = (
                "BYPASS BLOCKED — ZERO PRODUCTION SOURCE EDITS SINCE PREVIOUS PRE-SUBMIT REJECTION:\n"
                "The agent attempted to resubmit without editing any non-test production source file since the "
                "last pre-submit rejection (only test/scratch/read commands ran). Verify whether the previously "
                "flagged spec requirement is genuinely satisfied (in which case respond `VERDICT: APPROVE`) OR "
                "remains unimplemented in production code (in which case respond `VERDICT: REJECT: <concrete prod fix needed>`)."
            )
            state.log(
                f"tier3 presubmit: BLOCKED cap_bypass ({prior_intercepts}/{cfg.presubmit_max_intercepts}, "
                f"hard_max={eff_hard_max}) due to 0 prod edits since last intercept -> forcing 2B re-audit"
            )
        else:
            state.metrics.inc("presubmit_cap_bypasses", 1)
            state.log(
                f"tier3 presubmit: cap reached ({prior_intercepts}/{eff_hard_max if prior_intercepts >= eff_hard_max else cfg.presubmit_max_intercepts}) -> allowing submit"
            )
            return winner["j"], f"cap_bypass:{prior_intercepts}"

    prior_spec_intercepts = state.spec_intercepts.get(fp)
    spec_limit = eff_hard_max if bypass_blocked_kind else cfg.presubmit_spec_max_intercepts
    use_spec_critique = (
        cfg.presubmit_spec_critique
        and _has_real_code_edits(messages, signals)
        and prior_spec_intercepts < spec_limit
    )

    state.metrics.inc("presubmit_audits", 1)
    if use_spec_critique:
        state.metrics.inc("presubmit_spec_critiques", 1)

    audit_prompt = _build_presubmit_audit_prompt(
        messages,
        signals,
        winner,
        spec_critique=use_spec_critique,
        bypass_block_note=bypass_block_note,
    )
    sys_prompt = _PRESUBMIT_SPEC_CRITIQUE_SYS if use_spec_critique else _PRESUBMIT_AUDIT_SYS

    # On 6000 dual-checkpoint, prefer Secondary for true cross-model review!
    prefer_sec = cfg.has_dual_checkpoint
    audit_url = cfg.secondary_backend if prefer_sec else cfg.backend
    audit_model = (
        cfg.secondary_backend_model if (prefer_sec and cfg.secondary_backend_model)
        else (cfg.backend_model or base_model)
    )
    caps = state.ensure_capabilities(audit_model)
    # Tightly cap critic max_tokens <= 16384 and reserve >=2048 answer tokens via explicit thinking_budget
    critique_max_tok = min(max(2048, cfg.presubmit_critique_max_tokens), 16384)
    critique_tb = min(cfg.adaptive_floor_presubmit, max(1024, critique_max_tok - 2048))
    if caps.has_0079:
        audit_req: Dict[str, Any] = {
            "model": audit_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": audit_prompt},
            ],
            "max_tokens": critique_max_tok,
            "temperature": 0.0,
        }
        if caps.supports_thinking_budget:
            audit_req["thinking_budget"] = critique_tb
        if _is_deep_effort_turn("presubmit", cfg):
            crit_eff = caps.resolve_effort("critique_deep")
            if crit_eff is not None:
                audit_req["reasoning_effort"] = crit_eff
            else:
                audit_req.pop("reasoning_effort", None)
            if crit_eff == "auto" and caps.supports_adaptive_min_budget:
                audit_req["adaptive_min_budget"] = critique_tb
            else:
                audit_req.pop("adaptive_min_budget", None)
                if crit_eff not in (None, "auto") and crit_eff != caps.resolve_effort("critique"):
                    state.metrics.inc("deep_effort_escalations", 1)
        else:
            crit_eff = caps.resolve_effort("critique")
            if crit_eff is not None:
                audit_req["reasoning_effort"] = crit_eff
            else:
                audit_req.pop("reasoning_effort", None)
            if crit_eff == "auto" and caps.supports_adaptive_min_budget:
                audit_req["adaptive_min_budget"] = critique_tb
            else:
                audit_req.pop("adaptive_min_budget", None)
        state.metrics.inc_map("adaptive_floor_counts", str(cfg.adaptive_floor_presubmit), 1)
    else:
        max_tok = (
            critique_max_tok
            if use_spec_critique
            else min(cfg.presubmit_audit_max_tokens, 16384)
        )
        if not caps.supports_thinking_budget:
            max_tok = min(max_tok, 8192)
        audit_req = {
            "model": audit_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": audit_prompt},
            ],
            "max_tokens": max_tok,
            "temperature": 0.0,
        }
        crit_eff = caps.resolve_effort("critique")
        if crit_eff is not None:
            audit_req["reasoning_effort"] = crit_eff
        if caps.supports_thinking_budget:
            raw_tb = cfg.adaptive_floor_presubmit if use_spec_critique else cfg.presubmit_audit_budget
            audit_req["thinking_budget"] = min(raw_tb, max(1024, max_tok - 2048))
    _apply_thinking_min_p(audit_req, cfg)

    code, j = upstream_stream_collect(audit_url, "/v1/chat/completions", audit_req, auth, state, is_secondary=prefer_sec)
    if code != 200 and prefer_sec:
        state.metrics.inc("backend_failovers", 1)
        audit_req["model"] = cfg.backend_model or base_model
        code, j = upstream_stream_collect(cfg.backend, "/v1/chat/completions", audit_req, auth, state, is_secondary=False)

    if code != 200:
        state.metrics.inc("presubmit_approvals", 1)
        if use_spec_critique:
            state.metrics.inc("presubmit_spec_approvals", 1)
        return winner["j"], "audit_error_passthrough"

    ch0 = (j.get("choices") or [{}])[0]
    txt = ((ch0.get("message") or {}).get("content") or "")
    # 1x rescue retry if critic exhausted its budget (`finish_reason == "length"`) with empty stripped content!
    if ch0.get("finish_reason") == "length" and not _strip_stray_tool_calls(txt):
        retry_audit_req = dict(audit_req)
        retry_audit_req["temperature"] = 0.2
        retry_audit_req["seed"] = (uuid.uuid4().int & 0x7FFFFFFF) or 23
        retry_audit_req.pop("adaptive_min_budget", None)
        if caps.supports_thinking_budget:
            retry_audit_req["thinking_budget"] = min(6144, max(1024, int(retry_audit_req.get("max_tokens") or 8192) - 2048))
        state.log("tier3 presubmit: critic hit finish_reason=length with empty content -> 1x retry (temp=0.2, thinking_budget=6144)")
        r_code, r_j = upstream_stream_collect(audit_url, "/v1/chat/completions", retry_audit_req, auth, state, is_secondary=prefer_sec)
        if r_code != 200 and prefer_sec:
            state.metrics.inc("backend_failovers", 1)
            retry_audit_req["model"] = cfg.backend_model or base_model
            r_code, r_j = upstream_stream_collect(cfg.backend, "/v1/chat/completions", retry_audit_req, auth, state, is_secondary=False)
        if r_code == 200:
            j = r_j
            txt = (((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    should_intercept, reason, cmd, gap_items = _parse_spec_critique_decision(txt)
    if not should_intercept or (not cmd and not gap_items):
        state.metrics.inc("presubmit_approvals", 1)
        if use_spec_critique:
            state.metrics.inc("presubmit_spec_approvals", 1)
        return winner["j"], f"approved:{reason}"

    new_count = state.intercepts.increment(fp)
    if use_spec_critique:
        state.spec_intercepts.increment(fp)
        state.metrics.inc("presubmit_spec_rejects", 1)
    state.metrics.inc("presubmit_intercepts", 1)
    if bypass_blocked_kind == "failed_test" and signals.unresolved_failed_test_cmd:
        failed_cmd_preview = re.sub(r"\s+", " ", signals.unresolved_failed_test_cmd).strip()[:220]
        test_reminder = (
            f"[CONTRADICTED] Previously failed test command has NOT been re-run cleanly to rc=0: "
            f"`{failed_cmd_preview}` — fix the production root cause and re-run this full test command "
            f"(do NOT narrow/filter or skip the failing test)."
        )
        if not any(failed_cmd_preview[:60].lower() in g.lower() for g in (gap_items or [])):
            gap_items = list(gap_items or [])[:2] + [test_reminder]
    elif bypass_blocked_kind == "no_prod_edit":
        prod_reminder = (
            "[UNVERIFIED] Zero edits to non-test production source files occurred since the previous "
            "pre-submit rejection — implement the required production fix and re-run tests before submitting."
        )
        if not any("production" in g.lower() for g in (gap_items or [])):
            gap_items = list(gap_items or [])[:2] + [prod_reminder]
    preview = (cmd or "; ".join(gap_items))[:120]
    cap_label = eff_hard_max if bypass_blocked_kind else cfg.presubmit_max_intercepts
    state.log(
        f"tier3 presubmit ({'spec_critique' if use_spec_critique else 'audit'}): "
        f"INTERCEPT #{new_count}/{cap_label} ({reason}) -> {preview}"
    )
    critique_excerpt = _extract_critique_excerpt(_strip_stray_tool_calls(txt), reason, max_chars=600)
    intercepted_j = _build_intercept_completion(
        orig_submit_j=winner["j"],
        req_model=str(body.get("model") or base_model),
        tools=body.get("tools"),
        output_format=output_format,
        audit_reason=reason,
        audit_cmd=cmd,
        gap_items=gap_items or None,
        critique_excerpt=critique_excerpt,
    )
    if bypass_blocked_kind:
        return intercepted_j, f"intercepted#{new_count}:bypass_blocked_{bypass_blocked_kind}:{reason}"
    return intercepted_j, f"intercepted#{new_count}:{reason}"


# ---------------------------------------------------------------------------
# Agentic 4-Tier Orchestrator
# ---------------------------------------------------------------------------

def _run_tier2_consensus_5090(
    *,
    req_template: Dict[str, Any],
    existing_c1: Optional[Dict[str, Any]],
    signals: TurnSignals,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
    orig_body: Optional[Dict[str, Any]] = None,
    pending_commit: Optional[PendingWatermarkCommit] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Shared-KV N=3 parallel consensus with Quorum-2 Early Cancel (5090 & single-backend 6000)."""
    cfg = state.cfg
    cands: List[Dict[str, Any]] = []
    clean_by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    if existing_c1 is not None and existing_c1.get("code") == 200:
        cands.append(existing_c1)
        if _is_quorum_eligible(existing_c1, signals, cfg):
            clean_by_key[existing_c1["key"]].append(existing_c1)

    target_n = max(2, cfg.consensus_n_5090)
    needed = max(1, target_n - len(cands))
    temps = cfg.consensus_temps or (0.6, 0.7, 0.8)
    max_workers = min(needed, cfg.consensus_max_parallel) if cfg.consensus_max_parallel > 0 else needed
    base_len = len(cands)

    q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    cg = CancelGroup() if cfg.quorum_cancel else None
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers))

    def _worker(lane_idx: int) -> None:
        if cg is not None and cg.is_set():
            q.put({"code": 499, "cancelled": True})
            return
        try:
            temp = temps[(base_len + lane_idx) % len(temps)]
            seed = (uuid.uuid4().int & 0x7FFFFFFF) or (lane_idx + 1)
            res = _query_agent_candidate(
                source_name=cfg.backend_name,
                base_url=cfg.backend,
                model_override=cfg.backend_model,
                is_secondary=False,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                cancel_group=cg,
                temperature=temp,
                seed=seed,
                attempt_id=attempt_id,
                orig_body=orig_body,
                pending_commit=pending_commit,
            )
        except Exception as e:
            res = {"code": 502, "source": cfg.backend_name, "j": {"error": {"message": f"worker error: {e}"}}}
        q.put(res)

    for idx in range(needed):
        ex.submit(_worker, idx)

    quorum_cancelled = False
    remaining = needed
    try:
        while remaining > 0:
            c = q.get()
            remaining -= 1
            if c.get("code") == 200:
                cands.append(c)
                if cfg.quorum_cancel and _is_quorum_eligible(c, signals, cfg):
                    clean_by_key[c["key"]].append(c)
                    if len(clean_by_key[c["key"]]) >= 2:
                        if remaining > 0:
                            quorum_cancelled = True
                            state.metrics.inc("quorum2_early_cancels", 1)
                            if cg is not None:
                                cg.cancel()
                        break
    finally:
        if cg is not None and quorum_cancelled:
            cg.cancel()
        ex.shutdown(wait=not quorum_cancelled, cancel_futures=True)

    return cands, quorum_cancelled


def _run_tier2_consensus_6000_dual(
    *,
    req_template: Dict[str, Any],
    existing_c1: Optional[Dict[str, Any]],
    signals: TurnSignals,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
    orig_body: Optional[Dict[str, Any]] = None,
    pending_commit: Optional[PendingWatermarkCommit] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Heterogeneous Dual-Checkpoint A+B -> fast-commit on agreement (N=2) -> A2 (N=3 Q2) -> +B2 (N=4)."""
    cfg = state.cfg
    cands: List[Dict[str, Any]] = []
    temps = cfg.consensus_temps or (0.6, 0.7, 0.8)

    # Wave 1: Primary (A) + Secondary (B) in parallel (or just B if A=existing_c1 already ran)
    if existing_c1 is not None and existing_c1.get("code") == 200:
        cands.append(existing_c1)
        c_b = _query_agent_candidate(
            source_name=cfg.secondary_backend_name,
            base_url=cfg.secondary_backend,
            model_override=cfg.secondary_backend_model,
            is_secondary=True,
            req_template=req_template,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
            temperature=temps[0],
            seed=(uuid.uuid4().int & 0x7FFFFFFF) or 2,
            attempt_id=attempt_id,
            orig_body=orig_body,
            pending_commit=pending_commit,
        )
        if c_b.get("code") == 200:
            cands.append(c_b)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(
                _query_agent_candidate,
                source_name=cfg.backend_name,
                base_url=cfg.backend,
                model_override=cfg.backend_model,
                is_secondary=False,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                temperature=temps[0],
                seed=(uuid.uuid4().int & 0x7FFFFFFF) or 1,
                attempt_id=attempt_id,
                orig_body=orig_body,
                pending_commit=pending_commit,
            )
            fb = ex.submit(
                _query_agent_candidate,
                source_name=cfg.secondary_backend_name,
                base_url=cfg.secondary_backend,
                model_override=cfg.secondary_backend_model,
                is_secondary=True,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                temperature=temps[0],
                seed=(uuid.uuid4().int & 0x7FFFFFFF) or 2,
                attempt_id=attempt_id,
                orig_body=orig_body,
                pending_commit=pending_commit,
            )
            ca, cb = fa.result(), fb.result()
            if ca.get("code") == 200:
                cands.append(ca)
            if cb.get("code") == 200:
                cands.append(cb)

    if len(cands) == 0:
        return cands, "dual_failed"

    # Check instant N=2 heterogeneous agreement (50% cheaper than N=4!)
    if (
        len(cands) == 2
        and _is_quorum_eligible(cands[0], signals, cfg)
        and _is_quorum_eligible(cands[1], signals, cfg)
        and cands[0]["key"] == cands[1]["key"]
    ):
        state.metrics.inc("dual_fast_agreements", 1)
        return cands, "dual_fast_agree_n2"

    # Disagreement (or one failed/penalized) -> Wave 2: A2 first (Quorum-2 early stop at N=3)
    state.metrics.inc("dual_escalations", 1)
    c_a2 = _query_agent_candidate(
        source_name=cfg.backend_name,
        base_url=cfg.backend,
        model_override=cfg.backend_model,
        is_secondary=False,
        req_template=req_template,
        auth=auth,
        state=state,
        output_format=output_format,
        tools_required=tools_required,
        caller_want_logprobs=caller_want_logprobs,
        temperature=temps[1 % len(temps)],
        seed=(uuid.uuid4().int & 0x7FFFFFFF) or 3,
        attempt_id=attempt_id,
        orig_body=orig_body,
        pending_commit=pending_commit,
    )
    if c_a2.get("code") == 200:
        cands.append(c_a2)

    # Check Quorum-2 after A2 (early stop -> skips B2!)
    elig_counts: Dict[str, int] = defaultdict(int)
    for c in cands:
        if _is_quorum_eligible(c, signals, cfg):
            elig_counts[c["key"]] += 1
    if any(v >= 2 for v in elig_counts.values()):
        state.metrics.inc("quorum2_early_cancels", 1)
        return cands, "dual_quorum2_n3"

    # Still split -> spawn B2 (N=4)
    c_b2 = _query_agent_candidate(
        source_name=cfg.secondary_backend_name,
        base_url=cfg.secondary_backend,
        model_override=cfg.secondary_backend_model,
        is_secondary=True,
        req_template=req_template,
        auth=auth,
        state=state,
        output_format=output_format,
        tools_required=tools_required,
        caller_want_logprobs=caller_want_logprobs,
        temperature=temps[2 % len(temps)],
        seed=(uuid.uuid4().int & 0x7FFFFFFF) or 4,
        attempt_id=attempt_id,
        orig_body=orig_body,
        pending_commit=pending_commit,
    )
    if c_b2.get("code") == 200:
        cands.append(c_b2)
    return cands, "dual_wave2_n4"


def _run_stuck_anti_repeat_escape(
    *,
    req_template: Dict[str, Any],
    signals: TurnSignals,
    output_format: str,
    tools_required: bool,
    caller_want_logprobs: bool,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
    orig_body: Optional[Dict[str, Any]] = None,
    pending_commit: Optional[PendingWatermarkCommit] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], str, str]:
    """Anti-mode loop-escape for stuck/poll/wrapup routes (NEVER runs majority-vote Quorum-2).

    Runs 1 clean KV-invariant candidate first. If it already avoids repeating the immediately preceding
    command (and avoids polling in a poll loop), commits immediately at N=1. Otherwise, when
    `anti_repeat_on_stuck=True`, samples up to `stuck_escape_n` escape candidates at non-sharpened
    temperature (respecting `consensus_max_parallel` for mac-metal) and strictly selects the first/best
    valid non-repeating candidate (anti-mode selection, reducing repeat probability from p -> p^(1+stuck_escape_n)
    instead of amplifying p -> 3p^2 - 2p^3).
    """
    cfg = state.cfg
    cands: List[Dict[str, Any]] = []

    c1 = _query_agent_candidate(
        source_name=cfg.backend_name,
        base_url=cfg.backend,
        model_override=cfg.backend_model,
        is_secondary=False,
        req_template=req_template,
        auth=auth,
        state=state,
        output_format=output_format,
        tools_required=tools_required,
        caller_want_logprobs=caller_want_logprobs,
        attempt_id=attempt_id,
        orig_body=orig_body,
        pending_commit=pending_commit,
    )
    if c1["code"] != 200 and cfg.has_dual_checkpoint and _is_transient_failure(c1["code"], c1["j"]):
        state.metrics.inc("backend_failovers", 1)
        c1 = _query_agent_candidate(
            source_name=cfg.secondary_backend_name,
            base_url=cfg.secondary_backend,
            model_override=cfg.secondary_backend_model,
            is_secondary=True,
            req_template=req_template,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
            attempt_id=attempt_id,
            orig_body=orig_body,
            pending_commit=pending_commit,
        )
    if c1["code"] != 200:
        return [], None, f"tier2:{signals.reason}:single_failed", "failed"
    cands.append(c1)

    if not cfg.anti_repeat_on_stuck:
        _apply_agent_penalties_and_weights(cands, signals, state, output_format, record_metrics=False)
        return cands, c1, f"tier2:{signals.reason}:single_no_quorum", "single_no_quorum"

    c1_clean_non_repeat = (
        c1.get("valid_action")
        and (not c1.get("syntax_error"))
        and c1.get("natural")
        and (not c1.get("panic"))
        and (not _is_stuck_repeat_candidate(c1, signals))
    )
    if c1_clean_non_repeat:
        _apply_agent_penalties_and_weights(cands, signals, state, output_format, record_metrics=False)
        return cands, c1, f"tier2:{signals.reason}:single_clean", "single_no_quorum"

    # c1 repeated the immediately preceding command (or polled/errored) -> sample non-sharpened escape draws
    escape_n = max(1, int(cfg.stuck_escape_n))
    base_temp = req_template.get("temperature")
    escape_temp = max(float(base_temp), 1.0) if base_temp is not None else 1.0
    max_workers = min(escape_n, cfg.consensus_max_parallel) if (cfg.consensus_max_parallel or 0) > 0 else escape_n

    q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    cg = CancelGroup()
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers))

    def _escape_worker(lane_idx: int) -> None:
        if cg.is_set():
            q.put({"code": 499, "cancelled": True})
            return
        try:
            seed = (uuid.uuid4().int & 0x7FFFFFFF) or (lane_idx + 17)
            use_sec = bool(cfg.has_dual_checkpoint and (lane_idx % 2 == 0))
            res = _query_agent_candidate(
                source_name=(cfg.secondary_backend_name if use_sec else cfg.backend_name),
                base_url=(cfg.secondary_backend if use_sec else cfg.backend),
                model_override=(cfg.secondary_backend_model if use_sec else cfg.backend_model),
                is_secondary=use_sec,
                req_template=req_template,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                cancel_group=cg,
                temperature=escape_temp,
                seed=seed,
                attempt_id=attempt_id,
                orig_body=orig_body,
                pending_commit=pending_commit,
            )
        except Exception as e:
            res = {"code": 502, "source": cfg.backend_name, "j": {"error": {"message": f"escape worker error: {e}"}}}
        q.put(res)

    for idx in range(escape_n):
        ex.submit(_escape_worker, idx)

    early_escaped = False
    remaining = escape_n
    try:
        while remaining > 0:
            c = q.get()
            remaining -= 1
            if c.get("code") == 200:
                cands.append(c)
                if (
                    c.get("valid_action")
                    and (not c.get("syntax_error"))
                    and c.get("natural")
                    and (not c.get("panic"))
                    and (not _is_stuck_repeat_candidate(c, signals))
                ):
                    if remaining > 0:
                        early_escaped = True
                        cg.cancel()
                    break
    finally:
        if early_escaped:
            cg.cancel()
        ex.shutdown(wait=not early_escaped, cancel_futures=True)

    _apply_agent_penalties_and_weights(cands, signals, state, output_format, record_metrics=True)

    # Strictly filter OUT candidates repeating the immediately preceding command (anti-mode selection!)
    non_repeat_valid = [
        c
        for c in cands
        if c.get("valid_action") and (not c.get("syntax_error")) and (not _is_stuck_repeat_candidate(c, signals))
    ]

    def _escape_score(c: Dict[str, Any]):
        valid = 1 if (c.get("valid_action") and not c.get("syntax_error")) else 0
        has_action = 1 if (c.get("has_tcs") or bool((c.get("cmd") or "").strip())) else 0
        non_poll = 0 if c.get("action_kind") == "poll" else 1
        clean_finish = 1 if (c.get("natural") and not c.get("panic")) else 0
        non_penalized = 0 if c.get("penalized") else 1
        conf = _r_conf(c) if _r_conf(c) is not None else -9.9
        return (valid, has_action, non_poll, clean_finish, non_penalized, c.get("weight", 0.0), conf, -c.get("rtok", 0))

    if non_repeat_valid:
        winner = max(non_repeat_valid, key=_escape_score)
        if winner is not c1:
            state.metrics.inc("stuck_anti_repeat_escapes", 1)
        return cands, winner, f"tier2:{signals.reason}:anti_repeat_escape", f"anti_repeat_escape:1/{len(cands)}"

    winner = max(cands, key=_escape_score)
    return cands, winner, f"tier2:{signals.reason}:anti_repeat_fallback", f"anti_repeat_fallback:1/{len(cands)}"


def handle_agent_request(
    body: Dict[str, Any],
    base_model: str,
    output_format: str,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
) -> Tuple[int, Dict[str, Any]]:
    """Unified 4-Tier Agentic Turn Router & Consensus Orchestrator."""
    t0 = time.time()
    cfg = state.cfg
    state.metrics.inc("agent_requests", 1)
    caller_want_logprobs = bool(body.get("logprobs"))
    messages = body.get("messages") or []
    tool_choice = body.get("tool_choice")
    tools_required = bool(body.get("tools")) and (tool_choice == "required" or isinstance(tool_choice, dict))

    signals = classify_agent_turn(messages, cfg)
    state.metrics.inc_map("tier_counts", signals.tier_name, 1)

    req_base = dict(body, model=base_model, stream=False)
    req_base.pop("stream_options", None)
    orig_req_base = dict(req_base)
    pending_commits: List[PendingWatermarkCommit] = []
    req_base, _ = maybe_compact_proactive(
        req_base, state, attempt_id=attempt_id, commit=False, pending_commits=pending_commits
    )
    pending_commit = pending_commits[-1] if pending_commits else None
    floor_val, floor_reason, is_post_error = compute_adaptive_floor(signals, signals.tier, cfg)
    req_eff = apply_kv_safe_effort(req_base, signals.tier, state, signals=signals)
    final_req_eff = req_eff
    eff_tier = signals.tier
    eff_floor_reason = floor_reason
    caps_agent = state.ensure_capabilities(str(req_base.get("model") or ""))
    base_agent_eff = caps_agent.resolve_effort("agent")
    deep_actuated = bool(
        caps_agent.has_0079
        and _is_deep_effort_turn(floor_reason, cfg)
        and req_eff.get("reasoning_effort") not in (None, "auto")
        and req_eff.get("reasoning_effort") != base_agent_eff
    )
    if caps_agent.has_0079:
        state.metrics.inc_map("adaptive_floor_counts", str(floor_val), 1)
        if deep_actuated:
            state.metrics.inc("deep_effort_escalations", 1)
        if is_post_error:
            state.metrics.inc("post_error_escalations", 1)

    cands: List[Dict[str, Any]] = []
    route_tag = f"{signals.tier_name}:{signals.reason}"

    if signals.tier in (0, 1):
        # N=1 Fast/Standard Path
        c1 = _query_agent_candidate(
            source_name=cfg.backend_name,
            base_url=cfg.backend,
            model_override=cfg.backend_model,
            is_secondary=False,
            req_template=req_eff,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
            attempt_id=attempt_id,
            orig_body=orig_req_base,
            pending_commit=pending_commit,
        )
        # Failover to secondary if primary returned 5xx/connection error in dual mode
        if c1["code"] != 200 and cfg.has_dual_checkpoint and _is_transient_failure(c1["code"], c1["j"]):
            state.metrics.inc("backend_failovers", 1)
            c1 = _query_agent_candidate(
                source_name=cfg.secondary_backend_name,
                base_url=cfg.secondary_backend,
                model_override=cfg.secondary_backend_model,
                is_secondary=True,
                req_template=req_eff,
                auth=auth,
                state=state,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                attempt_id=attempt_id,
                orig_body=orig_req_base,
                pending_commit=pending_commit,
            )
        if c1["code"] != 200:
            return c1["code"], c1["j"]
        cands.append(c1)

        if signals.tier == 0:
            # Tier 0: Suppress DeepConf/Consensus fanouts!
            bad_output = (not c1["valid_action"]) or (c1["capped"] and not c1["content"].strip() and not c1["has_tcs"])
            if bad_output:
                # 1x clean retry with elevated floor (still KV-safe!)
                state.metrics.inc("tier0_hollow_retries", 1)
                retry_req = apply_kv_safe_effort(req_base, 1, state, floor_override=cfg.adaptive_floor_edit)
                c_retry = _query_agent_candidate(
                    source_name=cfg.backend_name,
                    base_url=cfg.backend,
                    model_override=cfg.backend_model,
                    is_secondary=False,
                    req_template=retry_req,
                    auth=auth,
                    state=state,
                    output_format=output_format,
                    tools_required=tools_required,
                    caller_want_logprobs=caller_want_logprobs,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or 9,
                    attempt_id=attempt_id,
                )
                if c_retry["code"] == 200:
                    cands.append(c_retry)
                route_tag = "tier0_clean_retry"
            else:
                if cfg.tier0_suppress_deepconf and (c1["uncertain"] or c1["rtok"] >= cfg.tier1_escalate_rtok):
                    state.metrics.inc("tier0_deepconf_suppressed", 1)
                    route_tag = "tier0_deepconf_suppressed"
                else:
                    route_tag = "tier0_fast_path"
        else:
            # Tier 1: Post-hoc escalation ONLY on severe low-confidence / empty / invalid / deep-think
            esc_reason = None
            if not c1["valid_action"]:
                esc_reason = "tier1_invalid_action"
            elif c1["capped"] or c1["panic"]:
                esc_reason = "tier1_capped_or_panic"
            elif c1["uncertain"]:
                esc_reason = "tier1_low_confidence"
            elif c1["rtok"] >= cfg.tier1_escalate_rtok:
                esc_reason = "tier1_deep_think"

            if esc_reason is not None:
                state.metrics.inc_map("escalations_by_reason", esc_reason, 1)
                crit_req = apply_kv_safe_effort(req_base, 2, state, signals=signals)
                _, crit_floor_reason, _ = compute_adaptive_floor(signals, 2, cfg)
                final_req_eff = crit_req
                eff_tier = 2
                eff_floor_reason = crit_floor_reason
                crit_deep = bool(
                    caps_agent.has_0079
                    and _is_deep_effort_turn(crit_floor_reason, cfg)
                    and crit_req.get("reasoning_effort") not in (None, "auto")
                    and crit_req.get("reasoning_effort") != base_agent_eff
                )
                if crit_deep and not deep_actuated:
                    deep_actuated = True
                    state.metrics.inc("deep_effort_escalations", 1)
                if cfg.has_dual_checkpoint:
                    cands, dtag = _run_tier2_consensus_6000_dual(
                        req_template=crit_req,
                        existing_c1=c1,
                        signals=signals,
                        output_format=output_format,
                        tools_required=tools_required,
                        caller_want_logprobs=caller_want_logprobs,
                        auth=auth,
                        state=state,
                        attempt_id=attempt_id,
                        orig_body=orig_req_base,
                        pending_commit=pending_commit,
                    )
                    route_tag = f"tier1_escalated:{esc_reason}:{dtag}"
                else:
                    cands, qcancel = _run_tier2_consensus_5090(
                        req_template=crit_req,
                        existing_c1=c1,
                        signals=signals,
                        output_format=output_format,
                        tools_required=tools_required,
                        caller_want_logprobs=caller_want_logprobs,
                        auth=auth,
                        state=state,
                        attempt_id=attempt_id,
                        orig_body=orig_req_base,
                        pending_commit=pending_commit,
                    )
                    route_tag = f"tier1_escalated:{esc_reason}:{'q2' if qcancel else 'n3'}"
            else:
                route_tag = "tier1_fast_path"
    else:
        # Tier 2: Anti-loop escape on stuck/poll/wrapup (NEVER Quorum-2 mode amplification!),
        # proactive consensus ONLY on hard-failure routes (post_edit_failure / consecutive_failures)
        # or when `DISABLE_STUCK_QUORUM=0` is explicitly opted in.
        state.metrics.inc_map("escalations_by_reason", f"tier2_{signals.reason}", 1)
        if cfg.disable_stuck_quorum and signals.reason in _NO_QUORUM_TIER2_REASONS:
            state.metrics.inc("stuck_quorum_bypassed", 1)
            cands, preselected_winner, route_tag, preselected_vote_tag = _run_stuck_anti_repeat_escape(
                req_template=req_eff,
                signals=signals,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                auth=auth,
                state=state,
                attempt_id=attempt_id,
                orig_body=orig_req_base,
                pending_commit=pending_commit,
            )
            if not cands or preselected_winner is None:
                return 502, {"error": {"message": "dunno proxy: stuck anti-repeat escape candidate failed"}}
        elif cfg.has_dual_checkpoint:
            preselected_winner = None
            preselected_vote_tag = ""
            cands, dtag = _run_tier2_consensus_6000_dual(
                req_template=req_eff,
                existing_c1=None,
                signals=signals,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                auth=auth,
                state=state,
                attempt_id=attempt_id,
                orig_body=orig_req_base,
                pending_commit=pending_commit,
            )
            route_tag = f"tier2:{signals.reason}:{dtag}"
        else:
            preselected_winner = None
            preselected_vote_tag = ""
            cands, qcancel = _run_tier2_consensus_5090(
                req_template=req_eff,
                existing_c1=None,
                signals=signals,
                output_format=output_format,
                tools_required=tools_required,
                caller_want_logprobs=caller_want_logprobs,
                auth=auth,
                state=state,
                attempt_id=attempt_id,
                orig_body=orig_req_base,
                pending_commit=pending_commit,
            )
            route_tag = f"tier2:{signals.reason}:{'q2' if qcancel else 'n3'}"

    if not cands:
        return 502, {"error": {"message": "dunno proxy: all agent consensus candidates failed"}}

    if signals.tier == 2 and cfg.disable_stuck_quorum and signals.reason in _NO_QUORUM_TIER2_REASONS:
        winner = preselected_winner
        vote_tag = preselected_vote_tag
    elif len(cands) == 1:
        _apply_agent_penalties_and_weights(cands, signals, state, output_format, record_metrics=False)
        winner = cands[0]
        vote_tag = "single"
    else:
        winner, vote_tag = _select_agent_winner(
            cands,
            signals,
            messages,
            auth,
            base_model,
            state,
            output_format,
            allow_arbiter=(cfg.allow_arbiter and signals.tier >= 1),
        )

    # Active Poll-Loop Breaker (Anti-sleep starvation):
    # If >=2 sleep/poll turns occurred in the last 8 assistant turns AND the winning candidate is STILL
    # a pure sleep/poll command, run max 1x fast low-latency constrained non-poll retry (100% model-authored).
    if (
        cfg.poll_loop_breaker
        and signals.recent_poll_turns >= 2
        and winner.get("action_kind") == "poll"
    ):
        pb_req = apply_kv_safe_effort(req_base, 0, state)
        pb_mt = int(pb_req.get("max_tokens") or 0)
        pb_tb = cfg.poll_breaker_budget
        if pb_mt > 0 and pb_tb >= pb_mt:
            pb_tb = max(256, pb_mt - 512)
        if state.caps.supports_thinking_budget:
            pb_req["thinking_budget"] = pb_tb
        else:
            pb_req.pop("thinking_budget", None)
            pb_req["max_tokens"] = min(pb_mt, 2048) if pb_mt > 0 else 2048
        pb_msgs = list(pb_req.get("messages") or [])
        pb_msgs.append({"role": "user", "content": _POLL_BREAKER_MSG})
        pb_req["messages"] = pb_msgs
        state.log(
            f"poll-loop-breaker: recent_poll_turns={signals.recent_poll_turns} -> "
            f"running 1x constrained non-poll retry ({'thinking_budget=' + str(pb_tb) if state.caps.supports_thinking_budget else 'max_tokens=' + str(pb_req.get('max_tokens'))})"
        )
        c_pb = _query_agent_candidate(
            source_name=cfg.backend_name,
            base_url=cfg.backend,
            model_override=cfg.backend_model,
            is_secondary=False,
            req_template=pb_req,
            auth=auth,
            state=state,
            output_format=output_format,
            tools_required=tools_required,
            caller_want_logprobs=caller_want_logprobs,
            seed=(uuid.uuid4().int & 0x7FFFFFFF) or 77,
            attempt_id=attempt_id,
        )
        if c_pb.get("code") == 200:
            cands.append(c_pb)
            if c_pb.get("valid_action") and c_pb.get("action_kind") != "poll":
                winner = c_pb
                vote_tag = f"{vote_tag}+poll_breaker"
                state.metrics.inc("poll_loop_breaks", 1)

    state.metrics.inc_map("winner_sources", str(winner.get("source") or cfg.backend_name), 1)

    # Tier 3: Pre-Submit Adversarial Audit Gate (runs whenever selected candidate proposes submission!)
    audit_status = "none"
    audit_meta: Dict[str, Any] = {
        "presubmit_bypass_blocked_failed_test": False,
        "presubmit_bypass_blocked_no_prod_edit": False,
    }
    final_j = winner["j"]
    if winner.get("is_submit"):
        final_j, audit_status = run_presubmit_audit_gate(
            winner=winner,
            body=body,
            signals=signals,
            output_format=output_format,
            auth=auth,
            base_model=base_model,
            state=state,
            meta_out=audit_meta,
            attempt_id=attempt_id,
        )

    out = json.loads(json.dumps(final_j))
    out["model"] = body.get("model", base_model)
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)

    sum_ptok = sum(c.get("ptok", 0) for c in cands)
    sum_ctok = sum(c.get("ctok", 0) for c in cands)
    sum_cached = sum(c.get("cached_tokens", 0) for c in cands)
    sum_rtok = sum(c.get("rtok", 0) for c in cands)
    state.metrics.add_usage(sum_ptok, sum_cached, sum_ctok, sum_rtok)
    if winner.get("rtok", 0) == 0:
        state.metrics.inc("zero_reasoning_turns", 1)

    out["usage"] = {
        "prompt_tokens": sum_ptok,
        "completion_tokens": sum_ctok,
        "total_tokens": sum_ptok + sum_ctok,
        "prompt_tokens_details": {"cached_tokens": sum_cached},
        "completion_tokens_details": {"reasoning_tokens": sum_rtok},
    }
    out["dunno_meta"] = {
        "version": PROXY_SHORT_VERSION,
        "profile": cfg.profile,
        "model_profile": state.caps.model_profile,
        "engine_has_0079": state.engine_has_0079(),
        "tier": eff_tier,
        "reasoning_effort": final_req_eff.get("reasoning_effort"),
        "deep_effort_actuated": deep_actuated,
        "adaptive_min_budget": final_req_eff.get("adaptive_min_budget") if caps_agent.has_0079 else None,
        "adaptive_floor_reason": eff_floor_reason if caps_agent.has_0079 else None,
        "route": route_tag,
        "vote": vote_tag,
        "audit": audit_status,
        "presubmit_bypass_blocked_failed_test": bool(audit_meta.get("presubmit_bypass_blocked_failed_test", False)),
        "presubmit_bypass_blocked_no_prod_edit": bool(audit_meta.get("presubmit_bypass_blocked_no_prod_edit", False)),
        "n_samples": len(cands),
        "winner_source": winner.get("source"),
        "wall_s": round(time.time() - t0, 3),
    }
    return 200, out


# ---------------------------------------------------------------------------
# Non-Tool / General Chat & Reasoning Mode (Dual-Gated v2 + Auto + run_python)
# ---------------------------------------------------------------------------

def _auto_print_last_expr(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1]
    if isinstance(last.value, ast.Call) and isinstance(last.value.func, ast.Name) and last.value.func.id == "print":
        return code
    lines = code.splitlines()
    start = last.lineno - 1
    end = getattr(last, "end_lineno", last.lineno)
    expr_src = "\n".join(lines[start:end])
    if expr_src.strip():
        wrapped = f"__ink_res = ({expr_src.strip()})\nif __ink_res is not None:\n    print(repr(__ink_res))"
        return "\n".join(lines[:start] + [wrapped] + lines[end:])
    return code


def exec_python_sandbox(code: str, timeout_s: int = 15) -> Tuple[bool, str]:
    """Isolated Python 3 execution for non-tool run_python verification."""
    def _limits() -> None:
        cpu = max(3, timeout_s - 1)
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_AS, (2048 * 1024 * 1024, 2048 * 1024 * 1024))
        except Exception:
            pass

    wrapped = _auto_print_last_expr(code)
    with tempfile.TemporaryDirectory(prefix="ink_py_") as tmp:
        script = Path(tmp) / "script.py"
        script.write_text(wrapped, encoding="utf-8")
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": tmp,
            "TMPDIR": tmp,
            "PYTHONHASHSEED": "0",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limits,
            )
            ok = proc.returncode == 0
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
            if not out.strip():
                out = f"(no output, exit_code={proc.returncode})"
            elif proc.returncode != 0:
                out += f"\n(exit_code={proc.returncode})"
        except subprocess.TimeoutExpired:
            ok, out = False, f"TIMEOUT after {timeout_s}s"
        except Exception as e:
            ok, out = False, f"SANDBOX_ERROR: {type(e).__name__}: {e}"
    if len(out) > 4000:
        out = out[:3600] + "\n...[truncated]...\n" + out[-350:]
    return ok, out


def _inject_py_system(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = json.loads(json.dumps(messages or []))
    for m in out:
        if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str):
            m["content"] = m["content"] + _PY_TOOL_ADDENDUM
            return out
    out.insert(0, {"role": "system", "content": _PY_TOOL_ADDENDUM.strip()})
    return out


def _query_nontool_candidate(
    *,
    source_name: str,
    base_url: str,
    model_override: str,
    is_secondary: bool,
    req_template: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    caller_want_logprobs: bool,
    use_py: bool = False,
    cancel_group: Optional[CancelGroup] = None,
    seed: Optional[int] = None,
    attempt_id: str = "",
    orig_body: Optional[Dict[str, Any]] = None,
    pending_commit: Optional[PendingWatermarkCommit] = None,
) -> Dict[str, Any]:
    msgs = _inject_py_system(req_template.get("messages") or []) if use_py else json.loads(json.dumps(req_template.get("messages") or []))
    max_turns = state.cfg.nontool_py_max_turns if use_py else 1
    tot_ptok = 0
    tot_ctok = 0
    tot_cached = 0
    tot_rtok = 0
    n_tools = 0
    n_tools_ok = 0
    last_j: Dict[str, Any] = {}
    last_ch: Dict[str, Any] = {}
    last_cont = ""
    last_reas = ""
    last_fin = None

    for turn in range(1, max_turns + 1):
        r = dict(req_template)
        if model_override:
            r["model"] = model_override
        r["messages"] = msgs
        if seed is not None:
            r["seed"] = int(seed) + turn - 1
        elif r.get("seed") is not None and turn > 1:
            r["seed"] = int(r["seed"]) + turn - 1
        if use_py:
            r["tools"] = _PY_TOOLS
            if turn == max_turns:
                r["tool_choice"] = "none"
                msgs.append({
                    "role": "user",
                    "content": "No more tool calls remain. Output ONLY your clean final answer now.",
                })
                r["messages"] = msgs
        else:
            r.pop("tools", None)
        if state.caps.supports_logprobs or caller_want_logprobs:
            r["logprobs"] = True
        else:
            r.pop("logprobs", None)

        turn_orig = orig_body if turn == 1 else None
        turn_pending = pending_commit if turn == 1 else None
        code, j = upstream_stream_collect(
            base_url,
            "/v1/chat/completions",
            r,
            auth,
            state,
            is_secondary=is_secondary,
            cancel_group=cancel_group,
            attempt_id=attempt_id,
            _orig_body=turn_orig,
            _pending_commit=turn_pending,
        )
        if code in (400, 422) and r.get("logprobs") and "logprob" in str(j).lower() and not caller_want_logprobs:
            state.mark_logprobs_unsupported()
            r.pop("logprobs", None)
            code, j = upstream_stream_collect(
                base_url,
                "/v1/chat/completions",
                r,
                auth,
                state,
                is_secondary=is_secondary,
                cancel_group=cancel_group,
                attempt_id=attempt_id,
                _orig_body=turn_orig,
                _pending_commit=turn_pending,
            )
        if code != 200:
            return {"code": code, "j": j, "source": source_name, "is_secondary": is_secondary}

        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = j.get("usage") or {}
        step_ctok = int(u.get("completion_tokens") or 0)
        step_reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tot_ptok += int(u.get("prompt_tokens") or 0)
        tot_ctok += step_ctok
        tot_cached += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        tot_rtok += _extract_reasoning_tokens(u, step_reas, step_ctok)
        last_j = j
        last_ch = ch
        last_cont = msg.get("content") or ""
        last_reas = msg.get("reasoning_content") or msg.get("reasoning") or ""
        last_fin = ch.get("finish_reason")
        tcs = msg.get("tool_calls") or []

        if use_py and tcs and turn < max_turns:
            asst_msg: Dict[str, Any] = {"role": "assistant", "tool_calls": tcs}
            if last_cont:
                asst_msg["content"] = last_cont
            if last_reas:
                asst_msg["reasoning_content"] = last_reas
            msgs.append(asst_msg)
            for idx, tc in enumerate(tcs):
                n_tools += 1
                tc_id = tc.get("id") or f"call_{turn}_{idx}"
                fn = tc.get("function") or {}
                if fn.get("name") == "run_python":
                    parsed, _ = repair_tool_call_json(fn.get("arguments"))
                    py_code = parsed.get("code", "") if isinstance(parsed, dict) else ""
                    if isinstance(py_code, str) and py_code.strip():
                        ok_py, tool_out = exec_python_sandbox(py_code, timeout_s=state.cfg.nontool_py_timeout_s)
                    else:
                        ok_py, tool_out = False, "ERROR: empty code"
                else:
                    ok_py, tool_out = False, f"ERROR: unknown tool {fn.get('name')!r}"
                if ok_py:
                    n_tools_ok += 1
                msgs.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out})
            continue
        break

    dc = extract_deepconf_stats(last_ch)
    syntax_ok, syntax_err = check_python_code_syntax(last_cont) if last_cont else (True, None)
    has_content = bool(last_cont.strip())
    natural = (last_fin == "stop") and has_content
    finished_valid = has_content and (last_fin != "length") and syntax_ok
    hedging = bool(has_content and _HEDGING_RE.search(last_cont))
    return {
        "code": 200,
        "source": source_name,
        "is_secondary": is_secondary,
        "j": last_j,
        "content": last_cont,
        "reasoning": last_reas,
        "fin": last_fin,
        "ptok": tot_ptok,
        "ctok": tot_ctok,
        "cached_tokens": tot_cached,
        "rtok": tot_rtok,
        "key": extract_vote_key(last_cont),
        "r_mean": dc["r_mean"],
        "r_tail512": dc["r_tail512"],
        "tail20": dc["tail20"],
        "p_ans": dc["p_ans"],
        "syntax_error": not syntax_ok,
        "syntax_err": syntax_err,
        "hedging": hedging,
        "natural": natural,
        "finished_valid": finished_valid,
        "py_verified": bool(use_py and n_tools_ok >= 1 and natural),
        "n_tools": n_tools,
        "weight": 0.0,
    }


def _nontool_needs_escalation(c: Dict[str, Any], state: RuntimeState, is_low_probe: bool = False) -> List[str]:
    cfg = state.cfg
    reasons: List[str] = []
    if c.get("fin") == "length":
        reasons.append("truncated_length")
    if not (c.get("content") or "").strip():
        reasons.append("empty_content")
    if c.get("syntax_error"):
        reasons.append("python_syntax_error")
    if c.get("hedging"):
        reasons.append("hedging")
    conf_thr = cfg.nontool_low_conf_thr if is_low_probe else cfg.dc_mean_thr
    if c.get("r_mean") is not None and c["r_mean"] < conf_thr:
        reasons.append("low_confidence")
    elif c.get("r_tail512") is not None and c["r_tail512"] < cfg.dc_tail_thr:
        reasons.append("low_tail_confidence")
    if c.get("rtok", 0) >= cfg.nontool_fast_rtok:
        reasons.append("high_reasoning_tokens")
    return reasons


def _select_nontool_winner(cands: List[Dict[str, Any]], state: RuntimeState) -> Tuple[Dict[str, Any], str]:
    cfg = state.cfg
    valid_pool = [c for c in cands if c.get("finished_valid")]
    pool = valid_pool if valid_pool else [c for c in cands if (c.get("content") or "").strip()]
    if not pool:
        pool = cands

    clean_confs = [_r_conf(c) for c in pool if _r_conf(c) is not None]
    max_rc = max(clean_confs) if clean_confs else None
    for c in cands:
        if not c.get("finished_valid"):
            c["weight"] = 0.001
            continue
        rc = _r_conf(c)
        dc_w = max(0.05, math.exp(cfg.dc_beta * (rc - max_rc))) if (rc is not None and max_rc is not None) else 1.0
        py_mult = 1.35 if c.get("py_verified") else 1.0
        c["weight"] = round(dc_w * py_mult, 4)

    by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in pool:
        if c.get("key") is not None:
            by_key[c["key"]].append(c)

    quorums = [grp for grp in by_key.values() if len(grp) >= 2]
    if quorums:
        quorums.sort(
            key=lambda g: (len(g), sum(c["weight"] for c in g), max((_r_conf(c) for c in g if _r_conf(c) is not None), default=-9.9)),
            reverse=True,
        )
        grp = quorums[0]
        best = max(grp, key=lambda c: (1 if c.get("py_verified") else 0, c["weight"], _r_conf(c) if _r_conf(c) is not None else -9.9))
        return best, f"quorum:{len(grp)}/{len(cands)}"

    def _rk(c: Dict[str, Any]):
        rc = _r_conf(c)
        return (
            1 if c.get("finished_valid") else 0,
            1 if c.get("py_verified") else 0,
            c["weight"],
            rc if rc is not None else -9.9,
            -c.get("ctok", 0),
        )

    best = max(pool, key=_rk)
    # Primary stability tie-break within PRIMARY_TIE_MARGIN
    if cfg.primary_tie_margin > 0 and best.get("is_secondary"):
        prim_pool = [c for c in pool if not c.get("is_secondary") and c.get("finished_valid")]
        if prim_pool:
            best_p = max(prim_pool, key=_rk)
            b_rc, p_rc = _r_conf(best), _r_conf(best_p)
            if b_rc is not None and p_rc is not None and (b_rc - p_rc) <= cfg.primary_tie_margin:
                return best_p, "primary_tiebreak"
    return best, "deepconf_best"


def handle_nontool_request(
    body: Dict[str, Any],
    base_model: str,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
) -> Tuple[int, Dict[str, Any]]:
    """Non-Tool / General Chat & Reasoning Handler (auto effort + Dual-Gated v2 + run_python escape hatch)."""
    t0 = time.time()
    cfg = state.cfg
    state.metrics.inc("nontool_requests", 1)
    caller_want_logprobs = bool(body.get("logprobs"))

    req_base = dict(body, model=base_model, stream=False)
    req_base.pop("stream_options", None)
    orig_req_base = dict(req_base)
    pending_commits: List[PendingWatermarkCommit] = []
    req_base, _ = maybe_compact_proactive(
        req_base, state, attempt_id=attempt_id, commit=False, pending_commits=pending_commits
    )
    pending_commit = pending_commits[-1] if pending_commits else None

    raw_chars = len(text_of(req_base.get("messages") or []))
    is_longctx = raw_chars >= cfg.nontool_longctx_chars
    use_py = cfg.nontool_py_tool and (not is_longctx)

    # Set initial effort from backend capability profile
    caps = state.ensure_capabilities(base_model)
    req_fast = dict(req_base)
    _apply_thinking_min_p(req_fast, cfg)
    caller_eff = str(req_base.get("reasoning_effort") or "").strip().lower()
    is_auto_mode = (caller_eff in AUTO_EFFORTS) or (not caller_eff and cfg.default_auto_effort) or str(body.get("model") or "").endswith(_AUTO_SUFFIX)
    is_low_probe = False
    if is_auto_mode:
        fast_eff = caps.resolve_effort("nontool_fast")
        if fast_eff is not None:
            req_fast["reasoning_effort"] = fast_eff
            is_low_probe = fast_eff in ("low", "minimal")
        else:
            req_fast.pop("reasoning_effort", None)
    elif caller_eff:
        resolved_caller = caps.resolve_effort("nontool_fast", requested=caller_eff)
        if resolved_caller is not None:
            req_fast["reasoning_effort"] = resolved_caller
        else:
            req_fast.pop("reasoning_effort", None)

    # Prevent premature 0079 tier-0 (~1024-tok) early landing on long-context non-tool prompts
    # strictly guarded by capability profile + resolved_effort == "auto" (NEVER leaks to qwen4/generic/non-auto!)
    longctx_floor_applied: Optional[int] = None
    can_apply_amb = bool(caps.has_0079 and caps.supports_adaptive_min_budget)
    if (
        is_longctx
        and cfg.nontool_longctx_min_budget > 0
        and can_apply_amb
        and req_fast.get("reasoning_effort") == "auto"
    ):
        existing_floor = int(req_fast.get("adaptive_min_budget") or 0)
        longctx_floor_applied = max(cfg.nontool_longctx_min_budget, existing_floor)
        req_fast["adaptive_min_budget"] = longctx_floor_applied
        state.metrics.inc_map("adaptive_floor_counts", str(longctx_floor_applied), 1)
    elif (not can_apply_amb) or (req_fast.get("reasoning_effort") != "auto"):
        req_fast.pop("adaptive_min_budget", None)

    c1 = _query_nontool_candidate(
        source_name=cfg.backend_name,
        base_url=cfg.backend,
        model_override=cfg.backend_model,
        is_secondary=False,
        req_template=req_fast,
        auth=auth,
        state=state,
        caller_want_logprobs=caller_want_logprobs,
        use_py=use_py,
        attempt_id=attempt_id,
        orig_body=orig_req_base,
        pending_commit=pending_commit,
    )
    if c1["code"] != 200 and cfg.has_dual_checkpoint and _is_transient_failure(c1["code"], c1["j"]):
        state.metrics.inc("backend_failovers", 1)
        c1 = _query_nontool_candidate(
            source_name=cfg.secondary_backend_name,
            base_url=cfg.secondary_backend,
            model_override=cfg.secondary_backend_model,
            is_secondary=True,
            req_template=req_fast,
            auth=auth,
            state=state,
            caller_want_logprobs=caller_want_logprobs,
            use_py=use_py,
            attempt_id=attempt_id,
            orig_body=orig_req_base,
            pending_commit=pending_commit,
        )
    if c1["code"] != 200:
        return c1["code"], c1["j"]

    cands: List[Dict[str, Any]] = [c1]
    esc_reasons = _nontool_needs_escalation(c1, state, is_low_probe=is_low_probe)
    mode_tag = "nontool_fast_path"

    if not esc_reasons:
        state.metrics.inc("nontool_fast_hits", 1)
    else:
        state.metrics.inc("nontool_escalations", 1)
        for r in esc_reasons:
            state.metrics.inc_map("escalations_by_reason", f"nontool_{r}", 1)

        req_esc = dict(req_base)
        _apply_thinking_min_p(req_esc, cfg)
        esc_req_hint = None if (is_auto_mode or is_low_probe or not caller_eff) else caller_eff
        esc_eff = caps.resolve_effort("nontool_esc", requested=esc_req_hint)
        if esc_eff is not None:
            req_esc["reasoning_effort"] = esc_eff
        else:
            req_esc.pop("reasoning_effort", None)
        if (
            is_longctx
            and cfg.nontool_longctx_min_budget > 0
            and can_apply_amb
            and req_esc.get("reasoning_effort") == "auto"
        ):
            existing_esc_floor = int(req_esc.get("adaptive_min_budget") or 0)
            req_esc["adaptive_min_budget"] = max(cfg.nontool_longctx_min_budget, existing_esc_floor)
        elif (not can_apply_amb) or (req_esc.get("reasoning_effort") != "auto"):
            req_esc.pop("adaptive_min_budget", None)

        if cfg.has_dual_checkpoint and cfg.nontool_dual_gated:
            # Dual-Gated v2: fire Secondary (B) + Primary tie-breaker (A2) in parallel with Quorum-2 cancel
            q: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue()
            cg_a2 = CancelGroup() if cfg.quorum_cancel else None
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)

            def _wb() -> None:
                res = _query_nontool_candidate(
                    source_name=cfg.secondary_backend_name,
                    base_url=cfg.secondary_backend,
                    model_override=cfg.secondary_backend_model,
                    is_secondary=True,
                    req_template=req_esc,
                    auth=auth,
                    state=state,
                    caller_want_logprobs=caller_want_logprobs,
                    use_py=use_py,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or 2,
                    attempt_id=attempt_id,
                )
                q.put(("B", res))

            def _wa2() -> None:
                res = _query_nontool_candidate(
                    source_name=cfg.backend_name,
                    base_url=cfg.backend,
                    model_override=cfg.backend_model,
                    is_secondary=False,
                    req_template=req_esc,
                    auth=auth,
                    state=state,
                    caller_want_logprobs=caller_want_logprobs,
                    use_py=use_py,
                    cancel_group=cg_a2,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or 3,
                    attempt_id=attempt_id,
                )
                q.put(("A2", res))

            ex.submit(_wb)
            ex.submit(_wa2)
            qcancel = False
            rem = 2
            try:
                while rem > 0:
                    tag, res = q.get()
                    rem -= 1
                    if res.get("code") == 200:
                        cands.append(res)
                        if (
                            tag == "B"
                            and rem > 0
                            and c1.get("finished_valid")
                            and res.get("finished_valid")
                            and c1.get("key") is not None
                            and c1["key"] == res.get("key")
                        ):
                            if cg_a2 is not None:
                                cg_a2.cancel()
                                qcancel = True
                                state.metrics.inc("quorum2_early_cancels", 1)
                            break
            finally:
                if cg_a2 is not None and qcancel:
                    cg_a2.cancel()
                ex.shutdown(wait=not qcancel, cancel_futures=True)
            mode_tag = "nontool_dual_gated_qcancel" if qcancel else "nontool_dual_gated_esc"
        else:
            # 5090 / single-backend / mac-metal: escalate with N-1 samples (serial when NONTOOL_PARALLEL_ESCALATE=0)
            extra = max(1, cfg.nontool_consensus_n - 1)
            q2: "queue.Queue[Dict[str, Any]]" = queue.Queue()
            cg = CancelGroup() if cfg.quorum_cancel else None
            nt_workers = extra if cfg.nontool_parallel_escalate else 1
            ex2 = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, nt_workers))

            def _w(lane: int) -> None:
                if cg is not None and cg.is_set():
                    q2.put({"code": 499, "cancelled": True})
                    return
                res = _query_nontool_candidate(
                    source_name=cfg.backend_name,
                    base_url=cfg.backend,
                    model_override=cfg.backend_model,
                    is_secondary=False,
                    req_template=req_esc,
                    auth=auth,
                    state=state,
                    caller_want_logprobs=caller_want_logprobs,
                    use_py=use_py,
                    cancel_group=cg,
                    seed=(uuid.uuid4().int & 0x7FFFFFFF) or (lane + 10),
                    attempt_id=attempt_id,
                )
                q2.put(res)

            for i in range(extra):
                ex2.submit(_w, i)
            seen_keys: Dict[str, int] = defaultdict(int)
            if c1.get("finished_valid") and c1.get("key") is not None:
                seen_keys[c1["key"]] += 1
            qcancel = False
            rem = extra
            try:
                while rem > 0:
                    res = q2.get()
                    rem -= 1
                    if res.get("code") == 200:
                        cands.append(res)
                        if res.get("finished_valid") and res.get("key") is not None:
                            seen_keys[res["key"]] += 1
                            if seen_keys[res["key"]] >= 2 and rem > 0 and cg is not None:
                                cg.cancel()
                                qcancel = True
                                state.metrics.inc("quorum2_early_cancels", 1)
                                break
            finally:
                if cg is not None and qcancel:
                    cg.cancel()
                ex2.shutdown(wait=not qcancel, cancel_futures=True)
            mode_tag = "nontool_5090_qcancel" if qcancel else "nontool_5090_esc"

    # v5.7 Closed-Book Empty-Py Escape Hatch: if run_python was enabled and ALL samples returned empty/truncated
    usable = [c for c in cands if (c.get("content") or "").strip()]
    if use_py and not usable:
        state.metrics.inc("py_escape_hatches", 1)
        state.log("nontool: all run_python candidates truncated/empty -> firing closed-book escape hatch")
        req_cb = dict(req_base)
        _apply_thinking_min_p(req_cb, cfg)
        cb_eff = caps.resolve_effort("nontool_esc")
        if cb_eff is not None:
            req_cb["reasoning_effort"] = cb_eff
        else:
            req_cb.pop("reasoning_effort", None)
        esc_c = _query_nontool_candidate(
            source_name=cfg.backend_name,
            base_url=cfg.backend,
            model_override=cfg.backend_model,
            is_secondary=False,
            req_template=req_cb,
            auth=auth,
            state=state,
            caller_want_logprobs=caller_want_logprobs,
            use_py=False,
            seed=(uuid.uuid4().int & 0x7FFFFFFF) or 99,
            attempt_id=attempt_id,
        )
        if esc_c.get("code") == 200:
            cands.append(esc_c)
            mode_tag = "nontool_py_empty_escape_hatch"

    winner, vote_tag = _select_nontool_winner(cands, state)
    state.metrics.inc_map("winner_sources", str(winner.get("source") or cfg.backend_name), 1)

    out = json.loads(json.dumps(winner["j"]))
    out["model"] = body.get("model", base_model)
    if not caller_want_logprobs:
        for ch in out.get("choices") or []:
            if isinstance(ch, dict):
                ch.pop("logprobs", None)

    sum_ptok = sum(c.get("ptok", 0) for c in cands)
    sum_ctok = sum(c.get("ctok", 0) for c in cands)
    sum_cached = sum(c.get("cached_tokens", 0) for c in cands)
    sum_rtok = sum(c.get("rtok", 0) for c in cands)
    state.metrics.add_usage(sum_ptok, sum_cached, sum_ctok, sum_rtok)
    if winner.get("rtok", 0) == 0:
        state.metrics.inc("zero_reasoning_turns", 1)

    out["usage"] = {
        "prompt_tokens": sum_ptok,
        "completion_tokens": sum_ctok,
        "total_tokens": sum_ptok + sum_ctok,
        "prompt_tokens_details": {"cached_tokens": sum_cached},
        "completion_tokens_details": {"reasoning_tokens": sum_rtok},
    }
    out["dunno_meta"] = {
        "version": PROXY_SHORT_VERSION,
        "profile": cfg.profile,
        "model_profile": state.caps.model_profile,
        "engine_has_0079": state.engine_has_0079(),
        "adaptive_min_budget": longctx_floor_applied,
        "mode": mode_tag,
        "vote": vote_tag,
        "n_samples": len(cands),
        "winner_source": winner.get("source"),
        "escalation_reasons": esc_reasons,
        "wall_s": round(time.time() - t0, 3),
    }
    return 200, out


# ---------------------------------------------------------------------------
# Single-Stream Direct Fallback & Resilient Wrapper
# ---------------------------------------------------------------------------

def _apply_small_cap_think_guard(
    req: Dict[str, Any],
    caps: BackendCapabilities,
    cfg: DunnoProxyConfig,
) -> Optional[int]:
    """Protect small-cap callers (`0 < max_tokens < 1024`) from empty `finish_reason=length` answers.

    On thinking models where engine `autoThinkLanding` returns null for `max_tokens < 1024`,
    reserves answer room via `thinking_budget` when caller did not explicitly supply one:
      - `192 <= mt < 1024`: `max(32, min(int(mt * 0.45), mt - 128))`
      - `1 <= mt < 192`:    `max(0, min(mt - 1, max(16, mt // 4)))`
      - `mt >= 1024`:       untouched!
    """
    if not cfg.small_cap_think_guard or not caps.supports_thinking_budget:
        return None
    if req.get("thinking_budget") is not None:
        return None
    raw_eff = str(req.get("reasoning_effort") or "").strip().lower()
    if raw_eff == "none":
        return None
    if req.get("enable_thinking") is False:
        return None
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if str(ctk.get("reasoning_effort") or "").strip().lower() == "none":
            return None
        if ctk.get("enable_thinking") is False:
            return None
    raw_mt = req.get("max_completion_tokens")
    if raw_mt is None:
        raw_mt = req.get("max_tokens")
    if isinstance(raw_mt, bool) or not isinstance(raw_mt, (int, float)):
        return None
    mt = int(raw_mt)
    if mt <= 0 or mt >= 1024:
        return None
    if mt >= 192:
        tb = max(32, min(int(mt * 0.45), mt - 128))
    else:
        tb = max(0, min(mt - 1, max(16, mt // 4)))
    if tb > 0:
        req["thinking_budget"] = tb
        return tb
    return None


def handle_minimal_request(
    body: Dict[str, Any],
    base_model: str,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
) -> Tuple[int, Dict[str, Any]]:
    """Minimal-mode pass-through: ONLY 210K quantized context compaction + KV-invariant effort + telemetry.

    Disables ALL Quorum-2/multi-candidate voting, ALL Tier-3 critique/audit, ALL forced-reasoning
    injection (preserving natural zero-reasoning fast reads), ALL python tool injection, and ALL
    proxy-side loop-guard intervention.
    """
    t0 = time.time()
    cfg = state.cfg
    state.metrics.inc("minimal_mode_requests", 1)

    req = dict(_strip_proxy_meta(body))
    req["model"] = cfg.backend_model or base_model
    req.pop("stream_options", None)
    caps = state.ensure_capabilities(str(req.get("model") or ""))
    orig_req = dict(req)
    pending_commits: List[PendingWatermarkCommit] = []
    req, did_compact = maybe_compact_proactive(
        req, state, attempt_id=attempt_id, commit=False, pending_commits=pending_commits
    )
    pending_commit = pending_commits[-1] if pending_commits else None

    # KV-invariant effort handling: NEVER inject reasoning_effort='max', adaptive_min_budget,
    # min_p, or logprobs; only translate 'auto' on non-0079 engines (and protect small-cap <1024 callers).
    raw_eff = str(req.get("reasoning_effort") or "").strip().lower()
    if not caps.has_0079 and raw_eff in AUTO_EFFORTS:
        fb_eff = caps.resolve_effort("direct_auto_fallback")
        if fb_eff is not None:
            req["reasoning_effort"] = fb_eff
        else:
            req.pop("reasoning_effort", None)
        req.pop("adaptive_min_budget", None)
    elif raw_eff and not caps.supported_efforts:
        req.pop("reasoning_effort", None)
    elif raw_eff and raw_eff not in AUTO_EFFORTS and raw_eff not in caps.supported_efforts:
        remapped = caps.resolve_effort("agent", requested=raw_eff)
        if remapped is not None:
            req["reasoning_effort"] = remapped
        else:
            req.pop("reasoning_effort", None)

    _apply_small_cap_think_guard(req, caps, cfg)

    # Guard against silent Block Verification disablement when caller explicitly passes min_p>0 or top_p<1
    _guard_bv_sampling(req, cfg)

    winner_src = cfg.backend_name
    code, j = upstream_stream_collect(
        cfg.backend,
        "/v1/chat/completions",
        req,
        auth,
        state,
        is_secondary=False,
        allow_loop_guard=False,
        attempt_id=attempt_id,
        _orig_body=orig_req,
        _pending_commit=pending_commit,
    )
    if code != 200 and cfg.has_dual_checkpoint and _is_transient_failure(code, j):
        state.metrics.inc("backend_failovers", 1)
        winner_src = cfg.secondary_backend_name
        req_b = dict(req, model=cfg.secondary_backend_model or base_model)
        orig_req_b = dict(orig_req, model=cfg.secondary_backend_model or base_model)
        code, j = upstream_stream_collect(
            cfg.secondary_backend,
            "/v1/chat/completions",
            req_b,
            auth,
            state,
            is_secondary=True,
            allow_loop_guard=False,
            attempt_id=attempt_id,
            _orig_body=orig_req_b,
            _pending_commit=pending_commit,
        )
    if code != 200:
        return code, j

    hollow, hreason = _is_hollow_completion(j)
    if hollow:
        return 502, {"error": {"message": f"dunno proxy: minimal passthrough {hreason}", "type": "hollow_stream"}}

    out = json.loads(json.dumps(j))
    out["model"] = body.get("model", base_model)
    ch0 = (out.get("choices") or [{}])[0]
    msg0 = ch0.get("message") or {}
    reas0 = msg0.get("reasoning_content") or msg0.get("reasoning") or ""
    u = out.get("usage") or {}
    ptok = int(u.get("prompt_tokens") or 0)
    ctok = int(u.get("completion_tokens") or 0)
    cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    rtok = _extract_reasoning_tokens(u, reas0, ctok)
    state.metrics.add_usage(ptok, cached_tok, ctok, rtok)
    if rtok == 0:
        state.metrics.inc("zero_reasoning_turns", 1)
    state.metrics.inc_map("winner_sources", winner_src, 1)

    out["dunno_meta"] = {
        "version": PROXY_SHORT_VERSION,
        "profile": cfg.profile,
        "model_profile": caps.model_profile,
        "mode": "minimal",
        "engine_has_0079": caps.has_0079,
        "reasoning_effort": req.get("reasoning_effort"),
        "route": "minimal_passthrough",
        "vote": "single",
        "audit": "disabled",
        "compacted": bool(did_compact),
        "compact_token_limit": cfg.effective_compact_token_limit,
        "seed_forwarded": bool(req.get("seed") is not None),
        "n_samples": 1,
        "winner_source": winner_src,
        "wall_s": round(time.time() - t0, 3),
    }
    return 200, out


def single_stream_direct_fallback(
    body: Dict[str, Any],
    base_model: str,
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
) -> Tuple[int, Dict[str, Any]]:
    caps = state.ensure_capabilities(base_model)
    req = dict(_strip_proxy_meta(body))
    req["model"] = state.cfg.backend_model or base_model
    req.pop("stream_options", None)
    orig_req = dict(req)
    pending_commits: List[PendingWatermarkCommit] = []
    req, _ = maybe_compact_proactive(
        req, state, attempt_id=attempt_id, commit=False, pending_commits=pending_commits
    )
    pending_commit = pending_commits[-1] if pending_commits else None
    raw_eff = str(req.get("reasoning_effort") or "").strip().lower()
    if not caps.has_0079 and raw_eff in AUTO_EFFORTS:
        fb_eff = caps.resolve_effort("direct_auto_fallback")
        if fb_eff is not None:
            req["reasoning_effort"] = fb_eff
        else:
            req.pop("reasoning_effort", None)
        req.pop("adaptive_min_budget", None)
    elif raw_eff and not caps.supported_efforts:
        req.pop("reasoning_effort", None)
    elif raw_eff and raw_eff not in AUTO_EFFORTS and raw_eff not in caps.supported_efforts:
        remapped = caps.resolve_effort("agent", requested=raw_eff)
        if remapped is not None:
            req["reasoning_effort"] = remapped
        else:
            req.pop("reasoning_effort", None)
    _apply_small_cap_think_guard(req, caps, state.cfg)
    code, j = upstream_stream_collect(
        state.cfg.backend,
        "/v1/chat/completions",
        req,
        auth,
        state,
        is_secondary=False,
        attempt_id=attempt_id,
        _orig_body=orig_req,
        _pending_commit=pending_commit,
    )
    if code != 200 and state.cfg.has_dual_checkpoint and _is_transient_failure(code, j):
        state.metrics.inc("backend_failovers", 1)
        req_b = dict(req, model=state.cfg.secondary_backend_model or base_model)
        orig_req_b = dict(orig_req, model=state.cfg.secondary_backend_model or base_model)
        code, j = upstream_stream_collect(
            state.cfg.secondary_backend,
            "/v1/chat/completions",
            req_b,
            auth,
            state,
            is_secondary=True,
            attempt_id=attempt_id,
            _orig_body=orig_req_b,
            _pending_commit=pending_commit,
        )
    if code == 200:
        hollow, hreason = _is_hollow_completion(j)
        if hollow:
            return 502, {"error": {"message": f"dunno proxy: direct fallback {hreason}", "type": "hollow_stream"}}
        j = dict(j)
        j["model"] = body.get("model", base_model)
        meta = dict(j.get("dunno_meta")) if isinstance(j.get("dunno_meta"), dict) else {}
        meta["seed_forwarded"] = bool(req.get("seed") is not None)
        j["dunno_meta"] = meta
    return code, j


def run_chat_resilient(
    body: Dict[str, Any],
    auth: str,
    state: RuntimeState,
    attempt_id: str = "",
) -> Tuple[int, Dict[str, Any]]:
    """Top-level resilient chat dispatcher: never returns HTTP 500 if backend is reachable."""
    state.metrics.inc("total_requests", 1)
    eff_attempt_id = _sanitize_attempt_id(attempt_id) or _extract_attempt_id(None, body)
    body = _strip_proxy_meta(body)
    body, _ = canonicalize_request(body)
    req_model = str(body.get("model") or "")
    base_model, suffix = _base_model_name(req_model)
    state.ensure_capabilities(request_model=base_model)

    if suffix == _DIRECT_SUFFIX:
        state.metrics.inc("passthrough_requests", 1)
        code, j = single_stream_direct_fallback(body, base_model, auth, state, attempt_id=eff_attempt_id)
        if code != 200 and state.cfg.upstream_retry_once and _is_transient_failure(code, j):
            state.metrics.inc("hollow_retries", 1)
            code, j = single_stream_direct_fallback(body, base_model, auth, state, attempt_id=eff_attempt_id)
        return code, j

    if state.cfg.proxy_minimal_mode:
        try:
            code, j = handle_minimal_request(body, base_model, auth, state, attempt_id=eff_attempt_id)
            if code != 200 and state.cfg.upstream_retry_once and _is_transient_failure(code, j):
                state.metrics.inc("hollow_retries", 1)
                code, j = handle_minimal_request(body, base_model, auth, state, attempt_id=eff_attempt_id)
        except Exception as e:
            state.log(f"internal minimal proxy exception ({type(e).__name__}: {e})")
            code, j = 500, {"error": {"message": f"dunno proxy: {type(e).__name__}: {e}", "type": "proxy_exception"}}
        return code, j

    agent_flag, out_fmt = is_agent_mode(body)

    try:
        if agent_flag:
            code, j = handle_agent_request(body, base_model, out_fmt, auth, state, attempt_id=eff_attempt_id)
        else:
            code, j = handle_nontool_request(body, base_model, auth, state, attempt_id=eff_attempt_id)
    except Exception as e:
        state.log(f"internal proxy exception ({type(e).__name__}: {e}) -> direct fallback")
        code, j = 500, {"error": {"message": f"dunno proxy: {type(e).__name__}: {e}", "type": "proxy_exception"}}

    if code == 200:
        hollow, hreason = _is_hollow_completion(j)
        if hollow:
            code = 502
            j = {"error": {"message": f"dunno proxy: {hreason}", "type": "hollow_stream"}}

    if code != 200 and state.cfg.upstream_retry_once and _is_transient_failure(code, j):
        state.metrics.inc("hollow_retries", 1)
        state.metrics.inc("direct_fallbacks", 1)
        state.log(f"transient/proxy failure (code={code}: {_err_summary(j, 120)}) -> 1x direct fallback")
        r_code, r_j = single_stream_direct_fallback(body, base_model, auth, state, attempt_id=eff_attempt_id)
        if r_code == 200:
            r_hollow, _ = _is_hollow_completion(r_j)
            if not r_hollow:
                return 200, r_j
        return r_code, r_j
    return code, j


# ---------------------------------------------------------------------------
# HTTP / SSE Server Handler
# ---------------------------------------------------------------------------

def make_handler_class(state: RuntimeState):
    class DunnoProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()
            self.close_connection = True

        def _check_auth(self) -> bool:
            api_key = state.cfg.api_key
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if not api_key or path == "/health":
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            expected = f"Bearer {api_key}"
            if hmac.compare_digest(auth, expected):
                return True
            self.send_json(401, {"error": {"message": "Unauthorized"}})
            return False

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if path == "/health":
                caps = state.ensure_capabilities()
                return self.send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "dunno-proxy",
                        "brand": "DUNNO",
                        "full_name": "Deep Unified Neural Network Optimizer",
                        "based_on": "tensorfold",
                        "release": RELEASE_VERSION,
                        "git_sha": GIT_SHA,
                        "version": PROXY_VERSION,
                        "profile": state.cfg.profile,
                        "model_profile": caps.model_profile,
                        "engine_has_0079": caps.has_0079,
                        "capabilities": caps.to_dict(),
                        "primary_backend": state.cfg.backend,
                        "secondary_backend": state.cfg.secondary_backend or None,
                        "dual_checkpoint_enabled": state.cfg.has_dual_checkpoint,
                        "consensus_n": state.cfg.consensus_n_5090,
                        "consensus_max_parallel": state.cfg.consensus_max_parallel,
                        "nontool_consensus_n": state.cfg.nontool_consensus_n,
                        "nontool_parallel_escalate": state.cfg.nontool_parallel_escalate,
                        "nontool_longctx_min_budget": state.cfg.nontool_longctx_min_budget,
                        "presubmit_critique_max_tokens": min(max(2048, state.cfg.presubmit_critique_max_tokens), 16384),
                        "presubmit_max_intercepts": state.cfg.presubmit_max_intercepts,
                        "presubmit_hard_max_intercepts": state.cfg.presubmit_hard_max_intercepts,
                        "deep_turn_max_effort": state.cfg.deep_turn_max_effort,
                        "deep_effort_tiers": list(state.cfg.deep_effort_tiers),
                        "allow_arbiter": state.cfg.allow_arbiter,
                        "proxy_minimal_mode": state.cfg.proxy_minimal_mode,
                        "disable_stuck_quorum": state.cfg.disable_stuck_quorum,
                        "anti_repeat_on_stuck": state.cfg.anti_repeat_on_stuck,
                        "stuck_escape_n": state.cfg.stuck_escape_n,
                        "bg_detach_penalty": state.cfg.bg_detach_penalty,
                        "presubmit_audit_enable": state.cfg.presubmit_audit_enable,
                        "presubmit_spec_critique": state.cfg.presubmit_spec_critique,
                        "context_compact_token_limit": state.cfg.effective_compact_token_limit,
                        "context_compact_min_yield_chars": state.cfg.context_compact_min_yield_chars,
                        "compact_structured": state.cfg.compact_structured,
                        "compact_delete_only": state.cfg.compact_delete_only,
                        "small_cap_think_guard": state.cfg.small_cap_think_guard,
                        "thinking_min_p": state.cfg.thinking_min_p,
                        "min_p_bv_guard": state.cfg.min_p_bv_guard,
                        "bv_safe_top_k": state.cfg.bv_safe_top_k,
                        "adaptive_floors": {
                            "explore": state.cfg.adaptive_floor_explore,
                            "edit": state.cfg.adaptive_floor_edit,
                            "error": state.cfg.adaptive_floor_error,
                            "consec_error": state.cfg.adaptive_floor_consec_error,
                            "presubmit": state.cfg.adaptive_floor_presubmit,
                        },
                        "uptime_s": state.metrics.snapshot()["uptime_s"],
                    },
                )
            if path == "/metrics":
                return self.send_json(200, state.metrics.snapshot())
            if path == "/v1/models":
                code, j = upstream_simple_get(
                    state.cfg.backend, "/v1/models", self.headers.get("Authorization") or "", state, timeout=15.0
                )
                if code == 200 and isinstance(j, dict) and isinstance(j.get("data"), list):
                    base_list = [m for m in list(j["data"]) if isinstance(m, dict) and "id" in m]
                    seen = {m["id"] for m in base_list}
                    for m in base_list:
                        for suf in (_AUTO_SUFFIX, _CONSENSUS_SUFFIX, _DIRECT_SUFFIX):
                            alias = m["id"] + suf
                            if alias not in seen:
                                j["data"].append(dict(m, id=alias))
                                seen.add(alias)
                return self.send_json(code, j)
            self.send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            if path != "/v1/chat/completions":
                return self.send_json(404, {"error": {"message": f"Not found: {path}"}})

            clen = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(clen) if clen > 0 else b""
            try:
                body = json.loads(data)
            except Exception as e:
                return self.send_json(400, {"error": {"message": f"Invalid JSON body: {e}"}})
            if not isinstance(body, dict):
                return self.send_json(400, {"error": {"message": "Request body must be a JSON object"}})

            auth = self.headers.get("Authorization") or ""
            attempt_id = _extract_attempt_id(self.headers, body)
            body = _strip_proxy_meta(body)
            if not body.get("stream"):
                code, j = run_chat_resilient(body, auth, state, attempt_id=attempt_id)
                return self.send_json(code, j)

            # SSE streaming client path with keepalive timer
            lock = threading.Lock()
            alive = [True]
            headers_sent = [False]
            stop_tick = threading.Event()
            cid = "chatcmpl-" + uuid.uuid4().hex

            def _ensure_headers_locked() -> None:
                if headers_sent[0]:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent[0] = True
                self.wfile.flush()

            def emit(delta: Optional[Dict[str, Any]] = None, finish: Optional[str] = None, raw: Optional[bytes] = None, extra: Optional[Dict[str, Any]] = None) -> None:
                with lock:
                    if not alive[0]:
                        return
                    try:
                        _ensure_headers_locked()
                        if raw is not None:
                            self.wfile.write(raw)
                        else:
                            obj: Dict[str, Any] = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": body.get("model", ""),
                                "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                            }
                            if extra:
                                obj.update(extra)
                            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                        self.wfile.flush()
                    except Exception:
                        alive[0] = False

            def tick() -> None:
                wait_s = max(0.05, state.cfg.sse_early_headers_sec)
                while not stop_tick.wait(wait_s):
                    wait_s = 15.0
                    with lock:
                        if not alive[0] or stop_tick.is_set():
                            return
                        try:
                            _ensure_headers_locked()
                            self.wfile.write(b": dunno-proxy\n\n")
                            self.wfile.flush()
                        except Exception:
                            alive[0] = False
                            return

            threading.Thread(target=tick, daemon=True).start()
            code, j = run_chat_resilient(body, auth, state, attempt_id=attempt_id)
            stop_tick.set()

            if code != 200:
                with lock:
                    alive[0] = False
                    if not headers_sent[0]:
                        self.send_json(code, j)
                    else:
                        err_payload = dict(j) if isinstance(j, dict) else {"error": {"message": str(j)}}
                        try:
                            self.wfile.write(b"event: error\ndata: " + json.dumps(err_payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
                            self.wfile.flush()
                        except Exception:
                            pass
                self.close_connection = True
                return

            emit({"role": "assistant"})
            m = (j.get("choices") or [{}])[0].get("message") or {}
            r_txt = m.get("reasoning_content") or m.get("reasoning") or ""
            for i in range(0, len(r_txt), 400):
                emit({"reasoning_content": r_txt[i : i + 400]})
            c_txt = m.get("content") or ""
            for i in range(0, len(c_txt), 400):
                emit({"content": c_txt[i : i + 400]})
            tcs = m.get("tool_calls") or []
            if tcs:
                deltas = []
                for idx, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    args_str = fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                    deltas.append({
                        "index": idx,
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": tc.get("type") or "function",
                        "function": {"name": fn.get("name") or "", "arguments": args_str},
                    })
                emit({"tool_calls": deltas})
            fin = (j.get("choices") or [{}])[0].get("finish_reason") or ("tool_calls" if tcs else "stop")
            emit({}, finish=fin)
            if (body.get("stream_options") or {}).get("include_usage"):
                extra_u: Dict[str, Any] = {"choices": [], "usage": j.get("usage")}
                if j.get("dunno_meta") is not None:
                    extra_u["dunno_meta"] = j["dunno_meta"]
                emit(extra=extra_u)
            emit(raw=b"data: [DONE]\n\n")
            with lock:
                alive[0] = False
            self.close_connection = True

    return DunnoProxyHandler


def create_server(cfg: DunnoProxyConfig) -> Tuple[http.server.ThreadingHTTPServer, RuntimeState]:
    state = RuntimeState(cfg)
    handler_cls = make_handler_class(state)
    server = http.server.ThreadingHTTPServer((cfg.bind, cfg.port), handler_cls)
    return server, state


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"DUNNO Proxy ({PROXY_VERSION}) — Deep Unified Neural Network Optimizer Multi-Model Adaptive Effort & Consensus Proxy (RTX 5090, RTX PRO 6000 & Apple Silicon Metal)"
    )
    p.add_argument("--bind", default=None, help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="Listen port (default: 8897 for 5090, 8888 for 6000, 8891 for mac-metal)")
    p.add_argument("--profile", choices=("5090", "6000", "mac-metal"), default=None, help="Hardware profile (5090, 6000, or mac-metal)")
    p.add_argument("--model-profile", choices=("auto", "inkling2", "qwen4_moe", "generic"), default=None, help="Model capability profile (auto, inkling2, qwen4_moe, generic)")
    p.add_argument("--backend", "--upstream", "--upstream-a", dest="backend", default=None, help="Primary engine base URL")
    p.add_argument("--backend-name", "--upstream-a-name", dest="backend_name", default=None, help="Primary model label")
    p.add_argument("--backend-model", "--upstream-a-model", dest="backend_model", default=None, help="Primary upstream model override")
    p.add_argument("--secondary-backend", "--upstream-b", dest="secondary_backend", default=None, help="Optional secondary checkpoint URL (96 GB dual mode)")
    p.add_argument("--secondary-backend-name", "--upstream-b-name", dest="secondary_backend_name", default=None, help="Secondary model label")
    p.add_argument("--secondary-backend-model", "--upstream-b-model", dest="secondary_backend_model", default=None, help="Secondary upstream model override")
    p.add_argument("--engine-has-0079", choices=("0", "1", "auto"), default=None, help="Whether engine supports native 0079 reasoning_effort='auto' (0, 1, auto)")
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--minimal-mode", action="store_true", default=None, help="Minimal passthrough + 210K quantized context compaction + telemetry only (default via PROXY_MINIMAL_MODE=1)")
    mode_grp.add_argument("--consensus-mode", "--no-minimal-mode", dest="consensus_mode", action="store_true", default=None, help="Opt in to full 4-tier multi-sample consensus mode (equivalent to PROXY_MINIMAL_MODE=0)")
    p.add_argument("--quiet", action="store_true", help="Suppress verbose logs")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    overrides: Dict[str, Any] = {
        "bind": args.bind,
        "port": args.port,
        "profile": args.profile,
        "model_profile": args.model_profile,
        "backend": args.backend,
        "backend_name": args.backend_name,
        "backend_model": args.backend_model,
        "secondary_backend": args.secondary_backend,
        "secondary_backend_name": args.secondary_backend_name,
        "secondary_backend_model": args.secondary_backend_model,
        "engine_has_0079": args.engine_has_0079,
    }
    if args.minimal_mode:
        overrides["proxy_minimal_mode"] = True
    elif args.consensus_mode:
        overrides["proxy_minimal_mode"] = False
    if args.quiet:
        overrides["verbose"] = False
    cfg = DunnoProxyConfig.from_env(overrides)
    server, state = create_server(cfg)
    state.log(
        f"listening on {cfg.bind}:{cfg.port} | version={PROXY_VERSION} | profile={cfg.profile} | "
        f"minimal_mode={int(cfg.proxy_minimal_mode)} | "
        f"model_profile={cfg.model_profile} | primary={cfg.backend} ({cfg.backend_name}) | "
        f"secondary={cfg.secondary_backend or 'none'} | dual={int(cfg.has_dual_checkpoint)} | "
        f"engine_has_0079={cfg.engine_has_0079} | consensus={cfg.consensus_n_5090}x(par={cfg.consensus_max_parallel}) | "
        f"stuck_no_quorum={int(cfg.disable_stuck_quorum)}/anti_rep={int(cfg.anti_repeat_on_stuck)} | "
        f"bg_detach_pen={cfg.bg_detach_penalty} | "
        f"nontool={cfg.nontool_consensus_n}x(par={int(cfg.nontool_parallel_escalate)}) | "
        f"floors={cfg.adaptive_floor_explore}/{cfg.adaptive_floor_edit}/{cfg.adaptive_floor_error}/{cfg.adaptive_floor_consec_error}/{cfg.adaptive_floor_presubmit} | "
        f"deep_effort={int(cfg.deep_turn_max_effort)} | min_p={cfg.thinking_min_p}(bv_guard={int(cfg.min_p_bv_guard)},k={cfg.bv_safe_top_k}) | "
        f"presubmit={int(cfg.presubmit_audit_enable)}/spec_critique={int(cfg.presubmit_spec_critique)} | "
        f"presubmit_cap={cfg.presubmit_max_intercepts}(hard={cfg.presubmit_hard_max_intercepts}) | critique_max_tok={min(max(2048, cfg.presubmit_critique_max_tokens), 16384)} | "
        f"loop_guard={int(cfg.loop_guard)} | compact={int(cfg.context_compact)}@{cfg.effective_compact_token_limit}/{cfg.context_window}"
    )
    if cfg.thinking_min_p > 0.0:
        state.log(
            f"WARNING: THINKING_MIN_P={cfg.thinking_min_p} is active — mini_bv full-vocab Block Verification "
            f"requires min_p=0 & top_p=1 (or top_k in 1..64); min_p_bv_guard={int(cfg.min_p_bv_guard)} "
            f"(enforcing top_k={cfg.bv_safe_top_k} when top_k is outside 1..64)."
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
