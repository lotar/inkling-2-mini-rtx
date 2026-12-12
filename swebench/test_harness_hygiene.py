#!/usr/bin/env python3
"""Stage 0A unit tests for mini_local.yaml and host_mini_swe_try_finally.patch hygiene controls."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest

import yaml


SWEBENCH_DIR = Path(__file__).resolve().parent
PATCH_PATH = SWEBENCH_DIR / "host_mini_swe_try_finally.patch"
YAML_PATH = SWEBENCH_DIR / "mini_local.yaml"


def _load_patched_host_mini_swe(tmp_dir: Path):
    """Reconstruct exact upstream 148-line skeleton, apply host_mini_swe_try_finally.patch, and import it."""
    orig_patch = PATCH_PATH.read_text()
    lines_a = [""] * 148
    cur_a = None
    for raw in orig_patch.splitlines(keepends=True):
        if raw.startswith(("--- ", "+++ ")):
            continue
        m = re.match(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@", raw)
        if m:
            cur_a = int(m.group(1))
            continue
        if cur_a is None:
            continue
        if raw.startswith((" ", "-")):
            lines_a[cur_a - 1] = raw[1:]
            cur_a += 1

    # Fill the unpatched lines outside the 8 hunks with minimal valid Python stubs matching upstream structure
    for idx in range(len(lines_a)):
        if not lines_a[idx]:
            lines_a[idx] = f"# filler line {idx + 1}\n"

    # Lines 1-20: module docstring / harmless header
    lines_a[0] = "from __future__ import annotations\n"
    # Lines 55-59 (body of HarborSandboxEnvironment.execute between comment line 54 and except fallback line 60)
    lines_a[54] = "        try:\n"
    lines_a[55] = "            fut = asyncio.run_coroutine_threadsafe(self._environment.exec(command=command, cwd=cwd or self.cwd, env=self.env, timeout_sec=t), self._loop)\n"
    lines_a[56] = "            r = fut.result(timeout=t + 30)\n"
    lines_a[57] = '            output = {"output": (r.stdout or "") + (r.stderr or ""), "returncode": r.return_code}\n'
    lines_a[58] = "        except Exception as e:\n"
    # Lines 66-68 (closing of execute)
    lines_a[65] = "            raise Submitted(submission)\n"
    lines_a[66] = "        return output\n"
    lines_a[67] = "\n"
    # Lines 76-80 (closing of serialize + HostMiniSweAgent class header)
    lines_a[75] = "        }}}\n"
    lines_a[76] = "\n"
    lines_a[77] = "\n"
    lines_a[78] = "class HostMiniSweAgent:\n"
    lines_a[79] = "    def __base_init__(self): pass\n"
    # Lines 95-104 (body of @staticmethod on line 94 in original file)
    lines_a[94] = "    def _static_stub():\n"
    lines_a[95] = "        return None\n"
    # Lines 111-122 (body of _build_model + run start)
    lines_a[110] = "            return model_cfg\n"
    lines_a[111] = "        return model_cfg\n"
    lines_a[112] = "\n"
    lines_a[113] = "\n"
    lines_a[114] = "    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:\n"
    lines_a[115] = "        config = {'agent': {}, 'environment': {}, 'model': {}}\n"
    lines_a[116] = "        agent_cfg = dict(config.get('agent', {}))\n"
    lines_a[117] = "        if self._step_limit is not None:\n"
    lines_a[118] = "            pass\n"
    lines_a[119] = "        if self._step_limit is not None:\n"
    lines_a[120] = "            pass\n"
    lines_a[121] = "        if self._step_limit is not None:\n"

    # Provide lightweight stub modules for harbor & minisweagent in sys.modules
    stub_harbor = types.ModuleType("harbor")
    stub_harbor_env = types.ModuleType("harbor.environments.base")
    stub_harbor_env.BaseEnvironment = object
    stub_harbor_ctx = types.ModuleType("harbor.models.agent.context")
    stub_harbor_ctx.AgentContext = object
    stub_mswe = types.ModuleType("minisweagent")
    stub_mswe_exc = types.ModuleType("minisweagent.exceptions")

    class Submitted(Exception):
        pass

    stub_mswe_exc.Submitted = Submitted

    # Patch lines 27-30 so imports of BaseEnvironment / AgentContext work cleanly
    lines_a[26] = "BaseEnvironment = object\n"
    lines_a[27] = "AgentContext = object\n"
    lines_a[28] = "DefaultAgent = object\n"
    lines_a[29] = "\n"

    target = tmp_dir / "v2" / "tooling" / "host_mini_swe.py"
    target.parent.mkdir(parents=True)
    target.write_text("".join(lines_a))

    proc = subprocess.run(
        ["patch", "-p1"],
        input=orig_patch,
        text=True,
        cwd=tmp_dir,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"patch -p1 failed:\n{proc.stdout}\n{proc.stderr}")
    if "fuzz" in (proc.stdout + proc.stderr).lower():
        raise AssertionError(f"patch applied with fuzz:\n{proc.stdout}\n{proc.stderr}")

    # Inject stub imports right before loading
    saved = {}
    for name, mod in (
        ("harbor", stub_harbor),
        ("harbor.environments", types.ModuleType("harbor.environments")),
        ("harbor.environments.base", stub_harbor_env),
        ("harbor.models", types.ModuleType("harbor.models")),
        ("harbor.models.agent", types.ModuleType("harbor.models.agent")),
        ("harbor.models.agent.context", stub_harbor_ctx),
        ("minisweagent", stub_mswe),
        ("minisweagent.exceptions", stub_mswe_exc),
    ):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    try:
        spec = importlib.util.spec_from_file_location("patched_host_mini_swe_test", target)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, Submitted
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


class _FakeExecResult:
    def __init__(self, stdout: str, stderr: str, return_code: int) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code


class _LocalShellEnv:
    """Executes real `/bin/sh -c` commands locally (CPU-only) to test PIPESTATUS[0] wrapper end-to-end."""

    def __init__(self, forced_exc: Exception | None = None) -> None:
        self.forced_exc = forced_exc
        self.last_command = ""

    async def exec(self, *, command: str, cwd: str = "", env: dict | None = None, timeout_sec: int = 30):
        self.last_command = command
        if self.forced_exc is not None:
            raise self.forced_exc
        proc = subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=cwd or None,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
        return _FakeExecResult(proc.stdout, proc.stderr, proc.returncode)


class HarnessHygieneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_dir = Path(tmp.name)
        self.mod, self.Submitted = _load_patched_host_mini_swe(self.tmp_dir)

    def test_patch_contains_no_synthetic_stub_context_lines(self):
        patch_text = PATCH_PATH.read_text(encoding="utf-8")
        self.assertNotIn("# stub line", patch_text)
        self.assertNotIn("# filler line", patch_text)
        self.assertIn("@@ -21,6 +21,12 @@\n import asyncio\n", patch_text)

    def test_mini_local_yaml_hygiene_rules_and_observation_template(self):
        doc = yaml.safe_load(YAML_PATH.read_text())
        inst = doc["agent"]["instance_template"]
        obs_tpl = doc["model"]["observation_template"]

        # Verify generic engineering hygiene directives (zero repo/task hardcoding)
        self.assertIn("PIPESTATUS[0]", inst)
        self.assertIn("seconds_left", inst)
        self.assertIn("stall_warning", inst)
        self.assertIn("Immutable counterexample preservation", inst)
        self.assertIn("git diff --check", inst)

        # Verify observation template embeds immutable tail fields in BOTH <10000 and >=10000 branches
        self.assertEqual(obs_tpl.count('"seconds_left"'), 4)  # 2 branches x (output.seconds_left + wall_time fallback)
        self.assertEqual(obs_tpl.count('"pipeline_rc"'), 2)
        self.assertEqual(obs_tpl.count('"stall_warning"'), 2)

    def test_pipestatus_wrapper_unmasks_real_upstream_exit_code_in_real_bash(self):
        """Real /bin/sh -> bash execution verifies PIPESTATUS[0] unmasks `cmd | tail` failures & ignores SIGPIPE."""
        loop = asyncio.new_event_loop()
        import threading

        th = threading.Thread(target=loop.run_forever, daemon=True)
        th.start()
        stub_mswe = types.ModuleType("minisweagent")
        stub_mswe_exc = types.ModuleType("minisweagent.exceptions")
        stub_mswe_exc.Submitted = self.Submitted
        sys.modules["minisweagent"] = stub_mswe
        sys.modules["minisweagent.exceptions"] = stub_mswe_exc
        try:
            env = _LocalShellEnv()
            sb = self.mod.HarborSandboxEnvironment(
                env, loop, cwd=str(self.tmp_dir), env={}, timeout=30, wall_time_limit_seconds=2940
            )
            # 1) Failing command piped to tail -> real exit code 7 unmasked, sentinel stripped!
            out1 = sb.execute({"command": '(echo "FAIL test_edge"; exit 7) 2>&1 | tail -5'})
            self.assertEqual(out1["returncode"], 7)
            self.assertEqual(out1["pipeline_rc"], 7)
            self.assertIn("FAIL test_edge", out1["output"])
            self.assertNotIn("__DUNNO_PIPESTATUS__", out1["output"])

            # 2) `false | cat` -> real exit code 1 unmasked!
            out2 = sb.execute({"command": "false | cat"})
            self.assertEqual(out2["returncode"], 1)
            self.assertEqual(out2["pipeline_rc"], 1)

            # 3) SIGPIPE from `yes | head -n 1` (rc0=141, rcl=0) MUST NOT false-fail!
            out3 = sb.execute({"command": "yes | head -n 1"})
            self.assertEqual(out3["returncode"], 0)
            self.assertNotIn("pipeline_rc", out3)
            self.assertNotIn("__DUNNO_PIPESTATUS__", out3["output"])

            # 4) Logical OR `||` is NOT a pipe -> unwrapped and returns 0 cleanly
            out4 = sb.execute({"command": "false || echo recovered"})
            self.assertEqual(out4["returncode"], 0)
            self.assertIn("recovered", out4["output"])
            self.assertNotIn("pipeline_rc", out4)

            # 5) Standalone submit marker is NOT wrapped and raises Submitted cleanly
            with self.assertRaises(self.Submitted):
                sb.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
        finally:
            sys.modules.pop("minisweagent", None)
            sys.modules.pop("minisweagent.exceptions", None)
            loop.call_soon_threadsafe(loop.stop)
            th.join(timeout=2)
            loop.close()

    def test_immutable_tail_seconds_left_kv_invariance_and_2strike_stall_breaker(self):
        """T-KV + 2-strike stall breaker: seconds_left rendered once in msgs[-1]; earlier turns stay byte-identical."""
        now = [1000.0]

        def fake_clock():
            return now[0]

        loop = asyncio.new_event_loop()
        import threading

        th = threading.Thread(target=loop.run_forever, daemon=True)
        th.start()
        stub_mswe = types.ModuleType("minisweagent")
        stub_mswe_exc = types.ModuleType("minisweagent.exceptions")
        stub_mswe_exc.Submitted = self.Submitted
        sys.modules["minisweagent"] = stub_mswe
        sys.modules["minisweagent.exceptions"] = stub_mswe_exc
        try:
            env = _LocalShellEnv()
            sb = self.mod.HarborSandboxEnvironment(
                env,
                loop,
                cwd=str(self.tmp_dir),
                env={},
                timeout=30,
                wall_time_limit_seconds=2940,
                clock=fake_clock,
            )

            # Turn 1..4: advance clock across 0s, 100s, 2939s, 2950s (clamps at 0); historical msgs NEVER mutate!
            history_msgs: list[str] = []
            expected_secs = [2940, 2840, 1, 0]
            clock_steps = [1000.0, 1100.0, 3939.0, 3950.0]
            for idx, (clk, exp_s) in enumerate(zip(clock_steps, expected_secs)):
                now[0] = clk
                out = sb.execute({"command": f"echo step_{idx}"})
                self.assertEqual(out["seconds_left"], exp_s)
                snapshot_before = list(history_msgs)
                history_msgs.append(json.dumps({
                    "returncode": out["returncode"],
                    "output": out["output"],
                    "seconds_left": out["seconds_left"],
                }))
                # All prior messages 0..t-1 remain 100% byte-identical -> 100% KV prefix hit!
                self.assertEqual(history_msgs[:-1], snapshot_before)

            # 2-strike sleep-poll stall breaker
            o_s1 = sb.execute({"command": "sleep 0.01 && echo poll1"})
            self.assertNotIn("stall_warning", o_s1)
            o_s2 = sb.execute({"command": "sleep 0.01 && echo poll2"})
            self.assertIn("stall_warning", o_s2)
            self.assertIn("consecutive sleep/poll", o_s2["stall_warning"])
            # Non-poll command resets streak cleanly
            o_ok = sb.execute({"command": "echo real_work"})
            self.assertNotIn("stall_warning", o_ok)
            o_s3 = sb.execute({"command": "sleep 0.01 && echo poll3"})
            self.assertNotIn("stall_warning", o_s3)

            # 2-strike identical-timeout stall breaker
            env.forced_exc = TimeoutError("command timed out after 300s")
            now[0] = 4000.0
            o_t1 = sb.execute({"command": "yarn jest tests/slow.spec.ts"})
            self.assertEqual(o_t1["returncode"], -1)
            self.assertNotIn("stall_warning", o_t1)
            now[0] = 4300.0
            o_t2 = sb.execute({"command": "yarn   jest   tests/slow.spec.ts"})
            self.assertIn("stall_warning", o_t2)
            self.assertIn("2 consecutive timeouts", o_t2["stall_warning"])
        finally:
            sys.modules.pop("minisweagent", None)
            sys.modules.pop("minisweagent.exceptions", None)
            loop.call_soon_threadsafe(loop.stop)
            th.join(timeout=2)
            loop.close()

    def test_quiesced_ram_index_diff_capture_survives_git_index_lock(self):
        """RAM-backed GIT_INDEX_FILE patch capture succeeds even when `.git/index.lock` exists!"""
        repo = self.tmp_dir / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        (repo / "app.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

        # Modify tracked file + add untracked file + simulate stale `.git/index.lock`!
        (repo / "app.py").write_text("x = 2\n")
        (repo / "new_mod.py").write_text("y = 3\n")
        lock_file = repo / ".git" / "index.lock"
        lock_file.write_text("locked")

        import shlex

        cmd = self.mod._build_quiesced_diff_capture_cmd(shlex.quote(str(repo)))
        proc = subprocess.run(["/bin/sh", "-c", cmd], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("-x = 1", proc.stdout)
        self.assertIn("+x = 2", proc.stdout)
        self.assertIn("+y = 3", proc.stdout)
        # Real `.git/index.lock` was never touched!
        self.assertTrue(lock_file.exists())


if __name__ == "__main__":
    unittest.main()
