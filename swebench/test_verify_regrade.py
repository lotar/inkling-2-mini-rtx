import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from verify_regrade import verify, verify_detailed


class RegradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ids = root / "ids.txt"
        self.ids.write_text("example\n")
        self.source, self.replay = root / "direct", root / "regrade"
        self.src = self.source / "example__first"
        self.dst = self.replay / "example__fresh"
        self.result = dict(task_name="suite/example", task_checksum="abc", exception_info=None,
                           verifier_result={"rewards": {"reward": 1}})
        for trial in (self.src, self.dst):
            (trial / "agent").mkdir(parents=True)
            (trial / "result.json").write_text(json.dumps(self.result))
        self.patch = self.src / "agent/model.patch"
        self.patch.write_text("sample diff")
        self.evidence = dict(task="example", patch="/original/direct/example__first/agent/model.patch", apply_rc=0)
        self.set_replay()

    def set_replay(self, **changes):
        result = dict(self.result, agent_info={"name": "patch-replay-agent"})
        result.update(changes)
        (self.dst / "result.json").write_text(json.dumps(result))
        (self.dst / "agent/replay.json").write_text(json.dumps(self.evidence))

    def check(self, *, strict_parity=True):
        return verify(self.ids, self.source, self.replay, strict_parity=strict_parity)

    def test_relocated_pair_and_legitimate_regrade_loss(self):
        self.assertEqual(self.check(), (1, 1, 1))
        self.set_replay(verifier_result={"rewards": {"reward": 0}})
        # Default strict_parity=True MUST reject shared=1 vs fresh=0 mismatch!
        with self.assertRaisesRegex(ValueError, "strict per-task shared==fresh parity failed.*example"):
            self.check()
        # Diagnostic mode (strict_parity=False) still reports legitimate regrade loss
        self.assertEqual(self.check(strict_parity=False), (1, 0, 1))

    def test_partial_and_duplicate_trials(self):
        (self.replay / "example__interrupted" / "agent").mkdir(parents=True)
        self.assertEqual(self.check(), (1, 1, 1))
        self.ids.write_text("example\nsecond\n")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.check()
        self.ids.write_text("example\n")
        shutil.copytree(self.dst, self.replay / "example__retry")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check()

    def test_invalid_trial_metadata(self):
        for change in ({"exception_info": {"exception_type": "Timeout"}},
                       {"verifier_result": {}}, {"task_checksum": "other"},
                       {"agent_info": {"name": "oracle"}}):
            with self.subTest(change=change):
                self.set_replay(**change)
                with self.assertRaises(ValueError):
                    self.check()

    def test_wrong_patch_or_failed_application(self):
        for change in ({"patch": "/other/trial/agent/model.patch"}, {"apply_rc": 1}):
            with self.subTest(change=change):
                (self.dst / "agent/replay.json").write_text(json.dumps(dict(self.evidence, **change)))
                with self.assertRaises(ValueError):
                    self.check()

    def test_empty_patch(self):
        self.patch.write_text("")
        self.evidence["patch"] = None
        self.set_replay()
        with self.assertRaisesRegex(ValueError, "empty patch"):
            self.check()
        self.set_replay(verifier_result={"rewards": {"reward": 0}})
        # Source had reward=1 while replay had reward=0 -> strict parity rejects, diagnostic allows
        with self.assertRaisesRegex(ValueError, "strict per-task shared==fresh parity failed"):
            self.check()
        self.assertEqual(self.check(strict_parity=False), (1, 0, 1))
        # When source also recorded reward=0 on empty patch, strict parity passes cleanly
        (self.src / "result.json").write_text(json.dumps(dict(self.result, verifier_result={"rewards": {"reward": 0}})))
        self.assertEqual(self.check(), (0, 0, 1))

    def test_strict_parity_rejects_swapped_equal_totals(self):
        """T-PARITY: Swapping a 1->0 and 0->1 pair keeps aggregate totals equal (1/2 == 1/2) but MUST fail!"""
        self.ids.write_text("task_a\ntask_b\n")
        # Recreate source & replay dirs cleanly with task_a (1->0) and task_b (0->1)
        shutil.rmtree(self.source)
        shutil.rmtree(self.replay)
        for task, s_rew, r_rew in (("task_a", 1, 0), ("task_b", 0, 1)):
            s_dir = self.source / f"{task}__src"
            r_dir = self.replay / f"{task}__dst"
            (s_dir / "agent").mkdir(parents=True)
            (r_dir / "agent").mkdir(parents=True)
            patch_bytes = f"diff --git a/{task}.py b/{task}.py\n".encode("utf-8")
            (s_dir / "agent" / "model.patch").write_bytes(patch_bytes)
            (s_dir / "result.json").write_text(json.dumps({
                "task_name": f"suite/{task}",
                "task_checksum": f"chk_{task}",
                "exception_info": None,
                "verifier_result": {"rewards": {"reward": s_rew}},
            }))
            (r_dir / "result.json").write_text(json.dumps({
                "task_name": f"suite/{task}",
                "task_checksum": f"chk_{task}",
                "exception_info": None,
                "agent_info": {"name": "patch-replay-agent"},
                "verifier_result": {"rewards": {"reward": r_rew}},
            }))
            (r_dir / "agent" / "replay.json").write_text(json.dumps({
                "task": task,
                "patch": f"/orig/direct/{task}__src/agent/model.patch",
                "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
                "apply_rc": 0,
            }))

        # Python API default (strict_parity=True) fails and names BOTH mismatched tasks!
        with self.assertRaises(ValueError) as ctx:
            verify(self.ids, self.source, self.replay)
        msg = str(ctx.exception)
        self.assertIn("task_a (shared=1, fresh=0)", msg)
        self.assertIn("task_b (shared=0, fresh=1)", msg)

        # CLI default AND explicit --strict-parity MUST both exit nonzero and identify both tasks
        script = Path(__file__).resolve().with_name("verify_regrade.py")
        for extra_flags in ([], ["--strict-parity"]):
            proc = subprocess.run(
                [sys.executable, str(script), "--ids", str(self.ids), *extra_flags, str(self.source), str(self.replay)],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("task_a", proc.stderr)
            self.assertIn("task_b", proc.stderr)

        # Diagnostic --no-strict-parity succeeds with 1/2 == 1/2
        proc_diag = subprocess.run(
            [sys.executable, str(script), "--ids", str(self.ids), "--no-strict-parity", str(self.source), str(self.replay)],
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc_diag.returncode, 0, proc_diag.stderr)
        self.assertIn("First pass 1/2. Fresh replay 1/2.", proc_diag.stdout)

    def test_patch_sha256_mismatch_and_attempt_counts(self):
        # Add an abandoned retry directory in source to confirm attempt transparency
        (self.source / "example__abandoned" / "agent").mkdir(parents=True)
        good_sha = hashlib.sha256(self.patch.read_bytes()).hexdigest()
        self.evidence["patch_sha256"] = good_sha
        self.set_replay()
        info = verify_detailed(self.ids, self.source, self.replay)
        self.assertEqual(info["source_attempts"], 2)
        self.assertEqual(info["replay_attempts"], 1)
        self.assertEqual(info["patch_hashes"]["example"], good_sha)

        # Corrupt patch_sha256 -> MUST fail!
        self.evidence["patch_sha256"] = "0" * 64
        self.set_replay()
        with self.assertRaisesRegex(ValueError, "patch SHA-256 mismatch"):
            self.check()


if __name__ == "__main__":
    unittest.main()
