import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("run_swebench.sh")
CONFIG = SCRIPT.with_name("mini_local.yaml")


class PilotRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name).resolve()
        self.root = self.parent / "benchmark checkout"
        tooling = self.root / "v2" / "tooling"
        tooling.mkdir(parents=True)
        # Patched host_mini_swe.py stub (contains required DUNNO try/finally + wall_time_limit_seconds markers)
        (tooling / "host_mini_swe.py").write_text(
            "# patched host_mini_swe stub\n"
            "wall_time_limit_seconds = 2940\n"
            "try:\n"
            "    pass\n"
            "finally:\n"
            "    sandbox.cancel()\n"
        )
        self.harbor = self.root / ".venv" / "bin" / "harbor"
        self.harbor.parent.mkdir(parents=True)
        self.harbor.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "print(json.dumps([os.getcwd(), sys.argv[1:], os.environ['PYTHONPATH']]))\n"
        )
        self.harbor.chmod(0o755)
        self.env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": "/existing",
            "OPENAI_API_BASE": "http://127.0.0.1:9/v1",
            "OPENAI_API_KEY": "fixture",
            "SWEBENCH_ROOT": self.root.name,
        }
        self.args = ["openai/test", "pilot", "datasets/pilot10", "1", "modal", "-i", "sample"]

    def launch(self, script=SCRIPT):
        return subprocess.run(
            [str(script), *self.args], cwd=self.parent, env=self.env,
            text=True, capture_output=True,
        )

    def check_launch(self, script, expected_timeout="300"):
        result = self.launch(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        cwd, args, pythonpath = json.loads(result.stdout)
        self.assertEqual(Path(cwd), self.root)
        self.assertEqual(pythonpath, f"{self.root}/v2/tooling:/existing")
        self.assertEqual(args, [
            "run", "-p", "datasets/pilot10", "-e", "modal", "-n", "1",
            "-a", "host_mini_swe:HostMiniSweAgent", "-m", "openai/test",
            "--ak", f"config_file={script.parent / CONFIG.name}",
            "--ak", f"command_timeout={expected_timeout}",
            "--job-name", "pilot", "-i", "sample",
        ])

    def test_separate_checkouts(self):
        self.check_launch(SCRIPT)

    def test_command_timeout_default_300_and_stock_override_60(self):
        self.env.pop("COMMAND_TIMEOUT", None)
        self.check_launch(SCRIPT, expected_timeout="300")
        self.env["COMMAND_TIMEOUT"] = "60"
        self.check_launch(SCRIPT, expected_timeout="60")

    def test_existing_local_configs_install(self):
        del self.env["SWEBENCH_ROOT"]
        local_configs = self.root / "local_configs"
        local_configs.mkdir()
        script = Path(shutil.copy2(SCRIPT, local_configs))
        shutil.copy2(CONFIG, local_configs)
        self.check_launch(script)

    def test_missing_checkout(self):
        self.env["SWEBENCH_ROOT"] = "absent"
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Set SWEBENCH_ROOT", result.stderr)

    def test_missing_harbor(self):
        self.harbor.unlink()
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Install Harbor", result.stderr)

    def test_missing_config(self):
        script = Path(shutil.copy2(SCRIPT, self.parent))
        result = self.launch(script)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected mini_local.yaml", result.stderr)

    def test_unpatched_host_mini_swe_fails_loudly(self):
        (self.root / "v2" / "tooling" / "host_mini_swe.py").write_text("# unpatched upstream stub\n")
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is unpatched", result.stderr)
        self.assertIn("host_mini_swe_try_finally.patch", result.stderr)

    def test_prefers_host_mini_swe_patched_module_when_present(self):
        (self.root / "v2" / "tooling" / "host_mini_swe.py").write_text("# unpatched upstream\n")
        (self.root / "v2" / "tooling" / "host_mini_swe_patched.py").write_text(
            "wall_time_limit_seconds = 2940\ntry:\n    pass\nfinally:\n    sandbox.cancel()\n"
        )
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        _, args, _ = json.loads(result.stdout)
        self.assertIn("host_mini_swe_patched:HostMiniSweAgent", args)
        self.assertIn("yaml_sha256=", result.stderr)
        self.assertIn("prompt_cache_disk=OFF", result.stderr)

    def test_allow_unpatched_explicit_override(self):
        (self.root / "v2" / "tooling" / "host_mini_swe.py").write_text("# unpatched upstream\n")
        self.env["ALLOW_UNPATCHED_HOST_MINI_SWE"] = "1"
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING: running unpatched", result.stderr)


if __name__ == "__main__":
    unittest.main()
