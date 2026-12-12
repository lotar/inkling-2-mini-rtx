#!/usr/bin/env python3
"""Unit tests for benchmarks/verify_numerics_kl.py: short-prefix rejection, ordered
reasoning_content + content logprob extraction, and >=64 logprob-step capture assertion."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import verify_numerics_kl as vkl


def _make_doc(label: str, *, n_tokens_list: list[int], shift: float = 0.0, diverge_count: int = 0) -> dict:
    recs = []
    for i, n_tok in enumerate(n_tokens_list):
        div = i < diverge_count
        p_top = max(0.05, min(0.95, 0.90 - shift))
        p_alt = 1.0 - p_top - 0.02
        toks = [f"t{k}" if not (div and k == 5) else "DIFF" for k in range(n_tok)]
        steps = [
            {
                "token": t,
                "logprob": math.log(p_top),
                "top": {t: math.log(p_top), "alt": math.log(p_alt)},
            }
            for t in toks
        ]
        recs.append({
            "id": f"p{i:02d}",
            "text_sha16": "same" if not div else f"diff{i}",
            "steps": steps,
        })
    return {"label": label, "records": recs}


def _make_lp_items(prefix: str, count: int, lp: float = -0.05) -> list[dict]:
    return [
        {
            "token": f"{prefix}{i}",
            "logprob": lp,
            "top_logprobs": [
                {"token": f"{prefix}{i}", "logprob": lp},
                {"token": f"alt_{prefix}{i}", "logprob": -3.2},
            ],
        }
        for i in range(count)
    ]


class NumericsKLHygieneTests(unittest.TestCase):
    def test_one_token_degenerate_candidate_never_passes_equivalent(self):
        ref = _make_doc("R", n_tokens_list=[64] * 12)
        cand_1tok = _make_doc("DEGEN_1", n_tokens_list=[1] * 12, shift=0.0)
        res = vkl.compare_captures(ref, cand_1tok)
        self.assertEqual(res["median_first_kl_nats"], 0.0)
        self.assertEqual(res["prefix16_matched"], 0)
        self.assertEqual(res["short_cand_prompts"], 12)
        self.assertEqual(res["verdict"], "MATERIALLY_LOSSY")
        self.assertNotEqual(res["verdict"], "EQUIVALENT")

    def test_short_prefix_below_64_tokens_rejected_by_default(self):
        ref = _make_doc("R", n_tokens_list=[64] * 12)
        for bad_len in (0, 1, 15, 16, 31, 48, 63):
            with self.subTest(bad_len=bad_len):
                cand = _make_doc(f"SHORT_{bad_len}", n_tokens_list=[bad_len] * 12, shift=0.0)
                res = vkl.compare_captures(ref, cand)
                self.assertEqual(res["short_cand_prompts"], 12)
                self.assertEqual(res["prefix16_matched"], 0)
                self.assertNotEqual(res["verdict"], "EQUIVALENT")
                if bad_len == 0:
                    self.assertEqual(res["verdict"], "INSUFFICIENT_DATA")
                else:
                    self.assertEqual(res["verdict"], "MATERIALLY_LOSSY")

    def test_single_short_prompt_out_of_12_still_blocks_equivalent(self):
        ref = _make_doc("R", n_tokens_list=[64] * 12)
        cand = _make_doc("ONE_BAD", n_tokens_list=[1] + [64] * 11, shift=0.0)
        res = vkl.compare_captures(ref, cand)
        self.assertEqual(res["short_cand_prompts"], 1)
        self.assertEqual(res["prefix16_matched"], 11)
        self.assertEqual(res["verdict"], "MATERIALLY_LOSSY")

    def test_short_reference_returns_insufficient_data(self):
        ref_short = _make_doc("R_SHORT", n_tokens_list=[32] * 12)
        cand = _make_doc("A", n_tokens_list=[64] * 12)
        res = vkl.compare_captures(ref_short, cand)
        self.assertEqual(res["short_ref_prompts"], 12)
        self.assertEqual(res["verdict"], "INSUFFICIENT_DATA")

    def test_exact_64_and_96_token_candidates_pass_equivalent(self):
        ref = _make_doc("R", n_tokens_list=[96] * 12)
        for ok_len in (64, 96):
            with self.subTest(ok_len=ok_len):
                cand = _make_doc(f"OK_{ok_len}", n_tokens_list=[ok_len] * 12, shift=0.001, diverge_count=1)
                res = vkl.compare_captures(ref, cand)
                self.assertEqual(res["short_cand_prompts"], 0)
                self.assertEqual(res["prefix16_matched"], 11)
                self.assertEqual(res["verdict"], "EQUIVALENT")

    def test_explicit_min_tokens_32_override(self):
        ref = _make_doc("R", n_tokens_list=[48] * 12)
        cand_ok = _make_doc("OK_32", n_tokens_list=[32] * 12, shift=0.001, diverge_count=1)
        res_ok = vkl.compare_captures(ref, cand_ok, min_tokens=32)
        self.assertEqual(res_ok["verdict"], "EQUIVALENT")
        cand_bad = _make_doc("BAD_31", n_tokens_list=[31] * 12, shift=0.0)
        res_bad = vkl.compare_captures(ref, cand_bad, min_tokens=32)
        self.assertEqual(res_bad["verdict"], "MATERIALLY_LOSSY")

    def test_reasoning_content_logprobs_never_silently_ignored(self):
        """Ordered logprobs.reasoning_content + logprobs.content must both be parsed in order."""
        # Case 1: reasoning_content + content -> reasoning tokens come first (starting at token 0)
        choice_both = {
            "logprobs": {
                "reasoning_content": _make_lp_items("r", 50),
                "content": _make_lp_items("c", 20),
            }
        }
        steps, n_rc, n_ct = vkl._extract_token_steps_with_counts(choice_both)
        self.assertEqual((n_rc, n_ct), (50, 20))
        self.assertEqual(len(steps), 70)
        self.assertEqual(steps[0]["token"], "r0")
        self.assertEqual(steps[0]["section"], "reasoning")
        self.assertEqual(steps[49]["token"], "r49")
        self.assertEqual(steps[50]["token"], "c0")
        self.assertEqual(steps[50]["section"], "content")
        self.assertIn("r0", steps[0]["top"])
        self.assertIn("alt_r0", steps[0]["top"])

        # Case 2: reasoning_content ONLY (e.g., max_tokens hit during thinking, content=[]/None)
        choice_rc_only = {
            "logprobs": {
                "reasoning_content": _make_lp_items("think_", 64),
                "content": [],
            }
        }
        steps_rc = vkl._extract_token_steps(choice_rc_only)
        self.assertEqual(len(steps_rc), 64)
        self.assertEqual(steps_rc[0]["token"], "think_0")
        self.assertEqual(steps_rc[-1]["token"], "think_63")
        self.assertTrue(all(s["section"] == "reasoning" for s in steps_rc))

    def test_capture_enforces_min_steps_64_and_forwards_reasoning_effort(self):
        """cmd_capture must enforce >=64 ordered logprob steps and pass reasoning_effort."""
        seen_payloads: list[dict] = []

        def fake_post(url: str, payload: dict, api_key: str, timeout: float) -> dict:
            seen_payloads.append(payload)
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"reasoning": "thought", "content": "answer"},
                        "logprobs": {
                            "reasoning_content": _make_lp_items("r", 48),
                            "content": _make_lp_items("c", 20),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 32, "completion_tokens": 68},
            }

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "cap.json"
            args = argparse.Namespace(
                base_url="http://127.0.0.1:8899/v1",
                model="Inkling-2-Mini-Derisked",
                api_key="",
                label="B_ring",
                prompts_jsonl=None,
                max_prompts=2,
                max_tokens=192,
                min_steps=64,
                top_logprobs=20,
                reasoning_effort="max",
                timeout=30.0,
                out=str(out_path),
            )
            with mock.patch.object(vkl, "_http_post_json", side_effect=fake_post):
                rc = vkl.cmd_capture(args)
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_payloads), 2)
            self.assertEqual(seen_payloads[0]["reasoning_effort"], "max")
            self.assertNotIn("chat_template_kwargs", seen_payloads[0])
            doc = json.loads(out_path.read_text())
            self.assertEqual(doc["schema"], "dunno.numerics_kl.v2")
            self.assertEqual(doc["min_steps"], 64)
            self.assertEqual(doc["records"][0]["n_steps"], 68)
            self.assertEqual(doc["records"][0]["n_rc_steps"], 48)
            self.assertEqual(doc["records"][0]["n_ct_steps"], 20)

    def test_capture_rejects_fewer_than_64_logprob_steps(self):
        """cmd_capture must raise RuntimeError if reasoning_content+content yields <64 steps."""
        def fake_post_short(url: str, payload: dict, api_key: str, timeout: float) -> dict:
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"reasoning": "short", "content": "ok"},
                        "logprobs": {
                            "reasoning_content": _make_lp_items("r", 30),
                            "content": _make_lp_items("c", 10),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 32, "completion_tokens": 40},
            }

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "cap_fail.json"
            args = argparse.Namespace(
                base_url="http://127.0.0.1:8899/v1",
                model="Inkling-2-Mini-Derisked",
                api_key="",
                label="B_ring",
                prompts_jsonl=None,
                max_prompts=1,
                max_tokens=192,
                min_steps=64,
                top_logprobs=20,
                reasoning_effort="medium",
                timeout=30.0,
                out=str(out_path),
            )
            with mock.patch.object(vkl, "_http_post_json", side_effect=fake_post_short):
                with self.assertRaises(RuntimeError) as ctx:
                    vkl.cmd_capture(args)
            self.assertIn("40 logprob steps", str(ctx.exception))
            self.assertIn("min_steps=64", str(ctx.exception))
            self.assertFalse(out_path.exists())

    def test_cli_compare_rejects_degenerate_1tok_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ref_p = td_p / "ref.json"
            cand_p = td_p / "cand.json"
            out_p = td_p / "out.json"
            ref_p.write_text(json.dumps(_make_doc("R", n_tokens_list=[64] * 12)))
            cand_p.write_text(json.dumps(_make_doc("DEGEN", n_tokens_list=[1] * 12)))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(BENCH_DIR / "verify_numerics_kl.py"),
                    "compare",
                    "--ref",
                    str(ref_p),
                    "--cand",
                    str(cand_p),
                    "--json-out",
                    str(out_p),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(out_p.read_text())
            self.assertEqual(summary[0]["verdict"], "MATERIALLY_LOSSY")
            self.assertEqual(summary[0]["short_cand_prompts"], 12)


if __name__ == "__main__":
    unittest.main()
