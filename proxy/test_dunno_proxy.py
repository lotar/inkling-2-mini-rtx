#!/usr/bin/env python3
"""Comprehensive Offline Test Suite for dunno_proxy.py (100% Mac-local, stdlib-only).

Spins up isolated ephemeral-port mock HTTP backends (Primary & Secondary) and proxy servers
on 127.0.0.1:0 — zero contact with live GPU endpoints or Docker/Harbor jobs.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

# Ensure local module import works under `python3 -I -m unittest`
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import dunno_proxy as dp


# ---------------------------------------------------------------------------
# Mock Upstream Helpers (SSE & JSON, Ephemeral Local Ports)
# ---------------------------------------------------------------------------

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}


def make_completion(
    *,
    content: str = "",
    reasoning: str = "thinking briefly",
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    finish_reason: Optional[str] = None,
    r_lp: float = -0.20,
    c_lp: float = -0.10,
    ptok: int = 1000,
    cached_tokens: int = 960,
    rtok: int = 120,
    ctok: int = 160,
    model: str = "Inkling-2-Mini",
) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    fin = finish_reason if finish_reason is not None else ("tool_calls" if tool_calls else "stop")
    r_lps = [{"token": "t", "logprob": r_lp} for _ in range(max(1, min(20, rtok)))] if reasoning else []
    c_lps = [{"token": "a", "logprob": c_lp} for _ in range(6)] if content else []
    lp_obj: Dict[str, Any] = {}
    if r_lps:
        lp_obj["reasoning_content"] = r_lps
    if c_lps:
        lp_obj["content"] = c_lps
    ch: Dict[str, Any] = {"index": 0, "message": msg, "finish_reason": fin}
    if lp_obj:
        ch["logprobs"] = lp_obj
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [ch],
        "usage": {
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "total_tokens": ptok + ctok,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": rtok},
        },
    }


def bash_tc(cmd: str, call_id: str = "call_1", tool_name: str = "bash") -> List[Dict[str, Any]]:
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": json.dumps({"command": cmd})},
        }
    ]


class MockBackend:
    """Thread-safe ephemeral mock OpenAI backend supporting JSON, SSE, delays, and scripted handlers."""

    def __init__(
        self,
        *,
        models: Optional[List[str]] = None,
        health_payload: Optional[Dict[str, Any]] = None,
        handler: Optional[Callable[[Dict[str, Any], int], Any]] = None,
    ) -> None:
        self.models = models or ["Inkling-2-Mini-Derisked"]
        self.health_payload = health_payload if health_payload is not None else {"status": "ok", "has_0079": True}
        self.handler = handler
        self._lock = threading.Lock()
        self.requests: List[Dict[str, Any]] = []
        self.cancelled_count = 0
        self._server = self._start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def _start(self) -> http.server.ThreadingHTTPServer:
        parent = self

        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *a: Any) -> None:
                pass

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                self.close_connection = True

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    return self._send_json(200, parent.health_payload)
                if self.path.rstrip("/") == "/v1/models":
                    return self._send_json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in parent.models]})
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(clen)) if clen > 0 else {}
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})

                spec = parent.handler(body, idx) if parent.handler else make_completion(content="FINAL_ANSWER: 42")

                # Special SSE raw streaming spec: ("sse", [chunk_dicts_or_delays...])
                if isinstance(spec, tuple) and spec[0] == "sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        for item in spec[1]:
                            if isinstance(item, (int, float)):
                                time.sleep(float(item))
                                continue
                            if isinstance(item, bytes):
                                self.wfile.write(item)
                            elif item == "[DONE]":
                                self.wfile.write(b"data: [DONE]\n\n")
                            else:
                                self.wfile.write(b"data: " + json.dumps(item).encode("utf-8") + b"\n\n")
                            self.wfile.flush()
                    except Exception:
                        with parent._lock:
                            parent.cancelled_count += 1
                    self.close_connection = True
                    return

                if isinstance(spec, tuple) and isinstance(spec[0], int):
                    code, payload = spec[0], spec[1]
                    return self._send_json(code, payload)

                return self._send_json(200, spec)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return srv

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class RunningProxy:
    """Context manager spinning up dunno_proxy on an ephemeral local port."""

    def __init__(self, cfg: dp.DunnoProxyConfig) -> None:
        cfg.port = 0
        cfg.verbose = False
        self.cfg = cfg
        self.server, self.state = dp.create_server(cfg)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def get_json(self, path: str, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
        req = urllib.request.Request(self.url + path, headers=headers or {}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            finally:
                e.close()

    def post_json(self, path: str, body: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            finally:
                e.close()

    def post_sse(self, path: str, body: Dict[str, Any]) -> Tuple[int, List[str]]:
        host, port = self.server.server_address
        conn = http.client.HTTPConnection(host, port, timeout=15)
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        lines = [ln.decode("utf-8", "replace").strip() for ln in resp.readlines() if ln.strip()]
        status = resp.status
        conn.close()
        return status, lines

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _agent_msgs(turns: List[Tuple[str, str]], system: str = "You are a coding agent.", task: str = "Fix the bug in app.") -> List[Dict[str, Any]]:
    """Build a tool-calling agent conversation from [(bash_cmd, tool_obs_str), ...]."""
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]
    for idx, (cmd, obs) in enumerate(turns, 1):
        cid = f"call_{idx}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": bash_tc(cmd, call_id=cid)})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": obs})
    return msgs


# ---------------------------------------------------------------------------
# 1. CLI, Config, Endpoints & Auth Tests
# ---------------------------------------------------------------------------

class TestEndpointsAndAuth(unittest.TestCase):
    def test_01_health_endpoint_5090_and_6000(self):
        b1 = MockBackend(health_payload={"status": "ok", "has_0079": True})
        b2 = MockBackend(health_payload={"status": "ok", "has_0079": True})
        p5090 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        p6000 = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b1.url, secondary_backend=b2.url, engine_has_0079="0"))
        try:
            st1, h1 = p5090.get_json("/health")
            self.assertEqual(st1, 200)
            self.assertEqual(h1["service"], "dunno-proxy")
            self.assertEqual(h1["brand"], "DUNNO")
            self.assertEqual(h1["full_name"], "Deep Unified Neural Network Optimizer")
            self.assertEqual(h1["based_on"], "tensorfold")
            self.assertEqual(h1["release"], "1.0.2")
            self.assertEqual(h1["version"], "dunno-proxy/1.0.2")
            self.assertEqual(h1["profile"], "5090")
            self.assertTrue(h1["engine_has_0079"])
            self.assertFalse(h1["dual_checkpoint_enabled"])
            self.assertFalse(h1["allow_arbiter"])

            st2, h2 = p6000.get_json("/health")
            self.assertEqual(st2, 200)
            self.assertEqual(h2["version"], "dunno-proxy/1.0.2")
            self.assertEqual(h2["profile"], "6000")
            self.assertFalse(h2["engine_has_0079"])
            self.assertTrue(h2["dual_checkpoint_enabled"])
            self.assertEqual(h2["secondary_backend"], b2.url)
        finally:
            p5090.close()
            p6000.close()
            b1.close()
            b2.close()

    def test_02_models_endpoint_proxies_and_adds_aliases(self):
        b1 = MockBackend(models=["Inkling-2-Mini-Derisked"])
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, data = proxy.get_json("/v1/models")
            self.assertEqual(st, 200)
            ids = {m["id"] for m in data["data"]}
            self.assertIn("Inkling-2-Mini-Derisked", ids)
            self.assertIn("Inkling-2-Mini-Derisked-auto", ids)
            self.assertIn("Inkling-2-Mini-Derisked-consensus", ids)
            self.assertIn("Inkling-2-Mini-Derisked-direct", ids)
        finally:
            proxy.close()
            b1.close()

    def test_03_metrics_endpoint_tracks_counters(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat README.md", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            mst, metrics = proxy.get_json("/metrics")
            self.assertEqual(mst, 200)
            self.assertEqual(metrics["total_requests"], 1)
            self.assertEqual(metrics["agent_requests"], 1)
            self.assertEqual(metrics["tier_counts"]["tier0"], 1)
            self.assertEqual(metrics["upstream_calls_primary"], 1)
            self.assertGreater(metrics["cache_hit_ratio"], 0.9)
        finally:
            proxy.close()
            b1.close()

    def test_04_bearer_auth_enforcement_and_health_bypass(self):
        b1 = MockBackend()
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, api_key="secret-xyz", engine_has_0079="1"))
        try:
            st_h, _ = proxy.get_json("/health")
            self.assertEqual(st_h, 200)
            st_no, _ = proxy.get_json("/metrics")
            self.assertEqual(st_no, 401)
            st_bad, _ = proxy.get_json("/metrics", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(st_bad, 401)
            st_ok, _ = proxy.get_json("/metrics", headers={"Authorization": "Bearer secret-xyz"})
            self.assertEqual(st_ok, 200)
        finally:
            proxy.close()
            b1.close()

    def test_05_cli_parser_and_env_overrides(self):
        parser = dp.build_arg_parser()
        args = parser.parse_args([
            "--profile", "6000",
            "--port", "9999",
            "--backend", "http://127.0.0.1:8889",
            "--secondary-backend", "http://127.0.0.1:8890",
            "--engine-has-0079", "1",
        ])
        with mock.patch.dict(os.environ, {"TIER0_BUDGET": "1536", "LATE_TURN_THRESHOLD": "88", "PRESUBMIT_MAX_INTERCEPTS": "2"}):
            cfg = dp.DunnoProxyConfig.from_env({
                "profile": args.profile,
                "port": args.port,
                "backend": args.backend,
                "secondary_backend": args.secondary_backend,
                "engine_has_0079": args.engine_has_0079,
            })
        self.assertEqual(cfg.profile, "6000")
        self.assertEqual(cfg.port, 9999)
        self.assertTrue(cfg.has_dual_checkpoint)
        self.assertEqual(cfg.tier0_budget, 1536)
        self.assertEqual(cfg.late_turn_threshold, 88)
        with mock.patch.dict(os.environ, {"DUNNO_API_KEY": "dnk_primary", "TENSORFOLD_API_KEY": "tf_legacy"}, clear=False):
            cfg_key = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertEqual(cfg_key.api_key, "dnk_primary")
        with mock.patch.dict(os.environ, {"TENSORFOLD_API_KEY": "tf_legacy"}, clear=True):
            cfg_fb = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertEqual(cfg_fb.api_key, "tf_legacy")


# ---------------------------------------------------------------------------
# 2. 4-Tier Turn Classifier Accuracy Tests
# ---------------------------------------------------------------------------

class TestTurnClassifier(unittest.TestCase):
    def setUp(self):
        self.cfg = dp.DunnoProxyConfig(profile="5090")

    def test_06_initial_turn_is_tier1_never_starved(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix bug"}]
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 1)
        self.assertEqual(sig.reason, "initial_turn")

    def test_07_clean_inspection_turn_is_tier0(self):
        msgs = _agent_msgs([
            ("ls -la src/", '{"returncode": 0, "output": "main.py"}'),
            ("grep -n foo src/main.py", '{"returncode": 0, "output": "12: def foo():"}'),
        ])
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 0)
        self.assertEqual(sig.last_cmd_kind, "read")
        self.assertTrue(sig.has_clean_exit)

    def test_08_clean_edit_turn_is_tier1_and_marks_unverified(self):
        msgs = _agent_msgs([
            ("cat src/app.py", '{"returncode": 0, "output": "x=1"}'),
            ("sed -i 's/x=1/x=2/' src/app.py", '{"returncode": 0, "output": ""}'),
        ])
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 1)
        self.assertTrue(sig.has_edit_in_history)
        self.assertFalse(sig.verified_since_last_edit)

    def test_09_nonzero_exit_after_edit_triggers_tier2(self):
        msgs = _agent_msgs([
            ("sed -i 's/a/b/' src/app.py", '{"returncode": 0, "output": ""}'),
            ("pytest tests/test_app.py", '{"returncode": 1, "output": "FAILED tests/test_app.py::test_x - AssertionError"}'),
        ])
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "post_edit_failure")
        self.assertIn("pytest tests/test_app.py", sig.last_failed_cmds)

    def test_10_stuck_repeated_command_triggers_tier2(self):
        msgs = _agent_msgs([
            ("grep -rn missing_symbol src/", '{"returncode": 0, "output": ""}'),
            ("grep -rn missing_symbol src/", '{"returncode": 0, "output": ""}'),
        ])
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "stuck_repeated_cmd_or_error")
        self.assertTrue(sig.repeated_cmd_or_error)

    def test_11_consecutive_poll_sleep_turns_trigger_tier2(self):
        msgs = _agent_msgs([
            ("sleep 55 && tail -n 20 /tmp/build.log", '{"returncode": 0, "output": "building..."}'),
            ("sleep 55 && tail -n 20 /tmp/build.log", '{"returncode": 0, "output": "still building..."}'),
        ])
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "consecutive_poll_loop")
        self.assertEqual(sig.consecutive_poll_turns, 2)

    def test_12_late_trajectory_wrapup_triggers_tier2(self):
        turns = [("sed -i 's/a/b/' f.txt", '{"returncode": 0, "output": ""}')]
        turns += [(f"cat file_{i}.txt", '{"returncode": 0, "output": "ok"}') for i in range(91)]
        msgs = _agent_msgs(turns)
        sig = dp.classify_agent_turn(msgs, self.cfg)
        self.assertEqual(sig.assistant_turns, 92)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "late_trajectory_wrapup")

    def test_13_text_bash_vs_normal_chat_detection(self):
        text_bash_body = {
            "model": "Inkling",
            "messages": [
                {"role": "system", "content": "Emit COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT when finished."},
                {"role": "user", "content": "Solve task"},
            ],
        }
        is_ag, fmt = dp.is_agent_mode(text_bash_body)
        self.assertTrue(is_ag)
        self.assertEqual(fmt, "text_bash")

        normal_chat_body = {
            "model": "Inkling",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        }
        is_ag2, fmt2 = dp.is_agent_mode(normal_chat_body)
        self.assertFalse(is_ag2)
        self.assertEqual(fmt2, "chat")


# ---------------------------------------------------------------------------
# 3. KV-Prefix Invariance Tests
# ---------------------------------------------------------------------------

class TestKVPrefixInvariance(unittest.TestCase):
    def test_14_kv_invariant_constant_auto_effort_with_0079(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", deep_turn_max_effort=False))
        try:
            # Turn 0 (Initial planning turn -> 12288)
            m0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix"}]
            # Turn 2+ (Tier 0 routine clean read -> 1024)
            m1 = _agent_msgs([
                ("ls -la", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            # Post-edit failure (1x error -> 20480)
            m2 = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            for m in (m0, m1, m2):
                st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m, "tools": [BASH_TOOL], "max_tokens": 32768})
                self.assertEqual(st, 200)

            efforts = [r["body"].get("reasoning_effort") for r in b1.requests]
            self.assertTrue(all(e == "auto" for e in efforts), f"reasoning_effort flipped: {efforts}")
            budgets = [r["body"].get("adaptive_min_budget") for r in b1.requests]
            self.assertEqual(budgets[0], 12288)  # Initial planning turn
            self.assertEqual(budgets[1], 1024)   # Routine Tier 0 exploration
            self.assertEqual(budgets[2], 20480)  # Post-error recovery
        finally:
            proxy.close()
            b1.close()

    def test_15_kv_invariant_constant_max_effort_v6o_fallback(self):
        b1 = MockBackend(
            health_payload={"status": "ok", "has_0079": False},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")),
        )
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="0"))
        try:
            m0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix"}]
            m1 = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            m2 = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            for m in (m0, m1, m2):
                st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m, "tools": [BASH_TOOL], "max_tokens": 32768})
                self.assertEqual(st, 200)

            efforts = [r["body"].get("reasoning_effort") for r in b1.requests]
            self.assertTrue(all(e == "max" for e in efforts), f"v6o fallback reasoning_effort flipped: {efforts}")
            tbs = [r["body"].get("thinking_budget") for r in b1.requests]
            self.assertEqual(tbs[0], 4096)   # Tier 1
            self.assertEqual(tbs[1], 1024)   # Tier 0
            self.assertEqual(tbs[2], 20480)  # Tier 2
            self.assertTrue(all("adaptive_min_budget" not in r["body"] for r in b1.requests))
        finally:
            proxy.close()
            b1.close()

    def test_16_auto_detect_0079_runtime_400_fallback(self):
        def _handler(body, i):
            if body.get("reasoning_effort") == "auto":
                return (400, {"error": {"message": "invalid reasoning_effort: 'auto' unsupported"}})
            return make_completion(tool_calls=bash_tc("pwd"))

        b1 = MockBackend(health_payload={"status": "ok"}, handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="auto"))
        try:
            msgs = _agent_msgs([
                ("ls -la", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertFalse(proxy.state.engine_has_0079())
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "max")
            self.assertEqual(b1.requests[1]["body"]["thinking_budget"], 1024)
        finally:
            proxy.close()
            b1.close()

    def test_17_canonicalize_tools_and_historical_tool_args_and_json_repair(self):
        raw_body = {
            "model": "Inkling",
            "tools": [
                {"type": "function", "function": {"name": "z_tool", "parameters": {"b": 1, "a": 2}}},
                {"type": "function", "function": {"name": "a_tool", "parameters": {"y": 1, "x": 2}}},
            ],
            "messages": [
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{ "b": 2, "a": 1, }'}}
                ]}
            ],
        }
        canon, changed = dp.canonicalize_request(raw_body)
        self.assertTrue(changed)
        self.assertEqual([t["function"]["name"] for t in canon["tools"]], ["a_tool", "z_tool"])
        self.assertEqual(canon["messages"][0]["tool_calls"][0]["function"]["arguments"], '{"a":1,"b":2}')


# ---------------------------------------------------------------------------
# 4. Tier-0 Suppression & Tier-1 Escalation Tests
# ---------------------------------------------------------------------------

class TestTier0AndTier1(unittest.TestCase):
    def test_18_tier0_suppresses_deepconf_fanout(self):
        # Even with very low logprob (-1.5) and high rtok (8000), Tier 0 must stay N=1!
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("cat b.py"), r_lp=-1.50, rtok=8000))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["dunno_meta"]["route"], "tier0_deepconf_suppressed")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["tier0_deepconf_suppressed"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_19_tier0_invalid_tool_call_triggers_single_clean_retry(self):
        def _handler(body, i):
            if i == 0:
                bad_tc = [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{broken json"}}]
                return make_completion(tool_calls=bad_tc)
            return make_completion(tool_calls=bash_tc("cat fixed.py"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)  # Only 1x retry, NOT N=3 fanout
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "cat fixed.py")
            self.assertEqual(b1.requests[1]["body"]["adaptive_min_budget"], 12288)
        finally:
            proxy.close()
            b1.close()

    def test_20_tier0_submit_still_triggers_tier3_presubmit_gate(self):
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
            # Audit call
            return make_completion(content="APPROVE")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_audit_enable=True))
        try:
            msgs = _agent_msgs([("git status", '{"returncode": 0, "output": "clean"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("approved"))
        finally:
            proxy.close()
            b1.close()

    def test_21_tier1_confident_fast_path_n1(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest"), r_lp=-0.15, rtok=300))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["dunno_meta"]["route"], "tier1_fast_path")
        finally:
            proxy.close()
            b1.close()

    def test_22_tier1_severe_low_confidence_escalates_posthoc(self):
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("pytest -q"), r_lp=-1.50, rtok=400)
            return make_completion(tool_calls=bash_tc("pytest -v tests/"), r_lp=-0.15, rtok=200)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(b1.requests), 3)
            self.assertIn("tier1_escalated:tier1_low_confidence", resp["dunno_meta"]["route"])
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "pytest -v tests/")
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 5. 5090 Tier-2 Consensus, Quorum-2 Early Cancel & Action Arbiter Tests
# ---------------------------------------------------------------------------

class TestProfile5090Consensus(unittest.TestCase):
    def test_23_5090_n3_quorum2_early_cancel_kills_straggler(self):
        lock = threading.Lock()
        counter = [0]

        def _handler(body, _idx):
            with lock:
                n = counter[0]
                counter[0] += 1
            if n < 2:
                return make_completion(tool_calls=bash_tc("pytest tests/test_core.py"), r_lp=-0.18)
            # Slow straggler streaming slowly for 4 seconds — must be cancelled immediately!
            chunk1 = {"id": "slow", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "slow..."}}]}
            return ("sse", [chunk1, 1.5, chunk1, 1.5, chunk1, "[DONE]"])

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' core.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED test_core"}'),
            ])
            t0 = time.time()
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            elapsed = time.time() - t0
            self.assertEqual(st, 200)
            self.assertLess(elapsed, 1.2, f"Quorum-2 early cancel did not abort slow lane! elapsed={elapsed:.2f}s")
            self.assertIn(":q2", resp["dunno_meta"]["route"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["quorum2_early_cancels"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_24_5090_3way_split_invokes_action_arbiter(self):
        cmds = ["pytest tests/test_a.py", "pytest tests/test_b.py", "git diff core.py"]

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "action arbiter" in sys_txt.lower():
                return make_completion(content="Candidate 2 targets the failing module.\nCHOICE: 2")
            return make_completion(tool_calls=bash_tc(cmds[i % 3]), r_lp=-0.20)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", allow_arbiter=True))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' core.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 4)  # 3 candidates + 1 arbiter
            self.assertTrue(resp["dunno_meta"]["vote"].startswith("arbiter:"))
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn(args["command"], cmds)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["arbiter_calls"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_25_bash_action_canonicalization_merges_comments_keeps_edits_distinct(self):
        k1 = dp.normalize_bash_command("# check tests\npytest   -q   tests/a.py\n")
        k2 = dp.normalize_bash_command("pytest -q tests/a.py")
        self.assertEqual(k1, k2)

        e1 = dp.normalize_bash_command("cat <<'EOF' > app.py\nprint(1)\nEOF")
        e2 = dp.normalize_bash_command("cat <<'EOF' > app.py\nprint(2)\nEOF")
        self.assertNotEqual(e1, e2)


# ---------------------------------------------------------------------------
# 6. 6000 Dual-Checkpoint Heterogeneous Consensus Tests
# ---------------------------------------------------------------------------

class TestProfile6000DualCheckpoint(unittest.TestCase):
    def _tier2_msgs(self):
        return _agent_msgs([
            ("sed -i 's/1/2/' mod.py", '{"returncode": 0, "output": ""}'),
            ("pytest", '{"returncode": 1, "output": "FAILED test_mod"}'),
        ])

    def test_26_6000_dual_ab_fast_agreement_commits_at_n2(self):
        b_a = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -k test_mod")))
        b_b = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("# run failing test\npytest  -k  test_mod")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 1)
            self.assertEqual(len(b_b.requests), 1)
            self.assertIn("dual_fast_agree_n2", resp["dunno_meta"]["route"])
            self.assertEqual(resp["dunno_meta"]["n_samples"], 2)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["dual_fast_agreements"], 1)
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_27_6000_dual_disagree_spawns_a2_quorum2_skips_b2(self):
        def _ha(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("cat mod.py"))
            return make_completion(tool_calls=bash_tc("pytest -vv tests/test_mod.py"))

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -vv tests/test_mod.py")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 2)  # A + A2
            self.assertEqual(len(b_b.requests), 1)  # B only (B2 skipped by Quorum-2!)
            self.assertIn("dual_quorum2_n3", resp["dunno_meta"]["route"])
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "pytest -vv tests/test_mod.py")
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_28_6000_dual_full_4way_split_runs_b2_and_arbiter(self):
        def _ha(body, i):
            return make_completion(tool_calls=bash_tc(f"cat file_a_{i}.py"))

        def _hb(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "action arbiter" in sys_txt.lower():
                return make_completion(content="CHOICE: 2")
            return make_completion(tool_calls=bash_tc(f"cat file_b_{i}.py"))

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=_hb)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1", allow_arbiter=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 2)  # A + A2
            self.assertEqual(len(b_b.requests), 3)  # B + B2 + Arbiter (prefers secondary)
            self.assertIn("dual_wave2_n4", resp["dunno_meta"]["route"])
            self.assertTrue(resp["dunno_meta"]["vote"].startswith("arbiter:"))
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_29_6000_without_secondary_degrades_gracefully_to_5090_n3(self):
        b_a = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -x")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend="", engine_has_0079="1"))
        try:
            self.assertFalse(proxy.cfg.has_dual_checkpoint)
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": self._tier2_msgs(), "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(b_a.requests), 2)
            self.assertNotIn("dual_", resp["dunno_meta"]["route"])
        finally:
            proxy.close()
            b_a.close()


# ---------------------------------------------------------------------------
# 7. Anti-Repeat & Anti-Poll Candidate Scoring Tests
# ---------------------------------------------------------------------------

class TestAntiRepeatAndAntiPoll(unittest.TestCase):
    def test_30_anti_repeat_penalizes_already_failed_command(self):
        # 2 candidates repeat the exact failed command, 1 proposes a new diagnostic command!
        def _handler(body, i):
            if i < 2:
                return make_completion(tool_calls=bash_tc("pytest tests/test_bad.py"), r_lp=-0.10)
            return make_completion(tool_calls=bash_tc("python3 -c 'import app; print(app)'"), r_lp=-0.35)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_bad.py", '{"returncode": 1, "output": "FAILED tests/test_bad.py"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # The 2 penalized repeats must NOT early-commit or outvote the non-repeating candidate!
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "python3 -c 'import app; print(app)'")
            _, metrics = proxy.get_json("/metrics")
            self.assertGreaterEqual(metrics["anti_repeat_penalties"], 2)
        finally:
            proxy.close()
            b1.close()

    def test_31_anti_poll_penalizes_sleep_and_blocks_quorum_commit(self):
        def _handler(body, i):
            if i < 2:
                return make_completion(tool_calls=bash_tc("sleep 55 && tail /tmp/build.log"), r_lp=-0.05)
            return make_completion(tool_calls=bash_tc("cat /tmp/build.log | tail -n 100"), r_lp=-0.30)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", disable_stuck_quorum=False))
        try:
            msgs = _agent_msgs([
                ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
                ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "cat /tmp/build.log | tail -n 100")
            _, metrics = proxy.get_json("/metrics")
            self.assertGreaterEqual(metrics["anti_poll_penalties"], 2)
        finally:
            proxy.close()
            b1.close()

    def test_32_no_false_anti_poll_when_previous_turn_was_not_poll(self):
        cfg = dp.DunnoProxyConfig(profile="5090")
        state = dp.RuntimeState(cfg)
        msgs = _agent_msgs([("pytest", '{"returncode": 0, "output": "ok"}')])
        sig = dp.classify_agent_turn(msgs, cfg)
        self.assertEqual(sig.consecutive_poll_turns, 0)
        cand = {
            "valid_action": True, "syntax_error": False, "tc_valid": True,
            "natural": True, "panic": False, "r_mean": -0.2, "r_tail512": -0.2,
            "p_ans": 0.9, "norm_cmd": "sleep 5", "action_kind": "poll",
            "weight": 0.0, "penalized": False, "penalty_reason": "",
        }
        dp._apply_agent_penalties_and_weights([cand], sig, state, "tool_calls")
        self.assertFalse(cand["penalized"])
        self.assertGreater(cand["weight"], 0.8)


# ---------------------------------------------------------------------------
# 8. Tier-3 Pre-Submit Adversarial Audit Gate Tests
# ---------------------------------------------------------------------------

class TestTier3PreSubmitAudit(unittest.TestCase):
    def test_33_presubmit_approve_passes_submit_through(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 0, "output": "10 passed"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args["command"])
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("approved"))
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_audits"], 1)
            self.assertEqual(metrics["presubmit_approvals"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_34_presubmit_intercept_tool_calls_format_safe(self):
        custom_tool = {
            "type": "function",
            "function": {
                "name": "shell",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
            },
        }

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="INTERCEPT: Tests were not run after the final edit.\n```bash\npytest -q && git diff --stat\n```")
            return make_completion(tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"cmd": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})},
            }])

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [custom_tool]})
            self.assertEqual(st, 200)
            ch0 = resp["choices"][0]
            self.assertEqual(ch0["finish_reason"], "tool_calls")
            tcs = ch0["message"]["tool_calls"]
            self.assertEqual(tcs[0]["function"]["name"], "shell")
            parsed = json.loads(tcs[0]["function"]["arguments"])
            self.assertEqual(parsed, {"cmd": "pytest -q && git diff --stat"})
            ok_tc, _, _ = dp.canonicalize_tool_calls(tcs)
            self.assertTrue(ok_tc)
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("intercepted#1"))
        finally:
            proxy.close()
            b1.close()

    def test_35_presubmit_intercept_text_bash_format_safe(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="INTERCEPT: Verify edge case.\n```bash\npython3 -m unittest\n```")
            return make_completion(content="Done!\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = [
                {"role": "system", "content": "Emit COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT when done."},
                {"role": "user", "content": "Fix parser bug"},
                {"role": "assistant", "content": "```bash\nsed -i 's/a/b/' p.py\n```"},
                {"role": "user", "content": "returncode: 0"},
            ]
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs})
            self.assertEqual(st, 200)
            ch0 = resp["choices"][0]
            self.assertEqual(ch0["finish_reason"], "stop")
            self.assertNotIn("tool_calls", ch0["message"])
            self.assertIn("```bash\npython3 -m unittest\n```", ch0["message"]["content"])
        finally:
            proxy.close()
            b1.close()

    def test_36_presubmit_hard_max2_intercept_cap_never_traps(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="INTERCEPT: Check once more.\n```bash\ngit status\n```")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True, presubmit_max_intercepts=2))
        try:
            msgs = _agent_msgs(
                [("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')],
                task="Unique task fingerprint for cap test",
            )
            # 1st submit -> intercepted
            _, r1 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertTrue(r1["dunno_meta"]["audit"].startswith("intercepted#1"))
            # 2nd submit -> intercepted
            _, r2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertTrue(r2["dunno_meta"]["audit"].startswith("intercepted#2"))
            # 3rd submit -> MUST bypass cap and emit original submit!
            _, r3 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(r3["dunno_meta"]["audit"], "cap_bypass:2")
            args3 = json.loads(r3["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args3["command"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_intercepts"], 2)
            self.assertEqual(metrics["presubmit_cap_bypasses"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_37_6000_dual_routes_presubmit_audit_to_secondary_and_surfaces_red_flags(self):
        captured_audit_prompts: List[str] = []

        def _ha(body, i):
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        def _hb(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured_audit_prompts.append(body["messages"][1]["content"])
                return make_completion(content="INTERCEPT: Remove /tmp/shim replace hack.\n```bash\ngit diff go.mod\n```")
            return make_completion(tool_calls=bash_tc("git status"))

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=_hb)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([
                ("go mod edit -replace example.com/pkg=/tmp/shim/", '{"returncode": 0, "output": ""}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(captured_audit_prompts), 1)
            self.assertIn("unverified_edit=True", captured_audit_prompts[0])
            self.assertIn("dirty_shim_red_flag=True", captured_audit_prompts[0])
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("intercepted#1"))
        finally:
            proxy.close()
            b_a.close()
            b_b.close()


# ---------------------------------------------------------------------------
# 9. Non-Tool / General Chat & Reasoning Mode Tests
# ---------------------------------------------------------------------------

class TestNonToolMode(unittest.TestCase):
    def test_38_5090_nontool_auto_fast_path_n1(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(content="FINAL_ANSWER: 42", r_lp=-0.10, rtok=150))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            body = {"model": "Inkling", "reasoning_effort": "auto", "messages": [{"role": "user", "content": "6 * 7?"}]}
            st, resp = proxy.post_json("/v1/chat/completions", body)
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(resp["dunno_meta"]["mode"], "nontool_fast_path")
        finally:
            proxy.close()
            b1.close()

    def test_39_5090_nontool_v6o_low_to_max_escalation_on_syntax_error(self):
        def _handler(body, i):
            if body.get("reasoning_effort") == "low":
                return make_completion(content="```python\ndef f(:\n    return 1\n```", r_lp=-0.10, rtok=100)
            return make_completion(content="```python\ndef f():\n    return 1\n```", r_lp=-0.12, rtok=300)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="0"))
        try:
            body = {"model": "Inkling", "reasoning_effort": "auto", "messages": [{"role": "user", "content": "Write f()"}]}
            st, resp = proxy.post_json("/v1/chat/completions", body)
            self.assertEqual(st, 200)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "low")
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "max")
            self.assertIn("def f():", resp["choices"][0]["message"]["content"])
            self.assertIn("python_syntax_error", resp["dunno_meta"]["escalation_reasons"])
        finally:
            proxy.close()
            b1.close()

    def test_40_6000_nontool_dual_gated_v2_fast_vs_escalate(self):
        def _ha(body, i):
            if i == 0:
                return make_completion(content="FINAL_ANSWER: 10", r_lp=-0.10, rtok=100)
            if i == 1:
                # Uncertain on 2nd request -> triggers dual escalation
                return make_completion(content="FINAL_ANSWER: 99", r_lp=-1.40, rtok=200)
            return make_completion(content="FINAL_ANSWER: 100", r_lp=-0.15, rtok=200)

        b_a = MockBackend(handler=_ha)
        b_b = MockBackend(handler=lambda body, i: make_completion(content="FINAL_ANSWER: 100", r_lp=-0.12, rtok=200))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            # Request 1: fast-path N=1 on Primary (Secondary untouched!)
            st1, r1 = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": [{"role": "user", "content": "5+5?"}]})
            self.assertEqual(st1, 200)
            self.assertEqual(len(b_b.requests), 0)
            self.assertEqual(r1["dunno_meta"]["mode"], "nontool_fast_path")

            # Request 2: uncertain Primary -> escalates to Secondary + A2 -> Quorum-2 picks 100!
            st2, r2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": [{"role": "user", "content": "Hard math"}]})
            self.assertEqual(st2, 200)
            self.assertEqual(len(b_b.requests), 1)
            self.assertIn("100", r2["choices"][0]["message"]["content"])
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_41_nontool_run_python_and_v57_empty_answer_escape_hatch(self):
        def _handler(body, i):
            has_py_tool = bool(body.get("tools"))
            if has_py_tool:
                # Simulate all run_python candidates truncating empty!
                return make_completion(content="", reasoning="running out of budget...", finish_reason="length", rtok=4096)
            # Closed-book escape hatch (use_py=False -> no tools!) succeeds cleanly!
            return make_completion(content="FINAL_ANSWER: 777", reasoning="direct solve", finish_reason="stop", rtok=200)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", nontool_py_tool=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "Compute X"}]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["dunno_meta"]["mode"], "nontool_py_empty_escape_hatch")
            self.assertIn("777", resp["choices"][0]["message"]["content"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["py_escape_hatches"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_42_nontool_run_python_executes_tool_and_returns_verified_answer(self):
        def _handler(body, i):
            msgs = body.get("messages") or []
            if any(m.get("role") == "tool" for m in msgs):
                tool_out = [m["content"] for m in msgs if m.get("role") == "tool"][-1].strip()
                return make_completion(content=f"FINAL_ANSWER: {tool_out}", r_lp=-0.10, rtok=80)
            return make_completion(
                content="",
                tool_calls=[{"id": "py1", "type": "function", "function": {"name": "run_python", "arguments": json.dumps({"code": "6 * 7"})}}],
                finish_reason="tool_calls",
            )

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", nontool_py_tool=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "Compute 6*7"}]})
            self.assertEqual(st, 200)
            self.assertIn("42", resp["choices"][0]["message"]["content"])
        finally:
            proxy.close()
            b1.close()

    def test_43_direct_suffix_passthrough(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(content="raw direct answer"))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-direct", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(b1.requests[0]["body"]["model"], "Inkling")
            self.assertEqual(resp["choices"][0]["message"]["content"], "raw direct answer")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["passthrough_requests"], 1)
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 10. Battle-Tested Resilience, LOOP_GUARD, CONTEXT_COMPACT & SSE Tests
# ---------------------------------------------------------------------------

class TestResilienceAndStreaming(unittest.TestCase):
    def test_44_hollow_stream_1x_retry_recovers(self):
        def _handler(body, i):
            if i == 0:
                return ("sse", ["[DONE]"])  # Hollow 0-token SSE!
            return make_completion(content="FINAL_ANSWER: recovered")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertIn("recovered", resp["choices"][0]["message"]["content"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["hollow_retries"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_45_backend_failover_primary_to_secondary(self):
        b_a = MockBackend(handler=lambda body, i: (502, {"error": {"message": "primary down"}}))
        b_b = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="6000", backend=b_a.url, secondary_backend=b_b.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("pwd", '{"returncode": 0, "output": "/repo"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_a.requests), 1)
            self.assertEqual(len(b_b.requests), 1)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["backend_failovers"], 1)
        finally:
            proxy.close()
            b_a.close()
            b_b.close()

    def test_46_unexpected_proxy_exception_falls_back_cleanly_never_500(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(content="fallback succeeded"))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            with mock.patch.object(dp, "handle_nontool_request", side_effect=RuntimeError("boom")):
                st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "fallback succeeded")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["direct_fallbacks"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_47_loop_guard_aborts_runaway_reasoning_and_retries(self):
        loop_chunk = "Wait let me re-check the exact same invariant over and over again! " * 6

        def _handler(body, i):
            if i == 0:
                chunks = [
                    {"id": "lg", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": loop_chunk}}]}
                    for _ in range(10)
                ]
                chunks.append("[DONE]")
                return ("sse", chunks)
            return make_completion(content="FINAL_ANSWER: clean_after_abort")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", loop_guard=True))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "solve"}]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertLessEqual(b1.requests[1]["body"]["thinking_budget"], 12288)
            self.assertIn("clean_after_abort", resp["choices"][0]["message"]["content"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["loop_guard_aborts"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_48_context_compact_triggers_only_above_85pct_and_preserves_prefix_and_tail(self):
        cfg = dp.DunnoProxyConfig(profile="5090", context_window=262144, context_compact=True)
        state = dp.RuntimeState(cfg)

        # Normal prompt (< 85% of 262K) MUST NOT be compacted
        small_msgs = [{"role": "system", "content": "SYS"}] + [
            {"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 5000} for i in range(12)
        ]
        out_small, compacted_small = dp.maybe_compact_proactive({"messages": small_msgs, "tools": [BASH_TOOL]}, state)
        self.assertFalse(compacted_small)
        self.assertEqual(out_small["messages"], small_msgs)

        # Oversized prompt (> 85% of 262K ~ 713K chars) MUST compact old tool msgs while preserving [0], tools, and last 8 verbatim!
        huge_msgs = [{"role": "system", "content": "SYS_EXACT"}]
        for i in range(12):
            huge_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"HEAD_{i}_" + ("Z" * 80000) + f"_TAIL_{i}"})
        out_big, compacted_big = dp.maybe_compact_proactive({"messages": huge_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(compacted_big)
        self.assertEqual(out_big["messages"][0]["content"], "SYS_EXACT")
        self.assertEqual(out_big["tools"], [BASH_TOOL])
        self.assertEqual(out_big["messages"][-8:], huge_msgs[-8:])
        self.assertIn("compacted", out_big["messages"][1]["content"])

    def test_49_sse_client_streaming_emits_tool_calls_usage_and_done(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(reasoning="checking", tool_calls=bash_tc("git status")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, lines = proxy.post_sse(
                "/v1/chat/completions",
                {
                    "model": "Inkling",
                    "messages": msgs,
                    "tools": [BASH_TOOL],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(lines[-1], "data: [DONE]")
            events = [json.loads(ln[5:].strip()) for ln in lines if ln.startswith("data:") and ln[5:].strip() != "[DONE]"]
            has_tc = any((ev.get("choices") or [{}])[0].get("delta", {}).get("tool_calls") for ev in events if ev.get("choices"))
            has_usage = any(isinstance(ev.get("usage"), dict) for ev in events)
            self.assertTrue(has_tc)
            self.assertTrue(has_usage)
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 11. Consensus Hardening Tests (Arbiter Off, Semantic Bash,
#     Watermark Compaction, Diff-Aware Pre-Submit Audit, Active Poll Breaker)
# ---------------------------------------------------------------------------

class TestV62Upgrades(unittest.TestCase):
    def test_50_arbiter_disabled_by_default_3way_split_deterministic_winner(self):
        # 3 distinct actions: poll (high lp), repeat-failed (high lp), productive new action (moderate lp)
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("sleep 30 && tail /tmp/run.log"), r_lp=-0.05, rtok=80)
            if i == 1:
                return make_completion(tool_calls=bash_tc("pytest tests/test_core.py"), r_lp=-0.05, rtok=90)
            return make_completion(tool_calls=bash_tc("git diff src/core.py"), r_lp=-0.30, rtok=120)

        b1 = MockBackend(handler=_handler)
        cfg = dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1")
        self.assertFalse(cfg.allow_arbiter)
        proxy = RunningProxy(cfg)
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' src/core.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_core.py", '{"returncode": 1, "output": "FAILED test_core"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # ZERO arbiter call (strictly 3 upstream calls!)
            self.assertEqual(len(b1.requests), 3)
            self.assertEqual(resp["dunno_meta"]["version"], "1.0.2")
            self.assertEqual(resp["dunno_meta"]["vote"], "weighted:1/3")
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "git diff src/core.py")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["arbiter_calls"], 0)
        finally:
            proxy.close()
            b1.close()

    def test_51_semantic_bash_normalization_forms_quorum2_early_cancel(self):
        # Verify semantic normalization directly
        k1 = dp.normalize_bash_command('cd /workspace/app && pytest  -k  "test_alpha"   # run target')
        k2 = dp.normalize_bash_command("pytest -k 'test_alpha'")
        k3 = dp.normalize_bash_command("pytest -k test_alpha")
        self.assertEqual(k1, k2)
        self.assertEqual(k2, k3)
        # Preserve quote semantics when $ variable expansion differs
        self.assertNotEqual(
            dp.normalize_bash_command('echo "$HOME"'),
            dp.normalize_bash_command("echo '$HOME'"),
        )
        # Merge plain literal string quote style
        self.assertEqual(
            dp.normalize_bash_command("grep -rn 'hello world' src/"),
            dp.normalize_bash_command('grep -rn "hello world" src/ # find string'),
        )

        # End-to-end Quorum-2 early cancel via semantic bash equivalence
        lock = threading.Lock()
        counter = [0]

        def _handler(body, _idx):
            with lock:
                n = counter[0]
                counter[0] += 1
            if n == 0:
                return make_completion(tool_calls=bash_tc('cd /repo && pytest -k "test_alpha" # check'), r_lp=-0.18)
            if n == 1:
                return make_completion(tool_calls=bash_tc("pytest   -k 'test_alpha'"), r_lp=-0.20)
            chunk = {"id": "slow", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "slow..."}}]}
            return ("sse", [chunk, 1.5, chunk, 1.5, "[DONE]"])

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            t0 = time.time()
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            elapsed = time.time() - t0
            self.assertEqual(st, 200)
            self.assertLess(elapsed, 1.2, f"Semantic Quorum-2 early cancel failed! elapsed={elapsed:.2f}s")
            self.assertIn(":q2", resp["dunno_meta"]["route"])
            self.assertTrue(resp["dunno_meta"]["vote"].startswith("quorum:"))
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["quorum2_early_cancels"], 1)
            self.assertEqual(metrics["arbiter_calls"], 0)
        finally:
            proxy.close()
            b1.close()

    def test_52_tier1_stricter_escalation_keeps_thorough_edit_n1(self):
        # A thorough Tier-1 edit with 8000 rtok and confident logprob (-0.25) MUST NOT escalate!
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pytest -q"), r_lp=-0.25, rtok=8000))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([("sed -i 's/a/b/' mod.py", '{"returncode": 0, "output": ""}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["dunno_meta"]["route"], "tier1_fast_path")
        finally:
            proxy.close()
            b1.close()

    def test_53_watermark_quantized_compaction_92pct_and_bit_exact_prefix(self):
        cfg = dp.DunnoProxyConfig(profile="5090", context_window=262144, context_compact=True, verbose=False)
        state = dp.RuntimeState(cfg)
        # 92% threshold check: 262144 * 0.92 * 3.2 = 771,751 chars
        self.assertGreater(cfg.context_compact_char_limit, 770000)

        # Prompt at ~88% (740K chars) MUST NOT trigger proactive compaction!
        mid_msgs = [{"role": "system", "content": "SYS_92"}, {"role": "user", "content": "Task 92pct check"}]
        for i in range(18):
            mid_msgs.append({"role": "tool", "tool_call_id": f"m{i}", "content": "A" * 41000})  # ~738K chars
        out_mid, did_mid = dp.maybe_compact_proactive({"messages": mid_msgs, "tools": [BASH_TOOL]}, state)
        self.assertFalse(did_mid)
        self.assertEqual(state.metrics.context_compactions, 0)

        # Prompt > 92% (~840K chars across 24 msgs) triggers compaction pinned to quantized watermark (multiple of 8!)
        turn1_msgs = [{"role": "system", "content": "SYS_WM"}, {"role": "user", "content": "Task watermark invariance"}]
        for i in range(22):
            turn1_msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"H{i}_" + ("B" * 39000) + f"_T{i}"})
        out1, did1 = dp.maybe_compact_proactive({"messages": turn1_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did1)
        fp = dp.conversation_fingerprint(turn1_msgs)
        wm1, pl1 = state.compaction_watermarks.get(fp)
        self.assertEqual(wm1 % 8, 0)
        self.assertGreaterEqual(wm1, 8)
        self.assertEqual(state.metrics.context_compactions, 1)

        # Turn 2: client resends FULL uncompacted turn1_msgs + 2 new small messages -> BIT-EXACT SAME PREFIX!
        turn2_msgs = list(turn1_msgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("git status", call_id="c23")},
            {"role": "tool", "tool_call_id": "c23", "content": '{"returncode": 0, "output": "clean"}'},
        ]
        out2, did2 = dp.maybe_compact_proactive({"messages": turn2_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did2)
        self.assertEqual(out2["messages"][: len(turn1_msgs)], out1["messages"])
        self.assertEqual(state.compaction_watermarks.get(fp), (wm1, pl1))
        self.assertEqual(state.metrics.context_compactions, 1)  # Watermark did NOT shift!
        self.assertEqual(state.metrics.context_compaction_reuses, 1)

        # Turn 3: another 2 messages -> STILL bit-exact prefix!
        turn3_msgs = list(turn2_msgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("pytest", call_id="c24")},
            {"role": "tool", "tool_call_id": "c24", "content": '{"returncode": 0, "output": "ok"}'},
        ]
        out3, did3 = dp.maybe_compact_proactive({"messages": turn3_msgs, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did3)
        self.assertEqual(out3["messages"][: len(turn2_msgs)], out2["messages"])
        self.assertEqual(state.metrics.context_compactions, 1)

    def test_54_no_duplicate_compaction_across_n3_candidates_and_clamp_first_400(self):
        # 1) Verify clamp-first in recover_from_400
        cfg = dp.DunnoProxyConfig(profile="5090", context_window=262144, context_compact=True, verbose=False)
        state = dp.RuntimeState(cfg)
        msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Clamp first test"}] + [
            {"role": "tool", "tool_call_id": f"c{i}", "content": "X" * 10000} for i in range(16)
        ]
        body = {"messages": msgs, "max_tokens": 32768}
        err_tight = "maximum context length is 262144 tokens, prompt has 259500 tokens, request at most 2644 reply tokens"
        rec, did_compact = dp.recover_from_400(body, err_tight, state, allow_compact=True)
        self.assertIsNotNone(rec)
        self.assertFalse(did_compact)
        self.assertEqual(rec["max_tokens"], 2644)
        self.assertEqual(rec["messages"], msgs)
        self.assertEqual(state.metrics.context_compactions, 0)

        # True overflow with no clamp room falls back to compaction
        err_overflow = "rendered prompt has 266000 tokens, exceeds the context window of 262144 tokens"
        rec2, did_compact2 = dp.recover_from_400(body, err_overflow, state, allow_compact=True)
        self.assertIsNotNone(rec2)
        self.assertTrue(did_compact2)
        self.assertEqual(state.metrics.context_compactions, 1)

        # 2) Verify proactive compaction runs ONLY ONCE across an N=3 Tier-2 consensus request (NOT inside upstream_stream_collect!)
        b1 = MockBackend(handler=lambda b, i: make_completion(tool_calls=bash_tc(f"cat f{i}.py")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            huge_turns = [("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')]
            for i in range(20):
                huge_turns.append((f"cat log_{i}.txt", '{"returncode": 0, "output": "' + ("Z" * 42000) + '"}'))
            huge_turns.append(("pytest", '{"returncode": 1, "output": "FAILED test_a"}'))
            hmsgs = _agent_msgs(huge_turns, task="Single compaction across N=3 test")
            st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": hmsgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 3)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["context_compactions"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_55_presubmit_audit_diff_aware_yarn_jest_and_verdict_format(self):
        captured: List[str] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured.append(body["messages"][1]["content"])
                return make_completion(content="VERDICT: APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs(
                [
                    ("sed -i 's/oldVal/newVal/' src/widget.ts", '{"returncode": 0, "output": ""}'),
                    ("git diff src/widget.ts", '{"returncode": 0, "output": "diff --git a/src/widget.ts b/src/widget.ts\\n@@ -1,2 +1,2 @@\\n-const x = oldVal;\\n+const x = newVal;"}'),
                    ("yarn jest src/widget.test.ts --runInBand", '{"returncode": 0, "output": "Tests: 14 passed, 14 total"}'),
                ],
                task="Update widget.ts to use newVal and ensure unit tests pass.",
            )
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(captured), 1)
            ap = captured[0]
            self.assertIn("Update widget.ts to use newVal", ap)
            self.assertIn("diff --git a/src/widget.ts b/src/widget.ts", ap)
            self.assertIn("+const x = newVal;", ap)
            self.assertIn("yarn jest src/widget.test.ts", ap)
            self.assertIn("Tests: 14 passed", ap)
            self.assertIn("verified_since_last_edit=True", ap)
            self.assertIn("unverified_edit=False", ap)
            self.assertEqual(resp["dunno_meta"]["audit"], "approved:approved")

            # Also test VERDICT: INTERCEPT parser directly
            ok, reason, cmd = dp._parse_audit_decision(
                "VERDICT: INTERCEPT: Missing null check edge case.\n```bash\npytest -k test_null\n```"
            )
            self.assertTrue(ok)
            self.assertIn("Missing null check", reason)
            self.assertEqual(cmd, "pytest -k test_null")
        finally:
            proxy.close()
            b1.close()

    def test_56_dirty_shim_detection_and_general_test_command_recognition(self):
        cfg = dp.DunnoProxyConfig(profile="5090")
        # Dirty shims MUST be flagged
        for bad_cmd in (
            "mkdir -p third_party/pkg && cat <<'EOF' > third_party/pkg/stub.go\npackage pkg\nEOF",
            "go work init . ./local_stub",
            "echo 'go 1.22' > go.work",
            "ln -sf /tmp/fake_dep ./vendor/dep",
        ):
            sig = dp.classify_agent_turn(_agent_msgs([(bad_cmd, '{"returncode": 0, "output": ""}')]), cfg)
            self.assertTrue(sig.dirty_shim_flag, f"Expected dirty_shim_flag=True for: {bad_cmd}")

        # Normal read of third_party/ MUST NOT false-positive
        clean_sig = dp.classify_agent_turn(_agent_msgs([("ls -la third_party/", '{"returncode": 0, "output": "ok"}')]), cfg)
        self.assertFalse(clean_sig.dirty_shim_flag)

        # All major test runners recognized cleanly
        for tcmd in (
            "yarn jest src/a.test.tsx",
            "npm test",
            "pytest -q tests/",
            "go test ./pkg/...",
            "cargo test --lib",
            "python3 -m unittest discover",
            "node --test tests/a.js",
            "make test",
            "timeout 120 go test ./...",
        ):
            self.assertEqual(dp.classify_bash_command(tcmd), "test", f"Expected 'test' for: {tcmd}")

    def test_57_active_poll_loop_breaker_interleaved_polls_triggers_1x_nonpoll_retry(self):
        # Interleaved polls across last 8 turns (consecutive_poll_turns == 0, recent_poll_turns == 2!)
        msgs = _agent_msgs([
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "still running"}'),
            ("sed -i 's/1/2/' app.py", '{"returncode": 0, "output": ""}'),
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "still running"}'),
            ("cat app.py", '{"returncode": 0, "output": "x=2"}'),
        ])
        cfg = dp.DunnoProxyConfig(profile="5090")
        sig = dp.classify_agent_turn(msgs, cfg)
        self.assertEqual(sig.consecutive_poll_turns, 0)
        self.assertEqual(sig.recent_poll_turns, 2)
        self.assertEqual(sig.tier, 2)
        self.assertEqual(sig.reason, "interleaved_poll_loop")

        def _handler(body, i):
            last_msg = (body.get("messages") or [{}])[-1].get("content", "")
            if "do not run another sleep/poll command" in last_msg:
                return make_completion(tool_calls=bash_tc("pytest -q tests/test_app.py"), r_lp=-0.15, rtok=100)
            # All 3 consensus candidates stubbornly propose another poll!
            return make_completion(tool_calls=bash_tc(f"sleep {40 + i} && tail /tmp/build.log"), r_lp=-0.10, rtok=100)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # 3 consensus calls + 1 constrained non-poll retry = 4 total
            self.assertEqual(len(b1.requests), 4)
            self.assertEqual(b1.requests[3]["body"]["thinking_budget"], 1024)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "pytest -q tests/test_app.py")
            self.assertIn("+poll_breaker", resp["dunno_meta"]["vote"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["poll_loop_breaks"], 1)
            self.assertGreaterEqual(metrics["anti_poll_penalties"], 3)
        finally:
            proxy.close()
            b1.close()

    def test_58_active_poll_loop_breaker_capped_at_one_retry(self):
        msgs = _agent_msgs([
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
            ("cat app.py", '{"returncode": 0, "output": "ok"}'),
            ("sleep 55 && tail /tmp/build.log", '{"returncode": 0, "output": "running"}'),
        ])
        # Even the 1x retry still returns a poll -> must NOT loop past 1 retry!
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc(f"sleep {30 + i}"), r_lp=-0.12))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 4)  # 3 consensus + strictly max 1 poll-breaker retry
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["poll_loop_breaks"], 0)
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 12. Dynamic 0079 Floors & min_p Upgrades (
#     2B Adversarial Spec-vs-Diff Pre-Submit Critique,
#     2C Domain-Agnostic Forward-Progress Candidate Scoring)
# ---------------------------------------------------------------------------

class TestV63ZeroBenchmaxUpgrades(unittest.TestCase):
    def test_59_v63_dynamic_floor_escalation_ladder_and_kv_invariance(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("git status")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", deep_turn_max_effort=False))
        try:
            # 1. Initial planning turn (0 assistant turns) -> 12288
            m_init0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Implement feature X"}]
            # 2. Initial planning turn (1 assistant turn so far) -> 12288
            m_init1 = _agent_msgs([("ls -la", '{"returncode": 0, "output": "src/"}')])
            # 3. Routine exploration / read turn (>=2 assistant turns, Tier 0) -> 1024
            m_explore = _agent_msgs([
                ("ls -la", '{"returncode": 0, "output": "src/"}'),
                ("cat src/core.py", '{"returncode": 0, "output": "def run(): pass"}'),
            ])
            # 4. Code-edit turn (post_edit_clean, >=2 assistant turns) -> 12288
            m_edit = _agent_msgs([
                ("ls -la", '{"returncode": 0, "output": "src/"}'),
                ("cat src/core.py", '{"returncode": 0, "output": "def run(): pass"}'),
                ("sed -i 's/pass/return 1/' src/core.py", '{"returncode": 0, "output": ""}'),
            ])
            # 5. Single post-error recovery turn (1x failure) -> 20480
            m_err1 = _agent_msgs([
                ("sed -i 's/pass/return 1/' src/core.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_core.py", '{"returncode": 1, "output": "FAILED tests/test_core.py::test_a"}'),
            ])
            # 6. Consecutive post-error recovery turn (>=2 consecutive failures) -> 32768
            m_err2 = _agent_msgs([
                ("sed -i 's/pass/return 1/' src/core.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_core.py", '{"returncode": 1, "output": "FAILED tests/test_core.py::test_a"}'),
                ("pytest tests/test_core.py -k test_a", '{"returncode": 1, "output": "AssertionError: 1 != 2"}'),
            ])

            expected_floors = [12288, 12288, 1024, 12288, 20480, 32768]
            for idx, (msgs, exp_floor) in enumerate(zip((m_init0, m_init1, m_explore, m_edit, m_err1, m_err2), expected_floors)):
                before = len(b1.requests)
                st, resp = proxy.post_json(
                    "/v1/chat/completions",
                    {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL], "max_tokens": 36864},
                )
                self.assertEqual(st, 200)
                self.assertEqual(resp["dunno_meta"]["adaptive_min_budget"], exp_floor, f"step {idx} mismatch")
                step_reqs = b1.requests[before:]
                self.assertGreaterEqual(len(step_reqs), 1)
                for r in step_reqs:
                    self.assertEqual(r["body"].get("reasoning_effort"), "auto")
                    self.assertEqual(r["body"].get("adaptive_min_budget"), exp_floor)
                    self.assertNotIn("thinking_budget", r["body"])

            _, metrics = proxy.get_json("/metrics")
            floors = metrics["adaptive_floor_counts"]
            self.assertEqual(floors["1024"], 1)
            self.assertEqual(floors["12288"], 3)
            self.assertEqual(floors["20480"], 1)
            self.assertEqual(floors["32768"], 1)
            self.assertEqual(metrics["post_error_escalations"], 2)
        finally:
            proxy.close()
            b1.close()

    def test_60_v63_post_error_recognizes_python_go_ts_js_tracebacks_and_compile_errors(self):
        cfg = dp.DunnoProxyConfig(profile="5090")
        error_samples = [
            "Traceback (most recent call last):\n  File 'a.py', line 1\nValueError: bad input",
            "panic: runtime error: index out of range [3] with length 2\ngoroutine 1 [running]:",
            "FAIL\tgithub.com/example/pkg\t0.042s",
            "./pkg/handler.go:42:10: undefined: parseConfig",
            "src/index.ts(14,5): error TS2322: Type 'string' is not assignable to type 'number'.",
            "ReferenceError: handler is not defined\n    at Object.<anonymous> (app.js:12:3)",
            "FAIL src/widget.test.ts\n  Expected 2, received 1",
            "error[E0308]: mismatched types",
            "ERROR: build failed for target app",
        ]
        for obs in error_samples:
            # 1x error (even with no explicit returncode field!) -> 20480
            msgs_1 = _agent_msgs([
                ("ls -la", '{"returncode": 0, "output": "ok"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
                ("run_check", obs),
            ])
            sig1 = dp.classify_agent_turn(msgs_1, cfg)
            self.assertTrue(sig1.has_hard_fail, f"Expected hard fail for: {obs}")
            f1, r1, is_err1 = dp.compute_adaptive_floor(sig1, sig1.tier, cfg)
            self.assertEqual(f1, 20480, f"Expected 20480 for: {obs}")
            self.assertEqual(r1, "post_error")
            self.assertTrue(is_err1)

            # 2x consecutive errors -> 32768
            msgs_2 = _agent_msgs([
                ("run_check_1", obs),
                ("run_check_2", obs),
            ])
            sig2 = dp.classify_agent_turn(msgs_2, cfg)
            self.assertEqual(sig2.recent_fail_streak, 2)
            f2, r2, is_err2 = dp.compute_adaptive_floor(sig2, sig2.tier, cfg)
            self.assertEqual(f2, 32768)
            self.assertEqual(r2, "consec_error")
            self.assertTrue(is_err2)

        # Clean reads with no failure text MUST stay at 1024 explore floor
        clean_msgs = _agent_msgs([
            ("ls -la", '{"returncode": 0, "output": "src/ tests/"}'),
            ("cat src/readme.txt", '{"returncode": 0, "output": "normal documentation text"}'),
        ])
        clean_sig = dp.classify_agent_turn(clean_msgs, cfg)
        self.assertFalse(clean_sig.has_hard_fail)
        f_clean, r_clean, is_err_clean = dp.compute_adaptive_floor(clean_sig, clean_sig.tier, cfg)
        self.assertEqual(f_clean, 1024)
        self.assertEqual(r_clean, "explore")
        self.assertFalse(is_err_clean)

    def test_61_v63_adaptive_floors_env_override_and_health_reporting(self):
        env_patch = {
            "ADAPTIVE_FLOOR_EXPLORE": "2048",
            "ADAPTIVE_FLOOR_EDIT": "10240",
            "ADAPTIVE_FLOOR_ERROR": "18432",
            "ADAPTIVE_FLOOR_CONSEC_ERROR": "28672",
            "ADAPTIVE_FLOOR_PRESUBMIT": "30720",
            "THINKING_MIN_P": "0.03",
            "PRESUBMIT_SPEC_CRITIQUE": "1",
        }
        with mock.patch.dict(os.environ, env_patch):
            cfg = dp.DunnoProxyConfig.from_env({"profile": "5090", "engine_has_0079": "1"})
        self.assertEqual(cfg.adaptive_floor_explore, 2048)
        self.assertEqual(cfg.adaptive_floor_edit, 10240)
        self.assertEqual(cfg.adaptive_floor_error, 18432)
        self.assertEqual(cfg.adaptive_floor_consec_error, 28672)
        self.assertEqual(cfg.adaptive_floor_presubmit, 30720)
        self.assertAlmostEqual(cfg.thinking_min_p, 0.03)
        self.assertTrue(cfg.presubmit_spec_critique)

        b1 = MockBackend()
        cfg.backend = b1.url
        proxy = RunningProxy(cfg)
        try:
            st, h = proxy.get_json("/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["version"], "dunno-proxy/1.0.2")
            self.assertTrue(h["presubmit_spec_critique"])
            self.assertAlmostEqual(h["thinking_min_p"], 0.03)
            self.assertEqual(h["adaptive_floors"]["explore"], 2048)
            self.assertEqual(h["adaptive_floors"]["consec_error"], 28672)
        finally:
            proxy.close()
            b1.close()

    def test_62_v63_thinking_min_p_default_off_passthrough_and_env_toggle(self):
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("pwd"), content="FINAL_ANSWER: 1"))
        # 1) Default THINKING_MIN_P=0.0: disabled when omitted, forwards explicit caller min_p
        p_off = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", thinking_min_p=0.0))
        # 2) Configured THINKING_MIN_P=0.04: injects 0.04 when omitted, preserves explicit caller min_p
        p_on = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", thinking_min_p=0.04))
        try:
            msgs = _agent_msgs([
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            st1, _ = p_off.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertNotIn("min_p", b1.requests[0]["body"])

            st2, _ = p_off.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL], "min_p": 0.05})
            self.assertEqual(st2, 200)
            self.assertAlmostEqual(b1.requests[1]["body"]["min_p"], 0.05)

            st3, _ = p_on.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st3, 200)
            self.assertAlmostEqual(b1.requests[2]["body"]["min_p"], 0.04)

            st4, _ = p_on.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL], "min_p": 0.08})
            self.assertEqual(st4, 200)
            self.assertAlmostEqual(b1.requests[3]["body"]["min_p"], 0.08)

            # Non-tool request also receives THINKING_MIN_P when enabled
            st5, _ = p_on.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "2+2?"}]})
            self.assertEqual(st5, 200)
            self.assertAlmostEqual(b1.requests[4]["body"]["min_p"], 0.04)
        finally:
            p_off.close()
            p_on.close()
            b1.close()

    def test_63_v63_spec_critique_max_effort_32768_and_clean_approve(self):
        critique_reqs: List[Dict[str, Any]] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                critique_reqs.append(body)
                return make_completion(
                    content=json.dumps({
                        "checklist": [
                            {"requirement": "Handle empty list", "status": "VERIFIED", "detail": "Covered in diff and test_empty"},
                            {"requirement": "Return sorted values", "status": "VERIFIED", "detail": "test_sorted passed"},
                        ],
                        "verdict": "APPROVE",
                    })
                )
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs(
                [
                    ("cat docs/noisy_unrelated_notes.txt", '{"returncode": 0, "output": "NOISY_EXPLORATION_SENTINEL"}'),
                    ("sed -i 's/return vals/return sorted(vals)/' src/sorter.py", '{"returncode": 0, "output": ""}'),
                    ("git diff src/sorter.py", '{"returncode": 0, "output": "diff --git a/src/sorter.py b/src/sorter.py\\n@@ -1 +1 @@\\n-return vals\\n+return sorted(vals)"}'),
                    ("pytest tests/test_sorter.py", '{"returncode": 0, "output": "2 passed (test_empty, test_sorted)"}'),
                ],
                task="Fix sorter.py to handle empty list and return sorted values.",
            )
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(critique_reqs), 1)
            creq = critique_reqs[0]
            # Isolated max-effort critique tightly capped at <= 16384 tokens
            self.assertEqual(creq["reasoning_effort"], "max")
            self.assertNotIn("adaptive_min_budget", creq)
            self.assertLessEqual(creq["max_tokens"], 16384)
            # Critic receives ONLY original request + diff/edits + test outputs (no noisy exploration!)
            prompt = creq["messages"][1]["content"]
            self.assertIn("Fix sorter.py to handle empty list", prompt)
            self.assertIn("diff --git a/src/sorter.py", prompt)
            self.assertIn("2 passed (test_empty, test_sorted)", prompt)
            self.assertNotIn("NOISY_EXPLORATION_SENTINEL", prompt)
            self.assertNotIn("IMMEDIATE RECENT TURNS", prompt)
            # Submission approved immediately
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args["command"])
            self.assertEqual(resp["dunno_meta"]["audit"], "approved:approved")
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_spec_critiques"], 1)
            self.assertEqual(metrics["presubmit_spec_approvals"], 1)
            self.assertEqual(metrics["presubmit_spec_rejects"], 0)
            self.assertGreaterEqual(metrics["adaptive_floor_counts"]["32768"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_64_v63_spec_critique_reject_line_checklist_injects_exact_gaps_no_cmd(self):
        critique_reply = (
            "CHECKLIST:\n"
            "1. [VERIFIED] Support JSON output format — tested and passing\n"
            "2. [UNVERIFIED] Handle negative timeout values (`$(echo injected)`) — no test checks ValueError\n"
            "3. [CONTRADICTED] Preserve default timeout of 30s — diff changed default from 30 to 10\n"
            "4. [UNVERIFIED] Extra fourth item — should be trimmed to max 3\n"
            "5. [UNVERIFIED] Extra fifth item — should be trimmed to max 3\n"
            "VERDICT: REJECT: Untested negative timeout and altered default timeout.\n"
        )

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content=critique_reply)
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs(
                [
                    ("sed -i 's/timeout=30/timeout=10/' src/client.py", '{"returncode": 0, "output": ""}'),
                    ("pytest tests/test_client.py", '{"returncode": 0, "output": "3 passed"}'),
                ],
                task="Support JSON output, reject negative timeouts with ValueError, and preserve default timeout of 30s.",
            )
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("intercepted#1:"))
            ch0 = resp["choices"][0]
            self.assertEqual(ch0["finish_reason"], "tool_calls")
            content = ch0["message"]["content"]
            # Exact untested/contradicted requirements injected (capped at 3!)
            self.assertIn("[UNVERIFIED] Handle negative timeout values", content)
            self.assertIn("[CONTRADICTED] Preserve default timeout of 30s", content)
            self.assertNotIn("Extra fifth item", content)
            # Tool call is valid and shell-injection-safe (single-quoted via shlex.quote!)
            cmd = json.loads(ch0["message"]["tool_calls"][0]["function"]["arguments"])["command"]
            self.assertIn("printf '%s\\n'", cmd)
            self.assertIn("git diff --stat", cmd)
            self.assertIn("'", cmd)  # shlex.quote neutralizes $(echo injected)
            self.assertNotIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", cmd)
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_spec_rejects"], 1)
            self.assertEqual(metrics["presubmit_intercepts"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_65_v63_spec_critique_reject_json_checklist_and_text_bash_format(self):
        json_reject = "```json\n" + json.dumps({
            "checklist": [
                {"requirement": "Parse UTF-8 headers", "status": "VERIFIED", "detail": "ok"},
                {"requirement": "Reject malformed header with 400", "status": "UNVERIFIED", "detail": "no test covers malformed header"},
            ],
            "verdict": "REJECT",
            "nudge": "Add a unit test verifying malformed headers return HTTP 400.",
        }) + "\n```"

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content=json_reject)
            return make_completion(content="All done!\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```")

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = [
                {"role": "system", "content": "Emit COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT when finished."},
                {"role": "user", "content": "Parse UTF-8 headers and reject malformed headers with HTTP 400."},
                {"role": "assistant", "content": "```bash\nsed -i 's/ascii/utf-8/' parser.py\n```"},
                {"role": "user", "content": "returncode: 0"},
            ]
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs})
            self.assertEqual(st, 200)
            ch0 = resp["choices"][0]
            self.assertEqual(ch0["finish_reason"], "stop")
            self.assertNotIn("tool_calls", ch0["message"])
            self.assertIn("[UNVERIFIED] Reject malformed header with 400", ch0["message"]["content"])
            self.assertIn("```bash\n", ch0["message"]["content"])
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("intercepted#1:"))
        finally:
            proxy.close()
            b1.close()

    def test_66_v63_spec_critique_hard_cap_max1_intercept_never_loops(self):
        critic_calls = [0]

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                critic_calls[0] += 1
                return make_completion(
                    content="1. [UNVERIFIED] Edge case X — missing test\nVERDICT: REJECT: Edge case X untested"
                )
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        # Default config: PRESUBMIT_SPEC_CRITIQUE=0 (opt-in), spec_max=2, total presubmit_max_intercepts=2
        cfg_default = dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1")
        self.assertFalse(cfg_default.presubmit_spec_critique)
        self.assertFalse(cfg_default.presubmit_audit_enable)
        self.assertEqual(cfg_default.presubmit_spec_max_intercepts, 2)
        self.assertEqual(cfg_default.presubmit_max_intercepts, 2)
        # Explicit opt-in + max-1 cap still strictly enforces cap_bypass:1 with zero extra critic calls
        cfg = dp.DunnoProxyConfig(
            profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True, presubmit_max_intercepts=1
        )
        proxy = RunningProxy(cfg)
        try:
            msgs = _agent_msgs(
                [("sed -i 's/1/2/' src/app.py", '{"returncode": 0, "output": ""}')],
                task="Unique fingerprint for max-1 spec critique cap test",
            )
            # 1st submit -> intercepted by spec critique
            st1, r1 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertTrue(r1["dunno_meta"]["audit"].startswith("intercepted#1:"))
            self.assertEqual(critic_calls[0], 1)

            # 2nd submit -> MUST immediately bypass cap with ZERO extra critic call!
            st2, r2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertEqual(r2["dunno_meta"]["audit"], "cap_bypass:1")
            self.assertEqual(critic_calls[0], 1)
            args2 = json.loads(r2["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args2["command"])
            _, metrics = proxy.get_json("/metrics")
            self.assertEqual(metrics["presubmit_spec_rejects"], 1)
            self.assertEqual(metrics["presubmit_cap_bypasses"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_67_v63_spec_critique_fail_open_on_backend_error_and_malformed_output(self):
        mode = ["502"]

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                if mode[0] == "502":
                    return (502, {"error": {"message": "critic temporarily unavailable"}})
                return make_completion(content="Here is some partial unstructured reasoning without any verdict...")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs(
                [("sed -i 's/a/b/' app.py", '{"returncode": 0, "output": ""}')],
                task="Fail-open test task",
            )
            # 1) Backend 502 on critic -> fail-open, submit passes through cleanly!
            st1, r1 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertEqual(r1["dunno_meta"]["audit"], "audit_error_passthrough")
            args1 = json.loads(r1["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args1["command"])

            # 2) Malformed/verdict-less critic text -> fail-open, submit passes through!
            mode[0] = "malformed"
            st2, r2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertTrue(r2["dunno_meta"]["audit"].startswith("approved:"))
            args2 = json.loads(r2["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args2["command"])
        finally:
            proxy.close()
            b1.close()

    def test_68_v63_spec_critique_supports_structured_nonbash_edit_tools(self):
        captured: List[str] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured.append(body["messages"][1]["content"])
                return make_completion(content="VERDICT: APPROVE")
            return make_completion(tool_calls=[{
                "id": "sub1", "type": "function",
                "function": {"name": "submit", "arguments": "{}"},
            }])

        edit_tool = {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
                },
            },
        }
        submit_tool = {
            "type": "function",
            "function": {"name": "submit", "parameters": {"type": "object", "properties": {}}},
        }
        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Fix division by zero in math_utils.py."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "e1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "src/math_utils.py",
                                "old_str": "return a / b",
                                "new_str": "return 0 if b == 0 else a / b",
                            }),
                        },
                    }],
                },
                {"role": "tool", "tool_call_id": "e1", "content": "ok"},
            ]
            st, resp = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs, "tools": [edit_tool, submit_tool, BASH_TOOL]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(captured), 1)
            self.assertIn("edit_file(src/math_utils.py)", captured[0])
            self.assertIn("return 0 if b == 0 else a / b", captured[0])
            self.assertEqual(resp["dunno_meta"]["audit"], "approved:approved")
        finally:
            proxy.close()
            b1.close()

    def test_69_v63_penalizes_duplicate_micro_reads_sed_head_tail_no_edit(self):
        # 2 lanes propose already-read tiny line slice (higher logprob!), 1 lane makes forward progress!
        def _handler(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("sed -n '20,45p' src/app.py"), r_lp=-0.05)
            if i == 1:
                return make_completion(tool_calls=bash_tc("sed -n '20,45p' src/app.py"), r_lp=-0.06)
            return make_completion(tool_calls=bash_tc('rg "def handle_request" src/'), r_lp=-0.28)

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", disable_stuck_quorum=False))
        try:
            # Tier-2 trigger via repeated error, with prior clean read of lines 1..100 of src/app.py and NO edit!
            msgs = _agent_msgs([
                ("sed -n '1,100p' src/app.py", '{"returncode": 0, "output": "...100 lines..."}'),
                ("pytest tests/test_a.py", '{"returncode": 1, "output": "AssertionError: boom"}'),
                ("pytest tests/test_b.py", '{"returncode": 1, "output": "AssertionError: boom"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            # Duplicate micro-read candidates MUST NOT early-commit Quorum-2 and MUST lose to forward progress!
            self.assertEqual(len(b1.requests), 3)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], 'rg "def handle_request" src/')
            _, metrics = proxy.get_json("/metrics")
            self.assertGreaterEqual(metrics["duplicate_micro_read_penalties"], 2)
            self.assertGreaterEqual(metrics["forward_progress_boosts"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_70_v63_forward_progress_prefers_concrete_edit_verify_and_new_file(self):
        cfg = dp.DunnoProxyConfig(profile="5090")
        state = dp.RuntimeState(cfg)
        msgs = _agent_msgs([
            ("sed -n '1,50p' src/a.py", '{"returncode": 0, "output": "lines 1..50"}'),
            ("cat src/a.py | head -n 40", '{"returncode": 0, "output": "lines 1..40"}'),
        ])
        sig = dp.classify_agent_turn(msgs, cfg)

        def _cand(cmd: str, kind: str, r_lp: float = -0.20) -> Dict[str, Any]:
            return {
                "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
                "natural": True, "panic": False, "fin": "tool_calls", "rtok": 150,
                "r_mean": r_lp, "r_tail512": r_lp, "p_ans": 0.90,
                "cmd": cmd, "norm_cmd": dp.normalize_bash_command(cmd),
                "read_slice": dp.parse_read_slice(cmd),
                "action_kind": kind, "key": f"TC:{cmd}",
                "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
            }

        c_dup = _cand("head -n 30 src/a.py", "read", r_lp=-0.10)              # Duplicate micro-read -> penalized!
        c_neutral = _cand("pwd", "read", r_lp=-0.20)                          # Neutral read -> 1.0x
        c_wider = _cand("sed -n '51,150p' src/a.py", "read", r_lp=-0.20)      # New/wider slice -> 1.08x
        c_newfile = _cand("cat src/b.py", "read", r_lp=-0.20)                 # New file -> 1.15x
        c_edit = _cand("sed -i 's/x/y/' src/a.py", "edit", r_lp=-0.20)        # Concrete edit -> 1.25x

        cands = [c_dup, c_neutral, c_wider, c_newfile, c_edit]
        dp._apply_agent_penalties_and_weights(cands, sig, state, "tool_calls")

        self.assertTrue(c_dup["penalized"])
        self.assertIn("dup_micro_read", c_dup["penalty_reason"])
        self.assertFalse(c_wider["penalized"])
        self.assertFalse(c_newfile["penalized"])
        self.assertFalse(c_edit["penalized"])
        self.assertLess(c_dup["weight"], c_neutral["weight"])
        self.assertLess(c_neutral["weight"], c_wider["weight"])
        self.assertLess(c_wider["weight"], c_newfile["weight"])
        self.assertLess(c_newfile["weight"], c_edit["weight"])
        self.assertEqual(c_wider["progress_tag"], "wider_or_new_slice")
        self.assertEqual(c_newfile["progress_tag"], "new_file_inspect")
        self.assertEqual(c_edit["progress_tag"], "concrete_edit")

    def test_71_v63_zero_false_positive_on_legitimate_retest_and_reread_after_edit(self):
        cfg = dp.DunnoProxyConfig(profile="5090")
        state = dp.RuntimeState(cfg)
        # Turn 1: read slice; Turn 2: test FAILS; Turn 3: EDIT fixes code!
        msgs = _agent_msgs([
            ("sed -n '10,40p' src/app.py", '{"returncode": 0, "output": "old code"}'),
            ("pytest tests/test_app.py", '{"returncode": 1, "output": "FAILED tests/test_app.py"}'),
            ("sed -i 's/bug/fix/' src/app.py", '{"returncode": 0, "output": ""}'),
        ])
        sig = dp.classify_agent_turn(msgs, cfg)
        # After edit, stale failed commands and stale read slices MUST be cleared!
        self.assertEqual(len(sig.last_failed_cmds), 0)
        self.assertEqual(len(sig.prior_line_slices_since_edit), 0)

        c_retest = {
            "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
            "natural": True, "panic": False, "fin": "tool_calls", "rtok": 120,
            "r_mean": -0.20, "r_tail512": -0.20, "p_ans": 0.90,
            "cmd": "pytest tests/test_app.py",
            "norm_cmd": dp.normalize_bash_command("pytest tests/test_app.py"),
            "read_slice": None, "action_kind": "test", "key": "TC:pytest",
            "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
        }
        c_reread = {
            "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
            "natural": True, "panic": False, "fin": "tool_calls", "rtok": 120,
            "r_mean": -0.20, "r_tail512": -0.20, "p_ans": 0.90,
            "cmd": "sed -n '10,40p' src/app.py",
            "norm_cmd": dp.normalize_bash_command("sed -n '10,40p' src/app.py"),
            "read_slice": dp.parse_read_slice("sed -n '10,40p' src/app.py"),
            "action_kind": "read", "key": "TC:sed",
            "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
        }
        dp._apply_agent_penalties_and_weights([c_retest, c_reread], sig, state, "tool_calls")

        # ZERO false positives on legitimate re-test and post-edit re-read!
        self.assertFalse(c_retest["penalized"])
        self.assertEqual(c_retest["penalty_reason"], "")
        self.assertEqual(c_retest["progress_tag"], "targeted_verify")
        self.assertFalse(c_reread["penalized"])
        self.assertEqual(c_reread["penalty_reason"], "")
        self.assertTrue(dp._is_quorum_eligible(c_retest, sig))
        self.assertTrue(dp._is_quorum_eligible(c_reread, sig))
        self.assertGreater(c_retest["weight"], c_reread["weight"])
        self.assertEqual(state.metrics.anti_repeat_penalties, 0)
        self.assertEqual(state.metrics.duplicate_micro_read_penalties, 0)

    def test_72_v63_parse_read_slice_and_ephemeral_log_exemption(self):
        self.assertEqual(dp.parse_read_slice("sed -n '10,40p' ./src/app.py"), ("range", "src/app.py", 10, 40))
        self.assertEqual(dp.parse_read_slice("nl -ba src/app.py | sed -n '5,25p'"), ("range", "src/app.py", 5, 25))
        self.assertEqual(dp.parse_read_slice("head -n 50 src/app.py"), ("range", "src/app.py", 1, 50))
        self.assertEqual(dp.parse_read_slice("tail -n +20 src/app.py | head -n 30"), ("range", "src/app.py", 20, 49))
        self.assertEqual(dp.parse_read_slice("tail -n 40 src/app.py"), ("tail", "src/app.py", 40, 40))
        self.assertEqual(dp.parse_read_slice("cat src/app.py"), ("full", "src/app.py", 1, 10**9))
        self.assertIsNone(dp.parse_read_slice("git status"))

        # Adjacent interval merging: [1..40] + [41..80] covers [20..60], does NOT cover [1..100]
        self.assertTrue(dp._is_range_covered(20, 60, [(1, 40), (41, 80)]))
        self.assertFalse(dp._is_range_covered(1, 100, [(1, 40), (41, 80)]))

        # Ephemeral /tmp/*.log files MUST NOT trigger duplicate micro-read penalty
        cfg = dp.DunnoProxyConfig(profile="5090")
        msgs = _agent_msgs([
            ("tail -n 50 /tmp/build.log", '{"returncode": 0, "output": "compiling..."}'),
        ])
        sig = dp.classify_agent_turn(msgs, cfg)
        self.assertFalse(dp._is_duplicate_micro_read("tail -n 20 /tmp/build.log", "tail -n 20 /tmp/build.log", sig))

    def test_73_v63_zero_benchmax_static_guard(self):
        src_path = os.path.join(_THIS_DIR, "dunno_proxy.py")
        with open(src_path, "r", encoding="utf-8") as fh:
            src = fh.read().lower()
        for forbidden in ("hard-51", "hard51", "flipt", "ansible", "navidrome", "qutebrowser", "teleport", "openlibrary", "step_limit=120"):
            self.assertNotIn(forbidden, src, f"Forbidden benchmark/repo token found in dunno_proxy.py: {forbidden}")
        cfg = dp.DunnoProxyConfig()
        self.assertFalse(cfg.allow_arbiter)
        self.assertEqual(cfg.backend_name, "Inkling-2-Mini-Derisked")
        self.assertFalse(cfg.presubmit_spec_critique)
        self.assertFalse(cfg.presubmit_audit_enable)
        self.assertEqual(cfg.bg_detach_penalty, 0.0)
        self.assertTrue(cfg.disable_stuck_quorum)
        self.assertTrue(cfg.anti_repeat_on_stuck)
        self.assertEqual(cfg.presubmit_spec_max_intercepts, 2)


# ---------------------------------------------------------------------------
# 13. Multi-Model & Mac/Metal Upgrades (BackendCapabilities, mac-metal,
#     Qwen4 MoE, Self-Learning 400 Effort Fallback, <think> Split, Calibration)
# ---------------------------------------------------------------------------

class TestV64MultiModelAndMacMetal(unittest.TestCase):
    def test_74_v64_mac_metal_profile_defaults_and_cli_env(self):
        cfg_direct = dp.DunnoProxyConfig(profile="mac-metal")
        self.assertEqual(cfg_direct.profile, "mac-metal")
        self.assertEqual(cfg_direct.port, 8891)
        self.assertEqual(cfg_direct.backend, "http://127.0.0.1:8890")
        self.assertEqual(cfg_direct.consensus_n_5090, 2)
        self.assertEqual(cfg_direct.consensus_max_parallel, 1)
        self.assertEqual(cfg_direct.nontool_consensus_n, 2)
        self.assertFalse(cfg_direct.nontool_parallel_escalate)
        self.assertEqual(cfg_direct.presubmit_critique_max_tokens, 16384)
        self.assertEqual(cfg_direct.adaptive_floor_presubmit, 12288)
        self.assertAlmostEqual(cfg_direct.upstream_timeout_s, 1200.0)
        self.assertAlmostEqual(cfg_direct.sse_early_headers_sec, 10.0)

        # Alias normalization ("metal" -> "mac-metal") & CLI parser
        args = dp.build_arg_parser().parse_args(["--profile", "mac-metal", "--model-profile", "qwen4_moe"])
        with mock.patch.dict(os.environ, {}, clear=False):
            cfg_cli = dp.DunnoProxyConfig.from_env({"profile": args.profile, "model_profile": args.model_profile})
        self.assertEqual(cfg_cli.profile, "mac-metal")
        self.assertEqual(cfg_cli.model_profile, "qwen4_moe")
        self.assertEqual(cfg_cli.port, 8891)
        self.assertEqual(cfg_cli.backend, "http://127.0.0.1:8890")
        self.assertEqual(cfg_cli.consensus_max_parallel, 1)
        self.assertFalse(cfg_cli.nontool_parallel_escalate)

        # Verify 5090 and 6000 profiles remain 100% unchanged!
        cfg5090 = dp.DunnoProxyConfig(profile="5090")
        self.assertEqual(cfg5090.port, 8897)
        self.assertEqual(cfg5090.consensus_n_5090, 3)
        self.assertEqual(cfg5090.consensus_max_parallel, 0)
        self.assertEqual(cfg5090.nontool_consensus_n, 3)
        self.assertTrue(cfg5090.nontool_parallel_escalate)
        self.assertEqual(cfg5090.presubmit_critique_max_tokens, 16384)
        self.assertEqual(cfg5090.presubmit_max_intercepts, 2)

        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"])
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url))
        try:
            st, h = p.get_json("/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["profile"], "mac-metal")
            self.assertEqual(h["model_profile"], "qwen4_moe")
            self.assertEqual(h["consensus_n"], 2)
            self.assertEqual(h["consensus_max_parallel"], 1)
            self.assertEqual(h["nontool_consensus_n"], 2)
            self.assertFalse(h["nontool_parallel_escalate"])
            self.assertEqual(h["presubmit_critique_max_tokens"], 16384)
        finally:
            p.close()
            b1.close()

    def test_75_v64_mac_metal_serial_consensus_never_overlaps_lanes(self):
        lock = threading.Lock()
        in_flight = [0]
        max_in_flight = [0]

        def _handler(body, i):
            with lock:
                in_flight[0] += 1
                max_in_flight[0] = max(max_in_flight[0], in_flight[0])
            time.sleep(0.06)
            with lock:
                in_flight[0] -= 1
            return make_completion(tool_calls=bash_tc("pytest -q"), r_lp=-0.15)

        b1 = MockBackend(handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", backend=b1.url, engine_has_0079="0"))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' src/app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            st, resp = p.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(max_in_flight[0], 1, "mac-metal MUST keep consensus lanes strictly serial!")
            self.assertEqual(len(b1.requests), 2)
            self.assertEqual(resp["dunno_meta"]["n_samples"], 2)
        finally:
            p.close()
            b1.close()

    def test_76_v64_mac_metal_nontool_serial_escalation(self):
        lock = threading.Lock()
        in_flight = [0]
        max_in_flight = [0]

        def _handler(body, i):
            with lock:
                in_flight[0] += 1
                max_in_flight[0] = max(max_in_flight[0], in_flight[0])
            time.sleep(0.05)
            with lock:
                in_flight[0] -= 1
            if i == 0:
                return make_completion(content="I'm not sure maybe 41", r_lp=-0.90, rtok=5000)
            return make_completion(content="FINAL_ANSWER: 42", r_lp=-0.12, rtok=300)

        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"], handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, nontool_py_tool=False))
        try:
            st, resp = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": "Solve X"}]})
            self.assertEqual(st, 200)
            self.assertEqual(max_in_flight[0], 1, "mac-metal nontool escalation MUST run serially!")
            self.assertEqual(len(b1.requests), 2)  # 1 initial + 1 escalated (NONTOOL_CONSENSUS_N=2)
            self.assertIn("FINAL_ANSWER: 42", resp["choices"][0]["message"]["content"])
        finally:
            p.close()
            b1.close()

    def test_77_v64_qwen4_moe_profile_constant_xhigh_no_auto_no_answer_max(self):
        b1 = MockBackend(
            models=["Cyber-Frost-35B-NVFP4"],
            health_payload={"status": "ok"},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("ls -la")),
        )
        # Note engine_has_0079="auto" -> MUST NOT optimistically send "auto" to qwen4_moe!
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="auto"))
        try:
            m0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Fix bug"}]
            m1 = _agent_msgs([
                ("ls -la", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            m2 = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            for m in (m0, m1, m2):
                st, _ = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m, "tools": [BASH_TOOL], "max_tokens": 32768})
                self.assertEqual(st, 200)

            self.assertFalse(p.state.engine_has_0079())
            efforts = [r["body"].get("reasoning_effort") for r in b1.requests]
            self.assertTrue(all(e == "xhigh" for e in efforts), f"Expected constant xhigh, got {efforts}")
            self.assertTrue(all("adaptive_min_budget" not in r["body"] for r in b1.requests))
            self.assertTrue(all("answer_max" not in r["body"] for r in b1.requests))
            tbs = [r["body"].get("thinking_budget") for r in b1.requests]
            self.assertEqual(tbs[0], 4096)   # Tier 1
            self.assertEqual(tbs[1], 1024)   # Tier 0
            self.assertEqual(tbs[2], 20480)  # Tier 2
            self.assertAlmostEqual(p.state.caps.chars_per_token, 2.7)
        finally:
            p.close()
            b1.close()

    def test_78_v64_qwen4_moe_auto_detect_from_models_and_request_name(self):
        for model_id in ("Cyber-Frost-35B-NVFP4", "Qwen4-35B-A3B-NVFP4"):
            seen_auto = [False]

            def _handler(body, i):
                if body.get("reasoning_effort") == "auto":
                    seen_auto[0] = True
                    return (400, {"error": {"message": "reasoning_effort must be none, minimal, low, medium, high, xhigh or max"}})
                return make_completion(tool_calls=bash_tc("pwd"))

            b1 = MockBackend(models=[model_id], health_payload={"status": "ok"}, handler=_handler)
            p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="auto", backend=b1.url, engine_has_0079="auto"))
            try:
                msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
                st, resp = p.post_json("/v1/chat/completions", {"model": model_id, "messages": msgs, "tools": [BASH_TOOL]})
                self.assertEqual(st, 200)
                self.assertFalse(seen_auto[0], f"Auto-detected {model_id} must NOT send 'auto' effort!")
                self.assertEqual(p.state.caps.model_profile, "qwen4_moe")
                self.assertEqual(resp["dunno_meta"]["model_profile"], "qwen4_moe")
                self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "xhigh")
            finally:
                p.close()
                b1.close()

    def test_79_v64_qwen4_moe_with_0079_enabled_uses_auto_effort(self):
        b1 = MockBackend(
            models=["Cyber-Frost-35B-NVFP4"],
            health_payload={"status": "ok", "has_0079": True},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("git status")),
        )
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="auto", backend=b1.url, engine_has_0079="auto"))
        try:
            msgs = _agent_msgs([
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            st, resp = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertTrue(p.state.engine_has_0079())
            self.assertEqual(p.state.caps.model_profile, "qwen4_moe")
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(b1.requests[0]["body"]["adaptive_min_budget"], 1024)
            self.assertAlmostEqual(p.state.caps.chars_per_token, 2.7)
            self.assertFalse(p.state.caps.supports_answer_max)
        finally:
            p.close()
            b1.close()

    def test_80_v64_inkling2_without_0079_stock_metal_fallback(self):
        b1 = MockBackend(
            models=["Inkling-2-Mini-Derisked"],
            handler=lambda body, i: make_completion(tool_calls=bash_tc("ls"), content="FINAL_ANSWER: 7"),
        )
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="inkling2", backend=b1.url, engine_has_0079="0", nontool_py_tool=False))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st1, _ = p.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "max")
            self.assertEqual(b1.requests[0]["body"]["thinking_budget"], 1024)
            self.assertNotIn("adaptive_min_budget", b1.requests[0]["body"])
            self.assertNotIn("answer_max", b1.requests[0]["body"])

            st2, _ = p.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": [{"role": "user", "content": "3+4?"}]})
            self.assertEqual(st2, 200)
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "low")
        finally:
            p.close()
            b1.close()

    def test_81_v64_self_learning_400_effort_enum_max_to_xhigh_to_high(self):
        def _handler(body, i):
            eff = body.get("reasoning_effort")
            if eff not in ("xhigh", "high", "low", "off"):
                return (400, {"error": {"message": "Invalid reasoning_effort: expected one of ('xhigh', 'high', 'low', 'off')"}})
            return make_completion(tool_calls=bash_tc("pwd"))

        b1 = MockBackend(models=["Inkling-2-Mini-Derisked"], handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="5090", model_profile="inkling2", backend=b1.url, engine_has_0079="0"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            # Turn 1: sends "max" -> 400 enum -> auto-learns ('xhigh', 'high', 'low', 'off') -> retries "xhigh" -> 200!
            st1, _ = p.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "max")
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "xhigh")
            self.assertEqual(p.state.caps.supported_efforts, ("xhigh", "high", "low", "off"))

            # Turn 2: immediately sends "xhigh" with ZERO 400!
            st2, _ = p.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertEqual(len(b1.requests), 3)
            self.assertEqual(b1.requests[2]["body"]["reasoning_effort"], "xhigh")
        finally:
            p.close()
            b1.close()

    def test_82_v64_self_learning_400_effort_stepdown_without_enum_list(self):
        def _handler(body, i):
            if body.get("reasoning_effort") == "xhigh":
                return (400, {"error": {"message": "unsupported reasoning_effort value 'xhigh'"}})
            return make_completion(tool_calls=bash_tc("pwd"))

        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"], handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="0"))
        try:
            msgs = _agent_msgs([("cat a.py", '{"returncode": 0, "output": "ok"}')])
            st, _ = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "xhigh")
            self.assertEqual(b1.requests[1]["body"]["reasoning_effort"], "high")
        finally:
            p.close()
            b1.close()

    def test_83_v64_self_learning_400_strips_effort_for_non_reasoning_model(self):
        def _handler(body, i):
            if "reasoning_effort" in body:
                return (422, {"error": {"message": "Extra inputs are not permitted: reasoning_effort"}})
            return make_completion(content="FINAL_ANSWER: 99")

        b1 = MockBackend(models=["generic-instruct-7b"], handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="generic", backend=b1.url, nontool_py_tool=False))
        try:
            st1, _ = p.post_json("/v1/chat/completions", {"model": "generic-instruct-7b", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st1, 200)
            self.assertIn("reasoning_effort", b1.requests[0]["body"])
            self.assertNotIn("reasoning_effort", b1.requests[1]["body"])
            self.assertEqual(p.state.caps.supported_efforts, ())

            # Next call strips reasoning_effort upfront with zero 422
            st2, _ = p.post_json("/v1/chat/completions", {"model": "generic-instruct-7b", "messages": [{"role": "user", "content": "hi2"}]})
            self.assertEqual(st2, 200)
            self.assertEqual(len(b1.requests), 3)
            self.assertNotIn("reasoning_effort", b1.requests[2]["body"])
        finally:
            p.close()
            b1.close()

    def test_84_v64_generic_profile_no_thinking_budget_bounds_loop_guard_and_critique(self):
        critique_reqs: List[Dict[str, Any]] = []
        loop_calls = [0]

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                critique_reqs.append(body)
                return make_completion(content="VERDICT: APPROVE")
            loop_calls[0] += 1
            if loop_calls[0] == 1:
                rep = ("Let me check this exact condition again and again carefully. " * 40)
                return ("sse", [
                    {"id": "lg", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": rep[:1000]}}]},
                    {"id": "lg", "choices": [{"index": 0, "delta": {"reasoning_content": rep[1000:]}}]},
                    "[DONE]",
                ])
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(models=["vllm-generic-model"], handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="generic", backend=b1.url, engine_has_0079="0", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/x/y/' app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 0, "output": "1 passed"}'),
            ])
            st, _ = p.post_json("/v1/chat/completions", {"model": "vllm-generic-model", "messages": msgs, "tools": [BASH_TOOL], "max_tokens": 32768})
            self.assertEqual(st, 200)
            # Loop guard retry bounded via max_tokens <= 8192 without thinking_budget/answer_max!
            retry_req = b1.requests[1]["body"]
            self.assertNotIn("thinking_budget", retry_req)
            self.assertNotIn("answer_max", retry_req)
            self.assertLessEqual(retry_req["max_tokens"], 8192)
            # Pre-submit critique bounded via max_tokens <= 8192 without thinking_budget!
            self.assertEqual(len(critique_reqs), 1)
            self.assertNotIn("thinking_budget", critique_reqs[0])
            self.assertLessEqual(critique_reqs[0]["max_tokens"], 8192)
        finally:
            p.close()
            b1.close()

    def test_85_v64_inline_think_tag_sse_fallback_splitter_across_chunks(self):
        # 1) Fragmented <think>...</think> across SSE deltas splits cleanly into reasoning_content + content
        chunks = [
            {"id": "t1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": " <thi"}}]},
            {"id": "t1", "choices": [{"index": 0, "delta": {"content": "nk>Step 1: compute 6*7=42.</th"}}]},
            {"id": "t1", "choices": [{"index": 0, "delta": {"content": "ink>\n\nFINAL_ANSWER: 42"}, "finish_reason": "stop"}]},
            {"id": "t1", "choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20}},
            "[DONE]",
        ]
        b1 = MockBackend(handler=lambda body, i: ("sse", chunks))
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, nontool_py_tool=False))
        try:
            st, resp = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": "6*7?"}]})
            self.assertEqual(st, 200)
            msg = resp["choices"][0]["message"]
            self.assertEqual(msg.get("reasoning_content"), "Step 1: compute 6*7=42.")
            self.assertEqual(msg.get("content"), "FINAL_ANSWER: 42")
        finally:
            p.close()
            b1.close()

        # 2) Runaway repetition inside inline <think> triggers LOOP_GUARD abort + retry!
        def _loop_handler(body, i):
            if i == 0:
                rep = "Repeating the exact same verification loop over and over again. " * 45
                return ("sse", [
                    {"id": "t2", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "<think>" + rep[:1200]}}]},
                    {"id": "t2", "choices": [{"index": 0, "delta": {"content": rep[1200:] + "</think>\n42"}}]},
                    "[DONE]",
                ])
            return make_completion(content="FINAL_ANSWER: 42")

        b2 = MockBackend(handler=_loop_handler)
        p2 = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b2.url, nontool_py_tool=False))
        try:
            st, resp = p2.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": "calc"}]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "FINAL_ANSWER: 42")
            _, metrics = p2.get_json("/metrics")
            self.assertEqual(metrics["loop_guard_aborts"], 1)
        finally:
            p2.close()
            b2.close()

    def test_86_v64_inline_think_tag_json_fallback_and_passthrough_safety(self):
        # Non-SSE JSON fallback with <think>...</think>
        msg = {"role": "assistant", "content": "<think>deep thought</think>\nClean answer"}
        dp._split_inline_think_message(msg)
        self.assertEqual(msg["reasoning_content"], "deep thought")
        self.assertEqual(msg["content"], "Clean answer")

        # Normal HTML/XML content starting with <div> MUST pass through untouched
        sp = dp._ThinkTagStreamSplitter()
        r1, c1 = sp.feed("<di")
        r2, c2 = sp.feed("v>hello</div>")
        r3, c3 = sp.flush()
        self.assertEqual(r1 + r2 + r3, "")
        self.assertEqual(c1 + c2 + c3, "<div>hello</div>")

    def test_87_v64_double_encoded_tool_call_json_repair(self):
        dbl = json.dumps(json.dumps({"command": "pytest -q"}))
        parsed, repaired = dp.repair_tool_call_json(dbl)
        self.assertEqual(parsed, {"command": "pytest -q"})
        self.assertTrue(repaired)

        tcs = [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": dbl}}]
        valid, key, repaired_tcs = dp.canonicalize_tool_calls(tcs)
        self.assertTrue(valid)
        self.assertIsNotNone(key)
        self.assertIsNotNone(repaired_tcs)
        self.assertEqual(json.loads(repaired_tcs[0]["function"]["arguments"]), {"command": "pytest -q"})

    def test_88_v64_live_prompt_tokens_calibrated_compaction(self):
        # Window=10000 -> 92% threshold = 9200 tokens.
        # At naive 3.2 chars/tok, ~24000 chars looks like ~7500 tokens (NO compaction!).
        # After recording actual usage.prompt_tokens=9000 for ~19000 chars (~2.1 chars/tok),
        # live calibration sees ~24000 chars -> ~11400 tokens (> 9200) and triggers proactive compaction!
        cfg = dp.DunnoProxyConfig(profile="mac-metal", model_profile="inkling2", context_window=10000, context_compact=True, verbose=False)
        state = dp.RuntimeState(cfg)
        # 4 bulky old messages (>3000 chars each so pass 1 compacts them) + 8 recent small messages (~24K total)
        small_dense = [{"role": "system", "content": "SYS_CAL2"}, {"role": "user", "content": "Dense JSON task 2"}]
        for i in range(4):
            small_dense.append({"role": "tool", "tool_call_id": f"d{i}", "content": f"D{i}_" + ("x" * 4500)})
        for i in range(8):
            small_dense.append({"role": "tool", "tool_call_id": f"r{i}", "content": f"R{i}_" + ("y" * 700)})
        body = {"messages": small_dense}
        # ~23.6K chars / 3.2 = 7380 tokens <= 9200 -> no compact yet
        _, did_before = dp.maybe_compact_proactive(body, state)
        self.assertFalse(did_before)

        # Record actual dense prompt_tokens observation (prior turn ~20K chars -> 9000 tokens => ~2.2 chars/tok)
        state.record_prompt_tokens({"messages": small_dense[:-3]}, {"prompt_tokens": 9000})
        # Now live estimate = 9000 + delta -> > 9200 tokens -> proactive compaction MUST fire!
        compacted, did_after = dp.maybe_compact_proactive(body, state)
        self.assertTrue(did_after)
        self.assertLess(dp.estimate_prompt_chars(compacted), dp.estimate_prompt_chars(body))

    def test_89_v64_qwen4_default_2p7_chars_per_token_compaction_threshold(self):
        cfg_ink = dp.DunnoProxyConfig(profile="mac-metal", model_profile="inkling2", context_window=131072)
        cfg_q4 = dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", context_window=131072)
        self.assertAlmostEqual(cfg_ink.default_chars_per_token, 3.2)
        self.assertAlmostEqual(cfg_q4.default_chars_per_token, 2.7)
        self.assertLess(cfg_q4.context_compact_char_limit, cfg_ink.context_compact_char_limit)

    def test_90_v64_universal_400_overflow_recovery_vllm_sglang_llamacpp(self):
        cfg = dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", context_window=131072, context_compact=True, verbose=False)
        state = dp.RuntimeState(cfg)
        msgs = [{"role": "system", "content": "SYS"}] + [
            {"role": "tool", "tool_call_id": f"t{i}", "content": "Z" * 10000} for i in range(12)
        ]
        body = {"messages": msgs, "max_tokens": 8192}

        # 1) vLLM reply clamp first (131072 - 129000 = 2072 reply tokens available)
        vllm_err = "This model's maximum context length is 131072 tokens. However, you requested 137192 tokens (129000 in the messages, 8192 in the completion)."
        rec1, did_compact1 = dp.recover_from_400(body, vllm_err, state)
        self.assertIsNotNone(rec1)
        self.assertFalse(did_compact1)
        self.assertEqual(rec1["max_tokens"], 2072)

        # 2) SGLang hard prompt overflow -> compaction
        sgl_err = "Input length 135000 exceeds max context length 131072."
        rec2, did_compact2 = dp.recover_from_400(body, sgl_err, state)
        self.assertIsNotNone(rec2)
        self.assertTrue(did_compact2)

        # 3) llama.cpp hard overflow -> compaction
        llama_err = "the request (135000 tokens) exceeds the available context size (131072 tokens)"
        state2 = dp.RuntimeState(cfg)
        rec3, did_compact3 = dp.recover_from_400(body, llama_err, state2)
        self.assertIsNotNone(rec3)
        self.assertTrue(did_compact3)

    def test_91_v64_deepconf_fallback_without_split_reasoning_logprobs(self):
        # 1) 700 content-only logprobs: first 188 high (-0.05), last 512 low (-1.50) -> r_tail512 MUST NOT collapse to r_mean!
        c_only = [{"token": "a", "logprob": -0.05}] * 188 + [{"token": "b", "logprob": -1.50}] * 512
        dc1 = dp.extract_deepconf_stats({"logprobs": {"content": c_only}})
        self.assertAlmostEqual(dc1["r_tail512"], -1.50, places=3)
        self.assertGreater(dc1["r_mean"], dc1["r_tail512"] + 0.30)

        # 2) Content logprobs containing </think> boundary -> computes r_mean / r_tail512 strictly on pre-</think> tokens!
        mixed = (
            [{"token": "<think>", "logprob": -0.10}]
            + [{"token": "step", "logprob": -0.80}] * 20
            + [{"token": "</think>", "logprob": -0.01}]
            + [{"token": "answer", "logprob": -0.01}] * 20
        )
        dc2 = dp.extract_deepconf_stats({"logprobs": {"content": mixed}})
        self.assertLess(dc2["r_mean"], -0.70)
        self.assertGreater(dc2["p_ans"], 0.95)

    def test_92_v64_direct_suffix_auto_effort_remap_for_qwen4_and_generic(self):
        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"], handler=lambda body, i: make_completion(content="ok"))
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="0"))
        try:
            st, resp = p.post_json(
                "/v1/chat/completions",
                {
                    "model": "Cyber-Frost-35B-NVFP4-direct",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "auto",
                    "adaptive_min_budget": 4096,
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(b1.requests[0]["body"]["reasoning_effort"], "xhigh")
            self.assertNotIn("adaptive_min_budget", b1.requests[0]["body"])
            self.assertEqual(resp["model"], "Cyber-Frost-35B-NVFP4-direct")
        finally:
            p.close()
            b1.close()

    def test_93_v64_mac_metal_presubmit_critique_respects_16384_cap(self):
        critique_reqs: List[Dict[str, Any]] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                critique_reqs.append(body)
                return make_completion(content="VERDICT: APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"], handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="0", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([
                ("sed -i 's/old/new/' src/foo.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 0, "output": "2 passed"}'),
            ])
            st, resp = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(critique_reqs), 1)
            self.assertEqual(critique_reqs[0]["reasoning_effort"], "xhigh")
            self.assertEqual(critique_reqs[0]["max_tokens"], 16384)
            self.assertLessEqual(critique_reqs[0]["thinking_budget"], 14336)
            self.assertNotIn("adaptive_min_budget", critique_reqs[0])
            self.assertNotIn("answer_max", critique_reqs[0])
            self.assertEqual(resp["dunno_meta"]["audit"], "approved:approved")
        finally:
            p.close()
            b1.close()


# ---------------------------------------------------------------------------
# 15. Forensic Bug Fixes & General Reliability Upgrades
# ---------------------------------------------------------------------------

class TestV64SyncedForensicBugFixes(unittest.TestCase):
    def test_94_bug1_markdown_verdict_and_checklist_parsing_all_formats(self):
        md_rejects = [
            "**VERDICT:** REJECT: Missing null check on empty input.",
            "**VERDICT**: REJECT — Default value was changed.",
            "### VERDICT: REJECT\nThe patch drops error handling for empty buffers.",
            "- **VERDICT:** **REJECT**: Existing unit test was weakened.",
            "> _VERDICT_: **REJECTED** — Edge case untested.",
            "1. **[CONTRADICTED]** Preserve default timeout — changed 30 to 10\n**VERDICT:** **REJECT**",
            "- Handle negative inputs: **[UNVERIFIED]** — no test found\n### VERDICT: REJECT",
            "| Requirement | Status | Notes |\n| Handle negative inputs | **UNVERIFIED** | Missing test |\n**VERDICT:** REJECT",
        ]
        for txt in md_rejects:
            ok, reason, _, gaps = dp._parse_spec_critique_decision(txt)
            self.assertTrue(ok, f"Expected REJECT intercept for:\n{txt}")
            self.assertTrue(bool(reason))
            self.assertTrue(bool(gaps))

        for txt in ("**VERDICT:** APPROVE", "### **VERDICT**: **APPROVED**", "- **VERDICT:** `VERIFIED_OK`"):
            ok, reason, _, _ = dp._parse_spec_critique_decision(txt)
            self.assertFalse(ok, f"Expected APPROVE for: {txt}")
            self.assertEqual(reason, "approved")

        ok_fb, reason_fb, _, gaps_fb = dp._parse_spec_critique_decision(
            "After reviewing the diff, I must REJECT: negative input raises wrong exception."
        )
        self.assertTrue(ok_fb)
        self.assertIn("negative input", reason_fb)
        self.assertTrue(bool(gaps_fb))

        self.assertFalse(dp._parse_spec_critique_decision("Everything looks solid; do not reject this change.")[0])

        # Never fail-open if [CONTRADICTED]/[UNVERIFIED] checklist items exist without explicit APPROVE
        ok_no_v, _, _, gaps_no_v = dp._parse_spec_critique_decision(
            "1. [VERIFIED] Basic flow works\n"
            "2. [CONTRADICTED] Return HTTP 400 on malformed header — code still returns 500\n"
        )
        self.assertTrue(ok_no_v)
        self.assertTrue(any("[CONTRADICTED]" in g for g in gaps_no_v))

    def test_95_bug1_stray_tool_call_stripping_and_critic_max_tokens_cap(self):
        with_closed_tc = (
            "1. **[CONTRADICTED]** Keep backward compatibility\n"
            "**VERDICT:** REJECT: Removed public helper function.\n"
            "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"git diff\"}}</tool_call>"
        )
        ok1, reason1, _, gaps1 = dp._parse_spec_critique_decision(with_closed_tc)
        self.assertTrue(ok1)
        self.assertNotIn("<tool_call>", reason1)
        self.assertTrue(all("<tool_call>" not in g for g in gaps1))

        captured_reqs: List[Dict[str, Any]] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured_reqs.append(body)
                return make_completion(content="VERDICT: APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        cfg = dp.DunnoProxyConfig(
            profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True, presubmit_critique_max_tokens=36864
        )
        proxy = RunningProxy(cfg)
        try:
            msgs = _agent_msgs([
                ("sed -i 's/a/b/' src/app.py", '{"returncode": 0, "output": ""}'),
                ("pytest tests/test_app.py", '{"returncode": 0, "output": "1 passed"}'),
            ])
            st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(captured_reqs), 1)
            self.assertLessEqual(captured_reqs[0]["max_tokens"], 16384)
            self.assertIn("<tool_call>", captured_reqs[0]["messages"][0]["content"])
        finally:
            proxy.close()
            b1.close()

    def test_96_bug1_existing_test_file_modification_flagged_in_critic_prompt(self):
        captured: List[str] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured.append(body["messages"][1]["content"])
                return make_completion(content="VERDICT: APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            diff_mod_test = (
                "diff --git a/tests/test_logger.py b/tests/test_logger.py\n"
                "--- a/tests/test_logger.py\n"
                "+++ b/tests/test_logger.py\n"
                "@@ -10,1 +10,1 @@\n"
                "-assert records[-2] == 'ready'\n"
                "+assert records[-3] == 'ready'\n"
            )
            msgs_mod = _agent_msgs([
                ("sed -i 's/-2/-3/' tests/test_logger.py", '{"returncode": 0, "output": ""}'),
                ("git diff", json.dumps({"returncode": 0, "output": diff_mod_test})),
            ], task="Fix duplicate log entry without weakening existing tests.")
            st1, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_mod, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertIn("modified_existing_test_files=True", captured[0])
            self.assertIn("tests/test_logger.py", captured[0])
        finally:
            proxy.close()
            b1.close()

    def test_97_bug2_presubmit_max_intercepts_default_2_and_never_empty_content(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(
                    content="**VERDICT:** REJECT: Empty payload crashes parser.\n```bash\npytest -k test_empty\n```"
                )
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([("sed -i 's/a/b/' parser.py", '{"returncode": 0, "output": ""}')], task="Bug2 metal test")
            st1, r1 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertTrue(r1["dunno_meta"]["audit"].startswith("intercepted#1:"))
            self.assertTrue(len(r1["choices"][0]["message"]["content"].strip()) > 20)
            st2, r2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertTrue(r2["dunno_meta"]["audit"].startswith("intercepted#2:"))
            st3, r3 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st3, 200)
            self.assertEqual(r3["dunno_meta"]["audit"], "cap_bypass:2")
        finally:
            proxy.close()
            b1.close()

        _, safe_cmd = dp._synthesize_spec_nudge(["[CONTRADICTED] Bad default"], "Default changed")
        proc = subprocess.run(["/bin/sh", "-c", safe_cmd], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)

    def test_98_bug3_classify_bash_and_parse_read_slice_strip_shell_boilerplate(self):
        for cmd in (
            "cd /app && sed -n '1,80p' foo.py",
            "cd /app && cat bar.py",
            "cd /app && grep -rn baz .",
            "cd /app && git diff",
            "cd /app && ls -la",
            "cd '/app/my repo'; head -n 20 foo.py",
            "set -e && export FOO=1 && cd /app && cat bar.py",
        ):
            self.assertEqual(dp.classify_bash_command(cmd), "read", f"Expected read for {cmd!r}")
        self.assertEqual(dp.classify_bash_command("cd /app && pytest -q"), "test")
        self.assertEqual(dp.classify_bash_command("cd /app && sed -i 's/a/b/' x.py"), "edit")
        self.assertEqual(dp.parse_read_slice("cd /app && sed -n '1,80p' foo.py"), ("range", "foo.py", 1, 80))

    def test_99_bug3_det_score_clean_finish_beats_truncated_and_no_n1_metric_inflation(self):
        cfg = dp.DunnoProxyConfig(profile="5090")
        state = dp.RuntimeState(cfg)
        msgs = _agent_msgs([
            ("sed -n '1,100p' src/app.py", '{"returncode": 0, "output": "..."}'),
            ("pytest", '{"returncode": 1, "output": "FAILED"}'),
        ])
        sig = dp.classify_agent_turn(msgs, cfg)
        c_clean_dup = {
            "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
            "natural": True, "panic": False, "fin": "tool_calls", "rtok": 200,
            "r_mean": -0.15, "r_tail512": -0.15, "p_ans": 0.90,
            "cmd": "sed -n '20,40p' src/app.py", "norm_cmd": "sed -n 20,40p src/app.py",
            "read_slice": ("range", "src/app.py", 20, 40),
            "action_kind": "read", "key": "TC:dup", "source": "A",
            "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
        }
        c_trunc = dict(c_clean_dup, natural=False, fin="length", cmd="cat src/other.py", norm_cmd="cat src/other.py", read_slice=("full", "src/other.py", 1, 10**9), key="TC:trunc")
        winner, _ = dp._select_agent_winner([c_trunc, c_clean_dup], sig, msgs, "", "Inkling", state, "tool_calls")
        self.assertEqual(winner["key"], "TC:dup")

        # Late wrapup disables edit boost
        turns = [("sed -i 's/a/b/' src/app.py", '{"returncode": 0, "output": ""}')]
        turns += [(f"cat src/f_{i}.py", '{"returncode": 0, "output": "ok"}') for i in range(91)]
        sig_late = dp.classify_agent_turn(_agent_msgs(turns), cfg)
        mult_e, tag_e = dp._forward_progress_boost({"action_kind": "edit", "cmd": "sed -i 's/x/y/' src/app.py", "norm_cmd": ""}, sig_late, cfg)
        self.assertEqual(mult_e, 1.0)
        self.assertEqual(tag_e, "late_wrapup_edit_neutral")

        # Single-candidate N=1 turn does not inflate forward_progress_boosts
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("sed -i 's/1/2/' src/a.py")))
        p = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            m = _agent_msgs([("ls", '{"returncode": 0, "output": "a"}'), ("cat a", '{"returncode": 0, "output": "1"}')])
            st, resp = p.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["dunno_meta"]["vote"], "single")
            _, met = p.get_json("/metrics")
            self.assertEqual(met["forward_progress_boosts"], 0)
        finally:
            p.close()
            b1.close()

    def test_100_bug4_hard_failure_rc0_and_content_loop_guard(self):
        self.assertFalse(dp._is_hard_failure_obs('{"returncode": 0, "output": "pkg/a.go:42: func f()"}', cmd_kind="read"))
        self.assertFalse(dp._is_hard_failure_obs('{"returncode": 0, "output": "OK -> ValueError: bad"}', cmd_kind="other"))
        self.assertTrue(dp._is_hard_failure_obs('{"returncode": 0, "output": "FAILED tests/test_a.py::test_x"}', cmd_kind="test"))
        self.assertTrue(dp._is_hard_failure_obs('{"returncode": 1, "output": ""}', cmd_kind="read"))

        rep_block = "echo checking_repeated_tool_call_content_payload_1234567890_alpha_beta_gamma; " * 4

        def _handler(body, i):
            if i == 0:
                chunks = [
                    {"id": "clg", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "<tool_call>{\"cmd\":\""}}]},
                ] + [
                    {"id": "clg", "choices": [{"index": 0, "delta": {"content": rep_block}}]}
                    for _ in range(30)
                ] + ["[DONE]"]
                return ("sse", chunks)
            return make_completion(content="FINAL_ANSWER: rescued_metal_content_loop")

        b1 = MockBackend(handler=_handler)
        p = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="0", loop_guard=True))
        try:
            st, resp = p.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "max_tokens": 32768})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertGreater(b1.requests[1]["body"].get("temperature", 0.0), 0.0)
            self.assertNotIn("answer_max", b1.requests[1]["body"])  # qwen4_moe safety preserved!
            _, met = p.get_json("/metrics")
            self.assertEqual(met["loop_guard_aborts"], 1)
            self.assertEqual(met["content_loop_guard_aborts"], 1)
        finally:
            p.close()
            b1.close()

    def test_101_bug4_deep_turn_effort_respects_backend_capabilities_qwen4_and_inkling2(self):
        # 1. qwen4_moe with 0079=1: Tier-0 explore -> "auto" (1024); Tier-2 post_error -> "xhigh" (NOT "max"!)
        b_q = MockBackend(
            models=["Cyber-Frost-35B-NVFP4"],
            health_payload={"status": "ok", "has_0079": True},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("git status")),
        )
        p_q = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b_q.url, engine_has_0079="1"))
        try:
            m_explore = _agent_msgs([
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            m_err = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            st1, r1 = p_q.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m_explore, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertEqual(b_q.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(b_q.requests[0]["body"]["adaptive_min_budget"], 1024)
            self.assertFalse(r1["dunno_meta"]["deep_effort_actuated"])

            before = len(b_q.requests)
            st2, r2 = p_q.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m_err, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertTrue(r2["dunno_meta"]["deep_effort_actuated"])
            for r in b_q.requests[before:]:
                self.assertEqual(r["body"]["reasoning_effort"], "xhigh")
                self.assertNotIn("adaptive_min_budget", r["body"])
        finally:
            p_q.close()
            b_q.close()

        # 2. inkling2 with 0079=1: Tier-0 explore -> "auto" (1024); Tier-2 post_error -> "max"; toggle DEEP_TURN_MAX_EFFORT=0 -> "auto"
        b_i = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("git status")))
        b_off = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("git status")))
        p_i = RunningProxy(dp.DunnoProxyConfig(profile="5090", model_profile="inkling2", backend=b_i.url, engine_has_0079="1"))
        p_off = RunningProxy(dp.DunnoProxyConfig(profile="5090", model_profile="inkling2", backend=b_off.url, engine_has_0079="1", deep_turn_max_effort=False))
        try:
            m_err = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "FAILED"}'),
            ])
            st1, _ = p_i.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_err, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertEqual(b_i.requests[0]["body"]["reasoning_effort"], "max")

            st2, _ = p_off.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_err, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertEqual(b_off.requests[0]["body"]["reasoning_effort"], "auto")
            self.assertEqual(b_off.requests[0]["body"]["adaptive_min_budget"], 20480)
        finally:
            p_i.close()
            p_off.close()
            b_i.close()
            b_off.close()

    def test_102_p0_1_content_loop_guard_zero_false_positives_and_per_index_tc_tracking(self):
        # 1. Normal 10+ method unittest file (>6000 chars) MUST return False
        unittest_code = "\n\n".join(
            f"    def test_case_{i:02d}_behavior(self):\n"
            f"        res = compute_value(arg_a={i}, arg_b={i * 3 + 1}, mode='mode_{i}')\n"
            f"        self.assertEqual(res.status_code, 200)\n"
            f"        self.assertEqual(res.payload['item_{i}'], {i * 7 + 2})\n"
            f"        self.assertTrue(res.verified_for_case_{i})\n"
            for i in range(25)
        )
        self.assertGreaterEqual(len(unittest_code), 6000)
        self.assertFalse(dp._detect_content_loop(unittest_code, len(unittest_code)))

        # 2. 12+ item JSON fixture array (>6000 chars) MUST return False
        json_fixture = json.dumps(
            [
                {
                    "id": f"rec-{i:04d}",
                    "name": f"service_endpoint_{i}_handler",
                    "description": f"Validates request payload variant #{i} with offset {i * 17}",
                    "tags": [f"tag_{i}", f"group_{i % 5}", f"tier_{i % 3}"],
                    "enabled": (i % 2 == 0),
                    "timeout_ms": 1000 + i * 250,
                }
                for i in range(30)
            ],
            indent=2,
        )
        self.assertGreaterEqual(len(json_fixture), 6000)
        self.assertFalse(dp._detect_content_loop(json_fixture, len(json_fixture)))

        # 3. 6+ `# ====` comment banners interleaved with normal code (>6000 chars) MUST return False
        banner_code = "\n".join(
            f"# {'=' * 78}\n# Section {i}: module_part_{i}\n# {'=' * 78}\n"
            + "\n".join(f"def fn_{i}_{j}(x): return x + {i * 100 + j}" for j in range(15))
            for i in range(10)
        )
        self.assertGreaterEqual(len(banner_code), 6000)
        self.assertFalse(dp._detect_content_loop(banner_code, len(banner_code)))

        # 4. `<tool_call>` inside fenced code blocks and heredocs MUST NOT trigger unclosed tag count!
        fenced_doc = "```xml\n" + "<tool_call>\n" * 8 + "```\n"
        self.assertEqual(dp._count_unclosed_tool_calls_outside_code(fenced_doc), (0, 0))
        heredoc_cmd = "cat <<'EOF' > docs/example.md\n" + "<tool_call>\n" * 8 + "EOF\n"
        self.assertEqual(dp._count_unclosed_tool_calls_outside_code(heredoc_cmd), (0, 0))
        raw_spam = "<tool_call>foo\n" * 6
        delta, _ = dp._count_unclosed_tool_calls_outside_code(raw_spam)
        self.assertEqual(delta, 6)
        self.assertTrue(dp._detect_content_loop(raw_spam, len(raw_spam), open_tc_delta=delta))

        # 5. 12 parallel `sed -n` tool calls streamed over SSE MUST NOT abort (per-index tracking!)
        def _parallel_12_handler(body, i):
            chunks = [{"id": "par12", "choices": [{"index": 0, "delta": {"role": "assistant"}}]}]
            for idx in range(12):
                chunks.append({
                    "id": "par12",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "id": f"call_{idx}",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps({"command": f"sed -n '{idx * 40 + 1},{idx * 40 + 40}p' src/module.py"}),
                                },
                            }]
                        },
                    }],
                })
            chunks.append({"id": "par12", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
            chunks.append("[DONE]")
            return ("sse", chunks)

        b1 = MockBackend(handler=_parallel_12_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", loop_guard=True))
        try:
            msgs = _agent_msgs([("ls", '{"returncode": 0, "output": "src/"}'), ("pwd", '{"returncode": 0, "output": "/app"}')])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(resp["choices"][0]["message"]["tool_calls"]), 12)
            _, met = proxy.get_json("/metrics")
            self.assertEqual(met["loop_guard_aborts"], 0)
        finally:
            proxy.close()
            b1.close()

    def test_103_p0_2_extract_obs_output_head_tail_and_stdout_stderr(self):
        head_diff = (
            "diff --git a/src/core.py b/src/core.py\n--- a/src/core.py\n+++ b/src/core.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
            + ("# filler context line\n" * 300)
        )
        tail_diff = (
            "diff --git a/tests/test_core.py b/tests/test_core.py\n"
            "--- a/tests/test_core.py\n+++ b/tests/test_core.py\n"
            "@@ -20,1 +20,1 @@\n-assert res == 1\n+assert res == 2\n"
        )
        obs_head_tail_diff = json.dumps({"returncode": 0, "output_head": head_diff, "output_tail": tail_diff})
        mod = dp._detect_modified_existing_test_files([(2, "git diff", "read", obs_head_tail_diff)], [])
        self.assertEqual(mod, ["tests/test_core.py"])

        obs_head_tail_fail = json.dumps({
            "returncode": 0,
            "output_head": "collecting tests...\n" + ("passed test_ok\n" * 400),
            "output_tail": "FAILED tests/test_core.py::test_edge\n=== 1 failed, 400 passed in 2.1s ===\n",
        })
        self.assertTrue(dp._is_hard_failure_obs(obs_head_tail_fail, cmd_kind="test"))

        obs_stdout_stderr = json.dumps({
            "returncode": 0,
            "stdout": "running suite...\nok",
            "stderr": "FAILED tests/test_net.py::test_timeout",
        })
        self.assertTrue(dp._is_hard_failure_obs(obs_stdout_stderr, cmd_kind="test"))

    def test_104_p0_3_redos_regex_guards_finish_under_50ms(self):
        t0 = time.perf_counter()
        evil_set = "set " + "-a " * 30 + "!"
        self.assertEqual(dp._strip_shell_boilerplate(evil_set), evil_set)
        self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)

        t1 = time.perf_counter()
        evil_banner = "=== 1 failed " + "=" * 30000 + "!\n"
        self.assertFalse(dp._is_hard_failure_obs(json.dumps({"returncode": 0, "output": evil_banner}), cmd_kind="test"))
        self.assertLess((time.perf_counter() - t1) * 1000.0, 50.0)

    def test_105_p1_1_classify_bash_command_zero_false_edits_and_shell_chains(self):
        self.assertEqual(dp.classify_bash_command("grep -ln handle src/"), "read")
        self.assertEqual(dp.classify_bash_command('python3 -c "print(open(\'a.py\').read())"'), "other")
        self.assertEqual(dp.classify_bash_command('python3 -c "print(open(\'a.py\', \'r\').read())"'), "other")
        self.assertEqual(dp.classify_bash_command('python3 -c "open(\'a.py\', \'w\').write(\'x\')"'), "edit")
        self.assertEqual(dp.classify_bash_command('python3 -c "open(\'a.py\', mode=\'a\').write(\'x\')"'), "edit")
        self.assertEqual(dp.classify_bash_command('rg "fn foo() -> Result" src/'), "read")
        self.assertEqual(dp.classify_bash_command('rg "=>" src/'), "read")
        self.assertEqual(dp.classify_bash_command("awk 'length > 79' src/app.py"), "read")
        self.assertEqual(dp.classify_bash_command("sed -n '1,20p' src/app.py # sed -i note"), "read")
        self.assertEqual(dp.classify_bash_command("pytest -q > /tmp/final_test.log 2>&1"), "test")
        self.assertEqual(dp.classify_bash_command("go test ./... 2>&1 | tee /tmp/test.log"), "test")
        self.assertEqual(dp.classify_bash_command("yarn jest 2>&1 | tee -a /var/tmp/jest.out"), "test")
        self.assertEqual(dp.classify_bash_command("pytest -q > results.txt"), "edit")
        self.assertEqual(dp.classify_bash_command("cd /app && sleep 5 && pytest tests/"), "test")
        self.assertEqual(dp.classify_bash_command("cd /app && sleep 5 && sed -i 's/a/b/' src/a.py"), "edit")
        self.assertEqual(dp.classify_bash_command("VAR=1 && cat a.py"), "read")
        self.assertEqual(dp.classify_bash_command("env PYTHONPATH=/app pytest -q"), "test")
        _, nudge_cmd = dp._synthesize_spec_nudge(["[CONTRADICTED] Remove /tmp/shim hack and go.work"], "dirty shim")
        self.assertEqual(dp.classify_bash_command(nudge_cmd), "other")
        sig = dp.classify_agent_turn(_agent_msgs([(nudge_cmd, '{"returncode": 1, "output": "rejected"}')]), dp.DunnoProxyConfig())
        self.assertFalse(sig.dirty_shim_flag)

    def test_106_p1_2_spec_critique_thinking_budget_length_retry_and_parser_edge_cases(self):
        cleaned = dp._clean_md_line("* Handle `__init__` with **kwargs: **[UNVERIFIED]** — missing check")
        self.assertTrue(cleaned.startswith("- "))
        self.assertIn("__init__", cleaned)
        self.assertIn("**kwargs", cleaned)
        ok_b, _, _, gaps_b = dp._parse_spec_critique_decision("* Handle `__init__` with **kwargs: **[UNVERIFIED]** — missing check")
        self.assertTrue(ok_b)
        self.assertTrue(any("__init__" in g and "**kwargs" in g for g in gaps_b))

        unclosed_before_v = "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"\nVERDICT: REJECT: Missing null check on input."
        ok_u, reason_u, _, _ = dp._parse_spec_critique_decision(unclosed_before_v)
        self.assertTrue(ok_u)
        self.assertIn("Missing null check", reason_u)

        prose_num = "1. [UNVERIFIED] Handle negative timeout — missing test\n2. APPROVED tests do not cover negative values\n"
        self.assertTrue(dp._parse_spec_critique_decision(prose_num)[0])
        self.assertTrue(dp._parse_spec_critique_decision("1. [CONTRADICTED] Default changed\nAPPROVE\n")[0])

        self.assertFalse(dp._parse_spec_critique_decision("1. [VERIFIED] REJECT invalid tokens with 400\nAll requirements are verified and ready to submit.")[0])
        self.assertFalse(dp._parse_spec_critique_decision("There is no need to ever REJECT this clean fix.")[0])
        self.assertFalse(dp._parse_spec_critique_decision("Deciding APPROVE vs REJECT: everything is clean.")[0])
        self.assertFalse(dp._parse_spec_critique_decision("1. [VERIFIED] State machine transitions to REJECT on error\nApproved and ready to submit.")[0])

        ok_ji, reason_ji, _, gaps_ji = dp._parse_spec_critique_decision(json.dumps({"verdict": "REJECT: Missing empty check"}))
        self.assertTrue(ok_ji)
        self.assertIn("Missing empty check", reason_ji)
        self.assertTrue(bool(gaps_ji))
        self.assertFalse(dp._parse_spec_critique_decision("REJECT")[0])
        self.assertFalse(dp._parse_spec_critique_decision("VERDICT: REJECT")[0])

        critic_reqs: List[Dict[str, Any]] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                critic_reqs.append(body)
                if len(critic_reqs) == 1:
                    return make_completion(reasoning="thinking too long...", content="", finish_reason="length")
                return make_completion(content="1. [UNVERIFIED] Edge case Z\nVERDICT: REJECT: Edge case Z untested")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            msgs = _agent_msgs([("sed -i 's/1/2/' src/a.py", '{"returncode": 0, "output": ""}')], task="Metal critic retry test")
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(critic_reqs), 2)
            self.assertEqual(critic_reqs[0]["thinking_budget"], 14336)
            self.assertEqual(critic_reqs[1]["temperature"], 0.2)
            self.assertEqual(critic_reqs[1]["thinking_budget"], 6144)
            self.assertTrue(resp["dunno_meta"]["audit"].startswith("intercepted#1:"))
            st2, resp2 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertTrue(resp2["dunno_meta"]["audit"].startswith("intercepted#2:"))
            _, met = proxy.get_json("/metrics")
            self.assertEqual(met["presubmit_spec_critiques"], 2)
            self.assertEqual(met["presubmit_spec_rejects"], 2)
        finally:
            proxy.close()
            b1.close()

    def test_107_p1_3_backend_capabilities_generic_and_strip_never_attach_adaptive_min_budget(self):
        # 1. generic + 0079=1: eff=="high" (never "auto"), so adaptive_min_budget MUST NEVER be attached and deep_actuated==False!
        b_gen = MockBackend(
            models=["custom-openai-model"],
            health_payload={"status": "ok", "has_0079": True},
            handler=lambda body, i: (
                make_completion(content="VERDICT: APPROVE")
                if "pre-submission" in ((body.get("messages") or [{}])[0].get("content", "")).lower()
                else make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
            ),
        )
        p_gen = RunningProxy(
            dp.DunnoProxyConfig(profile="mac-metal", model_profile="generic", backend=b_gen.url, engine_has_0079="1")
        )
        try:
            m_explore = _agent_msgs([
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            st1, r1 = p_gen.post_json("/v1/chat/completions", {"model": "custom-openai-model", "messages": m_explore, "tools": [BASH_TOOL]})
            self.assertEqual(st1, 200)
            self.assertFalse(r1["dunno_meta"]["deep_effort_actuated"])
            self.assertIsNone(r1["dunno_meta"]["adaptive_min_budget"])
            for req in b_gen.requests:
                self.assertNotIn("adaptive_min_budget", req["body"])

            # Also verify presubmit critique on generic + 0079=1 NEVER attaches adaptive_min_budget or increments deep_effort_escalations!
            b_gen.requests.clear()
            m_edit = _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')], task="Generic presubmit")
            st2, r2 = p_gen.post_json("/v1/chat/completions", {"model": "custom-openai-model", "messages": m_edit, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertFalse(r2["dunno_meta"]["deep_effort_actuated"])
            for req in b_gen.requests:
                self.assertNotIn("adaptive_min_budget", req["body"])
                self.assertNotIn("thinking_budget", req["body"])
            _, met = p_gen.get_json("/metrics")
            self.assertEqual(met["deep_effort_escalations"], 0)
        finally:
            p_gen.close()
            b_gen.close()

        # 2. default_effort_override="strip" + 0079=1: eff==None -> NEVER attaches reasoning_effort or adaptive_min_budget!
        b_strip = MockBackend(
            models=["non-reasoning-model"],
            health_payload={"status": "ok", "has_0079": True},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("git status")),
        )
        p_strip = RunningProxy(
            dp.DunnoProxyConfig(
                profile="mac-metal",
                model_profile="generic",
                default_effort_override="strip",
                backend=b_strip.url,
                engine_has_0079="1",
            )
        )
        try:
            m_explore = _agent_msgs([
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "ok"}'),
            ])
            st, resp = p_strip.post_json("/v1/chat/completions", {"model": "non-reasoning-model", "messages": m_explore, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertFalse(resp["dunno_meta"]["deep_effort_actuated"])
            self.assertIsNone(resp["dunno_meta"]["adaptive_min_budget"])
            self.assertIsNone(resp["dunno_meta"]["reasoning_effort"])
            self.assertNotIn("reasoning_effort", b_strip.requests[0]["body"])
            self.assertNotIn("adaptive_min_budget", b_strip.requests[0]["body"])
        finally:
            p_strip.close()
            b_strip.close()

        # 3. Loop-guard retry when supports_thinking_budget=False MUST pop max_completion_tokens!
        loop_chunk = "Repeat the same invariant over and over again forever and ever! " * 6

        def _loop_generic_handler(body, i):
            if i == 0:
                chunks = [
                    {"id": "lg", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": loop_chunk}}]}
                    for _ in range(10)
                ] + ["[DONE]"]
                return ("sse", chunks)
            return make_completion(content="FINAL_ANSWER: ok")

        b_lg = MockBackend(models=["custom-openai-model"], handler=_loop_generic_handler)
        p_lg = RunningProxy(
            dp.DunnoProxyConfig(profile="mac-metal", model_profile="generic", backend=b_lg.url, engine_has_0079="0", loop_guard=True)
        )
        try:
            st, _ = p_lg.post_json(
                "/v1/chat/completions",
                {"model": "custom-openai-model", "messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 16384},
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(b_lg.requests), 2)
            self.assertNotIn("max_completion_tokens", b_lg.requests[1]["body"])
            self.assertEqual(b_lg.requests[1]["body"]["max_tokens"], 8192)
            self.assertNotIn("thinking_budget", b_lg.requests[1]["body"])
        finally:
            p_lg.close()
            b_lg.close()

    def test_108_p1_4_detect_modified_existing_test_files_sed_perl_and_narrow_diff(self):
        for ecmd in (
            "sed -i 's/foo bar/baz qux/' tests/test_spaces.py",
            "sed -i.bak 's/1/2/' tests/test_bak.py",
            "sed -i -e 's/1/2/' -e 's/3/4/' tests/test_multi_e.py",
            "perl -pi -e 's/old/new/g' tests/test_perl.py",
        ):
            found = dp._detect_modified_existing_test_files([], [(1, ecmd, "edit", "")])
            self.assertEqual(len(found), 1, f"Expected 1 test file for: {ecmd}")
            self.assertTrue(found[0].startswith("tests/test_"))

        full_diff_obs = json.dumps({
            "returncode": 0,
            "output": (
                "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n"
                "diff --git a/tests/test_app.py b/tests/test_app.py\n--- a/tests/test_app.py\n+++ b/tests/test_app.py\n"
                "@@ -5 +5 @@\n-assert x == 1\n+assert x == 2\n"
            ),
        })
        narrow_diff_obs = json.dumps({
            "returncode": 0,
            "output": "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n",
        })
        found_agg = dp._detect_modified_existing_test_files(
            [(2, "git diff", "read", full_diff_obs), (4, "git diff src/app.py", "read", narrow_diff_obs)],
            [],
        )
        self.assertEqual(found_agg, ["tests/test_app.py"])

    def test_109_p2_loop_guard_small_max_tokens_and_dunno_meta_accuracy(self):
        loop_chunk = "Repeat the same invariant over and over again forever and ever! " * 6

        def _handler_small_mt(body, i):
            if i == 0:
                chunks = [
                    {"id": "smt", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": loop_chunk}}]}
                    for _ in range(10)
                ] + ["[DONE]"]
                return ("sse", chunks)
            return make_completion(content="FINAL_ANSWER: ok")

        b1 = MockBackend(handler=_handler_small_mt)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", loop_guard=True))
        try:
            st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "x"}], "max_tokens": 512})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)
            self.assertEqual(b1.requests[1]["body"]["thinking_budget"], 256)
            self.assertLess(b1.requests[1]["body"]["thinking_budget"], 512)
        finally:
            proxy.close()
            b1.close()

        def _handler_esc(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc("git status"), r_lp=-2.5)
            return make_completion(tool_calls=bash_tc("git diff"), r_lp=-0.1)

        b2 = MockBackend(handler=_handler_esc)
        proxy2 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b2.url, engine_has_0079="1"))
        try:
            msgs_t1 = _agent_msgs([
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("pytest", '{"returncode": 0, "output": "1 passed"}'),
            ])
            st, resp = proxy2.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_t1, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["dunno_meta"]["tier"], 2)
            self.assertEqual(resp["dunno_meta"]["reasoning_effort"], "max")
            self.assertTrue(resp["dunno_meta"]["deep_effort_actuated"])
            self.assertIsNone(resp["dunno_meta"]["adaptive_min_budget"])
        finally:
            proxy2.close()
            b2.close()

    def test_110_v64_nontool_longctx_min_budget_capability_gated(self):
        long_prompt = "Context document line with distinct facts.\n" * 1000  # > 40,000 chars

        # 1. inkling2 + 0079=1: long-context non-tool prompt gets adaptive_min_budget=4096 (on fast + esc),
        #    preserves higher caller floor (8192), skips short prompts, and skips non-"auto" effort ("max")!
        def _inkling_handler(body, i):
            if i == 0:
                return make_completion(content="FINAL_ANSWER: 42", r_lp=-1.2)
            return make_completion(content="FINAL_ANSWER: 42", r_lp=-0.05)

        b_i = MockBackend(handler=_inkling_handler)
        p_i = RunningProxy(dp.DunnoProxyConfig(profile="5090", model_profile="inkling2", backend=b_i.url, engine_has_0079="1"))
        try:
            st_h, h = p_i.get_json("/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(h["version"], "dunno-proxy/1.0.2")
            self.assertEqual(h["nontool_longctx_min_budget"], 4096)
            self.assertTrue(h["capabilities"]["supports_adaptive_min_budget"])

            st1, r1 = p_i.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": long_prompt}], "reasoning_effort": "auto"},
            )
            self.assertEqual(st1, 200)
            self.assertEqual(r1["dunno_meta"]["adaptive_min_budget"], 4096)
            self.assertGreaterEqual(len(b_i.requests), 2)
            for req in b_i.requests:
                self.assertEqual(req["body"].get("reasoning_effort"), "auto")
                self.assertEqual(req["body"].get("adaptive_min_budget"), 4096)

            # Higher caller floor preserved
            b_i.requests.clear()
            st_hi, r_hi = p_i.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": long_prompt}], "reasoning_effort": "auto", "adaptive_min_budget": 8192},
            )
            self.assertEqual(st_hi, 200)
            self.assertEqual(r_hi["dunno_meta"]["adaptive_min_budget"], 8192)
            hi_reqs = [r for r in b_i.requests if r["body"].get("adaptive_min_budget") == 8192]
            self.assertGreaterEqual(len(hi_reqs), 1)

            # Short non-tool prompt MUST NOT attach adaptive_min_budget
            b_i.requests.clear()
            st_s, r_s = p_i.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": "auto"},
            )
            self.assertEqual(st_s, 200)
            self.assertIsNone(r_s["dunno_meta"]["adaptive_min_budget"])
            short_reqs = [
                r for r in b_i.requests
                if any(m.get("content") == "2+2?" for m in (r["body"].get("messages") or []))
            ]
            self.assertGreaterEqual(len(short_reqs), 1)
            self.assertNotIn("adaptive_min_budget", short_reqs[0]["body"])

            # Explicit non-"auto" effort ("max") MUST NOT attach adaptive_min_budget
            b_i.requests.clear()
            st_m, r_m = p_i.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": long_prompt}], "reasoning_effort": "max"},
            )
            self.assertEqual(st_m, 200)
            self.assertIsNone(r_m["dunno_meta"]["adaptive_min_budget"])
            max_reqs = [r for r in b_i.requests if r["body"].get("reasoning_effort") == "max"]
            self.assertGreaterEqual(len(max_reqs), 1)
            self.assertNotIn("adaptive_min_budget", max_reqs[0]["body"])
        finally:
            p_i.close()
            b_i.close()

        # 2. qwen4_moe on Mac Metal (no 0079, engine_has_0079="auto"): NEVER leaks adaptive_min_budget!
        b_q = MockBackend(
            models=["Cyber-Frost-35B-NVFP4"],
            health_payload={"status": "ok"},
            handler=lambda body, i: make_completion(content="FINAL_ANSWER: 99"),
        )
        p_q = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b_q.url, engine_has_0079="auto"))
        try:
            st_q, r_q = p_q.post_json(
                "/v1/chat/completions",
                {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": long_prompt}], "reasoning_effort": "auto"},
            )
            self.assertEqual(st_q, 200)
            self.assertFalse(p_q.state.caps.supports_adaptive_min_budget)
            self.assertIsNone(r_q["dunno_meta"]["adaptive_min_budget"])
            for req in b_q.requests:
                self.assertEqual(req["body"].get("reasoning_effort"), "xhigh")
                self.assertNotIn("adaptive_min_budget", req["body"])
        finally:
            p_q.close()
            b_q.close()

        # 3. generic + 0079=1: supports_adaptive_min_budget=False -> NEVER leaks adaptive_min_budget!
        b_g = MockBackend(
            models=["custom-openai-model"],
            health_payload={"status": "ok", "has_0079": True},
            handler=lambda body, i: make_completion(content="FINAL_ANSWER: 99"),
        )
        p_g = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="generic", backend=b_g.url, engine_has_0079="1"))
        try:
            st_g, r_g = p_g.post_json(
                "/v1/chat/completions",
                {"model": "custom-openai-model", "messages": [{"role": "user", "content": long_prompt}], "reasoning_effort": "auto"},
            )
            self.assertEqual(st_g, 200)
            self.assertFalse(p_g.state.caps.supports_adaptive_min_budget)
            self.assertIsNone(r_g["dunno_meta"]["adaptive_min_budget"])
            for req in b_g.requests:
                self.assertEqual(req["body"].get("reasoning_effort"), "high")
                self.assertNotIn("adaptive_min_budget", req["body"])
        finally:
            p_g.close()
            b_g.close()

        # 4. Explicit supports_adaptive_min_budget=False on inkling2 + 0079=1 blocks adaptive_min_budget cleanly!
        b_noamb = MockBackend(handler=lambda body, i: make_completion(content="FINAL_ANSWER: 1"))
        p_noamb = RunningProxy(dp.DunnoProxyConfig(profile="5090", model_profile="inkling2", backend=b_noamb.url, engine_has_0079="1"))
        try:
            p_noamb.state.caps.supports_adaptive_min_budget = False
            st_n, r_n = p_noamb.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": long_prompt}], "reasoning_effort": "auto"},
            )
            self.assertEqual(st_n, 200)
            self.assertIsNone(r_n["dunno_meta"]["adaptive_min_budget"])
            self.assertNotIn("adaptive_min_budget", b_noamb.requests[0]["body"])
        finally:
            p_noamb.close()
            b_noamb.close()

    def test_111_v64_fix3a_unresolved_failed_test_blocks_cap_bypass_and_clears_on_clean_rerun(self):
        self.assertFalse(dp._test_cmd_supersedes("pytest tests/test_a.py -k test_happy", "pytest tests/test_a.py"))
        self.assertFalse(dp._test_cmd_supersedes("pytest tests/test_a.py --deselect tests/test_a.py::test_edge", "pytest tests/test_a.py"))
        self.assertFalse(dp._test_cmd_supersedes("pytest tests/test_b.py", "pytest tests/test_a.py"))
        self.assertTrue(dp._test_cmd_supersedes("cd /app && pytest tests/test_a.py -v 2>&1 | tail -n 20", "pytest tests/test_a.py -q"))
        self.assertTrue(dp._test_cmd_supersedes("pytest tests/test_a.py", "pytest tests/test_a.py::TestX::test_broken"))
        self.assertFalse(dp._test_cmd_supersedes("go test -run TestBar ./pkg/foo/...", "go test ./pkg/foo/..."))
        self.assertFalse(dp._test_cmd_supersedes("go test ./pkg/foo", "go test ./pkg/foo/..."))
        self.assertTrue(dp._test_cmd_supersedes("go test ./...", "go test ./pkg/foo/..."))
        self.assertFalse(dp._test_cmd_supersedes("npm test -- tests/a.test.js -t one", "npm test -- tests/a.test.js"))
        self.assertTrue(dp._test_cmd_supersedes("npm test", "npm test -- tests/a.test.js"))

        cfg_s = dp.DunnoProxyConfig(profile="mac-metal")
        sig_eph = dp.classify_agent_turn(
            _agent_msgs([
                ("python3 /tmp/repro.py", '{"returncode": 1, "output": "AssertionError"}'),
                ("pytest", '{"returncode": 127, "output": "bash: pytest: command not found"}'),
            ]),
            cfg_s,
        )
        self.assertEqual(sig_eph.unresolved_failed_test_cmd, "")

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="1. [CONTRADICTED] Full suite failing\nVERDICT: REJECT: Run full test file")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"], health_payload={"status": "ok"}, handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="auto", presubmit_spec_critique=True))
        try:
            task = "Metal Fix 3A failed test guard"
            m0 = _agent_msgs([("sed -i 's/1/2/' src/core.py", '{"returncode": 0, "output": ""}')], task=task)
            proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m0, "tools": [BASH_TOOL]})  # #1
            proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m0, "tools": [BASH_TOOL]})  # #2

            m_narrow = _agent_msgs(
                [
                    ("sed -i 's/1/2/' src/core.py", '{"returncode": 0, "output": ""}'),
                    ("pytest tests/test_core.py", '{"returncode": 1, "output": "FAILED tests/test_core.py::test_edge"}'),
                    ("sed -i 's/2/3/' src/core.py", '{"returncode": 0, "output": ""}'),
                    ("pytest tests/test_core.py -k test_happy", '{"returncode": 0, "output": "1 passed"}'),
                ],
                task=task,
            )
            st3, r3 = proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m_narrow, "tools": [BASH_TOOL]})
            self.assertEqual(st3, 200)
            self.assertTrue(r3["dunno_meta"]["audit"].startswith("intercepted#3:bypass_blocked_failed_test:"), r3["dunno_meta"]["audit"])
            self.assertTrue(r3["dunno_meta"]["presubmit_bypass_blocked_failed_test"])
            self.assertIn("pytest tests/test_core.py", r3["choices"][0]["message"]["content"])

            m_clean = _agent_msgs(
                [
                    ("sed -i 's/1/2/' src/core.py", '{"returncode": 0, "output": ""}'),
                    ("pytest tests/test_core.py", '{"returncode": 1, "output": "FAILED tests/test_core.py::test_edge"}'),
                    ("sed -i 's/2/3/' src/core.py", '{"returncode": 0, "output": ""}'),
                    ("cd /app && pytest tests/test_core.py -v", '{"returncode": 0, "output": "5 passed"}'),
                ],
                task=task,
            )
            st4, r4 = proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m_clean, "tools": [BASH_TOOL]})
            self.assertEqual(st4, 200)
            self.assertEqual(r4["dunno_meta"]["audit"], "cap_bypass:3")
            _, met = proxy.get_json("/metrics")
            self.assertEqual(met["presubmit_bypass_blocked_failed_test"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_112_v64_fix3b_zero_prod_edit_blocks_cap_bypass_forces_2b_reaudit(self):
        self.assertTrue(dp._is_test_or_scratch_only_edit({}, "cat <<'EOF' > tests/test_new.py\nassert True\nEOF"))
        self.assertTrue(dp._is_test_or_scratch_only_edit({}, 'echo "a > b" > /tmp/check.txt'))
        self.assertTrue(dp._is_test_or_scratch_only_edit({}, "rm -f /tmp/repro.py"))
        self.assertFalse(dp._is_test_or_scratch_only_edit({}, "sed -i 's/a/b/' src/app.py"))
        self.assertFalse(dp._is_test_or_scratch_only_edit({}, "rm -f /tmp/repro.py && python3 - <<'EOF'\nopen('src/app.py','w').write('x')\nEOF"))

        def _msgs_with_intercept(task_txt: str, post_turns: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
            ms: List[Dict[str, Any]] = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": task_txt},
                {"role": "assistant", "content": "", "tool_calls": bash_tc("sed -i 's/1/2/' src/app.py")},
                {"role": "tool", "tool_call_id": "call_1", "content": '{"returncode": 0, "output": ""}'},
                {
                    "role": "assistant",
                    "content": "PRE-SUBMIT REVIEW REJECTED — Do NOT submit yet. Verify and fix these concrete gaps:\n1. [CONTRADICTED] Missing prod fix",
                    "tool_calls": bash_tc("printf 'PRE-SUBMIT REVIEW REJECTED\\n'; false"),
                },
                {"role": "tool", "tool_call_id": "call_2", "content": '{"returncode": 1, "output": "PRE-SUBMIT REVIEW REJECTED"}'},
            ]
            for idx, (c, o) in enumerate(post_turns, 3):
                ms.append({"role": "assistant", "content": "", "tool_calls": bash_tc(c)})
                ms.append({"role": "tool", "tool_call_id": f"call_{idx}", "content": o})
            return ms

        critic_mode = ["reject"]
        critic_prompts: List[str] = []

        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                critic_prompts.append((body.get("messages") or [{}, {}])[1].get("content", ""))
                if critic_mode[0] == "approve":
                    return make_completion(content="1. [VERIFIED] Spec satisfied\nVERDICT: APPROVE")
                return make_completion(content="1. [UNVERIFIED] Missing error check\nVERDICT: REJECT: Missing error check")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            m_a = _msgs_with_intercept("Metal Fix 3B Scenario A", [
                ("cat <<'EOF' > /tmp/scratch.py\nprint(1)\nEOF", '{"returncode": 0, "output": ""}'),
                ("cat <<'EOF' > tests/test_extra.py\ndef test_ok(): assert True\nEOF", '{"returncode": 0, "output": ""}'),
            ])
            proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_a, "tools": [BASH_TOOL]})
            proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_a, "tools": [BASH_TOOL]})
            st3, r3 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_a, "tools": [BASH_TOOL]})
            self.assertEqual(st3, 200)
            self.assertIn("ZERO PRODUCTION SOURCE EDITS", critic_prompts[-1])
            self.assertTrue(r3["dunno_meta"]["audit"].startswith("intercepted#3:bypass_blocked_no_prod_edit:"))
            self.assertTrue(r3["dunno_meta"]["presubmit_bypass_blocked_no_prod_edit"])

            critic_mode[0] = "approve"
            st4, r4 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_a, "tools": [BASH_TOOL]})
            self.assertEqual(st4, 200)
            self.assertEqual(r4["dunno_meta"]["audit"], "approved:approved")

            critic_mode[0] = "reject"
            m_c = _msgs_with_intercept("Metal Fix 3B Scenario C", [
                ("sed -i 's/2/3/' src/app.py", '{"returncode": 0, "output": ""}'),
            ])
            proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_c, "tools": [BASH_TOOL]})
            proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_c, "tools": [BASH_TOOL]})
            st_c3, r_c3 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": m_c, "tools": [BASH_TOOL]})
            self.assertEqual(st_c3, 200)
            self.assertEqual(r_c3["dunno_meta"]["audit"], "cap_bypass:2")
        finally:
            proxy.close()
            b1.close()

    def test_113_v64_hard_max_intercepts_ceiling_4_always_allows_submit(self):
        def _handler(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                return make_completion(content="1. [CONTRADICTED] Still broken\nVERDICT: REJECT: Still broken")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(handler=_handler)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", presubmit_spec_critique=True))
        try:
            _, h = proxy.get_json("/health")
            self.assertEqual(h["presubmit_hard_max_intercepts"], 4)
            msgs_worst = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Metal hard ceiling 4 guard"},
                {"role": "assistant", "content": "", "tool_calls": bash_tc("sed -i 's/1/2/' src/a.py")},
                {"role": "tool", "tool_call_id": "c1", "content": '{"returncode": 0, "output": ""}'},
                {
                    "role": "assistant",
                    "content": "PRE-SUBMIT REVIEW REJECTED — Do NOT submit yet.",
                    "tool_calls": bash_tc("pytest tests/test_a.py"),
                },
                {"role": "tool", "tool_call_id": "c2", "content": '{"returncode": 1, "output": "FAILED tests/test_a.py::test_1"}'},
            ]
            for expected_n in (1, 2, 3, 4):
                st, r = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_worst, "tools": [BASH_TOOL]})
                self.assertEqual(st, 200)
                self.assertTrue(r["dunno_meta"]["audit"].startswith(f"intercepted#{expected_n}:"))
            st5, r5 = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_worst, "tools": [BASH_TOOL]})
            self.assertEqual(st5, 200)
            self.assertEqual(r5["dunno_meta"]["audit"], "cap_bypass:4")
        finally:
            proxy.close()
            b1.close()

    def test_114_v64_fix3c_bg_detach_launch_penalized_in_2c_consensus_zero_false_positives(self):
        self.assertTrue(dp._is_bg_detach_launch("nohup pytest -q > /tmp/a.log 2>&1 &"))
        self.assertTrue(dp._is_bg_detach_launch("go test ./... > /tmp/t.log 2>&1 & echo $!"))
        self.assertFalse(dp._is_bg_detach_launch("pytest -q > /tmp/a.log 2>&1"))
        self.assertFalse(dp._is_bg_detach_launch("cd /app && pytest -q && echo done"))
        self.assertFalse(dp._is_bg_detach_launch("echo err >&2 && pytest"))
        self.assertFalse(dp._is_bg_detach_launch("pytest tests/a.py & pytest tests/b.py & wait"))

        cfg = dp.DunnoProxyConfig(profile="mac-metal", bg_detach_penalty=0.30)
        state = dp.RuntimeState(cfg)
        msgs = _agent_msgs([("sed -i 's/1/2/' src/a.py", '{"returncode": 0, "output": ""}')])
        sig = dp.classify_agent_turn(msgs, cfg)

        def _mk(cmd, key, conf):
            return {
                "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
                "natural": True, "panic": False, "fin": "tool_calls", "rtok": 120,
                "r_mean": conf, "r_tail512": conf, "p_ans": 0.9,
                "cmd": cmd, "norm_cmd": dp.normalize_bash_command(cmd),
                "read_slice": None, "action_kind": dp.classify_bash_command(cmd), "key": key, "source": "A",
                "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
            }

        bg1 = _mk("nohup pytest -q > /tmp/a.log 2>&1 &", "TC:bg", -0.05)
        bg2 = _mk("nohup pytest -q > /tmp/a.log 2>&1 &", "TC:bg", -0.06)
        fg = _mk("pytest -q tests/test_core.py", "TC:fg", -0.25)
        winner, _ = dp._select_agent_winner([bg1, bg2, fg], sig, msgs, "", "Cyber-Frost-35B-NVFP4", state, "tool_calls")
        self.assertEqual(winner["key"], "TC:fg")
        self.assertTrue(bg1["penalized"])
        self.assertEqual(state.metrics.snapshot()["bg_detach_penalties"], 2)

        bg_only1 = _mk("nohup pytest -q > /tmp/a.log 2>&1 &", "TC:bg", -0.1)
        bg_only2 = _mk("nohup pytest -q > /tmp/a.log 2>&1 &", "TC:bg", -0.1)
        w_all_bg, _ = dp._select_agent_winner([bg_only1, bg_only2], sig, msgs, "", "Cyber-Frost-35B-NVFP4", state, "tool_calls")
        self.assertEqual(w_all_bg["key"], "TC:bg")
        self.assertFalse(bg_only1["penalized"])

    def test_115_v64_reviewer_p0_p1_p2_regression_suite(self):
        # [P0-1] O(N) _is_trailing_bg_echo_only / _is_bg_detach_launch: ZERO ReDoS!
        evil_tail = "echo " * 25 + "\n!"
        t0 = time.perf_counter()
        self.assertFalse(dp._is_trailing_bg_echo_only(evil_tail))
        self.assertFalse(dp._is_bg_detach_launch("sleep 1 & " + evil_tail))
        evil_timeout = "timeout " + "-s " * 50 + "foo"
        self.assertEqual(dp._strip_shell_boilerplate(evil_timeout), evil_timeout)
        self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)

        # [P1-2] Heredoc body `&` and `<&0` fd dup MUST NOT trigger _is_bg_detach_launch!
        self.assertFalse(dp._is_bg_detach_launch("cat <&0 > /tmp/out.txt"))
        self.assertFalse(dp._is_bg_detach_launch("cat <<'EOF' > src/app.py\n# run bg &\nfoo &\nEOF"))

        # [P2] Quote-aware redirection stripping preserves `pytest -k "a > b"`!
        self.assertEqual(dp._strip_shell_redirs_for_test_parse('pytest -k "a > b" > /tmp/t.log 2>&1'), 'pytest -k "a > b"')
        sig_q = dp._parse_single_test_segment('pytest -k "a > b" tests/test_a.py > /tmp/t.log 2>&1')
        self.assertIsNotNone(sig_q)
        self.assertEqual(sig_q[2].get("k"), {"a > b"})

        # [P1-1] All 8 test-command parser & supersede edge cases:
        wrapped_pytest = "cd /app && timeout 300 env QT_QPA_PLATFORM=offscreen PYTHONPATH=/app python3 -m pytest tests/test_a.py"
        self.assertEqual(dp.classify_bash_command(wrapped_pytest), "test")
        self.assertTrue(dp._test_cmd_supersedes(wrapped_pytest, "pytest tests/test_a.py"))
        self.assertTrue(dp._test_cmd_supersedes("pytest -r a tests/test_a.py", "pytest tests/test_a.py"))
        self.assertFalse(dp._test_cmd_supersedes('go test -ginkgo.focus "MySuite" ./pkg/...', "go test ./pkg/..."))
        self.assertFalse(dp._test_cmd_supersedes("go test -test.run TestFoo ./pkg/...", "go test ./pkg/..."))
        self.assertFalse(dp._test_cmd_supersedes("pytest tests/ --ignore=a.py --ignore=b.py", "pytest tests/ --ignore=a.py"))
        self.assertTrue(dp._test_cmd_supersedes("pytest tests/ --ignore=a.py", "pytest tests/ --ignore=a.py --ignore=b.py"))
        self.assertFalse(dp._test_cmd_supersedes("go test .", "go test ./pkg/foo"))
        self.assertFalse(dp._test_cmd_supersedes("go test ./pkg", "go test ./pkg/foo"))
        self.assertFalse(dp._test_cmd_supersedes("npm test", "npm run test:integration"))
        self.assertFalse(dp._test_cmd_supersedes("npm run test:unit", "npm run test:integration"))
        self.assertFalse(dp._test_cmd_supersedes("python3 -m unittest discover -s tests -p test_foo.py", "python3 -m unittest discover -s tests"))
        self.assertTrue(dp._test_cmd_supersedes("python3 -m unittest tests.test_mod", "python3 -m unittest tests.test_mod.TestCls.test_one"))

        cfg = dp.DunnoProxyConfig(profile="mac-metal")
        sig_cmp = dp.classify_agent_turn(
            _agent_msgs([
                ("pytest tests/test_a.py", '{"returncode": 1, "output": "FAILED tests/test_a.py::test_1"}'),
                ("sed -i 's/1/2/' src/a.py && pytest tests/test_a.py", '{"returncode": 0, "output": "3 passed"}'),
            ]),
            cfg,
        )
        self.assertEqual(sig_cmp.unresolved_failed_test_cmd, "")

        # [P0-2] Timeouts without test failure + `git stash` baseline probes do NOT poison unresolved_failed_test_cmd!
        sig_clean = dp.classify_agent_turn(
            _agent_msgs([
                ("pytest tests/test_slow.py", '{"returncode": 124, "output": "Command timed out after 120s"}'),
                ("pytest tests/test_killed.py", '{"returncode": 137, "output": "Killed"}'),
                ("pytest tests/test_harness_to.py", '{"returncode": -1, "output": "Command timed out"}'),
                ("git stash && pytest tests/test_base.py && git stash pop", '{"returncode": 1, "output": "FAILED tests/test_base.py::test_env"}'),
            ]),
            cfg,
        )
        self.assertEqual(sig_clean.unresolved_failed_test_cmd, "")

        # [P0-2] Fix 3A routes through 2B re-audit and APPROVEs genuine pre-existing container failures!
        captured_prompts: List[str] = []

        def _handler_approve_env(body, i):
            sys_txt = (body.get("messages") or [{}])[0].get("content", "")
            if "pre-submission" in sys_txt.lower():
                captured_prompts.append((body.get("messages") or [{}, {}])[1].get("content", ""))
                if len(captured_prompts) <= 2:
                    return make_completion(content="1. [UNVERIFIED] Verify env\nVERDICT: REJECT: Verify failure on HEAD")
                return make_completion(content="1. [VERIFIED] Container failure verified on clean HEAD\nVERDICT: APPROVE")
            return make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

        b1 = MockBackend(models=["Cyber-Frost-35B-NVFP4"], health_payload={"status": "ok"}, handler=_handler_approve_env)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b1.url, engine_has_0079="auto", presubmit_spec_critique=True))
        try:
            m = _agent_msgs(
                [
                    ("sed -i 's/1/2/' src/a.py", '{"returncode": 0, "output": ""}'),
                    ("go test ./pkg/fs/...", '{"returncode": 1, "output": "FAIL\\tpkg/fs"}'),
                ],
                task="Metal Fix 3A 2B re-audit approve test",
            )
            proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m, "tools": [BASH_TOOL]})
            proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m, "tools": [BASH_TOOL]})
            st3, r3 = proxy.post_json("/v1/chat/completions", {"model": "Cyber-Frost-35B-NVFP4", "messages": m, "tools": [BASH_TOOL]})
            self.assertEqual(st3, 200)
            self.assertEqual(r3["dunno_meta"]["audit"], "approved:approved")
            self.assertTrue(r3["dunno_meta"]["presubmit_bypass_blocked_failed_test"])
            self.assertIn("BYPASS BLOCKED — UNRESOLVED FAILED TEST COMMAND", captured_prompts[-1])
        finally:
            proxy.close()
            b1.close()


# ---------------------------------------------------------------------------
# 16. Anti-Loop Escape, Default-OFF Critique & BG-Detach,
#     Minimal 210K Compaction Mode (Fix 3C), Stale Reasoning Compaction (P1),
#     Exact Zero-Reasoning Telemetry Integrity, & Mac-Metal Profile Guards
# ---------------------------------------------------------------------------

class TestV641AntiLoopMinimalModeAndReasoningCompaction(unittest.TestCase):
    def test_116_v641_defaults_2b_and_bg_detach_off_and_optin_reproducibility(self):
        # 1. Clean env defaults: 2B critique OFF, presubmit audit OFF, bg_detach OFF, stuck anti-repeat ON, minimal ON (210K)
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "PRESUBMIT_SPEC_CRITIQUE", "PRESUBMIT_AUDIT_ENABLE", "BG_DETACH_PENALTY",
                "DISABLE_STUCK_QUORUM", "ANTI_REPEAT_ON_STUCK", "PROXY_MINIMAL_MODE",
                "CONTEXT_COMPACT_TRIGGER_TOKENS", "CONTEXT_COMPACT_TOKEN_LIMIT",
            )
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            cfg = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertFalse(cfg.presubmit_spec_critique)
        self.assertFalse(cfg.presubmit_audit_enable)
        self.assertEqual(cfg.bg_detach_penalty, 0.0)
        self.assertTrue(cfg.disable_stuck_quorum)
        self.assertTrue(cfg.anti_repeat_on_stuck)
        self.assertTrue(cfg.proxy_minimal_mode)
        self.assertEqual(cfg.effective_compact_token_limit, 210000)

        # Explicit opt-in to full multi-sample consensus mode via PROXY_MINIMAL_MODE=0
        with mock.patch.dict(os.environ, dict(clean_env, PROXY_MINIMAL_MODE="0"), clear=True):
            cfg_cons = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertFalse(cfg_cons.proxy_minimal_mode)
        self.assertEqual(cfg_cons.effective_compact_token_limit, int(262144 * 0.92))

        # 2. Opt-in env reproducibility: PRESUBMIT_SPEC_CRITIQUE=1 auto-enables presubmit_audit_enable,
        #    while explicit PRESUBMIT_AUDIT_ENABLE=0 overrides it!
        with mock.patch.dict(os.environ, dict(clean_env, PRESUBMIT_SPEC_CRITIQUE="1", BG_DETACH_PENALTY="0.30"), clear=True):
            cfg_opt = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertTrue(cfg_opt.presubmit_spec_critique)
        self.assertTrue(cfg_opt.presubmit_audit_enable)
        self.assertAlmostEqual(cfg_opt.bg_detach_penalty, 0.30)

        with mock.patch.dict(
            os.environ,
            dict(clean_env, PRESUBMIT_SPEC_CRITIQUE="1", PRESUBMIT_AUDIT_ENABLE="0"),
            clear=True,
        ):
            cfg_override = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertTrue(cfg_override.presubmit_spec_critique)
        self.assertFalse(cfg_override.presubmit_audit_enable)

        # 3. Default submit passes straight through with ZERO Tier-3 LLM calls and audit == "disabled"
        b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st_h, h = proxy.get_json("/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(h["version"], "dunno-proxy/1.0.2")
            self.assertFalse(h["presubmit_spec_critique"])
            self.assertFalse(h["presubmit_audit_enable"])
            self.assertEqual(h["bg_detach_penalty"], 0.0)
            self.assertTrue(h["disable_stuck_quorum"])
            self.assertTrue(h["anti_repeat_on_stuck"])
            self.assertFalse(h["proxy_minimal_mode"])

            msgs = _agent_msgs([
                ("sed -i 's/a/b/' src/app.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 0, "output": "5 passed"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            self.assertEqual(resp["dunno_meta"]["audit"], "disabled")
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertIn("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", args["command"])
        finally:
            proxy.close()
            b1.close()

        # 4. Default BG_DETACH_PENALTY=0 MUST NOT penalize or zero-out detached background launches!
        state = dp.RuntimeState(dp.DunnoProxyConfig(profile="5090"))
        sig = dp.classify_agent_turn(_agent_msgs([("sed -i 's/1/2/' a.ts", '{"returncode": 0, "output": ""}')]), state.cfg)
        bg = {
            "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
            "natural": True, "panic": False, "fin": "tool_calls", "rtok": 80,
            "r_mean": -0.05, "r_tail512": -0.05, "p_ans": 0.95,
            "cmd": "nohup yarn jest src/a.test.ts > /tmp/j.log 2>&1 &",
            "norm_cmd": "nohup yarn jest src/a.test.ts > /tmp/j.log 2>&1 &",
            "read_slice": None, "action_kind": "test", "key": "TC:bg", "source": "A",
            "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
        }
        fg = {
            "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
            "natural": True, "panic": False, "fin": "tool_calls", "rtok": 80,
            "r_mean": -0.35, "r_tail512": -0.35, "p_ans": 0.80,
            "cmd": "yarn jest src/a.test.ts",
            "norm_cmd": "yarn jest src/a.test.ts",
            "read_slice": None, "action_kind": "test", "key": "TC:fg", "source": "A",
            "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
        }
        winner, _ = dp._select_agent_winner([bg, fg], sig, [], "", "Inkling", state, "tool_calls")
        self.assertEqual(winner["key"], "TC:bg")
        self.assertFalse(bg["penalized"])
        self.assertGreater(bg["weight"], 0.5)
        self.assertEqual(state.metrics.snapshot()["bg_detach_penalties"], 0)

    def test_117_v641_fix3a_no_quorum2_on_stuck_poll_wrapup_and_anti_mode_escape(self):
        repeated_cmd = 'cat /tmp/build.log; pgrep -f "go build" | head -3'
        escape_cmd = "go test ./pkg/core/... -count=1"

        def _handler_escape(body, i):
            if i in (0, 1):
                return make_completion(tool_calls=bash_tc(repeated_cmd), r_lp=-0.02)
            return make_completion(tool_calls=bash_tc(escape_cmd), r_lp=-0.35)

        b1 = MockBackend(handler=_handler_escape)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs_stuck = _agent_msgs([
                ("sed -i 's/1/2/' pkg/core/a.go", '{"returncode": 0, "output": ""}'),
                (repeated_cmd, '{"returncode": 0, "output": "still building..."}'),
                (repeated_cmd, '{"returncode": 0, "output": "still building..."}'),
            ])
            sig = dp.classify_agent_turn(msgs_stuck, proxy.cfg)
            self.assertEqual(sig.tier, 2)
            self.assertEqual(sig.reason, "stuck_repeated_cmd_or_error")
            self.assertEqual(sig.last_norm_cmd, dp.normalize_bash_command(repeated_cmd))

            st, resp = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs_stuck, "tools": [BASH_TOOL], "temperature": 1.0},
            )
            self.assertEqual(st, 200)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], escape_cmd)
            self.assertIn("anti_repeat_escape", resp["dunno_meta"]["route"])
            self.assertNotIn(":q2", resp["dunno_meta"]["route"])
            for r in b1.requests:
                self.assertGreaterEqual(r["body"].get("temperature", 1.0), 1.0)
                self.assertIn(r["body"].get("reasoning_effort"), ("auto", "max"))
            _, met = proxy.get_json("/metrics")
            self.assertEqual(met["quorum2_early_cancels"], 0)
            self.assertEqual(met["stuck_quorum_bypassed"], 1)
            self.assertEqual(met["stuck_anti_repeat_escapes"], 1)
        finally:
            proxy.close()
            b1.close()

        # 2. If c1 on stuck / late_trajectory_wrapup ALREADY emits a non-repeating command -> N=1 fast commit!
        b2 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("git diff --stat"), r_lp=-0.1))
        p2 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b2.url, engine_has_0079="1", late_turn_threshold=4))
        try:
            msgs_wrap = _agent_msgs([
                ("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 0, "output": "1 passed"}'),
                ("ls", '{"returncode": 0, "output": "a.py"}'),
                ("cat a.py", '{"returncode": 0, "output": "x=2"}'),
            ])
            sig_w = dp.classify_agent_turn(msgs_wrap, p2.cfg)
            self.assertEqual(sig_w.reason, "late_trajectory_wrapup")
            st2, r2 = p2.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_wrap, "tools": [BASH_TOOL]})
            self.assertEqual(st2, 200)
            self.assertEqual(len(b2.requests), 1)
            self.assertEqual(r2["dunno_meta"]["route"], "tier2:late_trajectory_wrapup:single_clean")
            self.assertEqual(r2["dunno_meta"]["n_samples"], 1)
        finally:
            p2.close()
            b2.close()

        # 3. If ALL escape candidates still repeat, falls back cleanly without error or quorum amplification!
        b3 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc(repeated_cmd), r_lp=-0.1))
        p3 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b3.url, engine_has_0079="1"))
        try:
            msgs_stuck3 = _agent_msgs([
                (repeated_cmd, '{"returncode": 0, "output": "ok"}'),
                (repeated_cmd, '{"returncode": 0, "output": "ok"}'),
            ])
            st3, r3 = p3.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_stuck3, "tools": [BASH_TOOL]})
            self.assertEqual(st3, 200)
            self.assertEqual(r3["dunno_meta"]["route"], "tier2:stuck_repeated_cmd_or_error:anti_repeat_fallback")
            self.assertEqual(len(b3.requests), 3)
        finally:
            p3.close()
            b3.close()

        # 4. DISABLE_STUCK_QUORUM=1 + ANTI_REPEAT_ON_STUCK=0 -> pure N=1 single-stream pass-through
        b4 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc(repeated_cmd), r_lp=-0.1))
        p4 = RunningProxy(dp.DunnoProxyConfig(
            profile="5090", backend=b4.url, engine_has_0079="1",
            disable_stuck_quorum=True, anti_repeat_on_stuck=False,
        ))
        try:
            msgs_stuck4 = _agent_msgs([
                (repeated_cmd, '{"returncode": 0, "output": "ok"}'),
                (repeated_cmd, '{"returncode": 0, "output": "ok"}'),
            ])
            st4, r4 = p4.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs_stuck4, "tools": [BASH_TOOL]})
            self.assertEqual(st4, 200)
            self.assertEqual(len(b4.requests), 1)
            self.assertEqual(r4["dunno_meta"]["route"], "tier2:stuck_repeated_cmd_or_error:single_no_quorum")
        finally:
            p4.close()
            b4.close()

    def test_118_v641_fix3a_statistical_simulation_p85_proves_no_loop_amplification(self):
        import random

        rng = random.Random(64100)
        p_repeat = 0.85
        n_trials = 2000
        rep_cmd = 'grep -n "eventUpdates" src/hooks/useEvents.ts | head -20'
        alt_cmd = "pytest tests/test_events.py -q"
        msgs = _agent_msgs([
            (rep_cmd, '{"returncode": 0, "output": "line 42: eventUpdates"}'),
            (rep_cmd, '{"returncode": 0, "output": "line 42: eventUpdates"}'),
        ])

        def _mk_cand(is_rep: bool) -> Dict[str, Any]:
            cmd = rep_cmd if is_rep else alt_cmd
            return {
                "code": 200, "valid_action": True, "syntax_error": False, "tc_valid": True, "has_tcs": True,
                "natural": True, "panic": False, "fin": "tool_calls", "rtok": 50,
                "r_mean": -0.05 if is_rep else -0.25, "r_tail512": -0.05 if is_rep else -0.25, "p_ans": 0.9,
                "cmd": cmd, "norm_cmd": dp.normalize_bash_command(cmd),
                "read_slice": None, "action_kind": dp.classify_bash_command(cmd),
                "key": "BASH:" + dp.normalize_bash_command(cmd), "source": "A",
                "weight": 0.0, "penalized": False, "penalty_reason": "", "progress_tag": "",
            }

        cfg_legacy = dp.DunnoProxyConfig(profile="5090", disable_stuck_quorum=False, anti_repeat_on_stuck=False)
        cfg_v641 = dp.DunnoProxyConfig(profile="5090", disable_stuck_quorum=True, anti_repeat_on_stuck=True, stuck_escape_n=2)
        sig_legacy = dp.classify_agent_turn(msgs, cfg_legacy)
        sig_v641 = dp.classify_agent_turn(msgs, cfg_v641)
        state_legacy = dp.RuntimeState(cfg_legacy)

        legacy_repeats = 0
        v641_repeats = 0
        single_repeats = 0

        for _ in range(n_trials):
            draws = [rng.random() < p_repeat for _ in range(3)]
            if draws[0]:
                single_repeats += 1

            c_leg = [_mk_cand(d) for d in draws]
            w_leg, _ = dp._select_agent_winner(c_leg, sig_legacy, msgs, "", "Inkling", state_legacy, "tool_calls", allow_arbiter=False)
            if w_leg["norm_cmd"] == sig_legacy.last_norm_cmd:
                legacy_repeats += 1

            c_new = [_mk_cand(draws[0])]
            if dp._is_stuck_repeat_candidate(c_new[0], sig_v641):
                for d in draws[1:]:
                    c = _mk_cand(d)
                    c_new.append(c)
                    if not dp._is_stuck_repeat_candidate(c, sig_v641):
                        break
            non_rep = [c for c in c_new if not dp._is_stuck_repeat_candidate(c, sig_v641)]
            w_new = non_rep[0] if non_rep else c_new[0]
            if w_new["norm_cmd"] == sig_v641.last_norm_cmd:
                v641_repeats += 1

        rate_legacy = legacy_repeats / n_trials
        rate_single = single_repeats / n_trials
        rate_v641 = v641_repeats / n_trials

        self.assertGreater(rate_legacy, 0.91, f"Expected legacy quorum2 amplification >0.91, got {rate_legacy:.4f}")
        self.assertLess(rate_v641, rate_single - 0.15, f"Expected anti-loop ({rate_v641:.4f}) << single ({rate_single:.4f})")
        self.assertLess(rate_v641, 0.68, f"Expected anti-loop repeat rate ~0.614 (<0.68), got {rate_v641:.4f}")

    def test_119_v641_fix3c_minimal_mode_pure_passthrough_zero_rtok_and_kv_invariance(self):
        def _zero_rtok_handler(body, i):
            return {
                "id": f"chatcmpl-min-{i}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "Inkling"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "", "tool_calls": bash_tc("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")},
                    "finish_reason": "tool_calls",
                }],
                "usage": {
                    "prompt_tokens": 2400,
                    "completion_tokens": 38,
                    "total_tokens": 2438,
                    "prompt_tokens_details": {"cached_tokens": 2200},
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }

        b1 = MockBackend(handler=_zero_rtok_handler)
        cfg = dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", proxy_minimal_mode=True)
        self.assertEqual(cfg.effective_compact_token_limit, 210000)
        proxy = RunningProxy(cfg)
        try:
            st_h, h = proxy.get_json("/health")
            self.assertEqual(st_h, 200)
            self.assertTrue(h["proxy_minimal_mode"])
            self.assertEqual(h["context_compact_token_limit"], 210000)

            msgs_hard = _agent_msgs([
                ("sed -i 's/1/2/' src/a.py", '{"returncode": 0, "output": ""}'),
                ("pytest", '{"returncode": 1, "output": "AssertionError: fail"}'),
                ("pytest", '{"returncode": 1, "output": "AssertionError: fail"}'),
            ])
            st, resp = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs_hard, "tools": [BASH_TOOL], "reasoning_effort": "auto", "temperature": 1.0},
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 1)
            sent = b1.requests[0]["body"]
            self.assertEqual(sent.get("reasoning_effort"), "auto")
            self.assertNotIn("adaptive_min_budget", sent)
            self.assertNotIn("thinking_budget", sent)
            self.assertNotIn("min_p", sent)
            self.assertNotIn("logprobs", sent)
            self.assertEqual(sent.get("temperature"), 1.0)
            self.assertEqual(resp["dunno_meta"]["mode"], "minimal")
            self.assertEqual(resp["dunno_meta"]["route"], "minimal_passthrough")
            self.assertEqual(resp["dunno_meta"]["audit"], "disabled")
            self.assertEqual(resp["dunno_meta"]["n_samples"], 1)
            self.assertEqual(resp["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
            self.assertEqual(resp["usage"]["completion_tokens"], 38)

            st_nt, resp_nt = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": "Compute 17 * 19"}], "reasoning_effort": "max"},
            )
            self.assertEqual(st_nt, 200)
            self.assertEqual(len(b1.requests), 2)
            sent_nt = b1.requests[1]["body"]
            self.assertNotIn("tools", sent_nt)
            self.assertEqual(sent_nt.get("reasoning_effort"), "max")
            self.assertEqual(resp_nt["dunno_meta"]["mode"], "minimal")

            _, met = proxy.get_json("/metrics")
            self.assertEqual(met["minimal_mode_requests"], 2)
            self.assertEqual(met["zero_reasoning_turns"], 2)
            self.assertEqual(met["reasoning_tokens_total"], 0)
            self.assertEqual(met["presubmit_audits"], 0)
            self.assertEqual(met["quorum2_early_cancels"], 0)
        finally:
            proxy.close()
            b1.close()

        args = dp.build_arg_parser().parse_args(["--minimal-mode"])
        self.assertTrue(args.minimal_mode)
        with mock.patch.dict(os.environ, {"PROXY_MINIMAL_MODE": "1"}):
            cfg_env = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertTrue(cfg_env.proxy_minimal_mode)
        self.assertEqual(cfg_env.effective_compact_token_limit, 210000)

    def test_120_v641_fix3c_minimal_mode_210k_quantized_compaction_and_live_calibration(self):
        cfg = dp.DunnoProxyConfig(profile="5090", context_window=262144, proxy_minimal_mode=True, verbose=False)
        state = dp.RuntimeState(cfg)
        self.assertEqual(cfg.effective_compact_token_limit, 210000)

        msgs = [{"role": "system", "content": "SYS_210K"}, {"role": "user", "content": "Dense XML task"}]
        for i in range(20):
            msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"H{i}_" + ("X" * 29500) + f"_T{i}"})
        body = {"messages": msgs, "tools": [BASH_TOOL]}

        out_pre, did_pre = dp.maybe_compact_proactive(body, state)
        self.assertFalse(did_pre)

        state.record_prompt_tokens(body, {"prompt_tokens": 218500})
        out1, did1 = dp.maybe_compact_proactive(body, state)
        self.assertTrue(did1)
        self.assertEqual(out1["messages"][0]["content"], "SYS_210K")
        self.assertEqual(out1["messages"][-8:], msgs[-8:])
        fp = dp.conversation_fingerprint(msgs)
        wm1, pl1 = state.compaction_watermarks.get(fp)
        self.assertEqual(wm1 % 8, 0)
        self.assertGreaterEqual(wm1, 8)
        self.assertEqual(state.metrics.context_compactions, 1)

        msgs_t2 = list(msgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("git status", call_id="c21")},
            {"role": "tool", "tool_call_id": "c21", "content": '{"returncode": 0, "output": "ok"}'},
        ]
        out2, did2 = dp.maybe_compact_proactive({"messages": msgs_t2, "tools": [BASH_TOOL]}, state)
        self.assertTrue(did2)
        self.assertEqual(out2["messages"][: len(msgs)], out1["messages"])
        self.assertEqual(state.compaction_watermarks.get(fp), (wm1, pl1))
        self.assertEqual(state.metrics.context_compaction_reuses, 1)

    def test_121_v641_lane5_stale_assistant_reasoning_compaction_220k_and_kv_prefix(self):
        for minimal_flag in (False, True):
            cfg = dp.DunnoProxyConfig(
                profile="5090",
                context_window=262144,
                proxy_minimal_mode=minimal_flag,
                context_compact_trigger_tokens=(0 if minimal_flag else 210000),
                verbose=False,
            )
            state = dp.RuntimeState(cfg)
            msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": "SYS_REASONING_COMPACT"},
                {"role": "user", "content": "Solve long multi-step engineering task."},
            ]
            for i in range(120):
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": f"Turn {i} detailed reasoning trace: " + ("R" * 6000),
                    "tool_calls": bash_tc(f"cat file_{i}.py", call_id=f"c_{i}"),
                })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": f"c_{i}",
                    "content": '{"returncode": 0, "output": "ok"}',
                })
            body = {"messages": msgs, "tools": [BASH_TOOL]}
            pre_chars = dp.estimate_prompt_chars(body)
            self.assertGreater(pre_chars, 720000)

            out1, did1 = dp.maybe_compact_proactive(body, state)
            self.assertTrue(did1, f"Expected stale reasoning compaction for minimal={minimal_flag}")
            post_chars = dp.estimate_prompt_chars(out1)
            self.assertLess(post_chars, cfg.effective_compact_token_limit * 3.2)
            self.assertEqual(out1["messages"][0], msgs[0])
            self.assertEqual(out1["messages"][-8:], msgs[-8:])
            self.assertIn("reasoning_content", out1["messages"][-2])
            self.assertNotIn("reasoning_content", out1["messages"][2])
            self.assertEqual(out1["messages"][2]["tool_calls"], msgs[2]["tool_calls"])

            fp = dp.conversation_fingerprint(msgs)
            wm1, pl1 = state.compaction_watermarks.get(fp)
            self.assertEqual(wm1 % 8, 0)
            msgs_next = list(msgs) + [
                {"role": "assistant", "content": "", "reasoning_content": "Fresh thinking", "tool_calls": bash_tc("ls", call_id="c_next")},
                {"role": "tool", "tool_call_id": "c_next", "content": '{"returncode": 0, "output": "ok"}'},
            ]
            out2, did2 = dp.maybe_compact_proactive({"messages": msgs_next, "tools": [BASH_TOOL]}, state)
            self.assertTrue(did2)
            self.assertEqual(out2["messages"][: len(msgs)], out1["messages"])
            self.assertEqual(state.compaction_watermarks.get(fp), (wm1, pl1))

        reas_only = [{"role": "system", "content": "s"}, {"role": "assistant", "content": "", "reasoning_content": "A" * 2000}] + [
            {"role": "tool", "tool_call_id": f"x{i}", "content": "ok"} for i in range(10)
        ]
        comp_m, freed_m, _ = dp._apply_compaction_range(reas_only, watermark=8, pass_level=1)
        self.assertGreater(freed_m, 1500)
        self.assertIn("compacted", comp_m[1].get("reasoning_content", ""))

    def test_122_v641_exact_zero_reasoning_tokens_telemetry_integrity(self):
        self.assertEqual(dp._extract_reasoning_tokens({"completion_tokens_details": {"reasoning_tokens": 0}}, "", 45), 0)
        self.assertEqual(dp._extract_reasoning_tokens({"reasoning_tokens": 0}, "", 45), 0)
        self.assertEqual(dp._extract_reasoning_tokens({}, "", 45), 0)
        self.assertEqual(dp._extract_reasoning_tokens({}, "thought", 45), 45)
        self.assertEqual(dp._extract_reasoning_tokens({"completion_tokens_details": {"reasoning_tokens": 12}}, "thought", 45), 12)

        def _zero_r_agent(body, i):
            return {
                "id": f"chatcmpl-zr-{i}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "Inkling",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "", "tool_calls": bash_tc("ls -la")},
                    "finish_reason": "tool_calls",
                }],
                "usage": {
                    "prompt_tokens": 1500,
                    "completion_tokens": 41,
                    "total_tokens": 1541,
                    "prompt_tokens_details": {"cached_tokens": 1400},
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }

        b1 = MockBackend(handler=_zero_r_agent)
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                ("pwd", '{"returncode": 0, "output": "/app"}'),
                ("ls", '{"returncode": 0, "output": "src"}'),
            ])
            st, resp = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(resp["usage"]["completion_tokens"], 41)
            self.assertEqual(resp["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
            _, met = proxy.get_json("/metrics")
            self.assertEqual(met["reasoning_tokens_total"], 0)
            self.assertEqual(met["zero_reasoning_turns"], 1)
        finally:
            proxy.close()
            b1.close()

    def test_123_v641_0079_auto_max_kv_invariance_end_to_end(self):
        for has_0079, allowed in (("1", {"auto", "max"}), ("0", {"max"})):
            b1 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc(f"cat f{i}.py"), r_lp=-0.1))
            proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079=has_0079, late_turn_threshold=4))
            try:
                scenarios = [
                    _agent_msgs([("ls", '{"returncode": 0, "output": "a"}'), ("pwd", '{"returncode": 0, "output": "/app"}')]),
                    _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}')]),
                    _agent_msgs([("cat x", '{"returncode": 0, "output": "1"}'), ("cat x", '{"returncode": 0, "output": "1"}')]),
                    _agent_msgs([("sed -i 's/1/2/' a.py", '{"returncode": 0, "output": ""}'), ("pytest", '{"returncode": 1, "output": "AssertionError"}')]),
                ]
                for msgs in scenarios:
                    st, _ = proxy.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
                    self.assertEqual(st, 200)
                self.assertGreaterEqual(len(b1.requests), 4)
                for req in b1.requests:
                    eff = req["body"].get("reasoning_effort")
                    self.assertIn(eff, allowed, f"KV invariance violation for 0079={has_0079}: got effort={eff!r}")
            finally:
                proxy.close()
                b1.close()

    def test_124_v641_mac_metal_anti_repeat_serial_minimal_qwen4_and_no_disk_prompt_cache(self):
        # 1. mac-metal profile (consensus_max_parallel=1) serializes anti-repeat escape cleanly and stops as soon as c2 escapes!
        rep_cmd = "cat /tmp/build.log"
        esc_cmd = "pytest tests/test_core.py -q"
        b1 = MockBackend(
            models=["Inkling-2-Mini-Derisked"],
            health_payload={"status": "ok", "has_0079": True},
            handler=lambda body, i: make_completion(tool_calls=bash_tc(rep_cmd if i == 0 else esc_cmd), r_lp=-0.1),
        )
        p_metal = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                (rep_cmd, '{"returncode": 0, "output": "building"}'),
                (rep_cmd, '{"returncode": 0, "output": "building"}'),
            ])
            st, resp = p_metal.post_json("/v1/chat/completions", {"model": "Inkling-2-Mini-Derisked", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            self.assertEqual(len(b1.requests), 2)  # serial: c1 repeated, c2 escaped immediately -> no 3rd draw!
            self.assertIn("anti_repeat_escape", resp["dunno_meta"]["route"])
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], esc_cmd)
        finally:
            p_metal.close()
            b1.close()

        # 2. PROXY_MINIMAL_MODE=1 on mac-metal + qwen4_moe safely remaps auto -> xhigh without leaking adaptive_min_budget
        b2 = MockBackend(
            models=["Cyber-Frost-35B-NVFP4"],
            health_payload={"status": "ok"},
            handler=lambda body, i: make_completion(tool_calls=bash_tc("ls")),
        )
        p_q4 = RunningProxy(dp.DunnoProxyConfig(profile="mac-metal", model_profile="qwen4_moe", backend=b2.url, engine_has_0079="0", proxy_minimal_mode=True))
        try:
            st, resp = p_q4.post_json(
                "/v1/chat/completions",
                {"model": "Cyber-Frost-35B-NVFP4", "messages": _agent_msgs([("pwd", '{"returncode": 0, "output": "/app"}')]), "tools": [BASH_TOOL], "reasoning_effort": "auto"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(b2.requests), 1)
            self.assertEqual(b2.requests[0]["body"]["reasoning_effort"], "xhigh")
            self.assertNotIn("adaptive_min_budget", b2.requests[0]["body"])
            self.assertEqual(resp["dunno_meta"]["mode"], "minimal")
        finally:
            p_q4.close()
            b2.close()

        # 3. Verify mac-metal/profiles/inkling2-mini-derisked.env keeps --prompt-cache-disk OFF (0 SSD writes!)
        #    and leaves BOTH DUNNO_INKLING2_ANSWER_TEMP and TF_INKLING2_ANSWER_TEMP unset (uniform T=1.0, 0069 OFF default).
        profile_env = os.path.join(os.path.dirname(_THIS_DIR), "mac-metal", "profiles", "inkling2-mini-derisked.env")
        if os.path.exists(profile_env):
            with open(profile_env, "r", encoding="utf-8") as fh:
                env_raw = fh.read()
            env_txt = env_raw.lower()
            self.assertNotIn("prompt-cache-disk", env_txt)
            self.assertNotIn("prompt_cache_disk", env_txt)
            active_lines = [ln.strip() for ln in env_raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            self.assertFalse(
                any(ln.startswith(("DUNNO_INKLING2_ANSWER_TEMP=", "TF_INKLING2_ANSWER_TEMP=")) for ln in active_lines),
                "DUNNO_INKLING2_ANSWER_TEMP and TF_INKLING2_ANSWER_TEMP must remain unset by default (uniform T=1.0)",
            )

    def test_125_v641_p0_3_compaction_preserves_6k_first_user_task_prompt_fingerprint_and_kv_watermark(self):
        # [P0-3] Regression guard: a 6,000-char initial user task prompt (msgs[1]) MUST NEVER be truncated
        # in pass 1 OR pass 2 of _apply_compaction_range! Preserving msgs[1] verbatim keeps the task spec
        # intact, keeps conversation_fingerprint(msgs) invariant across compaction, ensures record_prompt_tokens
        # updates the exact same fp bucket queried on turn t+1, and preserves bit-exact multiples-of-8 KV prefix reuse.
        task_prompt_6k = (
            "TASK_HEAD_SENTINEL: Resolve concurrency bug in storage engine.\n"
            + ("Spec requirement detail line explaining edge case behavior.\n" * 55)
            + "TASK_MIDDLE_CRITICAL_SENTINEL_MUST_SURVIVE_PASS1_AND_PASS2\n"
            + ("Additional acceptance criterion and compatibility contract.\n" * 55)
            + "TASK_TAIL_SENTINEL: Do not break existing public interfaces."
        )
        self.assertGreater(len(task_prompt_6k), 6000)

        for minimal_flag in (False, True):
            cfg = dp.DunnoProxyConfig(
                profile="5090",
                context_window=262144,
                proxy_minimal_mode=minimal_flag,
                context_compact_trigger_tokens=(0 if minimal_flag else 210000),
                verbose=False,
            )
            state = dp.RuntimeState(cfg)
            msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": "SYS_P0_3_GUARD"},
                {"role": "user", "content": task_prompt_6k},
            ]
            for i in range(60):
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": f"Turn {i} deep reasoning: " + ("R" * 5000),
                    "tool_calls": bash_tc(f"cat module_{i}.py", call_id=f"c_{i}"),
                })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": f"c_{i}",
                    "content": f"OUT_{i}_" + ("T" * 7500) + f"_END_{i}",
                })

            body = {"messages": msgs, "tools": [BASH_TOOL]}
            fp_before = dp.conversation_fingerprint(msgs)
            self.assertGreater(dp.estimate_prompt_chars(body), 740000)

            for pl in (1, 2):
                c_direct, freed_direct, _ = dp._apply_compaction_range(msgs, watermark=len(msgs) - 8, pass_level=pl)
                self.assertGreater(freed_direct, 500000)
                self.assertEqual(c_direct[0], msgs[0])
                self.assertEqual(c_direct[1]["content"], task_prompt_6k, f"msgs[1] mutated at pass_level={pl}!")
                self.assertIn("TASK_MIDDLE_CRITICAL_SENTINEL_MUST_SURVIVE_PASS1_AND_PASS2", c_direct[1]["content"])
                self.assertEqual(dp.conversation_fingerprint(c_direct), fp_before)

            out1, did1 = dp.maybe_compact_proactive(body, state)
            self.assertTrue(did1)
            self.assertEqual(out1["messages"][0], msgs[0])
            self.assertEqual(out1["messages"][1]["content"], task_prompt_6k)
            self.assertEqual(out1["messages"][-8:], msgs[-8:])
            fp_after = dp.conversation_fingerprint(out1["messages"])
            self.assertEqual(fp_after, fp_before)

            wm1, pl1 = state.compaction_watermarks.get(fp_before)
            self.assertEqual(wm1 % 8, 0)
            self.assertGreaterEqual(wm1, 8)

            state.record_prompt_tokens(out1, {"prompt_tokens": 115000})
            self.assertIn(fp_before, state.token_calibration._conv)
            self.assertEqual(len(state.token_calibration._conv), 1)
            self.assertEqual(state.token_calibration._conv[fp_before][1], 115000)

            msgs_next = list(msgs) + [
                {"role": "assistant", "content": "", "reasoning_content": "next turn", "tool_calls": bash_tc("git diff", call_id="c_next")},
                {"role": "tool", "tool_call_id": "c_next", "content": '{"returncode": 0, "output": "clean"}'},
            ]
            self.assertEqual(dp.conversation_fingerprint(msgs_next), fp_before)
            out2, did2 = dp.maybe_compact_proactive({"messages": msgs_next, "tools": [BASH_TOOL]}, state)
            self.assertTrue(did2)
            self.assertEqual(out2["messages"][1]["content"], task_prompt_6k)
            self.assertEqual(out2["messages"][: len(msgs)], out1["messages"])
            self.assertEqual(state.compaction_watermarks.get(fp_before), (wm1, pl1))
            self.assertEqual(state.metrics.context_compaction_reuses, 1)

    def test_126_v641_p2_escape_metric_only_on_c1_replacement_minimal_seed_and_500_guard(self):
        # 1. _run_stuck_anti_repeat_escape MUST NOT increment stuck_anti_repeat_escapes when winner is c1!
        rep_cmd = "cat /tmp/build.log"
        non_rep_cmd = "git status"

        def _handler_c1_trunc_escape_reps(body, i):
            if i == 0:
                return make_completion(tool_calls=bash_tc(non_rep_cmd), finish_reason="length", r_lp=-0.1)
            return make_completion(tool_calls=bash_tc(rep_cmd), finish_reason="tool_calls", r_lp=-0.05)

        b1 = MockBackend(handler=_handler_c1_trunc_escape_reps)
        p1 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            msgs = _agent_msgs([
                (rep_cmd, '{"returncode": 0, "output": "ok"}'),
                (rep_cmd, '{"returncode": 0, "output": "ok"}'),
            ])
            st, resp = p1.post_json("/v1/chat/completions", {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]})
            self.assertEqual(st, 200)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], non_rep_cmd)
            _, met = p1.get_json("/metrics")
            self.assertEqual(met["stuck_quorum_bypassed"], 1)
            self.assertEqual(met["stuck_anti_repeat_escapes"], 0)
        finally:
            p1.close()
            b1.close()

        # 2. handle_minimal_request preserves caller `seed` if provided
        b2 = MockBackend(handler=lambda body, i: make_completion(tool_calls=bash_tc("ls")))
        p2 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b2.url, engine_has_0079="1", proxy_minimal_mode=True))
        try:
            st_s, _ = p2.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], "seed": 424242},
            )
            self.assertEqual(st_s, 200)
            self.assertEqual(b2.requests[0]["body"].get("seed"), 424242)
        finally:
            p2.close()
            b2.close()

        # 3. run_chat_resilient catches internal exceptions inside handle_minimal_request -> clean JSON 500!
        cfg_err = dp.DunnoProxyConfig(profile="5090", backend="http://127.0.0.1:1", proxy_minimal_mode=True, verbose=False)
        st_err = dp.RuntimeState(cfg_err)
        with mock.patch.object(dp, "handle_minimal_request", side_effect=RuntimeError("boom_minimal")):
            code, payload = dp.run_chat_resilient({"model": "Inkling", "messages": [{"role": "user", "content": "hi"}]}, "", st_err)
        self.assertEqual(code, 500)
        self.assertEqual(payload["error"]["type"], "proxy_exception")
        self.assertIn("boom_minimal", payload["error"]["message"])

    def test_127_v641_qwen4_moe_skips_logprobs_and_compact_token_limit_alias(self):
        # 1. qwen4_moe NEVER sends logprobs=True unless caller explicitly requests it (zero HTTP 400 retries!)
        def strict_no_logprobs_handler(body, i):
            if body.get("logprobs"):
                return (400, {"error": {"message": "logprobs is not supported on qwen4_metal"}})
            if body.get("tools"):
                return make_completion(tool_calls=bash_tc("git status"), content="")
            return make_completion(content="42", reasoning="checked")

        b_q4 = MockBackend(handler=strict_no_logprobs_handler)
        p_q4 = RunningProxy(
            dp.DunnoProxyConfig(
                profile="mac-metal",
                model_profile="qwen4_moe",
                backend=b_q4.url,
                engine_has_0079="0",
                nontool_py_tool=False,
            )
        )
        try:
            st_h, h = p_q4.get_json("/health")
            self.assertEqual(st_h, 200)
            self.assertFalse(h["capabilities"]["supports_logprobs"])

            # Agent turn (consensus mode): must succeed in 1 upstream call without logprobs=True
            st_a, _ = p_q4.post_json(
                "/v1/chat/completions",
                {"model": "Cyber-Frost-35B-NVFP4", "messages": _agent_msgs([]), "tools": [BASH_TOOL]},
            )
            self.assertEqual(st_a, 200)
            self.assertEqual(len(b_q4.requests), 1)
            self.assertNotIn("logprobs", b_q4.requests[0]["body"])

            # Non-tool turn (consensus mode): must succeed in 1 upstream call without logprobs=True
            st_n, r_n = p_q4.post_json(
                "/v1/chat/completions",
                {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": "What is 6 * 7?"}]},
            )
            self.assertEqual(st_n, 200)
            self.assertEqual(len(b_q4.requests), 2)
            self.assertNotIn("logprobs", b_q4.requests[1]["body"])
            self.assertEqual(r_n["choices"][0]["message"]["content"], "42")

            # Caller explicitly requesting logprobs=True still forwards it transparently
            st_exp, _ = p_q4.post_json(
                "/v1/chat/completions",
                {"model": "Cyber-Frost-35B-NVFP4", "messages": [{"role": "user", "content": "hi"}], "logprobs": True},
            )
            self.assertEqual(st_exp, 400)
            self.assertTrue(b_q4.requests[-1]["body"].get("logprobs"))
        finally:
            p_q4.close()
            b_q4.close()

        # 2. Generic backend rejecting logprobs on request 1 auto-learns supports_logprobs=False for request 2
        b_gen = MockBackend(handler=strict_no_logprobs_handler)
        p_gen = RunningProxy(
            dp.DunnoProxyConfig(
                profile="5090",
                model_profile="generic",
                backend=b_gen.url,
                engine_has_0079="0",
                nontool_py_tool=False,
            )
        )
        try:
            st1, _ = p_gen.post_json("/v1/chat/completions", {"model": "Gen", "messages": [{"role": "user", "content": "a"}]})
            self.assertEqual(st1, 200)
            self.assertEqual(len(b_gen.requests), 2)  # 1x 400 + 1x clean retry
            self.assertFalse(p_gen.state.caps.supports_logprobs)

            st2, _ = p_gen.post_json("/v1/chat/completions", {"model": "Gen", "messages": [{"role": "user", "content": "b"}]})
            self.assertEqual(st2, 200)
            self.assertEqual(len(b_gen.requests), 3)  # Zero extra 400!
            self.assertNotIn("logprobs", b_gen.requests[2]["body"])
        finally:
            p_gen.close()
            b_gen.close()

        # 3. CONTEXT_COMPACT_TOKEN_LIMIT env alias & --consensus-mode / --no-minimal-mode CLI flag
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("PROXY_MINIMAL_MODE", "CONTEXT_COMPACT_TRIGGER_TOKENS", "CONTEXT_COMPACT_TOKEN_LIMIT")
        }
        with mock.patch.dict(os.environ, dict(clean_env, CONTEXT_COMPACT_TOKEN_LIMIT="195000"), clear=True):
            cfg_lim = dp.DunnoProxyConfig.from_env({"profile": "5090"})
        self.assertTrue(cfg_lim.proxy_minimal_mode)
        self.assertEqual(cfg_lim.effective_compact_token_limit, 195000)

        args_c = dp.build_arg_parser().parse_args(["--consensus-mode"])
        self.assertTrue(args_c.consensus_mode)
        args_nm = dp.build_arg_parser().parse_args(["--no-minimal-mode"])
        self.assertTrue(args_nm.consensus_mode)
        # Mutually exclusive CLI guard: --minimal-mode + --consensus-mode must fail cleanly
        with self.assertRaises(SystemExit):
            dp.build_arg_parser().parse_args(["--minimal-mode", "--consensus-mode"])

    def test_128_v100_release_health_probe_auth_unlatched_rebuild_and_first_nonempty_user(self):
        # 1. /health exposes single-source SemVer "release": "1.0.2" + optional "git_sha"
        b1 = MockBackend(handler=lambda body, i: make_completion(content="ok"))
        p1 = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st_h, h = p1.get_json("/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(h["service"], "dunno-proxy")
            self.assertEqual(h["brand"], "DUNNO")
            self.assertEqual(h["full_name"], "Deep Unified Neural Network Optimizer")
            self.assertEqual(h["based_on"], "tensorfold")
            self.assertEqual(h["release"], "1.0.2")
            self.assertEqual(h["version"], "dunno-proxy/1.0.2")
            self.assertIn("git_sha", h)
        finally:
            p1.close()
            b1.close()

        # 2. _probe_backend_metadata sends Bearer cfg.api_key fallback when upstream_api_key is unset,
        #    and ensure_capabilities("") does NOT latch _probed_profile when backend probe fails.
        seen_auth = []

        class AuthModelsServer(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                seen_auth.append((self.path, self.headers.get("Authorization")))
                if self.path == "/health":
                    self.send_response(503)
                    self.end_headers()
                    return
                if self.path == "/v1/models":
                    if self.headers.get("Authorization") != "Bearer secret-probe-key":
                        self.send_response(401)
                        self.end_headers()
                        return
                    payload = json.dumps({"data": [{"id": "Cyber-Frost-35B-NVFP4"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), AuthModelsServer)
        srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            cfg_auth = dp.DunnoProxyConfig(
                profile="mac-metal",
                model_profile="auto",
                backend=url,
                engine_has_0079="auto",
                api_key="secret-probe-key",
                verbose=False,
            )
            st_auth = dp.RuntimeState(cfg_auth)
            caps_auth = st_auth.ensure_capabilities("")
            self.assertEqual(caps_auth.model_profile, "qwen4_moe")
            self.assertFalse(caps_auth.has_0079)
            self.assertIn(("/v1/models", "Bearer secret-probe-key"), seen_auth)
        finally:
            srv.shutdown()
            srv.server_close()

        # When backend is unreachable during /health probe (request_model == ""), _probed_profile MUST NOT latch!
        cfg_unreach = dp.DunnoProxyConfig(
            profile="mac-metal",
            model_profile="auto",
            backend="http://127.0.0.1:1",
            engine_has_0079="auto",
            verbose=False,
        )
        st_unreach = dp.RuntimeState(cfg_unreach)
        st_unreach.ensure_capabilities("")
        self.assertFalse(st_unreach._probed_profile)
        caps_later = st_unreach.ensure_capabilities("Cyber-Frost-35B-NVFP4")
        self.assertEqual(caps_later.model_profile, "qwen4_moe")
        self.assertFalse(caps_later.has_0079)

        # 3. Learned supports_logprobs=False persists across _rebuild_caps_locked even when profile changes!
        cfg_lp = dp.DunnoProxyConfig(profile="5090", model_profile="inkling2", backend="http://127.0.0.1:1", verbose=False)
        st_lp = dp.RuntimeState(cfg_lp)
        st_lp.mark_logprobs_unsupported()
        self.assertFalse(st_lp.caps.supports_logprobs)
        self.assertFalse(st_lp.caps.supports_split_reasoning_logprobs)
        with st_lp._cap_lock:
            st_lp._rebuild_caps_locked("generic", False)
        self.assertFalse(st_lp.caps.supports_logprobs)
        self.assertFalse(st_lp.caps.supports_split_reasoning_logprobs)

        # 4. handle_minimal_request remaps unsupported explicit reasoning_effort cleanly
        b_min = MockBackend(handler=lambda body, i: make_completion(content="ok"))
        cfg_min = dp.DunnoProxyConfig(profile="5090", model_profile="generic", backend=b_min.url, engine_has_0079="0", proxy_minimal_mode=True)
        p_min = RunningProxy(cfg_min)
        try:
            p_min.state.caps.supported_efforts = ("none", "low", "medium", "high")
            st_m, _ = p_min.post_json(
                "/v1/chat/completions",
                {"model": "Gen", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "max"},
            )
            self.assertEqual(st_m, 200)
            self.assertEqual(b_min.requests[0]["body"].get("reasoning_effort"), "high")
        finally:
            p_min.close()
            b_min.close()

        # 5. _apply_compaction_range aligns first_user_idx with conversation_fingerprint on leading empty user turn
        real_task = "TASK_SPEC_REAL_USER_PROMPT: " + ("requirement detail " * 250)
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": ""},
            {"role": "user", "content": real_task},
        ]
        for i in range(14):
            msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"TOOL_{i}_" + ("X" * 5000)})
        fp_before = dp.conversation_fingerprint(msgs)
        c_msgs, freed, _ = dp._apply_compaction_range(msgs, watermark=10, pass_level=2)
        self.assertGreater(freed, 0)
        self.assertEqual(c_msgs[2]["content"], real_task)
        self.assertEqual(dp.conversation_fingerprint(c_msgs), fp_before)

    def test_129_fix3_min_yield_pin_nested_watermarks_and_hard_overflow_safety(self):
        # 1. Config env parsing for DUNNO_COMPACT_MIN_YIELD_CHARS and default 24000
        orig = os.environ.get("DUNNO_COMPACT_MIN_YIELD_CHARS")
        try:
            os.environ["DUNNO_COMPACT_MIN_YIELD_CHARS"] = "32000"
            cfg_env = dp.DunnoProxyConfig.from_env()
            self.assertEqual(cfg_env.context_compact_min_yield_chars, 32000)
            self.assertEqual(cfg_env.effective_compact_hard_overflow_tokens, 250000)
        finally:
            if orig is None:
                os.environ.pop("DUNNO_COMPACT_MIN_YIELD_CHARS", None)
            else:
                os.environ["DUNNO_COMPACT_MIN_YIELD_CHARS"] = orig

        # 2. BoundedWatermarkTracker enforces wm1 >= wm2 >= wm3 >= 0 monotonicity + backward-compatible get()
        trk = dp.BoundedWatermarkTracker(maxsize=64)
        self.assertEqual(trk.get_levels("k"), (0, 0, 0))
        self.assertEqual(trk.get("k"), (0, 0))
        self.assertEqual(trk.update_levels("k", 32, 0, 0), (32, 0, 0))
        self.assertEqual(trk.get("k"), (32, 1))
        self.assertEqual(trk.update_levels("k", 24, 16, 0), (32, 16, 0))  # monotonic wm1, nested wm2
        self.assertEqual(trk.get("k"), (32, 2))
        self.assertEqual(trk.update_levels("k", 16, 8, 40), (40, 40, 40))  # wm3 lifts wm2 & wm1 to preserve wm1>=wm2>=wm3
        self.assertEqual(trk.get("k"), (40, 3))

        # 3. Min-yield pin: above 210K trigger but below 250K hard overflow with < min_yield_chars available ->
        #    MUST pin existing watermarks unchanged and preserve 100% bit-exact prefix (NO thrash rebuild!).
        cfg = dp.DunnoProxyConfig(
            profile="6000",
            proxy_minimal_mode=True,
            context_window=262144,
            context_compact=True,
            context_compact_min_yield_chars=24000,
            verbose=False,
        )
        state = dp.RuntimeState(cfg)
        task_spec = "TASK_INVARIANT_SPEC_HEAD " + ("spec detail " * 300) + " TASK_INVARIANT_SPEC_TAIL"
        msgs = [
            {"role": "system", "content": "SYS_FIX3"},
            {"role": "user", "content": task_spec},
        ]
        # Build 32 short non-compactable messages (each <= 250 chars so none of level 1/2/3 can shed >= 24K)
        # plus 1 bulky message at index 2 (40K chars) for the initial compaction at wm1=8.
        msgs.append({"role": "tool", "tool_call_id": "bulk0", "content": "B" * 40000})
        for i in range(31):
            msgs.append({"role": "assistant", "content": "", "tool_calls": bash_tc(f"echo {i}", call_id=f"c{i}")})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": '{"returncode": 0, "output": "short"}'})

        fp = dp.conversation_fingerprint(msgs)
        body1 = {"messages": msgs, "tools": [BASH_TOOL]}
        # Seed live calibration so prompt looks like 215,000 tokens (> 210K trigger, < 250K hard overflow)
        state.token_calibration.record(fp, dp.estimate_prompt_chars(body1), 215000)
        out1, did1 = dp.maybe_compact_proactive(body1, state)
        self.assertTrue(did1)
        self.assertEqual(state.compaction_watermarks.get_levels(fp), (8, 0, 0))
        self.assertEqual(state.metrics.context_compactions, 1)
        self.assertEqual(out1["messages"][1]["content"], task_spec)

        # Next turn: add one small 4,000-char tool msg (yields ~2,100 chars < 24,000 min_yield) and keep
        # calibrated tokens at 220,000 (> 210K trigger, < 250K hard overflow). Must PIN (8, 0, 0) unchanged!
        msgs2 = list(msgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("ls -la", call_id="c_small")},
            {"role": "tool", "tool_call_id": "c_small", "content": "S" * 4000},
        ] + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc(f"true {j}", call_id=f"pad{j}")}
            for j in range(10)
        ]
        body2 = {"messages": msgs2, "tools": [BASH_TOOL]}
        _, base_freed2, _ = dp._apply_compaction_levels(msgs2, 8, 0, 0)
        state.token_calibration.record(fp, dp.estimate_prompt_chars(body2) - base_freed2, 220000)
        out2, did2 = dp.maybe_compact_proactive(body2, state)
        self.assertTrue(did2)
        self.assertEqual(state.compaction_watermarks.get_levels(fp), (8, 0, 0))  # PINNED!
        self.assertEqual(state.metrics.context_compactions, 1)  # NO useless advance!
        self.assertEqual(state.metrics.context_compaction_pins, 1)
        self.assertEqual(out2["messages"][: len(msgs)], out1["messages"])  # 100% bit-exact prefix!

        # 4. Hard-overflow safety fallback: once calibrated tokens hit >= 250K, min-yield pin yields to safety!
        state.token_calibration.record(fp, dp.estimate_prompt_chars(body2) - base_freed2, 252000)
        out3, did3 = dp.maybe_compact_proactive(body2, state)
        self.assertTrue(did3)
        self.assertGreater(state.compaction_watermarks.get_levels(fp)[0], 8)
        self.assertEqual(state.metrics.context_compactions, 2)
        self.assertEqual(out3["messages"][1]["content"], task_spec)

        # 5. Nested escalation L1 -> L2 -> L3 squeezes ONLY the oldest quantized block while keeping recent history rich!
        state_n = dp.RuntimeState(cfg)
        nmsgs = [
            {"role": "system", "content": "SYS_NEST"},
            {"role": "user", "content": task_spec},
        ]
        # 40 turns = 80 messages: every tool output is 2,500 chars (NOT compactable at L1 min_len=3000,
        # compactable at L2 min_len=1200->~760 chars freeing ~1740 chars/msg, and at L3 min_len=300->~260 chars!).
        # Plus 1st 8 messages have stale reasoning (5000 chars each) so L1 fires first at wm1=8..16.
        for i in range(40):
            nmsgs.append({
                "role": "assistant",
                "content": "",
                "reasoning_content": ("R" * 7000) if i < 4 else "",
                "tool_calls": bash_tc(f"cat f{i}.py", call_id=f"nc{i}"),
            })
            nmsgs.append({
                "role": "tool",
                "tool_call_id": f"nc{i}",
                "content": f"OUT_{i:02d}_" + ("D" * 2480) + "_END",
            })
        nbody = {"messages": nmsgs, "tools": [BASH_TOOL]}
        nfp = dp.conversation_fingerprint(nmsgs)

        # Step A: Trigger L1 on stale reasoning -> advances wm1 only (wm2=0, wm3=0)
        state_n.token_calibration.record(nfp, dp.estimate_prompt_chars(nbody), 218000)
        nout1, ndid1 = dp.maybe_compact_proactive(nbody, state_n)
        self.assertTrue(ndid1)
        w1a, w2a, w3a = state_n.compaction_watermarks.get_levels(nfp)
        self.assertGreater(w1a, 0)
        self.assertEqual((w1a % 8, w2a, w3a), (0, 0, 0))
        self.assertEqual(nout1["messages"][1]["content"], task_spec)

        # Step B: L1 material is now exhausted! Push calibrated tokens > 210K -> MUST escalate to L2 over oldest block ONLY!
        _, bf_a, _ = dp._apply_compaction_levels(nmsgs, w1a, w2a, w3a)
        state_n.token_calibration.record(nfp, dp.estimate_prompt_chars(nbody) - bf_a, 218000)
        nout2, ndid2 = dp.maybe_compact_proactive(nbody, state_n)
        self.assertTrue(ndid2)
        w1b, w2b, w3b = state_n.compaction_watermarks.get_levels(nfp)
        self.assertGreaterEqual(w1b, w2b)
        self.assertGreater(w2b, 0)
        self.assertEqual(w2b % 8, 0)
        self.assertEqual(w3b, 0)
        self.assertLess(w2b, len(nmsgs) - 8)  # Did NOT re-elide the entire history!
        self.assertEqual(nout2["messages"][1]["content"], task_spec)
        # Verify an old tool msg inside [1, w2b) was compacted to L2, while a newer eligible msg >= w2b stayed verbatim!
        self.assertIn("compacted", nout2["messages"][3]["content"])
        self.assertNotIn("compacted", nout2["messages"][w2b + 1]["content"])

        # Step C: Steady-state turn right after L2 advance -> 100% bit-exact prefix reuse!
        nmsgs_next = list(nmsgs) + [
            {"role": "assistant", "content": "", "tool_calls": bash_tc("git status", call_id="nc_next")},
            {"role": "tool", "tool_call_id": "nc_next", "content": '{"returncode": 0, "output": "ok"}'},
        ]
        _, bf_b, _ = dp._apply_compaction_levels(nmsgs, w1b, w2b, w3b)
        state_n.token_calibration.record(nfp, dp.estimate_prompt_chars(nbody) - bf_b, 195000)
        nout2_reuse, ndid2_reuse = dp.maybe_compact_proactive({"messages": nmsgs_next, "tools": [BASH_TOOL]}, state_n)
        self.assertTrue(ndid2_reuse)
        self.assertEqual(state_n.compaction_watermarks.get_levels(nfp), (w1b, w2b, w3b))
        self.assertEqual(nout2_reuse["messages"][: len(nmsgs)], nout2["messages"])

        # Step D: Exhaust L2 across all eligible messages, then trigger again -> MUST escalate to L3 (tool call intact + first 200 chars)!
        max_q = ((len(nmsgs) - 8) // 8) * 8
        state_n.compaction_watermarks.update_levels(nfp, max_q, max_q, 0)
        _, bf_l2full, _ = dp._apply_compaction_levels(nmsgs, max_q, max_q, 0)
        state_n.token_calibration.record(nfp, dp.estimate_prompt_chars(nbody) - bf_l2full, 222000)
        # Use 12K min_yield so L3 over ~30 msgs (~15K incremental chars) triggers cleanly
        cfg_l3 = dp.DunnoProxyConfig(
            profile="6000",
            proxy_minimal_mode=True,
            context_window=262144,
            context_compact=True,
            context_compact_min_yield_chars=12000,
            verbose=False,
        )
        state_n.cfg = cfg_l3
        nout3, ndid3 = dp.maybe_compact_proactive(nbody, state_n)
        self.assertTrue(ndid3)
        w1c, w2c, w3c = state_n.compaction_watermarks.get_levels(nfp)
        self.assertGreaterEqual(w1c, w2c)
        self.assertGreaterEqual(w2c, w3c)
        self.assertGreater(w3c, 0)
        self.assertEqual(w3c % 8, 0)
        self.assertEqual(nout3["messages"][1]["content"], task_spec)
        # Level-3 tool output keeps first 200 chars + marker (no tail), and preceding assistant tool_call is intact!
        self.assertEqual(nout3["messages"][2]["tool_calls"], nmsgs[2]["tool_calls"])
        self.assertTrue(nout3["messages"][3]["content"].startswith(nmsgs[3]["content"][:200]))
        self.assertNotIn("_END", nout3["messages"][3]["content"])

    def test_bv_guardrail_for_min_p_and_top_p(self):
        """Fact 5 guardrail: min_p > 0 or 0 < top_p < 1 without top_k in 1..64 enforces top_k=64 + warns."""
        dp._BV_GUARD_WARNED_KEYS.clear()
        b1 = MockBackend(handler=lambda body, i: make_completion(content="ok"))
        cfg_on = dp.DunnoProxyConfig(
            profile="5090",
            backend=b1.url,
            engine_has_0079="1",
            thinking_min_p=0.04,
            min_p_bv_guard=True,
            bv_safe_top_k=64,
        )
        cfg_off = dp.DunnoProxyConfig(
            profile="5090",
            backend=b1.url,
            engine_has_0079="1",
            thinking_min_p=0.0,
            min_p_bv_guard=True,
            bv_safe_top_k=64,
            proxy_minimal_mode=True,
        )
        p_on = RunningProxy(cfg_on)
        p_min = RunningProxy(cfg_off)
        try:
            # 1) THINKING_MIN_P=0.04 with no top_k -> enforces top_k=64 to keep BV active
            st1, _ = p_on.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st1, 200)
            self.assertAlmostEqual(b1.requests[0]["body"]["min_p"], 0.04)
            self.assertEqual(b1.requests[0]["body"]["top_k"], 64)

            # 2) Explicit valid top_k=32 is preserved
            st2, _ = p_on.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], "top_k": 32})
            self.assertEqual(st2, 200)
            self.assertEqual(b1.requests[1]["body"]["top_k"], 32)

            # 3) Explicit out-of-range top_k=128 with min_p>0 is clamped to 64
            st3, _ = p_on.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], "top_k": 128})
            self.assertEqual(st3, 200)
            self.assertEqual(b1.requests[2]["body"]["top_k"], 64)

            # 4) Default minimal mode (min_p=0, top_p=1) does NOT inject top_k or min_p
            st4, _ = p_min.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], "temperature": 1.0, "top_p": 1.0})
            self.assertEqual(st4, 200)
            self.assertNotIn("top_k", b1.requests[3]["body"])
            self.assertNotIn("min_p", b1.requests[3]["body"])

            # 5) Minimal mode with caller top_p=0.95 and no top_k -> enforces top_k=64
            st5, _ = p_min.post_json("/v1/chat/completions", {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], "temperature": 1.0, "top_p": 0.95})
            self.assertEqual(st5, 200)
            self.assertEqual(b1.requests[4]["body"]["top_k"], 64)

            # 6) Greedy (temperature=0.0) is untouched
            req_g = {"temperature": 0.0, "min_p": 0.05}
            dp._apply_thinking_min_p(req_g, cfg_on)
            self.assertNotIn("top_k", req_g)

            # 7) Health endpoint reports min_p_bv_guard and bv_safe_top_k
            st_h, h = p_on.get_json("/health")
            self.assertEqual(st_h, 200)
            self.assertTrue(h["min_p_bv_guard"])
            self.assertEqual(h["bv_safe_top_k"], 64)
        finally:
            p_on.close()
            p_min.close()
            b1.close()


class TestSlice1HygieneAndCompaction(unittest.TestCase):
    """Stage 0A tests for 2B Slice 1B P0/P1 proxy hygiene, isolation, atomic commits, JSON compaction & SSE."""

    def test_130_attempt_isolated_compaction_3way_and_zero_prompt_leakage(self):
        """T-ISO: 3 interleaved attempts with identical system+user[0] stay isolated with 0 prompt token leakage."""
        b1 = MockBackend(
            handler=lambda body, i: make_completion(
                tool_calls=bash_tc("git status"),
                ptok=218000 if len(body.get("messages") or []) >= 20 else 6000,
                cached_tokens=200000 if len(body.get("messages") or []) >= 20 else 5000,
            )
        )
        cfg = dp.DunnoProxyConfig(
            profile="5090",
            backend=b1.url,
            engine_has_0079="1",
            proxy_minimal_mode=True,
            context_window=262144,
        )
        proxy = RunningProxy(cfg)
        try:
            sys_msg = {"role": "system", "content": "SYS_SHARED_ISO"}
            usr_msg = {"role": "user", "content": "Fix shared SWE task prompt verbatim."}

            # Branch A: long trajectory (>210K chars calibrated / >700K chars raw)
            msgs_a = [sys_msg, usr_msg]
            for i in range(22):
                msgs_a.append({
                    "role": "tool",
                    "tool_call_id": f"a_{i}",
                    "content": json.dumps({"returncode": 0, "output": f"A_HEAD_{i}\n" + ("A" * 34000) + f"\nA_TAIL_{i}"}),
                })
            # Branches B and C: shorter trajectories sharing IDENTICAL system + user[0]
            msgs_b = [sys_msg, usr_msg]
            for i in range(12):
                msgs_b.append({
                    "role": "tool",
                    "tool_call_id": f"b_{i}",
                    "content": json.dumps({"returncode": 0, "output": f"B_OUT_{i}_" + ("B" * 4500)}),
                })
            msgs_c = [sys_msg, usr_msg]
            for i in range(14):
                msgs_c.append({
                    "role": "tool",
                    "tool_call_id": f"c_{i}",
                    "content": json.dumps({"returncode": 0, "output": f"C_OUT_{i}_" + ("C" * 4200)}),
                })

            # Send Branch A -> compacts & commits watermark ONLY under fp::att-a!
            st_a, resp_a = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs_a, "tools": [BASH_TOOL]},
                headers={"X-Dunno-Attempt-Id": "att-a"},
            )
            self.assertEqual(st_a, 200)
            self.assertTrue(resp_a["dunno_meta"]["compacted"])

            fp_a = dp.conversation_fingerprint(msgs_a, attempt_id="att-a")
            fp_b = dp.conversation_fingerprint(msgs_b, attempt_id="att-b")
            fp_c = dp.conversation_fingerprint(msgs_c, attempt_id="att-c")
            self.assertNotEqual(fp_a, fp_b)
            self.assertNotEqual(fp_b, fp_c)
            self.assertGreater(proxy.state.compaction_watermarks.get_levels(fp_a)[0], 0)
            self.assertEqual(proxy.state.compaction_watermarks.get_levels(fp_b), (0, 0, 0))
            self.assertEqual(proxy.state.compaction_watermarks.get_levels(fp_c), (0, 0, 0))

            # Interleave Branches B and C -> MUST remain byte-identical to uncompacted originals!
            st_b, resp_b = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs_b, "tools": [BASH_TOOL], "extra_body": {"attempt_id": "att-b"}},
                headers={"X-Dunno-Attempt-Id": "att-b"},
            )
            st_c, resp_c = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs_c, "tools": [BASH_TOOL], "dunno_attempt_id": "att-c"},
            )
            self.assertEqual(st_b, 200)
            self.assertEqual(st_c, 200)
            self.assertFalse(resp_b["dunno_meta"]["compacted"])
            self.assertFalse(resp_c["dunno_meta"]["compacted"])

            sent_a = b1.requests[0]["body"]
            sent_b = b1.requests[1]["body"]
            sent_c = b1.requests[2]["body"]
            self.assertEqual(sent_b["messages"], msgs_b)
            self.assertEqual(sent_c["messages"], msgs_c)
            # Zero attempt_id leakage into upstream messages or request body -> 100% KV prefix sharing!
            self.assertEqual(sent_a["messages"][:2], sent_b["messages"][:2])
            self.assertEqual(sent_b["messages"][:2], sent_c["messages"][:2])
            for sent, aid in ((sent_a, "att-a"), (sent_b, "att-b"), (sent_c, "att-c")):
                raw_wire = json.dumps(sent)
                self.assertNotIn(aid, raw_wire)
                self.assertNotIn("dunno_attempt_id", sent)
                self.assertNotIn("extra_body", sent)

            # Length-regression guard (even WITHOUT X-Dunno-Attempt-Id):
            # Seed watermark=24 on bare fp, then send a fresh 12-msg trajectory (max_eligible=4 < 24)
            fp_bare = dp.conversation_fingerprint(msgs_b)
            proxy.state.compaction_watermarks.update_levels(fp_bare, 24, 0, 0)
            out_short, did_short = dp.maybe_compact_proactive({"messages": msgs_b, "tools": [BASH_TOOL]}, proxy.state)
            self.assertFalse(did_short)
            self.assertEqual(out_short["messages"], msgs_b)
        finally:
            proxy.close()
            b1.close()

    def test_131_atomic_watermark_rollback_on_500_and_immutable_400_l2_retry(self):
        """T-RETRY: Failed 500/400 never commits watermarks; 400 retry after proactive L1 compacts from immutable original."""
        # 1) HTTP 500 failure -> watermarks MUST remain (0, 0, 0) and context_compactions == 0!
        b_err = MockBackend(handler=lambda body, i: (500, {"error": {"message": "upstream boom"}}))
        cfg_err = dp.DunnoProxyConfig(
            profile="5090",
            backend=b_err.url,
            engine_has_0079="1",
            proxy_minimal_mode=True,
            context_window=262144,
            upstream_retry_once=False,
        )
        p_err = RunningProxy(cfg_err)
        try:
            msgs = [{"role": "system", "content": "SYS_ATOMIC"}, {"role": "user", "content": "Atomic test"}]
            for i in range(22):
                msgs.append({"role": "tool", "tool_call_id": f"m{i}", "content": f"H{i}_" + ("X" * 35000) + f"_T{i}"})
            fp = dp.conversation_fingerprint(msgs, attempt_id="fail-500")
            st, _ = p_err.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]},
                headers={"X-Dunno-Attempt-Id": "fail-500"},
            )
            self.assertEqual(st, 500)
            self.assertEqual(p_err.state.compaction_watermarks.get_levels(fp), (0, 0, 0))
            self.assertEqual(p_err.state.metrics.context_compactions, 0)
        finally:
            p_err.close()
            b_err.close()

        # 2) Proactive L1 -> upstream 400 overflow -> L2 retry MUST be byte-identical to direct L2 from original!
        def _handler_400_then_200(body, i):
            if i == 0:
                return (400, {"error": {"message": "rendered prompt has 266000 tokens, exceeds the context window of 262144 tokens"}})
            return make_completion(tool_calls=bash_tc("pytest -q"), ptok=140000)

        b_rec = MockBackend(handler=_handler_400_then_200)
        cfg_rec = dp.DunnoProxyConfig(
            profile="5090",
            backend=b_rec.url,
            engine_has_0079="1",
            proxy_minimal_mode=True,
            context_window=262144,
            upstream_retry_once=False,
        )
        p_rec = RunningProxy(cfg_rec)
        try:
            # Build 20 msgs: first 16 are 2,500 chars (not compacted at L1, compacted at L2) + 4 stale reasoning msgs (L1)
            msgs_r = [{"role": "system", "content": "SYS_IMMUT"}, {"role": "user", "content": "Immutable retry test"}]
            for i in range(16):
                msgs_r.append({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": ("R" * 45000) if i < 4 else "",
                    "tool_calls": bash_tc(f"cat f{i}.py", call_id=f"c{i}"),
                })
                msgs_r.append({
                    "role": "tool",
                    "tool_call_id": f"c{i}",
                    "content": f"HEAD_{i}_" + ("D" * 2450) + f"_TAIL_{i}",
                })
            body_r = {"model": "Inkling", "messages": msgs_r, "tools": [BASH_TOOL]}
            fp_r = dp.conversation_fingerprint(msgs_r, attempt_id="retry-l2")
            # Seed calibration so proactive L1 fires on turn 1
            p_rec.state.token_calibration.record(fp_r, dp.estimate_prompt_chars(body_r), 220000)
            st, _ = p_rec.post_json("/v1/chat/completions", body_r, headers={"X-Dunno-Attempt-Id": "retry-l2"})
            self.assertEqual(st, 200)
            self.assertEqual(len(b_rec.requests), 2)
            # Committed levels after HTTP 200
            wm1, wm2, wm3 = p_rec.state.compaction_watermarks.get_levels(fp_r)
            self.assertGreater(wm1, 0)
            # Retry messages MUST be byte-identical to applying committed levels directly to canonicalized original msgs_r!
            canon_body, _ = dp.canonicalize_request(body_r)
            direct_msgs, _, _ = dp._apply_compaction_levels(
                canon_body["messages"], wm1, wm2, wm3, structured=cfg_rec.compact_structured, delete_only=cfg_rec.compact_delete_only
            )
            self.assertEqual(b_rec.requests[1]["body"]["messages"], direct_msgs)
            self.assertEqual(p_rec.state.metrics.context_compactions, 1)
        finally:
            p_rec.close()
            b_rec.close()

        # 3) HTTP 429 is treated as transient failure
        self.assertTrue(dp._is_transient_failure(429, {"error": {"message": "rate limited"}}))

    def test_132_seed_preservation_in_single_stream_direct_fallback(self):
        """T-SEED: single_stream_direct_fallback preserves caller `seed` and logs `seed_forwarded`."""
        b1 = MockBackend(handler=lambda body, i: make_completion(content="seeded answer"))
        proxy = RunningProxy(dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1"))
        try:
            st1, r1 = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling-direct", "messages": [{"role": "user", "content": "hi"}], "seed": 987654},
            )
            self.assertEqual(st1, 200)
            self.assertEqual(b1.requests[0]["body"].get("seed"), 987654)
            self.assertTrue(r1["dunno_meta"]["seed_forwarded"])

            st2, r2 = proxy.post_json(
                "/v1/chat/completions",
                {"model": "Inkling-direct", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st2, 200)
            self.assertNotIn("seed", b1.requests[1]["body"])
            self.assertFalse(r2["dunno_meta"]["seed_forwarded"])
        finally:
            proxy.close()
            b1.close()

    def test_133_small_cap_thinking_budget_guard_exact_formula(self):
        """Small-cap <1024 max_tokens guard attaches exact thinking_budget; >=1024 and explicit callers untouched."""
        b1 = MockBackend(handler=lambda body, i: make_completion(content="ok"))
        p_min = RunningProxy(
            dp.DunnoProxyConfig(profile="5090", backend=b1.url, engine_has_0079="1", proxy_minimal_mode=True)
        )
        p_gen = RunningProxy(
            dp.DunnoProxyConfig(
                profile="5090",
                model_profile="generic",
                backend=b1.url,
                engine_has_0079="0",
                supports_thinking_budget=False,
                proxy_minimal_mode=True,
            )
        )
        p_off = RunningProxy(
            dp.DunnoProxyConfig(
                profile="5090",
                backend=b1.url,
                engine_has_0079="1",
                proxy_minimal_mode=True,
                small_cap_think_guard=False,
            )
        )
        try:
            cases = [
                ({"max_tokens": 256}, 115),
                ({"max_tokens": 512}, 230),
                ({"max_tokens": 800}, 360),
                ({"max_tokens": 192}, 64),
                ({"max_tokens": 128}, 32),
                ({"max_completion_tokens": 512}, 230),
                ({"max_tokens": 1024}, None),
                ({"max_tokens": 4096}, None),
                ({"max_tokens": 512, "thinking_budget": 77}, 77),
                ({"max_tokens": 256, "reasoning_effort": "none"}, None),
            ]
            for extra, expected_tb in cases:
                before_n = len(b1.requests)
                req = {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], **extra}
                st, _ = p_min.post_json("/v1/chat/completions", req)
                self.assertEqual(st, 200)
                sent = b1.requests[before_n]["body"]
                self.assertEqual(sent.get("thinking_budget"), expected_tb, f"Failed for {extra}: sent={sent}")

            # Direct fallback (-direct) also applies small-cap guard
            before_d = len(b1.requests)
            st_d, _ = p_min.post_json(
                "/v1/chat/completions",
                {"model": "Inkling-direct", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 512},
            )
            self.assertEqual(st_d, 200)
            self.assertEqual(b1.requests[before_d]["body"].get("thinking_budget"), 230)

            # Non-thinking-budget backend untouched
            before_g = len(b1.requests)
            st_g, _ = p_gen.post_json(
                "/v1/chat/completions",
                {"model": "generic-llm", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 256},
            )
            self.assertEqual(st_g, 200)
            self.assertNotIn("thinking_budget", b1.requests[before_g]["body"])

            # Explicitly disabled via DUNNO_SMALL_CAP_THINK_GUARD=0 untouched
            before_off = len(b1.requests)
            st_off, _ = p_off.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 256},
            )
            self.assertEqual(st_off, 200)
            self.assertNotIn("thinking_budget", b1.requests[before_off]["body"])
        finally:
            p_min.close()
            p_gen.close()
            p_off.close()
            b1.close()

    def test_134_structured_json_safe_and_delete_only_compaction(self):
        """T-JSON: 100/100 JSON observations stay valid across L1/L2/L3; delete-only inserts 0 marker tokens."""
        # 1) 100 diverse JSON tool observations across L1, L2, L3 (ANSI, Unicode, tracebacks, split head/tail)
        samples: List[Dict[str, Any]] = []
        for i in range(100):
            if i % 3 == 0:
                obs = {
                    "returncode": 1,
                    "output": (
                        f"\x1b[31mRunning suite {i} 🚀\x1b[0m\n"
                        + "".join(f"test_case_{k} ... ok\n" for k in range(260))
                        + f"AssertionError: expected {i + 1} got {i}\n"
                        + f"FAILED tests/test_mod_{i}.py::test_edge\n"
                    ),
                    "exception_info": f"exit_status=1 on run {i}",
                    "seconds_left": 2400 - i,
                    "pipeline_rc": 1,
                }
            elif i % 3 == 1:
                obs = {
                    "returncode": 0,
                    "output_head": f"HEAD_{i}\n" + ("alpha line \"quoted\" \\\\ path\n" * 160),
                    "output_tail": ("beta line\n" * 160) + f"--- FAIL: TestGo_{i}\n",
                    "elided_chars": 5000,
                    "warning": "Output too long.",
                    "seconds_left": 1800 - i,
                }
            else:
                obs = {
                    "returncode": 2,
                    "output": f"Start {i}\n" + ("verbose log line with unicode λ=42\n" * 200) + f"ERROR: boom_{i}\n",
                    "seconds_left": 900 - i,
                }
            samples.append(obs)

        for lvl in (1, 2, 3):
            for idx, obs in enumerate(samples):
                raw = json.dumps(obs, indent=2, ensure_ascii=False)
                msg = {"role": "tool", "tool_call_id": f"t_{idx}", "content": raw}
                nm, freed = dp._compact_single_message(msg, lvl, structured=True, delete_only=False)
                self.assertGreater(freed, 0, f"Expected savings at level {lvl} sample {idx}")
                parsed = json.loads(nm["content"])
                self.assertEqual(parsed["returncode"], obs["returncode"])
                self.assertEqual(parsed["seconds_left"], obs["seconds_left"])
                if "exception_info" in obs:
                    self.assertEqual(parsed["exception_info"], obs["exception_info"])
                if "pipeline_rc" in obs:
                    self.assertEqual(parsed["pipeline_rc"], obs["pipeline_rc"])
                if "warning" in obs:
                    self.assertEqual(parsed["warning"], obs["warning"])
                # Even at Level 3, failure diagnosis survives!
                if idx % 3 == 0:
                    self.assertIn("AssertionError", parsed["output"])
                elif idx % 3 == 2:
                    self.assertIn(f"ERROR: boom_{idx}", parsed["output"])

        # 2) Opt-in DUNNO_COMPACT_DELETE_ONLY=1: ZERO inserted marker tokens & pure deletion & valid JSON!
        for idx, obs in enumerate(samples[:15]):
            raw = json.dumps(obs, indent=2, ensure_ascii=False)
            msg = {"role": "tool", "tool_call_id": f"d_{idx}", "content": raw}
            nm, freed = dp._compact_single_message(msg, 1, structured=True, delete_only=True)
            self.assertGreater(freed, 0)
            out_s = nm["content"]
            self.assertNotIn("compacted", out_s)
            # Verify valid JSON and untouched metadata
            parsed = json.loads(out_s)
            self.assertEqual(parsed["returncode"], obs["returncode"])
            self.assertEqual(parsed["seconds_left"], obs["seconds_left"])
            # For single-output observations, verify STRICT single contiguous pure deletion: out_s == raw[:a] + raw[b:]
            if "output" in obs:
                pref = 0
                while pref < len(out_s) and raw[pref] == out_s[pref]:
                    pref += 1
                suf = 0
                while suf < (len(out_s) - pref) and raw[len(raw) - 1 - suf] == out_s[len(out_s) - 1 - suf]:
                    suf += 1
                self.assertEqual(pref + suf, len(out_s), "Delete-only compaction inserted non-source bytes!")

        # 3) Plain multiline delete-only compaction inserts 0 markers; single giant line skips without hard overflow
        plain_multi = "".join(f"line_{k:04d} payload text\n" for k in range(300))
        c_plain, f_plain = dp._compact_text_payload(plain_multi, 3000, 1000, 800, structured=False, delete_only=True)
        self.assertGreater(f_plain, 0)
        self.assertNotIn("compacted", c_plain)
        self.assertTrue(plain_multi.startswith(c_plain[:500]))
        self.assertTrue(plain_multi.endswith(c_plain[-500:]))

        giant_single_line = "X" * 5000
        c_skip, f_skip = dp._compact_text_payload(giant_single_line, 3000, 1000, 800, structured=False, delete_only=True, force_hard_overflow=False)
        self.assertEqual(f_skip, 0)
        self.assertEqual(c_skip, giant_single_line)

        # 4) String-aware trailing-comma repair does NOT mutate commas inside quoted strings!
        raw_tc = '{"command": "python3 -c \'x = [1, ]\'",}'
        repaired_dict, was_rep = dp.repair_tool_call_json(raw_tc)
        self.assertTrue(was_rep)
        self.assertEqual(repaired_dict, {"command": "python3 -c 'x = [1, ]'"})

    def test_135_sse_truncated_json_eof_rejected_and_valid_terminal_without_done_accepted(self):
        """T-SSE: Never return HTTP 200 tool_calls on truncated/unparseable JSON or premature EOF."""
        # 1) Unclosed bash tool-call JSON + malformed SSE frame + premature EOF -> MUST return 502 (never 200!)
        trunc_chunk = {
            "id": "chatcmpl-trunc",
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_trunc",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "pytest tests/test_foo.py'},
                    }],
                },
            }],
        }
        b_trunc = MockBackend(handler=lambda body, i: ("sse", [trunc_chunk, b"data: {malformed_frame_cut\n\n"]))
        p_trunc = RunningProxy(
            dp.DunnoProxyConfig(
                profile="5090",
                backend=b_trunc.url,
                engine_has_0079="1",
                proxy_minimal_mode=True,
                upstream_retry_once=False,
            )
        )
        try:
            msgs = [{"role": "system", "content": "SYS_SSE"}, {"role": "user", "content": "SSE EOF test"}]
            for i in range(22):
                msgs.append({"role": "tool", "tool_call_id": f"s{i}", "content": f"S{i}_" + ("Z" * 35000)})
            fp = dp.conversation_fingerprint(msgs, attempt_id="sse-eof")
            st, resp = p_trunc.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": msgs, "tools": [BASH_TOOL]},
                headers={"X-Dunno-Attempt-Id": "sse-eof"},
            )
            self.assertEqual(st, 502)
            self.assertEqual(resp["error"]["type"], "truncated_tool_call_stream")
            # Atomic commit guarantee: failed SSE truncation MUST NOT commit compaction watermarks!
            self.assertEqual(p_trunc.state.compaction_watermarks.get_levels(fp), (0, 0, 0))
        finally:
            p_trunc.close()
            b_trunc.close()

        # 2) Truncated JSON even WITH finish_reason="tool_calls" + [DONE] -> still rejected (502), retried cleanly!
        def _trunc_then_ok(body, i):
            if i == 0:
                bad_fin = {
                    "id": "chatcmpl-badfin",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_bad",
                                "type": "function",
                                "function": {"name": "bash", "arguments": '{"command": "unclosed'},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                }
                return ("sse", [bad_fin, "[DONE]"])
            # Second call: valid terminal finish_reason="tool_calls" WITHOUT [DONE] -> MUST succeed 200!
            good_no_done = {
                "id": "chatcmpl-good",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_ok",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "git status"}'},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            }
            return ("sse", [good_no_done])

        b_rec = MockBackend(handler=_trunc_then_ok)
        p_rec = RunningProxy(
            dp.DunnoProxyConfig(
                profile="5090",
                backend=b_rec.url,
                engine_has_0079="1",
                proxy_minimal_mode=True,
                upstream_retry_once=True,
            )
        )
        try:
            st, resp = p_rec.post_json(
                "/v1/chat/completions",
                {"model": "Inkling", "messages": [{"role": "user", "content": "check"}], "tools": [BASH_TOOL]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(b_rec.requests), 2)
            args = json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(args["command"], "git status")
        finally:
            p_rec.close()
            b_rec.close()

    def test_136_small_cap_guard_skips_chat_template_kwargs_none_and_enable_thinking_false(self):
        """P2 guard: chat_template_kwargs.reasoning_effort='none' or enable_thinking=False must NOT inject thinking_budget."""
        caps = dp.BackendCapabilities(model_profile="inkling2", supports_thinking_budget=True)
        cfg = dp.DunnoProxyConfig(profile="5090", backend="http://127.0.0.1:9", small_cap_think_guard=True)

        req_ctk_none = {"max_tokens": 256, "chat_template_kwargs": {"reasoning_effort": "none"}}
        self.assertIsNone(dp._apply_small_cap_think_guard(req_ctk_none, caps, cfg))
        self.assertNotIn("thinking_budget", req_ctk_none)

        req_ctk_off = {"max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False}}
        self.assertIsNone(dp._apply_small_cap_think_guard(req_ctk_off, caps, cfg))
        self.assertNotIn("thinking_budget", req_ctk_off)

        req_top_off = {"max_tokens": 256, "enable_thinking": False}
        self.assertIsNone(dp._apply_small_cap_think_guard(req_top_off, caps, cfg))
        self.assertNotIn("thinking_budget", req_top_off)

        # Control: chat_template_kwargs with reasoning_effort="medium" still triggers guard
        req_ctk_med = {"max_tokens": 256, "chat_template_kwargs": {"reasoning_effort": "medium"}}
        self.assertEqual(dp._apply_small_cap_think_guard(req_ctk_med, caps, cfg), 115)
        self.assertEqual(req_ctk_med["thinking_budget"], 115)

    def test_137_delete_only_compaction_preserves_returncode_only_json_without_corruption(self):
        """P2 compaction: delete_only=True on a returncode-only JSON dict (e.g. stdout key) must return untouched valid JSON."""
        raw = json.dumps({"returncode": 0, "stdout": "line\n" * 1200}, indent=2)
        out_s, freed = dp._compact_text_payload(raw, 3000, 1000, 800, structured=True, delete_only=True)
        self.assertEqual(freed, 0)
        self.assertEqual(out_s, raw)
        parsed = json.loads(out_s)
        self.assertEqual(parsed["returncode"], 0)

    def test_138_consensus_mode_n1_fast_path_preserves_caller_seed(self):
        """P2 consensus: opt-in PROXY_MINIMAL_MODE=0 N=1 fast paths preserve caller `seed`."""
        b = MockBackend(handler=lambda body, i: make_completion(content="The answer is 42."))
        p = RunningProxy(
            dp.DunnoProxyConfig(
                profile="5090",
                backend=b.url,
                engine_has_0079="1",
                proxy_minimal_mode=False,
                nontool_py_tool=False,
            )
        )
        try:
            st, resp = p.post_json(
                "/v1/chat/completions",
                {
                    "model": "Inkling",
                    "messages": [{"role": "user", "content": "What is 6 * 7?"}],
                    "seed": 314159,
                },
            )
            self.assertEqual(st, 200)
            self.assertGreaterEqual(len(b.requests), 1)
            self.assertEqual(b.requests[0]["body"].get("seed"), 314159)
        finally:
            p.close()
            b.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
