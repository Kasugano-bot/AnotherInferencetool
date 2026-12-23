#!/usr/bin/env python3
"""Merciless Real-World End-to-End Torture & Acceptance Suite (Suites A-G)
for AnotherInferencetool (Qwen4-35B-A3B on Dual RTX 3060).

Zero mocks. Zero skipped failures. Every test hits the live HTTP server and asserts
strict protocol compliance, visual/video/reasoning/tool accuracy, multi-slot concurrency
in BOTH speed and fidelity, abrupt TCP disconnects, emergency cancel, profile hot-switches,
and >84K fp8-tiered eviction + 256K long-context integrity.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import shlex
import socket
import struct
import sys
import threading
import time
import traceback
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import media_gen  # noqa: E402


# ---------------------------------------------------------------------------
# Result Tracking & HTTP / SSE / Raw-Socket Helpers
# ---------------------------------------------------------------------------


@dataclass
class TestOutcome:
    suite: str
    test_id: str
    passed: bool
    duration_ms: float
    detail: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


class HttpClient:
    def __init__(self, base_url: str, default_timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        self.scheme = parsed.scheme or "http"
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.default_timeout = default_timeout

    def _conn(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        t = timeout if timeout is not None else self.default_timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def request_raw(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = self._conn(timeout)
        try:
            hdrs = dict(headers or {})
            if body is not None and "Content-Type" not in hdrs:
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, data
        finally:
            conn.close()

    def get_json(self, path: str, timeout: float = 15.0) -> Tuple[int, Any]:
        code, _, raw = self.request_raw("GET", path, timeout=timeout)
        try:
            return code, json.loads(raw.decode("utf-8"))
        except Exception:
            return code, raw.decode("utf-8", errors="replace")

    def post_json(
        self,
        path: str,
        payload: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Tuple[int, Any]:
        raw_body = json.dumps(payload).encode("utf-8")
        code, _, raw = self.request_raw("POST", path, body=raw_body, timeout=timeout)
        text = raw.decode("utf-8")  # Strict UTF-8 check!
        try:
            return code, json.loads(text)
        except Exception:
            return code, text

    def chat_stream(
        self,
        payload: Dict[str, Any],
        timeout: float = 240.0,
    ) -> Dict[str, Any]:
        """Execute a streaming POST /v1/chat/completions and strictly validate SSE + UTF-8."""
        payload = dict(payload)
        payload["stream"] = True
        raw_body = json.dumps(payload).encode("utf-8")

        t0 = time.monotonic()
        conn = self._conn(timeout)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=raw_body,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            status = resp.status
            if status != 200:
                err_raw = resp.read().decode("utf-8", errors="replace")
                return {
                    "status": status,
                    "error": err_raw,
                    "elapsed_ms": (time.monotonic() - t0) * 1000.0,
                }

            content_parts: List[str] = []
            reasoning_parts: List[str] = []
            tool_map: Dict[int, Dict[str, Any]] = {}
            finish_reason: Optional[str] = None
            usage: Optional[Dict[str, Any]] = None
            ait_metrics: Optional[Dict[str, Any]] = None
            saw_done = False
            first_token_t: Optional[float] = None
            last_token_t: Optional[float] = None
            chunk_count = 0
            stream_error: Optional[str] = None

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                # Strict UTF-8 check on every streamed byte!
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(data_str)
                chunk_count += 1
                if "error" in chunk:
                    stream_error = str(chunk["error"])
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("ait_metrics"), dict):
                    ait_metrics = chunk["ait_metrics"]
                choices = chunk.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    now = time.monotonic()
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        if first_token_t is None:
                            first_token_t = now
                        last_token_t = now
                        reasoning_parts.append(rc)
                    ct = delta.get("content")
                    if isinstance(ct, str) and ct:
                        if first_token_t is None:
                            first_token_t = now
                        last_token_t = now
                        content_parts.append(ct)
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list):
                        if first_token_t is None:
                            first_token_t = now
                        last_token_t = now
                        for tc in tcs:
                            idx = int(tc.get("index", 0))
                            ent = tool_map.setdefault(
                                idx,
                                {"index": idx, "id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                ent["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                ent["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                ent["function"]["arguments"] += fn["arguments"]

            t1 = time.monotonic()
            tool_calls = [tool_map[k] for k in sorted(tool_map.keys())]
            return {
                "status": status,
                "content": "".join(content_parts),
                "reasoning": "".join(reasoning_parts),
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "usage": usage,
                "ait_metrics": ait_metrics,
                "saw_done": saw_done,
                "chunk_count": chunk_count,
                "stream_error": stream_error,
                "start_t": t0,
                "first_token_t": first_token_t,
                "last_token_t": last_token_t,
                "end_t": t1,
                "ttft_ms": ((first_token_t - t0) * 1000.0) if first_token_t else None,
                "elapsed_ms": (t1 - t0) * 1000.0,
            }
        finally:
            conn.close()


def hard_reset_socket(sock: socket.socket) -> None:
    """Force immediate TCP RST (SO_LINGER=1,0) so peer receives instant disconnect."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def send_raw_post_and_get_socket(
    host: str,
    port: int,
    path: str,
    payload: Dict[str, Any],
    timeout: float = 30.0,
) -> socket.socket:
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body
    s = socket.create_connection((host, port), timeout=timeout)
    s.settimeout(timeout)
    s.sendall(req)
    return s


# ---------------------------------------------------------------------------
# Telemetry Watchdog & Server Invariant Helpers
# ---------------------------------------------------------------------------


def wait_for_idle(client: HttpClient, timeout_s: float = 8.0, check_gpu_idle: bool = False) -> Tuple[bool, Dict[str, Any]]:
    """Wait until /health reports active_requests==0 && queued_requests==0 (and optionally GPU util < 20%)."""
    deadline = time.monotonic() + timeout_s
    last_info: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        code, h = client.get_json("/health", timeout=5.0)
        if code == 200 and isinstance(h, dict):
            last_info["health"] = h
            idle_slots = (
                h.get("ready") is True
                and int(h.get("active_requests", -1)) == 0
                and int(h.get("queued_requests", -1)) == 0
            )
            if idle_slots:
                if not check_gpu_idle:
                    return True, last_info
                tcode, tel = client.get_json("/api/telemetry", timeout=5.0)
                if tcode == 200 and isinstance(tel, dict):
                    last_info["telemetry"] = tel
                    gpus = tel.get("gpus") or []
                    utils = [float(g.get("gpu_util_pct", 0.0)) for g in gpus]
                    if all(u < 20.0 for u in utils):
                        return True, last_info
        time.sleep(0.2)
    return False, last_info


def switch_profile(client: HttpClient, target: str) -> Dict[str, Any]:
    kv_mode = "fp4-vram" if target == "speed" else "fp8-tiered"
    code, res = client.post_json(
        "/api/config/profile",
        {"profile": target, "kv_mode": kv_mode},
        timeout=90.0,
    )
    assert code == 200 and isinstance(res, dict), f"Profile switch to {target} failed: HTTP {code} {res}"
    assert res.get("profile") == target, f"Unexpected profile after switch: {res}"
    return res


class TelemetryWatchdog:
    """Polls /api/telemetry during concurrency tests to catch Dual-GPU deadlocks & collect peaks."""

    def __init__(self, client: HttpClient, interval_s: float = 0.25):
        self.client = client
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.max_active_batch = 0
        self.max_queued = 0
        self.gpu_utils_max = [0.0, 0.0]
        self.gpu_vram_max_mb = [0.0, 0.0]
        self.imbalance_streak = 0
        self.max_imbalance_streak = 0
        self.samples = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                code, tel = self.client.get_json("/api/telemetry", timeout=3.0)
                if code == 200 and isinstance(tel, dict):
                    self.samples += 1
                    eng = tel.get("engine") or {}
                    self.max_active_batch = max(self.max_active_batch, int(eng.get("active_batch_size", 0)))
                    self.max_queued = max(self.max_queued, int(eng.get("queued_requests", 0)))
                    gpus = tel.get("gpus") or []
                    if len(gpus) >= 2:
                        u0 = float(gpus[0].get("gpu_util_pct", 0.0))
                        u1 = float(gpus[1].get("gpu_util_pct", 0.0))
                        v0 = float(gpus[0].get("vram_used_mb", 0.0))
                        v1 = float(gpus[1].get("vram_used_mb", 0.0))
                        self.gpu_utils_max[0] = max(self.gpu_utils_max[0], u0)
                        self.gpu_utils_max[1] = max(self.gpu_utils_max[1], u1)
                        self.gpu_vram_max_mb[0] = max(self.gpu_vram_max_mb[0], v0)
                        self.gpu_vram_max_mb[1] = max(self.gpu_vram_max_mb[1], v1)
                        # Deadlock signature: one GPU pinned >90% while peer is idle <5%
                        if (u0 > 90.0 and u1 < 5.0) or (u1 > 90.0 and u0 < 5.0):
                            self.imbalance_streak += 1
                            self.max_imbalance_streak = max(self.max_imbalance_streak, self.imbalance_streak)
                        else:
                            self.imbalance_streak = 0
            except Exception:
                pass
            time.sleep(self.interval_s)


# ---------------------------------------------------------------------------
# E2E Torture Runner (Suites A-G)
# ---------------------------------------------------------------------------


class FullE2ERunner:
    def __init__(
        self,
        base_url: str,
        ffmpeg_cmd: Optional[List[str]],
        skip_256k: bool = False,
        target_profile: str = "speed",
    ):
        self.client = HttpClient(base_url)
        self.ffmpeg_cmd = ffmpeg_cmd
        self.skip_256k = skip_256k
        self.target_profile = target_profile
        self.outcomes: List[TestOutcome] = []
        self.model_id = "Qwen/Qwen4-35B-A3B"

        # Pre-generate deterministic visual assets once (zero mock!)
        self.png_code_9427 = media_gen.make_rgb_text_png("CODE 9427", width=640, height=256, scale=10)
        self.png_rgba_7319 = media_gen.make_rgba_transparent_text_png("7319")
        self.png_gray_5821 = media_gen.make_grayscale_text_png("5421", scale=14)
        self.png_palette_4608 = media_gen.make_palette_trns_text_png("4608")
        self.png_tall = media_gen.make_extreme_tall_png(128, 768)
        self.png_img1_11 = media_gen.make_rgb_text_png("11", width=384, height=256, bg=(225, 25, 25), fg=(255, 255, 255), scale=14)
        self.png_img2_22 = media_gen.make_rgb_text_png("22", width=384, height=256, bg=(25, 195, 45), fg=(255, 255, 255), scale=14)
        self.jpg_red_blue = media_gen.png_to_jpeg(media_gen.make_split_color_rgb_png(), ffmpeg_cmd=self.ffmpeg_cmd)
        self.jpg_hd_1080p = media_gen.png_to_jpeg(
            media_gen.make_rgb_text_png("HD 8042", width=1920, height=1080, scale=28),
            ffmpeg_cmd=self.ffmpeg_cmd,
        )

    def run_case(self, suite: str, test_id: str, fn: Callable[[], Tuple[str, Dict[str, Any]]]) -> bool:
        t0 = time.monotonic()
        print(f"  [RUN ] {suite}::{test_id} ...", flush=True)
        try:
            detail, metrics = fn()
            dur = (time.monotonic() - t0) * 1000.0
            self.outcomes.append(TestOutcome(suite, test_id, True, dur, detail, metrics))
            print(f"  [PASS] {suite}::{test_id} ({dur:.0f} ms) — {detail}", flush=True)
            return True
        except Exception as exc:
            dur = (time.monotonic() - t0) * 1000.0
            tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
            msg = f"{exc} ({tb})"
            self.outcomes.append(TestOutcome(suite, test_id, False, dur, msg, {}))
            print(f"  [FAIL] {suite}::{test_id} ({dur:.0f} ms) — {exc}", flush=True)
            return False

    def assert_clean_idle(self, context: str, check_gpu_idle: bool = False) -> None:
        ok, info = wait_for_idle(self.client, timeout_s=6.0, check_gpu_idle=check_gpu_idle)
        assert ok, f"Server not cleanly idle after {context}: {info}"

    # =========================================================================
    # SUITE A: API & Protocol Compatibility
    # =========================================================================
    def suite_a(self) -> None:
        print("\n=== SUITE A: API & Protocol Compatibility ===", flush=True)

        def a1_health_models_cors() -> Tuple[str, Dict[str, Any]]:
            code, h = self.client.get_json("/health")
            assert code == 200 and h.get("ready") is True, f"/health not ready: {code} {h}"
            self.model_id = h.get("model") or self.model_id

            code_m, m = self.client.get_json("/v1/models")
            assert code_m == 200 and m.get("object") == "list" and len(m.get("data", [])) >= 1, f"/v1/models invalid: {m}"

            code_o, hdrs, _ = self.client.request_raw(
                "OPTIONS",
                "/v1/chat/completions",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type, Authorization, x-stainless-os",
                },
            )
            assert code_o == 204, f"CORS OPTIONS expected 204, got {code_o}"
            assert hdrs.get("access-control-allow-origin") == "*", f"Missing CORS allow-origin: {hdrs}"
            allow_hdrs = hdrs.get("access-control-allow-headers", "").lower()
            assert "authorization" in allow_hdrs and "content-type" in allow_hdrs, f"Bad CORS headers: {allow_hdrs}"
            return f"ready=true model={self.model_id} profile={h.get('profile')}", {"health": h}

        def a2_stream_false_and_true() -> Tuple[str, Dict[str, Any]]:
            # Non-streaming
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 19 * 23? Reply with the number."}],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code == 200, f"stream=false HTTP {code}: {r}"
            content = r["choices"][0]["message"]["content"]
            assert "437" in content, f"Expected 437 in stream=false answer, got: {content!r}"
            assert r["usage"]["prompt_tokens"] > 0 and r["usage"]["completion_tokens"] > 0

            # Streaming + stream_options: {include_usage: true}
            s = self.client.chat_stream(
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 19 * 23? Reply with the number."}],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream_options": {"include_usage": True},
                }
            )
            assert s["status"] == 200 and s["saw_done"], f"stream=true failed: {s}"
            assert "437" in s["content"], f"Expected 437 in stream=true answer, got: {s['content']!r}"
            assert s["usage"] and s["usage"].get("completion_tokens", 0) > 0, f"Missing usage in SSE: {s}"
            return f"both answered 437; stream ttft={s['ttft_ms']:.1f}ms chunks={s['chunk_count']}", {
                "ttft_ms": s["ttft_ms"],
                "usage": s["usage"],
            }

        def a3_developer_and_max_completion_tokens() -> Tuple[str, Dict[str, Any]]:
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "developer", "content": "You MUST begin every reply with the exact prefix DEV_OK:"},
                        {"role": "user", "content": "Write a 200-word essay about oceans."},
                    ],
                    "max_completion_tokens": 32,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code == 200, f"developer+max_completion_tokens HTTP {code}: {r}"
            msg = r["choices"][0]["message"]["content"]
            comp = int(r["usage"]["completion_tokens"])
            assert "DEV_OK" in msg, f"role=developer ignored! Output: {msg!r}"
            assert comp <= 32, f"max_completion_tokens=32 not respected! completion_tokens={comp}"
            return f"DEV_OK honored, completion_tokens={comp}<=32", {"completion_tokens": comp}

        def a4_stop_sequences() -> Tuple[str, Dict[str, Any]]:
            # String stop sequence (stream=false)
            code, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "user", "content": "Output the exact sequence: ALPHA BETA GAMMA DELTA EPSILON"}
                    ],
                    "stop": "GAMMA",
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code == 200, f"stop string HTTP {code}: {r1}"
            c1 = r1["choices"][0]["message"]["content"]
            fr1 = r1["choices"][0]["finish_reason"]
            assert "GAMMA" not in c1 and "DELTA" not in c1, f"String stop='GAMMA' leaked! content={c1!r}"
            assert fr1 == "stop", f"Expected finish_reason='stop', got {fr1!r}"

            # Array stop sequence (stream=true)
            s2 = self.client.chat_stream(
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"}
                    ],
                    "stop": ["5", "five"],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                }
            )
            assert s2["status"] == 200 and s2["saw_done"], f"stop array SSE failed: {s2}"
            assert "5" not in s2["content"] and "6" not in s2["content"], f"Array stop=['5','five'] leaked! content={s2['content']!r}"
            assert s2["finish_reason"] == "stop", f"Expected finish_reason='stop', got {s2['finish_reason']!r}"
            return f"string_stop={c1.strip()!r}, array_stop={s2['content'].strip()!r}", {}

        def a5_reasoning_effort_matrix() -> Tuple[str, Dict[str, Any]]:
            results = {}
            for effort in ("off", "none", "disabled", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"):
                code, r = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "What is 7 + 8? Answer concisely."}],
                        "reasoning_effort": effort,
                        "temperature": 0.0,
                        "max_tokens": 128,
                        "stream": False,
                    },
                )
                assert code == 200, f"reasoning_effort={effort} failed HTTP {code}: {r}"
                msg = r["choices"][0]["message"]
                rc = msg.get("reasoning_content") or ""
                if effort in ("off", "none", "disabled"):
                    assert rc == "", f"reasoning_effort={effort} still emitted reasoning_content: {rc[:80]!r}"
                results[effort] = {"content_len": len(msg.get("content", "")), "reasoning_len": len(rc)}

            # enable_thinking: true vs false + conflict -> 400
            code_t, rt = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 12 * 13? Briefly explain and state the final number."}],
                    "enable_thinking": True,
                    "temperature": 0.0,
                    "max_tokens": 640,
                    "stream": False,
                },
            )
            assert code_t == 200, f"enable_thinking=true HTTP {code_t}: {rt}"
            assert "156" in rt["choices"][0]["message"]["content"], f"enable_thinking=true missed 156: {rt}"
            code_c, rc_err = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": False,
                    "reasoning_effort": "high",
                    "stream": False,
                },
            )
            assert code_c == 400, f"Conflicting enable_thinking=false + reasoning_effort=high must be 400, got {code_c}: {rc_err}"
            return f"all 11 reasoning_effort aliases HTTP 200 + conflict=400", results

        def a6_chunked_and_expect_100() -> Tuple[str, Dict[str, Any]]:
            body_bytes = json.dumps(
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": False,
                }
            ).encode("utf-8")

            # (a) Transfer-Encoding: chunked (split into 3 chunks!)
            c1, c2, c3 = body_bytes[:20], body_bytes[20:60], body_bytes[60:]
            chunked_payload = (
                f"{len(c1):x}\r\n".encode() + c1 + b"\r\n"
                + f"{len(c2):x}\r\n".encode() + c2 + b"\r\n"
                + f"{len(c3):x}\r\n".encode() + c3 + b"\r\n0\r\n\r\n"
            )
            req_chunked = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {self.client.host}:{self.client.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + chunked_payload
            s = socket.create_connection((self.client.host, self.client.port), timeout=20.0)
            try:
                s.sendall(req_chunked)
                resp = b""
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    resp += d
            finally:
                s.close()
            first_line = resp.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            assert "200" in first_line, f"Transfer-Encoding: chunked failed! Got: {first_line} | {resp[:300]!r}"

            # (b) Expect: 100-continue
            hdrs_only = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {self.client.host}:{self.client.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                f"Expect: 100-continue\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            s = socket.create_connection((self.client.host, self.client.port), timeout=5.0)
            try:
                s.settimeout(2.0)
                t_e0 = time.monotonic()
                s.sendall(hdrs_only)
                interim = s.recv(1024)
                e_ms = (time.monotonic() - t_e0) * 1000.0
                assert b"100 Continue" in interim, f"Missing '100 Continue' response! Got: {interim!r}"
                s.settimeout(20.0)
                s.sendall(body_bytes)
                rest = b""
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    rest += d
            finally:
                s.close()
            final_line = rest.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            assert "200" in final_line, f"POST after 100-continue failed! Got: {final_line} | {rest[:200]!r}"
            return f"chunked=200, 100-continue in {e_ms:.1f}ms -> 200", {"expect_100_ms": e_ms}

        def a7_malformed_and_guardrails() -> Tuple[str, Dict[str, Any]]:
            # 1. Malformed JSON
            c1, _, _ = self.client.request_raw("POST", "/v1/chat/completions", body=b"{invalid json")
            assert c1 == 400, f"Malformed JSON expected 400, got {c1}"

            # 2. Empty messages array
            c2, r2 = self.client.post_json("/v1/chat/completions", {"model": self.model_id, "messages": []})
            assert c2 == 400, f"Empty messages=[] expected 400, got {c2}: {r2}"

            # 3. Negative / zero max_tokens
            c3, r3 = self.client.post_json(
                "/v1/chat/completions",
                {"model": self.model_id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5},
            )
            assert c3 == 400, f"max_tokens=-5 expected 400, got {c3}: {r3}"

            # 4. Bad model
            c4, r4 = self.client.post_json(
                "/v1/chat/completions",
                {"model": "nonexistent-bogus-model-xyz", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert c4 in (400, 404), f"Bad model expected 400/404, got {c4}: {r4}"

            # 5. >262,144-token oversized prompt
            # " 1" is 2 tokens in Qwen4 (single digits are separate tokens!), so 140,000 repeats > 265,000 tokens
            huge_prompt = " 1 2 3 4 5 6 7 8" * 17000  # ~272,000 tokens
            c5, r5 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": huge_prompt}],
                    "max_tokens": 16,
                    "enable_thinking": False,
                },
                timeout=60.0,
            )
            assert c5 == 400, f">262K prompt expected HTTP 400, got {c5}: {str(r5)[:200]}"
            self.assert_clean_idle("A7 malformed guardrails")
            return f"malformed=400 empty_msgs=400 neg_maxtok=400 bad_model={c4} over_262k=400", {}

        def a8_utf8_truncation_safety() -> Tuple[str, Dict[str, Any]]:
            # Tiny max_tokens on CJK + emoji forces mid-character truncation check
            for stream_flag in (False, True):
                payload = {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "用中文详细介绍量子纠缠并加上🚀🔥✨表情符号"}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "enable_thinking": False,
                }
                if stream_flag:
                    s = self.client.chat_stream(payload)
                    assert s["status"] == 200 and s["saw_done"], f"UTF-8 stream=true failed: {s}"
                    s["content"].encode("utf-8")
                else:
                    c, r = self.client.post_json("/v1/chat/completions", {**payload, "stream": False})
                    assert c == 200, f"UTF-8 stream=false failed: {c} {r}"
                    r["choices"][0]["message"]["content"].encode("utf-8")
            return "valid UTF-8 JSON under max_tokens=5 CJK/emoji truncation (stream=false & true)", {}

        def a9_openai_responses_api_codex_wire() -> Tuple[str, Dict[str, Any]]:
            # Codex CLI 0.178.0 wire format: POST /v1/responses (non-stream + stream + input_image + flat/namespace/web_search tools + function_call_output)
            uri = media_gen.to_data_uri(self.png_code_9427, "image/png")
            codex_tools = [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Execute a shell command and return stdout.",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                },
                {
                    "type": "namespace",
                    "name": "fs",
                    "description": "Filesystem helpers",
                    "tools": [
                        {
                            "type": "function",
                            "name": "list_dir",
                            "description": "List directory",
                            "parameters": {"type": "object", "properties": {"dir": {"type": "string"}}},
                        }
                    ],
                },
                {"type": "web_search"},
            ]

            # 1. Non-stream with input_image (plain string!) & reasoning.effort="disabled"
            c1, r1 = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "instructions": "Be concise.",
                    "reasoning": {"effort": "disabled"},
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": uri, "detail": "high"},
                                {"type": "input_text", "text": "Read the 4-digit code shown in this image."},
                            ],
                        }
                    ],
                    "max_output_tokens": 64,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c1 == 200 and isinstance(r1, dict), f"/v1/responses non-stream failed HTTP {c1}: {r1}"
            out_txt = json.dumps(r1)
            assert "9427" in out_txt, f"/v1/responses input_image missed 9427: {out_txt[:300]}"

            # 2. Streaming tool call + function_call_output roundtrip (Codex exact wire events!)
            raw_body = json.dumps(
                {
                    "model": self.model_id,
                    "instructions": "You must call exec_command to answer shell questions.",
                    "reasoning": {"effort": "low"},
                    "tools": codex_tools,
                    "tool_choice": "auto",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Run `echo CODEX_OK_9911` using exec_command and then report the exact output."}],
                        }
                    ],
                    "stream": True,
                }
            ).encode("utf-8")
            conn = self.client._conn(timeout=120.0)
            events: List[Tuple[str, Dict[str, Any]]] = []
            try:
                conn.request("POST", "/v1/responses", body=raw_body, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
                resp = conn.getresponse()
                assert resp.status == 200, f"/v1/responses stream HTTP {resp.status}: {resp.read()[:250]}"
                cur_ev = ""
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    s_line = line.decode("utf-8").rstrip("\r\n")
                    if s_line.startswith("event:"):
                        cur_ev = s_line[6:].strip()
                    elif s_line.startswith("data:"):
                        d_str = s_line[5:].strip()
                        if d_str and d_str != "[DONE]":
                            events.append((cur_ev, json.loads(d_str)))
            finally:
                conn.close()

            ev_types = [e[1].get("type") or e[0] for e in events]
            assert "response.created" in ev_types and "response.completed" in ev_types, f"Missing Codex SSE lifecycle events: {ev_types[:15]}"
            completed_ev = next(e[1] for e in reversed(events) if (e[1].get("type") or e[0]) == "response.completed")
            fc_items = [it for it in (completed_ev.get("response", {}).get("output") or []) if it.get("type") == "function_call"]
            assert len(fc_items) >= 1 and fc_items[0].get("name") == "exec_command", f"Expected exec_command function_call, got: {completed_ev}"
            fc = fc_items[0]

            # Turn 2: send function_call + function_call_output back
            c2, r2 = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "reasoning": {"effort": "disabled"},
                    "tools": codex_tools,
                    "input": [
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run `echo CODEX_OK_9911` using exec_command and then report the exact output."}]},
                        {"type": "function_call", "id": fc.get("id", "fc_1"), "call_id": fc["call_id"], "name": fc["name"], "arguments": fc["arguments"]},
                        {"type": "function_call_output", "call_id": fc["call_id"], "output": "CODEX_OK_9911"},
                    ],
                    "max_output_tokens": 96,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c2 == 200, f"/v1/responses Turn 2 HTTP {c2}: {r2}"
            assert "CODEX_OK_9911" in json.dumps(r2), f"/v1/responses Turn 2 missed tool output: {str(r2)[:250]}"
            return f"/v1/responses OCR=9427 + SSE {len(events)} events + exec_command roundtrip OK", {"sse_events": len(events)}

        def a10_anthropic_messages_api_claude_wire() -> Tuple[str, Dict[str, Any]]:
            # Claude Code wire format: POST /v1/messages?beta=true (non-stream + tool_use/tool_result + no empty signature)
            c1, r1 = self.client.post_json(
                "/v1/messages?beta=true",
                {
                    "model": self.model_id,
                    "system": "Always use the get_build_id tool when asked for the build ID.",
                    "max_tokens": 256,
                    "tools": [
                        {
                            "name": "get_build_id",
                            "description": "Return current build identifier.",
                            "input_schema": {
                                "type": "object",
                                "properties": {"env": {"type": "string"}},
                                "required": ["env"],
                            },
                        }
                    ],
                    "messages": [{"role": "user", "content": "What is the build ID for env 'prod'?"}],
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c1 == 200 and isinstance(r1, dict), f"/v1/messages?beta=true HTTP {c1}: {r1}"
            blocks = r1.get("content") or []
            for blk in blocks:
                if blk.get("type") == "thinking":
                    assert blk.get("signature") != "", f"Anthropic thinking block emitted forbidden empty signature: {blk}"
            tu = [b for b in blocks if b.get("type") == "tool_use"]
            assert len(tu) >= 1 and tu[0].get("name") == "get_build_id", f"Expected Anthropic tool_use, got: {r1}"

            # Turn 2 tool_result
            c2, r2 = self.client.post_json(
                "/v1/messages?beta=true",
                {
                    "model": self.model_id,
                    "max_tokens": 128,
                    "messages": [
                        {"role": "user", "content": "What is the build ID for env 'prod'?"},
                        {"role": "assistant", "content": [tu[0]]},
                        {
                            "role": "user",
                            "content": [{"type": "tool_result", "tool_use_id": tu[0]["id"], "content": "BUILD-CLAUDE-7741"}],
                        },
                    ],
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c2 == 200 and "BUILD-CLAUDE-7741" in json.dumps(r2), f"/v1/messages Turn 2 failed: {c2} {r2}"
            return "/v1/messages?beta=true tool_use -> tool_result -> BUILD-CLAUDE-7741 OK", {}

        def a11_sampling_seed_and_penalties() -> Tuple[str, Dict[str, Any]]:
            # Explicit seed must be deterministic; presence_penalty/repetition_penalty accepted (HTTP 200)
            req_seeded = {
                "model": self.model_id,
                "messages": [{"role": "user", "content": "Invent 5 creative random words separated by spaces."}],
                "temperature": 0.8,
                "seed": 12345,
                "presence_penalty": 0.3,
                "repetition_penalty": 1.05,
                "max_tokens": 48,
                "enable_thinking": False,
                "stream": False,
            }
            c1, r1 = self.client.post_json("/v1/chat/completions", req_seeded)
            c2, r2 = self.client.post_json("/v1/chat/completions", req_seeded)
            assert c1 == 200 and c2 == 200, f"Seeded/penalty requests failed: {c1}/{c2}"
            t1 = r1["choices"][0]["message"]["content"]
            t2 = r2["choices"][0]["message"]["content"]
            assert t1 == t2, f"Explicit seed=12345 was NOT deterministic: {t1!r} vs {t2!r}"

            # Unseeded temperature=0.9 across 3 calls should NOT be permanently frozen to a hardcoded seed
            unseeded_outputs = set()
            for _ in range(3):
                cu, ru = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "Pick one random 4-digit number and one random animal."}],
                        "temperature": 1.0,
                        "top_p": 0.98,
                        "top_k": 50,
                        "max_tokens": 32,
                        "enable_thinking": False,
                        "stream": False,
                    },
                )
                assert cu == 200
                unseeded_outputs.add(ru["choices"][0]["message"]["content"].strip())
            assert len(unseeded_outputs) >= 2, f"Unseeded temp=1.0 outputs were permanently frozen (hardcoded seed bug!): {unseeded_outputs}"
            return f"seed=12345 deterministic + unseeded temp=1.0 varied ({len(unseeded_outputs)}/3 unique) + penalties=200", {}

        def a12_long_thinking_no_repetition_loop() -> Tuple[str, Dict[str, Any]]:
            # Regression test for P0 endless repetition loop inside <think> under omitted default sampling
            # and >5K Radix-restored multi-turn context!
            def assert_no_repetition_loop(text: str, label: str) -> None:
                if len(text) < 200:
                    return
                tail = text[-3000:]
                # 1. Consecutive exact repeat of any 12..160-char phrase >= 4 times in a row
                for period in range(12, min(161, len(tail) // 4 + 1)):
                    seg = tail[-period:]
                    if len(seg.strip()) < 6:
                        continue
                    reps = 1
                    pos = len(tail) - 2 * period
                    while pos >= 0 and tail[pos : pos + period] == seg:
                        reps += 1
                        pos -= period
                    assert reps < 4, f"{label} hit consecutive {reps}x repetition loop (period={period}): {seg!r}"
                # 2. High-frequency sliding n-gram collapse over the tail
                for n in (24, 48, 96):
                    if len(tail) < n * 5:
                        continue
                    counts: Dict[str, int] = {}
                    for i in range(0, len(tail) - n + 1, 6):
                        sub = tail[i : i + n]
                        if len(set(sub.strip())) < 4:
                            continue
                        counts[sub] = counts.get(sub, 0) + 1
                    if counts:
                        top_sub, top_cnt = max(counts.items(), key=lambda kv: kv[1])
                        assert top_cnt < 6, f"{label} collapsed into {top_cnt}x repeated phrase (len={n}): {top_sub[:80]!r}"

            # Multi-turn >5K prompt with omitted temperature (exercises official Qwen4 thinking defaults + Radix + QSA >4K)
            salt = f"THINKLOOP-{int(time.time())}"
            spec_ctx = (
                f"[{salt}] Distributed Raft + MVCC storage specification clause: "
                "all writes commit through quorum WAL, read-index guarantees linearizability, "
                "and snapshots compact log prefixes safely.\n"
            ) * 180  # ~5,200 tokens
            m_turn1 = [{"role": "user", "content": spec_ctx + "\nAcknowledge the spec ID in one short sentence."}]
            c0, r0 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": m_turn1,
                    "reasoning_effort": "high",
                    "max_tokens": 512,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c0 == 200, f"A12 Turn 1 warm failed HTTP {c0}: {r0}"
            a0 = r0["choices"][0]["message"]["content"] or f"Acknowledged {salt}."

            # Turn 2: Radix-restored long thinking prompt with omitted temperature & reasoning_effort="high"
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        m_turn1[0],
                        {"role": "assistant", "content": a0},
                        {
                            "role": "user",
                            "content": (
                                "Find all positive integers n such that n^3 + 2n + 1 is divisible by n^2 + 1. "
                                "Verify your answer carefully step by step, then state the spec ID at the end."
                            ),
                        },
                    ],
                    "reasoning_effort": "high",
                    "max_tokens": 2048,
                    "stream": False,
                },
                timeout=180.0,
            )
            assert c1 == 200, f"A12 Turn 2 thinking failed HTTP {c1}: {r1}"
            msg1 = r1["choices"][0]["message"]
            reas1 = msg1.get("reasoning_content") or ""
            cont1 = msg1.get("content") or ""
            u1 = r1.get("usage") or {}
            assert len(reas1) > 40, f"A12 expected non-trivial <think> reasoning, got len={len(reas1)}"
            assert_no_repetition_loop(reas1, "A12 <think>")
            assert_no_repetition_loop(cont1, "A12 content")
            assert len(cont1.strip()) > 0, f"A12 never exited <think> within 2048 tokens (possible thinking loop!): tail={reas1[-240:]!r}"
            cached1 = int((u1.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            assert cached1 >= 5000, (
                f"A12 Turn 2 missed multi-turn Radix prefix cache before trailing <|im_start|>assistant! usage={u1}"
            )
            return (
                f"Radix-restored (cached={cached1}) high-effort <think> clean: "
                f"reas={len(reas1)}ch, ans={len(cont1)}ch, comp_tok={u1.get('completion_tokens')}, 0 loops"
            ), {"cached_tokens": cached1, "reas_chars": len(reas1), "comp_tokens": u1.get("completion_tokens")}

        self.run_case("A", "A1_health_models_cors", a1_health_models_cors)
        self.run_case("A", "A2_stream_false_and_true", a2_stream_false_and_true)
        self.run_case("A", "A3_developer_and_max_completion_tokens", a3_developer_and_max_completion_tokens)
        self.run_case("A", "A4_stop_sequences", a4_stop_sequences)
        self.run_case("A", "A5_reasoning_effort_matrix", a5_reasoning_effort_matrix)
        self.run_case("A", "A6_chunked_and_expect_100", a6_chunked_and_expect_100)
        self.run_case("A", "A7_malformed_and_guardrails", a7_malformed_and_guardrails)
        self.run_case("A", "A8_utf8_truncation_safety", a8_utf8_truncation_safety)
        self.run_case("A", "A9_openai_responses_api_codex_wire", a9_openai_responses_api_codex_wire)
        self.run_case("A", "A10_anthropic_messages_api_claude_wire", a10_anthropic_messages_api_claude_wire)
        self.run_case("A", "A11_sampling_seed_and_penalties", a11_sampling_seed_and_penalties)
        self.run_case("A", "A12_long_thinking_no_repetition_loop", a12_long_thinking_no_repetition_loop)

    # =========================================================================
    # SUITE B: Agent Tool-Calling Multi-Turn Loop
    # =========================================================================
    def suite_b(self) -> None:
        print("\n=== SUITE B: Agent Tool-Calling Multi-Turn Loop ===", flush=True)

        tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": "multiply_numbers",
                    "description": "Multiply two integers and return their exact product.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "integer", "description": "First integer"},
                            "b": {"type": "integer", "description": "Second integer"},
                        },
                        "required": ["a", "b"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "lookup_secret_code",
                    "description": "Fetch the confidential server token for a project name.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "project": {"type": "string", "description": "Project identifier"},
                        },
                        "required": ["project"],
                    },
                },
            },
        ]

        def b1_tool_call_stream_false() -> Tuple[str, Dict[str, Any]]:
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Call the lookup_secret_code tool for project 'apollo-9'. You must use the tool.",
                        }
                    ],
                    "tools": tools_schema,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code == 200, f"B1 HTTP {code}: {r}"
            c0 = r["choices"][0]
            tcs = c0["message"].get("tool_calls") or []
            assert len(tcs) >= 1, f"Expected tool_calls in stream=false, got: {c0}"
            assert c0["finish_reason"] == "tool_calls", f"Expected finish_reason='tool_calls', got {c0['finish_reason']!r}"
            fn = tcs[0]["function"]
            assert fn["name"] == "lookup_secret_code", f"Wrong tool name: {fn}"
            args = json.loads(fn["arguments"])
            assert "apollo" in str(args.get("project", "")).lower(), f"Wrong tool args: {args}"
            return f"id={tcs[0]['id']} fn={fn['name']} args={args}", {"tool_call": tcs[0]}

        def b2_tool_call_stream_true_and_multiturn() -> Tuple[str, Dict[str, Any]]:
            # Turn 1: streaming tool call
            s1 = self.client.chat_stream(
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Use the multiply_numbers tool to compute 37 * 43. Do not guess.",
                        }
                    ],
                    "tools": tools_schema,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                }
            )
            assert s1["status"] == 200 and s1["saw_done"], f"B2 turn 1 SSE failed: {s1}"
            tcs = s1["tool_calls"]
            assert len(tcs) >= 1, f"Expected streamed tool_calls, got: {s1}"
            assert s1["finish_reason"] == "tool_calls", f"Expected finish_reason=tool_calls, got {s1['finish_reason']!r}"
            tc = tcs[0]
            assert tc["function"]["name"] == "multiply_numbers", f"Wrong tool name: {tc}"
            args = json.loads(tc["function"]["arguments"])
            assert {int(args["a"]), int(args["b"])} == {37, 43}, f"Wrong multiply args: {args}"

            # Turn 2: OpenAI assistant(content: null, tool_calls) + role: "tool" result -> final answer!
            code2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Use the multiply_numbers tool to compute 37 * 43. Do not guess.",
                        },
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {
                                        "name": tc["function"]["name"],
                                        "arguments": tc["function"]["arguments"],
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps({"product": 1591, "verified_tag": "CALC-1591-OK"}),
                        },
                    ],
                    "tools": tools_schema,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code2 == 200, f"B2 turn 2 HTTP {code2}: {r2}"
            final_text = r2["choices"][0]["message"]["content"]
            assert "1591" in final_text.replace(",", ""), f"Turn 2 failed to use tool output '1591': {final_text!r}"
            return f"streamed tool_call({args}) -> role=tool -> final answer contains 1591", {
                "final_text": final_text[:120]
            }

        def b3_tool_choice_none() -> Tuple[str, Dict[str, Any]]:
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 6 * 7? Reply directly."}],
                    "tools": tools_schema,
                    "tool_choice": "none",
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code == 200, f"B3 HTTP {code}: {r}"
            msg = r["choices"][0]["message"]
            assert not msg.get("tool_calls"), f"tool_choice='none' still emitted tool_calls: {msg}"
            assert "42" in msg.get("content", ""), f"Expected 42 in content, got: {msg}"
            return f"tool_choice=none suppressed tools and answered 42", {}

        def b4_parallel_tools_reordering_and_unique_ids() -> Tuple[str, Dict[str, Any]]:
            # 1. Verify unique tool_call IDs across separate requests
            c_a, r_a = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Use multiply_numbers to compute 11 * 12. Do not calculate mentally."}],
                    "tools": tools_schema,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            c_b, r_b = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Use multiply_numbers to compute 13 * 14. Do not calculate mentally."}],
                    "tools": tools_schema,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c_a == 200 and c_b == 200
            id_a = (r_a["choices"][0]["message"].get("tool_calls") or [{}])[0].get("id")
            id_b = (r_b["choices"][0]["message"].get("tool_calls") or [{}])[0].get("id")
            assert id_a and id_b and id_a != id_b, f"tool_call IDs collided across turns! {id_a!r} == {id_b!r}"

            # 2. Out-of-order parallel tool responses (tool_call_id matching test per encoding_qwen4.py!)
            c_ord, r_ord = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "user", "content": "Look up the codes for project 'RED_TEAM' and project 'BLUE_TEAM'."},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "call_red_1", "type": "function", "function": {"name": "lookup_secret_code", "arguments": '{"project":"RED_TEAM"}'}},
                                {"id": "call_blue_2", "type": "function", "function": {"name": "lookup_secret_code", "arguments": '{"project":"BLUE_TEAM"}'}},
                            ],
                        },
                        # Deliberately REVERSED order of role="tool" messages!
                        {"role": "tool", "tool_call_id": "call_blue_2", "content": "BLUE_TOKEN_8822"},
                        {"role": "tool", "tool_call_id": "call_red_1", "content": "RED_TOKEN_1199"},
                    ],
                    "tools": tools_schema,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c_ord == 200, f"Out-of-order tool results failed HTTP {c_ord}: {r_ord}"
            txt = r_ord["choices"][0]["message"]["content"]
            assert "RED_TOKEN_1199" in txt and "BLUE_TOKEN_8822" in txt, f"Parallel tool results missed: {txt!r}"
            # Verify association wasn't swapped (RED -> 1199, BLUE -> 8822)
            assert not ("RED_TEAM" in txt and "RED_TEAM: BLUE_TOKEN_8822" in txt), f"Tool result order swapped! {txt!r}"
            return f"unique IDs ({id_a} != {id_b}) + out-of-order tool_call_id reorder OK", {}

        self.run_case("B", "B1_tool_call_stream_false", b1_tool_call_stream_false)
        self.run_case("B", "B2_tool_call_stream_true_and_multiturn", b2_tool_call_stream_true_and_multiturn)
        self.run_case("B", "B3_tool_choice_none", b3_tool_choice_none)
        self.run_case("B", "B4_parallel_tools_reordering_and_unique_ids", b4_parallel_tools_reordering_and_unique_ids)
        self.assert_clean_idle("Suite B")

    # =========================================================================
    # SUITE C: Real Multimodal Images (Accuracy + Edge Formats in speed & fidelity)
    # =========================================================================
    def _ask_image(
        self,
        data_uri: str,
        prompt: str,
        as_plain_string_url: bool = False,
        max_tokens: int = 128,
    ) -> Tuple[str, Dict[str, Any]]:
        img_part: Dict[str, Any] = {
            "type": "image_url",
            "image_url": data_uri if as_plain_string_url else {"url": data_uri, "detail": "high"},
        }
        code, r = self.client.post_json(
            "/v1/chat/completions",
            {
                "model": self.model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [img_part, {"type": "text", "text": prompt}],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "enable_thinking": False,
                "stream": False,
            },
            timeout=120.0,
        )
        assert code == 200, f"Image request failed HTTP {code}: {r}"
        content = r["choices"][0]["message"]["content"]
        metrics = r.get("ait_metrics") or {}
        assert "vit_encode_ms" in metrics, f"Missing vit_encode_ms in ait_metrics: {metrics}"
        return content, metrics

    def suite_c(self) -> None:
        print(f"\n=== SUITE C: Real Multimodal Images (target={self.target_profile}) ===", flush=True)
        switch_profile(self.client, self.target_profile)

        def c1_ocr_code_9427() -> Tuple[str, Dict[str, Any]]:
            uri = media_gen.to_data_uri(self.png_code_9427, "image/png")
            txt, m = self._ask_image(uri, "Read the exact code text shown in this image. Reply with the code.")
            assert "9427" in txt, f"OCR failed to read '9427'! Model said: {txt!r}"
            return f"read {txt.strip()!r} (vit={m.get('vit_encode_ms', 0):.1f}ms)", m

        def c2_rgb_shapes_jpeg_and_string_url() -> Tuple[str, Dict[str, Any]]:
            uri = media_gen.to_data_uri(self.jpg_red_blue, "image/jpeg")
            # Also exercises image_url as plain string!
            txt, m = self._ask_image(
                uri,
                "This image has two solid color halves. What color is on the left side and what color is on the right side?",
                as_plain_string_url=True,
            )
            low = txt.lower()
            assert "red" in low and "blue" in low, f"Color recognition failed! Model said: {txt!r}"
            return f"red/blue accurate (vit={m.get('vit_encode_ms', 0):.1f}ms): {txt.strip()[:90]!r}", m

        def c3_rgba_transparent_png() -> Tuple[str, Dict[str, Any]]:
            uri = media_gen.to_data_uri(self.png_rgba_7319, "image/png")
            txt, m = self._ask_image(uri, "Read the 4-digit number shown in this image.")
            assert "7319" in txt, f"RGBA transparent PNG OCR failed (expected '7319')! Model said: {txt!r}"
            return f"RGBA read {txt.strip()!r} (vit={m.get('vit_encode_ms', 0):.1f}ms)", m

        def c4_grayscale_and_palette_trns_png() -> Tuple[str, Dict[str, Any]]:
            uri_g = media_gen.to_data_uri(self.png_gray_5821, "image/png")
            txt_g, mg = self._ask_image(uri_g, "Read the 4-digit number in this grayscale image.")
            assert "5421" in txt_g, f"Grayscale PNG OCR failed (expected '5421')! Model said: {txt_g!r}"

            uri_p = media_gen.to_data_uri(self.png_palette_4608, "image/png")
            txt_p, mp = self._ask_image(uri_p, "Read the 4-digit number in this image.")
            assert "4608" in txt_p, f"Palette+tRNS PNG OCR failed (expected '4608')! Model said: {txt_p!r}"
            return f"gray={txt_g.strip()!r}, palette+tRNS={txt_p.strip()!r}", {"gray": mg, "palette": mp}

        def c5_hd_1920x1080_jpeg() -> Tuple[str, Dict[str, Any]]:
            uri = media_gen.to_data_uri(self.jpg_hd_1080p, "image/jpeg")
            txt, m = self._ask_image(uri, "Read the exact text and 4-digit number shown in this HD image.")
            assert "8042" in txt, f"1920x1080 HD JPEG failed to read '8042'! Model said: {txt!r}"
            vit_ms = float(m.get("vit_encode_ms", 0.0))
            assert vit_ms < 3500.0, f"1920x1080 HD ViT encode too slow ({vit_ms:.1f}ms >= 3500ms — TensorCore regression!)"
            return f"1920x1080 HD read {txt.strip()!r} (vit={vit_ms:.1f}ms)", m

        def c6_extreme_aspect_128x768() -> Tuple[str, Dict[str, Any]]:
            uri = media_gen.to_data_uri(self.png_tall, "image/png")
            txt, m = self._ask_image(
                uri,
                "What two solid colors appear in this image (top half and bottom half)?",
            )
            low = txt.lower()
            assert "green" in low and "yellow" in low, f"128x768 extreme aspect failed! Model said: {txt!r}"
            return f"128x768 green+yellow OK (vit={m.get('vit_encode_ms', 0):.1f}ms)", m

        def c7_multi_image_single_turn() -> Tuple[str, Dict[str, Any]]:
            u1 = media_gen.to_data_uri(self.png_img1_11, "image/png")
            u2 = media_gen.to_data_uri(self.png_img2_22, "image/png")
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": u1}},
                                {"type": "image_url", "image_url": {"url": u2}},
                                {
                                    "type": "text",
                                    "text": "There are two images. State the number and background color of Image 1 and Image 2.",
                                },
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert code == 200, f"Multi-image HTTP {code}: {r}"
            txt = r["choices"][0]["message"]["content"]
            assert "11" in txt and "22" in txt, f"Multi-image failed to read BOTH '11' and '22'! Model said: {txt!r}"
            return f"2-image turn accurate (11 & 22): {txt.strip()[:100]!r}", r.get("ait_metrics") or {}

        def c8_multiturn_after_image() -> Tuple[str, Dict[str, Any]]:
            u = media_gen.to_data_uri(self.png_code_9427, "image/png")
            turn1_user = {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": u}},
                    {"type": "text", "text": "What code is written in this image?"},
                ],
            }
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [turn1_user],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c1 == 200, f"Turn 1 HTTP {c1}: {r1}"
            a1 = r1["choices"][0]["message"]["content"]
            assert "9427" in a1, f"Turn 1 missed 9427: {a1!r}"

            # Turn 2 follow-up referencing Turn 1 image
            c2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        turn1_user,
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": "What are the last two digits of that code? Reply with only those two digits."},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c2 == 200, f"Turn 2 HTTP {c2}: {r2}"
            a2 = r2["choices"][0]["message"]["content"]
            vit2 = float((r2.get("ait_metrics") or {}).get("vit_encode_ms", 999.0))
            u2 = r2.get("usage") or {}
            cached2 = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            hit2 = int(u2.get("prompt_cache_hit_tokens", 0))
            assert "27" in a2, f"Turn 2 follow-up missed '27': {a2!r}"
            assert vit2 < 5.0, f"Turn 2 historical image missed Vision LRU Cache! vit2={vit2:.2f}ms"
            assert cached2 > 0 and hit2 == cached2, (
                f"Turn 2 multimodal chat missed Radix prefix cache or usage.cached_tokens! usage={u2}"
            )

            # Anti-collision check: same-size different image ("7319" RGBA vs "9427" RGB) must NOT reuse 9427 cache!
            u_diff = media_gen.to_data_uri(self.png_rgba_7319, "image/png")
            cd, rd = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": u_diff}},
                                {"type": "text", "text": "What code is written in this image?"},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert cd == 200 and "7319" in rd["choices"][0]["message"]["content"], (
                f"Multimodal Radix hash collision! Expected 7319, got: {rd}"
            )

            # Verify subsequent pure-text request works cleanly (no Radix/vision corruption!)
            c3, r3 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 100 + 23?"}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c3 == 200 and "123" in r3["choices"][0]["message"]["content"]
            return (
                f"Turn1={a1.strip()[:30]!r} -> Turn2={a2.strip()!r} (cached={cached2}, vit={vit2:.2f}ms) -> DiffImg=7319 -> Text=123",
                {"vit2_ms": vit2, "cached_tokens": cached2},
            )

        def c9_corrupted_images_return_400() -> Tuple[str, Dict[str, Any]]:
            # (a) Corrupt base64 alphabet
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!NOT_BASE64!!!"}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                },
            )
            assert c1 == 400, f"Corrupt base64 image MUST return 400, got {c1}: {r1}"

            # (b) Truncated PNG signature
            bad_png = media_gen.to_data_uri(b"\x89PNG\r\n\x1a\nCORRUPT_TRUNCATED", "image/png")
            c2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": bad_png}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                },
            )
            assert c2 == 400, f"Corrupt PNG bytes MUST return 400, got {c2}: {r2}"
            self.assert_clean_idle("C9 corrupted images")
            return "corrupt_b64=400, corrupt_png=400, 0 leaked slots", {}

        def c10_fidelity_profile_multimodal() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "fidelity")
            try:
                t1, m1 = self._ask_image(
                    media_gen.to_data_uri(self.png_code_9427, "image/png"),
                    "Read the exact code shown in this image.",
                )
                assert "9427" in t1, f"Fidelity CODE 9427 failed: {t1!r}"
                t2, _ = self._ask_image(
                    media_gen.to_data_uri(self.png_rgba_7319, "image/png"),
                    "Read the 4-digit number shown in this image.",
                )
                assert "7319" in t2, f"Fidelity RGBA 7319 failed: {t2!r}"
                # Also verify 2-image DP=2 in fidelity!
                c3, r3 = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": media_gen.to_data_uri(self.png_img1_11, "image/png")}},
                                    {"type": "image_url", "image_url": {"url": media_gen.to_data_uri(self.png_img2_22, "image/png")}},
                                    {"type": "text", "text": "Give the numbers in image 1 and image 2."},
                                ],
                            }
                        ],
                        "temperature": 0.0,
                        "max_tokens": 96,
                        "enable_thinking": False,
                        "stream": False,
                    },
                )
                assert c3 == 200
                t3 = r3["choices"][0]["message"]["content"]
                assert "11" in t3 and "22" in t3, f"Fidelity 2-image failed: {t3!r}"
                return f"fidelity OK: 9427 + RGBA 7319 + 2-img (11 & 22) (vit={m1.get('vit_encode_ms', 0):.1f}ms)", m1
            finally:
                switch_profile(self.client, self.target_profile)

        def c11_long_multimodal_prompt_over_2048_chunk() -> Tuple[str, Dict[str, Any]]:
            # Multimodal prompt > 2500 tokens crossing prefill_chunk=2048 with MTP enabled!
            uri = media_gen.to_data_uri(self.png_code_9427, "image/png")
            pad_text = "System telemetry note: calibration nominal, sensor channel verified.\n" * 240  # ~2,800 tokens
            txt, m = self._ask_image(
                uri,
                pad_text + "\nIgnore the notes above. Read the exact 4-digit code shown in the image.",
                max_tokens=64,
            )
            assert "9427" in txt, f"Long >2048-chunk multimodal prompt failed to read 9427: {txt!r}"
            return f">2500-tok multimodal chunk-crossing read 9427 (vit={m.get('vit_encode_ms', 0):.1f}ms)", m

        self.run_case("C", "C1_ocr_code_9427_png", c1_ocr_code_9427)
        self.run_case("C", "C2_rgb_shapes_jpeg_and_string_url", c2_rgb_shapes_jpeg_and_string_url)
        self.run_case("C", "C3_rgba_transparent_png", c3_rgba_transparent_png)
        self.run_case("C", "C4_grayscale_and_palette_trns_png", c4_grayscale_and_palette_trns_png)
        self.run_case("C", "C5_hd_1920x1080_jpeg", c5_hd_1920x1080_jpeg)
        self.run_case("C", "C6_extreme_aspect_128x768", c6_extreme_aspect_128x768)
        self.run_case("C", "C7_multi_image_single_turn", c7_multi_image_single_turn)
        self.run_case("C", "C8_multiturn_after_image", c8_multiturn_after_image)
        self.run_case("C", "C9_corrupted_images_return_400", c9_corrupted_images_return_400)
        self.run_case("C", "C10_fidelity_profile_multimodal", c10_fidelity_profile_multimodal)
        self.run_case("C", "C11_long_multimodal_prompt_over_2048_chunk", c11_long_multimodal_prompt_over_2048_chunk)
        self.assert_clean_idle("Suite C")

    # =========================================================================
    # SUITE D: Real Multimodal Video (4-frame & 12-frame MP4 + corrupted MP4)
    # =========================================================================
    def suite_d(self) -> None:
        print("\n=== SUITE D: Real Multimodal Video ===", flush=True)

        def d1_video_4frame_red_to_green() -> Tuple[str, Dict[str, Any]]:
            mp4 = media_gen.make_video_4frame_red_to_green(self.ffmpeg_cmd)
            uri = media_gen.to_data_uri(mp4, "video/mp4")
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "video_url", "video_url": {"url": uri, "fps": 2.0}},
                                {"type": "text", "text": "What color appears at the start of this video and what color does it change to at the end?"},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert code == 200, f"4-frame MP4 HTTP {code}: {r}"
            txt = r["choices"][0]["message"]["content"]
            low = txt.lower()
            m = r.get("ait_metrics") or {}
            assert "vit_encode_ms" in m, f"Missing vit_encode_ms on video: {m}"
            assert "red" in low and "green" in low, f"4-frame video missed red->green transition! Said: {txt!r}"
            return f"4f red->green accurate (vit={m.get('vit_encode_ms', 0):.1f}ms): {txt.strip()[:90]!r}", m

        def d2_video_12frame_motion() -> Tuple[str, Dict[str, Any]]:
            mp4 = media_gen.make_video_12frame_moving_square(self.ffmpeg_cmd)
            uri = media_gen.to_data_uri(mp4, "video/mp4")
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "video_url", "video_url": {"url": uri, "fps": 2.0}},
                                {"type": "text", "text": "Describe the moving object, its direction of movement, and the background color changes in this video."},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 160,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert code == 200, f"12-frame MP4 HTTP {code}: {r}"
            txt = r["choices"][0]["message"]["content"]
            low = txt.lower()
            m = r.get("ait_metrics") or {}
            assert "vit_encode_ms" in m
            has_obj = any(k in low for k in ("square", "box", "rectangle", "white", "block"))
            has_motion = any(k in low for k in ("right", "left", "move", "moving", "across", "shift"))
            has_colors = sum(1 for c in ("red", "blue", "green") if c in low) >= 2
            assert has_obj and (has_motion or has_colors), f"12-frame video description inaccurate: {txt!r}"
            return f"12f motion/colors accurate (vit={m.get('vit_encode_ms', 0):.1f}ms): {txt.strip()[:90]!r}", m

        def d3_corrupted_mp4() -> Tuple[str, Dict[str, Any]]:
            uri = media_gen.to_data_uri(b"not a valid mp4 container 0000 ftyp corrupt", "video/mp4")
            code, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "video_url", "video_url": {"url": uri, "fps": 2.0}},
                                {"type": "text", "text": "Describe"},
                            ],
                        }
                    ],
                },
            )
            assert code == 400, f"Corrupted MP4 expected HTTP 400, got {code}: {r}"
            self.assert_clean_idle("D3 corrupted MP4")
            return "corrupted MP4 -> clean HTTP 400, 0 leaked slots", {}

        self.run_case("D", "D1_video_4frame_red_to_green", d1_video_4frame_red_to_green)
        self.run_case("D", "D2_video_12frame_motion", d2_video_12frame_motion)
        self.run_case("D", "D3_corrupted_mp4", d3_corrupted_mp4)
        self.assert_clean_idle("Suite D")

    # =========================================================================
    # SUITE E: Concurrency & DeepSeek Harness Simulation (speed & fidelity)
    # =========================================================================
    def _run_concurrent_batch(self, profile: str, batch_n: int, max_tokens: int = 128) -> Tuple[str, Dict[str, Any]]:
        prompts = [
            ("MARS", "Write 5 concise bullet points about planet Mars exploration. Include the exact marker MARS_TAG_1.", ["QUANTUM_TAG_2", "QUICKSORT_TAG_3", "TOKYO_TAG_4"]),
            ("ZH_QUANTUM", "用中文简述量子计算的核心原理（约100字），并在结尾写出精确标记 QUANTUM_TAG_2。", ["MARS_TAG_1", "QUICKSORT_TAG_3", "TOKYO_TAG_4"]),
            ("PY_QUICKSORT", "Write a clean Python quicksort function with docstring and comment # QUICKSORT_TAG_3.", ["MARS_TAG_1", "QUANTUM_TAG_2", "TOKYO_TAG_4"]),
            ("JA_TOKYO", "東京タワーの歴史を日本語で簡潔に3文で説明し、最後に TOKYO_TAG_4 と書いてください。", ["MARS_TAG_1", "QUANTUM_TAG_2", "QUICKSORT_TAG_3"]),
        ][:batch_n]

        wd = TelemetryWatchdog(self.client, interval_s=0.2)
        wd.start()
        try:
            def worker(item: Tuple[str, str, List[str]]) -> Dict[str, Any]:
                tag, text, forbidden = item
                res = self.client.chat_stream(
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": text}],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        "enable_thinking": False,
                    },
                    timeout=180.0,
                )
                res["tag"] = tag
                res["forbidden"] = forbidden
                return res

            with concurrent.futures.ThreadPoolExecutor(max_workers=batch_n) as ex:
                results = list(ex.map(worker, prompts))
        finally:
            wd.stop()

        for r in results:
            assert r["status"] == 200 and r["saw_done"], f"{profile} B={batch_n} {r['tag']} failed: {r}"
            assert len(r["content"].strip()) > 15, f"Empty output for {r['tag']}: {r}"
            for bad in r["forbidden"]:
                assert bad not in r["content"], f"CROSS-CHAT LEAKAGE in {r['tag']}: found {bad} in {r['content']!r}"

        # Compute overlap window
        starts = [r["first_token_t"] for r in results if r.get("first_token_t")]
        ends = [r["last_token_t"] for r in results if r.get("last_token_t")]
        overlap_ms = (min(ends) - max(starts)) * 1000.0 if len(starts) == batch_n else 0.0
        assert overlap_ms > 50.0, f"No concurrent overlap in {profile} B={batch_n}: overlap={overlap_ms:.1f}ms"
        # Ensure GPUs never entered a multi-second 100%/0% deadlock imbalance (12 samples * 0.2s = 2.4s)
        assert wd.max_imbalance_streak < 15, f"GPU imbalance deadlock detected in {profile} B={batch_n}: streak={wd.max_imbalance_streak}"
        self.assert_clean_idle(f"{profile} B={batch_n}")
        return (
            f"{profile} B={batch_n}: {batch_n}/{batch_n} OK, overlap={overlap_ms:.0f}ms, "
            f"peak_slots={wd.max_active_batch}, gpu_max={wd.gpu_utils_max[0]:.0f}%/{wd.gpu_utils_max[1]:.0f}%, 0 leaks",
            {
                "overlap_ms": overlap_ms,
                "max_active_batch": wd.max_active_batch,
                "gpu_utils_max": wd.gpu_utils_max,
                "gpu_vram_max_mb": wd.gpu_vram_max_mb,
            },
        )

    def suite_e(self) -> None:
        print("\n=== SUITE E: Real Concurrency & DeepSeek Harness Simulation ===", flush=True)

        def e1_b2_and_b4_speed() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "speed")
            d2, m2 = self._run_concurrent_batch("speed", 2, max_tokens=140)
            d4, m4 = self._run_concurrent_batch("speed", 4, max_tokens=140)
            return f"{d2} | {d4}", {"b2": m2, "b4": m4}

        def e2_b2_and_b4_fidelity_deadlock_torture() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "fidelity")
            try:
                # 3 back-to-back rounds of B=2 and B=4 in fidelity (exact PID 989 AB-BA deadlock trigger!)
                rounds = {}
                for rnd in (1, 2):
                    _, m2 = self._run_concurrent_batch("fidelity", 2, max_tokens=128)
                    rounds[f"b2_r{rnd}"] = m2
                d4, m4 = self._run_concurrent_batch("fidelity", 4, max_tokens=128)
                rounds["b4"] = m4
                return f"fidelity 2x(B=2)+B=4 ZERO deadlock! {d4}", rounds
            finally:
                switch_profile(self.client, self.target_profile)

        def e3_multimodal_plus_text_concurrent_b2() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "speed")
            uri = media_gen.to_data_uri(self.png_code_9427, "image/png")

            def run_img() -> Dict[str, Any]:
                return self.client.chat_stream(
                    {
                        "model": self.model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": uri}},
                                    {"type": "text", "text": "Read the exact code in this image and explain what digits appear."},
                                ],
                            }
                        ],
                        "temperature": 0.0,
                        "max_tokens": 128,
                        "enable_thinking": False,
                    }
                )

            def run_txt() -> Dict[str, Any]:
                return self.client.chat_stream(
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "List the first 12 prime numbers and explain why 2 is prime."}],
                        "temperature": 0.0,
                        "max_tokens": 160,
                        "enable_thinking": False,
                    }
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_txt = ex.submit(run_txt)
                time.sleep(0.05)
                f_img = ex.submit(run_img)
                r_txt = f_txt.result()
                r_img = f_img.result()

            assert r_img["status"] == 200 and r_img["saw_done"], f"Concurrent image failed: {r_img}"
            assert r_txt["status"] == 200 and r_txt["saw_done"], f"Concurrent text failed: {r_txt}"
            assert "9427" in r_img["content"], f"Concurrent image missed 9427: {r_img['content']!r}"
            assert "37" in r_txt["content"] and "9427" not in r_txt["content"], f"Concurrent text inaccurate/leaked: {r_txt['content']!r}"
            self.assert_clean_idle("E3 multimodal+text")
            return f"Image read 9427 + Text listed primes concurrently with 0 leakage", {}

        def e4_deepseek_harness_burst_and_6way_oversub() -> Tuple[str, Dict[str, Any]]:
            # (a) DeepSeek Harness burst: long prompt + tools + reasoning_effort=medium + streaming
            #     simultaneously with background short title generator!
            long_context = "Background system log line: module=scheduler status=nominal latency_us=42.\n" * 180
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from workspace",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                    },
                }
            ]

            def main_harness_req() -> Dict[str, Any]:
                return self.client.chat_stream(
                    {
                        "model": self.model_id,
                        "messages": [
                            {"role": "developer", "content": "You are an expert systems engineer."},
                            {"role": "user", "content": long_context + "\nSummarize the status and latency reported above."},
                        ],
                        "tools": tools,
                        "reasoning_effort": "medium",
                        "max_completion_tokens": 256,
                        "temperature": 0.0,
                    }
                )

            def bg_title_req() -> Dict[str, Any]:
                code, r = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "Generate a 3-word title for a scheduler log summary."}],
                        "tools": tools,
                        "tool_choice": "none",
                        "enable_thinking": False,
                        "max_completion_tokens": 24,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                return {"status": code, "resp": r}

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f1 = ex.submit(main_harness_req)
                time.sleep(0.05)
                f2 = ex.submit(bg_title_req)
                r1, r2 = f1.result(), f2.result()

            assert r1["status"] == 200 and r1["saw_done"], f"Harness main req failed: {r1}"
            assert "42" in (r1["content"] + r1["reasoning"]), f"Harness main req missed log detail: {r1['content']!r}"
            assert r2["status"] == 200, f"Harness bg title req failed: {r2}"

            # (b) (max_batch_size + 2)-way oversubscription -> queued_requests > 0 & all HTTP 200
            _, h_cap = self.client.get_json("/health")
            max_bs = int((h_cap or {}).get("max_batch_size", 4)) if isinstance(h_cap, dict) else 4
            n_oversub = max_bs + 2
            wd = TelemetryWatchdog(self.client, interval_s=0.15)
            wd.start()
            try:
                def oversub_worker(idx: int) -> Dict[str, Any]:
                    return self.client.chat_stream(
                        {
                            "model": self.model_id,
                            "messages": [{"role": "user", "content": f"Write a short 80-word paragraph about number {idx + 100}."}],
                            "max_tokens": 110,
                            "temperature": 0.0,
                            "enable_thinking": False,
                        },
                        timeout=240.0,
                    )

                with concurrent.futures.ThreadPoolExecutor(max_workers=n_oversub) as ex:
                    res_ov = list(ex.map(oversub_worker, range(n_oversub)))
            finally:
                wd.stop()

            ok_ov = sum(1 for r in res_ov if r["status"] == 200 and r["saw_done"] and len(r["content"]) > 10)
            assert ok_ov == n_oversub, f"{n_oversub}-way oversubscription had failures: {ok_ov}/{n_oversub}"
            assert wd.max_active_batch <= max_bs, f"active_batch_size exceeded {max_bs}: {wd.max_active_batch}"
            assert wd.max_queued >= 1, f"Expected queued_requests > 0 under {n_oversub}-way burst, saw max_queued={wd.max_queued}"
            self.assert_clean_idle(f"E4 {n_oversub}-way oversub")
            return f"Harness burst OK + {ok_ov}/{n_oversub} oversub OK (max_slots={wd.max_active_batch}/{max_bs}, max_queued={wd.max_queued})", {
                "max_active_batch": wd.max_active_batch,
                "max_queued": wd.max_queued,
            }

        def e5_b4_long_prompts_staggered_finish() -> Tuple[str, Dict[str, Any]]:
            # llama.cpp #34920 & Basalt #1806: 4 concurrent >1200-token prompts finishing staggered (B=4 -> 3 -> 2 -> 1 MTP re-enable!)
            switch_profile(self.client, "speed")
            specs = [
                ("ALPHA-4101", 40),
                ("BRAVO-5202", 80),
                ("CHARLIE-6303", 120),
                ("DELTA-7404", 180),
            ]
            base_doc = "Distributed storage cluster audit record: replica healthy, checksum OK, quorum stable.\n" * 100

            def run_one(sp: Tuple[str, int]) -> Dict[str, Any]:
                key, max_tok = sp
                res = self.client.chat_stream(
                    {
                        "model": self.model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"SESSION_KEY={key}\n" + base_doc + f"\nState the SESSION_KEY above and explain why quorum replication prevents split-brain.",
                            }
                        ],
                        "max_tokens": max_tok,
                        "temperature": 0.0,
                        "enable_thinking": False,
                    },
                    timeout=180.0,
                )
                res["key"] = key
                return res

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                outs = list(ex.map(run_one, specs))

            all_keys = [s[0] for s in specs]
            for o in outs:
                assert o["status"] == 200 and o["saw_done"], f"E5 {o['key']} failed: {o}"
                assert o["key"].split("-")[1] in o["content"], f"E5 {o['key']} missed own key: {o['content'][:120]!r}"
                for other in all_keys:
                    if other != o["key"]:
                        assert other not in o["content"], f"E5 cross-slot leakage ({other} inside {o['key']}): {o['content'][:120]!r}"
                # Check against degenerate repetition collapse (e.g. "/////" or 40x same char)
                assert len(set(o["content"][-40:])) >= 5 if len(o["content"]) >= 40 else True, f"E5 repetition collapse in {o['key']}: {o['content'][-60:]!r}"
            self.assert_clean_idle("E5 staggered B4->B1")
            return "4x >1200-tok staggered B4->B1 (MTP re-enable) passed with 0 leaks & 0 repetition collapse", {}

        self.run_case("E", "E1_b2_and_b4_speed", e1_b2_and_b4_speed)
        self.run_case("E", "E2_b2_and_b4_fidelity_deadlock_torture", e2_b2_and_b4_fidelity_deadlock_torture)
        self.run_case("E", "E3_multimodal_plus_text_concurrent_b2", e3_multimodal_plus_text_concurrent_b2)
        self.run_case("E", "E4_deepseek_harness_burst_and_6way_oversub", e4_deepseek_harness_burst_and_6way_oversub)
        self.run_case("E", "E5_b4_long_prompts_staggered_finish", e5_b4_long_prompts_staggered_finish)

    # =========================================================================
    # SUITE F: Abrupt TCP Disconnects & Emergency Cancel
    # =========================================================================
    def suite_f(self) -> None:
        print(f"\n=== SUITE F: Abrupt TCP Disconnects & Emergency Cancel ({self.target_profile}) ===", flush=True)
        switch_profile(self.client, self.target_profile)

        def f1_disconnect_mid_decode_stream_true() -> Tuple[str, Dict[str, Any]]:
            s = send_raw_post_and_get_socket(
                self.client.host,
                self.client.port,
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Write a 2000-word detailed history of computing."}],
                    "max_tokens": 1500,
                    "enable_thinking": False,
                    "stream": True,
                },
            )
            # Read until we receive at least 4 SSE data chunks
            buf = b""
            t0 = time.monotonic()
            while buf.count(b"data:") < 5 and (time.monotonic() - t0) < 15.0:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
            assert buf.count(b"data:") >= 4, f"Did not receive streaming chunks before disconnect: {buf[:200]!r}"
            t_close = time.monotonic()
            hard_reset_socket(s)

            ok, info = wait_for_idle(self.client, timeout_s=3.0, check_gpu_idle=True)
            rel_ms = (time.monotonic() - t_close) * 1000.0
            assert ok, f"Mid-decode stream=true disconnect did NOT release slot/GPU within 3s: {info}"
            return f"slot + GPUs returned to idle in {rel_ms:.0f} ms (<3000 ms)", {"release_ms": rel_ms}

        def f2_disconnect_mid_decode_stream_false() -> Tuple[str, Dict[str, Any]]:
            s = send_raw_post_and_get_socket(
                self.client.host,
                self.client.port,
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Write a very long 2000-word epic story about dragons."}],
                    "max_tokens": 1500,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            # Wait until server registers active_requests >= 1
            seen_active = False
            for _ in range(30):
                _, h = self.client.get_json("/health")
                if isinstance(h, dict) and int(h.get("active_requests", 0)) >= 1:
                    seen_active = True
                    break
                time.sleep(0.1)
            assert seen_active, "stream=false request never became active"
            t_close = time.monotonic()
            hard_reset_socket(s)

            ok, info = wait_for_idle(self.client, timeout_s=3.0, check_gpu_idle=True)
            rel_ms = (time.monotonic() - t_close) * 1000.0
            assert ok, f"Mid-decode stream=false disconnect did NOT release slot/GPU within 3s: {info}"
            return f"non-streaming slot + GPUs idle in {rel_ms:.0f} ms (<3000 ms)", {"release_ms": rel_ms}

        def f3_disconnect_mid_32k_prefill_and_mid_queue() -> Tuple[str, Dict[str, Any]]:
            # Create a ~32K-token prompt (takes ~2-4s to prefill so we can drop mid-prefill!)
            long_32k = ("The orbital telemetry log entry records nominal pressure and sensor checksum 9941.\n") * 2200
            _, h_cap = self.client.get_json("/health")
            max_bs = int((h_cap or {}).get("max_batch_size", 4)) if isinstance(h_cap, dict) else 4
            sockets: List[socket.socket] = []
            try:
                # 1. Fill all max_bs active slots (slot 0 = 32K prefill, slots 1..max_bs-1 = long decodes)
                s_prefill = send_raw_post_and_get_socket(
                    self.client.host,
                    self.client.port,
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": long_32k + "\nSummarize in detail."}],
                        "max_tokens": 1024,
                        "enable_thinking": False,
                        "stream": False,
                    },
                )
                sockets.append(s_prefill)
                for i in range(max_bs - 1):
                    sockets.append(
                        send_raw_post_and_get_socket(
                            self.client.host,
                            self.client.port,
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": f"Write a 1500-word essay #{i} about physics."}],
                                "max_tokens": 1200,
                                "enable_thinking": False,
                                "stream": False,
                            },
                        )
                    )
                # 2. Launch 2 queued requests (#max_bs+1 & #max_bs+2 -> queued_requests == 2)
                s_q1 = send_raw_post_and_get_socket(
                    self.client.host,
                    self.client.port,
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "Queued request 1: write 500 words."}],
                        "max_tokens": 500,
                        "enable_thinking": False,
                        "stream": False,
                    },
                )
                s_q2 = send_raw_post_and_get_socket(
                    self.client.host,
                    self.client.port,
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "Queued request 2: write 500 words."}],
                        "max_tokens": 500,
                        "enable_thinking": False,
                        "stream": False,
                    },
                )
                sockets.extend([s_q1, s_q2])

                # Confirm queue formed
                saw_queue = False
                for _ in range(40):
                    _, h = self.client.get_json("/health")
                    if isinstance(h, dict) and int(h.get("queued_requests", 0)) >= 1:
                        saw_queue = True
                        break
                    time.sleep(0.1)
                assert saw_queue, f"Failed to observe queued_requests >= 1 (max_bs={max_bs}) before queue disconnect test"

                # Drop BOTH queued requests first -> verify queued_requests drops to 0!
                hard_reset_socket(s_q1)
                hard_reset_socket(s_q2)
                q_dropped = False
                for _ in range(30):
                    _, h = self.client.get_json("/health")
                    if isinstance(h, dict) and int(h.get("queued_requests", 99)) == 0:
                        q_dropped = True
                        break
                    time.sleep(0.1)
                assert q_dropped, f"Mid-queue TCP disconnect did NOT purge queued_requests to 0: {h}"

                # Drop the 32K prefill socket AND remaining active sockets -> all must drop to 0 within 4s!
                t_close = time.monotonic()
                for sk in sockets[:max_bs]:
                    hard_reset_socket(sk)
                sockets.clear()

                ok, info = wait_for_idle(self.client, timeout_s=4.5, check_gpu_idle=True)
                rel_ms = (time.monotonic() - t_close) * 1000.0
                assert ok, f"Mid-32K-prefill + {max_bs}-way disconnect did NOT clean up within 4.5s: {info}"
                return f"mid-queue purged + mid-32K-prefill & {max_bs}-way released in {rel_ms:.0f} ms", {"release_ms": rel_ms}
            finally:
                for sk in sockets:
                    hard_reset_socket(sk)

        def f4_cancel_all_under_4way_load() -> Tuple[str, Dict[str, Any]]:
            # Wait briefly so we never cancel-all an unrelated external live session
            ok_pre, pre_info = wait_for_idle(self.client, timeout_s=30.0)
            assert ok_pre, f"External request still active before F4 cancel-all: {pre_info}"
            sockets: List[socket.socket] = []
            try:
                for i in range(4):
                    sockets.append(
                        send_raw_post_and_get_socket(
                            self.client.host,
                            self.client.port,
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": f"Write a 2000-word novel chapter {i}."}],
                                "max_tokens": 1500,
                                "enable_thinking": False,
                                "stream": True,
                            },
                        )
                    )
                saw_4 = False
                for _ in range(40):
                    _, h = self.client.get_json("/health")
                    if isinstance(h, dict) and int(h.get("active_requests", 0)) >= 4:
                        saw_4 = True
                        break
                    time.sleep(0.1)
                assert saw_4, f"Expected 4 active slots before cancel-all, saw: {h}"

                t_c = time.monotonic()
                code, res = self.client.post_json("/api/requests/cancel-all", {}, timeout=10.0)
                assert code == 200, f"POST /api/requests/cancel-all failed HTTP {code}: {res}"

                ok, info = wait_for_idle(self.client, timeout_s=3.0, check_gpu_idle=True)
                rel_ms = (time.monotonic() - t_c) * 1000.0
                assert ok, f"cancel-all did not release all 4 slots within 3s: {info}"
            finally:
                for sk in sockets:
                    hard_reset_socket(sk)

            # Follow-up request must immediately succeed with HTTP 200!
            code_f, rf = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 9 + 10? Reply with only the number."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert code_f == 200 and "19" in rf["choices"][0]["message"]["content"], f"Follow-up failed: {code_f} {rf}"
            return f"cancel-all cleared 4/4 slots in {rel_ms:.0f} ms + follow-up HTTP 200 (19)", {"release_ms": rel_ms}

        self.run_case("F", "F1_disconnect_mid_decode_stream_true", f1_disconnect_mid_decode_stream_true)
        self.run_case("F", "F2_disconnect_mid_decode_stream_false", f2_disconnect_mid_decode_stream_false)
        self.run_case("F", "F3_disconnect_mid_32k_prefill_and_mid_queue", f3_disconnect_mid_32k_prefill_and_mid_queue)
        self.run_case("F", "F4_cancel_all_under_4way_load", f4_cancel_all_under_4way_load)

    # =========================================================================
    # SUITE G: Profile Hot-Switch + Long Context >84K Tiered Stress + Radix Cache
    # =========================================================================
    def suite_g(self) -> None:
        print("\n=== SUITE G: Profile Hot-Switch + Long Context >84K Tiered + Radix ===", flush=True)

        def g1_rapid_profile_pingpong() -> Tuple[str, Dict[str, Any]]:
            seq = ["speed", "fidelity", "speed", "fidelity", "speed"]
            timings = []
            for p in seq:
                sw = switch_profile(self.client, p)
                timings.append((p, round(float(sw.get("reload_ms", 0.0)), 1)))
                code, r = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": "What is 17 + 25? Reply with only the number."}],
                        "temperature": 0.0,
                        "max_tokens": 32,
                        "enable_thinking": False,
                        "stream": False,
                    },
                )
                assert code == 200 and "42" in r["choices"][0]["message"]["content"], f"Post-switch ({p}) chat failed: {code} {r}"
            self.assert_clean_idle("G1 profile pingpong")
            return f"5/5 rapid switches + chats OK: {timings}", {"switches": timings}

        def g2_radix_exact_repeat_speedup() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "speed")
            nonce = f"RADIX-SALT-{int(time.time())}"
            doc = (
                f"[{nonce}] Distributed consensus protocols coordinate state transitions across replicas "
                "using monotonic terms, quorum voting, write-ahead logs, and snapshot compaction.\n"
            ) * 240  # ~4,500 tokens
            payload = {
                "model": self.model_id,
                "messages": [
                    {"role": "user", "content": doc + f"\nWhat is the exact salt string at the start? Reply concisely."}
                ],
                "temperature": 0.0,
                "max_tokens": 32,
                "enable_thinking": False,
                "stream": False,
            }
            c1, r1 = self.client.post_json("/v1/chat/completions", payload, timeout=120.0)
            assert c1 == 200, f"Radix run 1 failed: {c1} {r1}"
            m1 = r1.get("ait_metrics") or {}
            ttft1 = float(m1.get("ttft_ms", 0.0))

            c2, r2 = self.client.post_json("/v1/chat/completions", payload, timeout=120.0)
            assert c2 == 200, f"Radix run 2 failed: {c2} {r2}"
            m2 = r2.get("ait_metrics") or {}
            u2 = r2.get("usage") or {}
            ttft2 = float(m2.get("ttft_ms", 0.0))
            hit2 = int(m2.get("prefix_cache_hit_tokens", 0))
            cached_std = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            ds_hit = int(u2.get("prompt_cache_hit_tokens", 0))
            ds_miss = int(u2.get("prompt_cache_miss_tokens", -1))
            pt2 = int(u2.get("prompt_tokens", 0))
            assert hit2 >= 2000, f"Expected Radix prefix cache hit >= 2000 tokens, got {hit2}: {m2}"
            assert cached_std >= 2000 and ds_hit == cached_std and ds_miss == (pt2 - cached_std), (
                f"Standard usage cached_tokens fields missing/mismatched! usage={u2}"
            )
            assert ttft2 < ttft1 * 0.85, f"Expected Radix TTFT speedup: run1={ttft1:.1f}ms vs run2={ttft2:.1f}ms"
            a1 = r1["choices"][0]["message"]["content"]
            a2 = r2["choices"][0]["message"]["content"]
            assert a1 == a2, f"Radix output mismatch! r1={a1!r} vs r2={a2!r}"
            return f"hit={cached_std}/{pt2} tok (usage+ds fields OK), TTFT {ttft1:.0f}ms -> {ttft2:.0f}ms ({ttft1 / max(1.0, ttft2):.1f}x faster)", {
                "hit_tokens": cached_std,
                "ttft1_ms": ttft1,
                "ttft2_ms": ttft2,
            }

        def g5_prompt_cache_system_boundary_and_all_endpoints() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "speed")
            salt = f"SYSBOUND-{int(time.time())}"
            big_sys = (
                f"[{salt}] You are an automated production systems architect.\n"
                + "Policy clause: verify latency, VRAM safety, zero regressions, and deterministic behavior.\n" * 35
            )
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "inspect_cluster",
                        "description": "Inspect GPU cluster health and return telemetry summary.",
                        "parameters": {"type": "object", "properties": {"node": {"type": "string"}}, "required": ["node"]},
                    },
                }
            ]

            # 1. Session A warms System+Tools prefix (>400 tokens)
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": big_sys},
                        {"role": "user", "content": "Answer in 3 words: what is 2 + 2?"},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c1 == 200, f"G5 Session A failed: {c1} {r1}"

            # 2. Brand-new Session B with SAME System+Tools prefix but COMPLETELY DIFFERENT user question!
            c2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": big_sys},
                        {"role": "user", "content": "Name one planet in our solar system."},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c2 == 200, f"G5 Session B failed: {c2} {r2}"
            u2 = r2.get("usage") or {}
            sys_cached = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            assert sys_cached >= 300, f"System+Tools boundary checkpoint missed on Turn 1 of new session! usage={u2}"

            # 3. /v1/responses Turn 1 -> Turn 2 usage.input_tokens_details.cached_tokens > 0
            resp_doc = f"[{salt}-RESP] " + ("Structured response cache verification line.\n" * 40)
            cr1, rr1 = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "instructions": "Reply briefly.",
                    "reasoning": {"effort": "disabled"},
                    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": resp_doc + "\nReply OK."}]}],
                    "max_output_tokens": 24,
                    "stream": False,
                },
            )
            assert cr1 == 200
            cr2, rr2 = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "instructions": "Reply briefly.",
                    "reasoning": {"effort": "disabled"},
                    "input": [
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": resp_doc + "\nReply OK."}]},
                        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]},
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Now reply DONE."}]},
                    ],
                    "max_output_tokens": 24,
                    "stream": False,
                },
            )
            assert cr2 == 200
            resp_cached = int(((rr2.get("usage") or {}).get("input_tokens_details") or {}).get("cached_tokens", 0))
            assert resp_cached > 100, f"/v1/responses missing input_tokens_details.cached_tokens! usage={rr2.get('usage')}"

            # 4. /v1/messages?beta=true Turn 1 -> Turn 2 usage.cache_read_input_tokens > 0
            anth_doc = f"[{salt}-ANTH] " + ("Anthropic message cache verification line.\n" * 40)
            ca1, ra1 = self.client.post_json(
                "/v1/messages?beta=true",
                {
                    "model": self.model_id,
                    "system": "Reply briefly.",
                    "max_tokens": 24,
                    "messages": [{"role": "user", "content": anth_doc + "\nReply OK."}],
                    "stream": False,
                },
            )
            assert ca1 == 200
            ca2, ra2 = self.client.post_json(
                "/v1/messages?beta=true",
                {
                    "model": self.model_id,
                    "system": "Reply briefly.",
                    "max_tokens": 24,
                    "messages": [
                        {"role": "user", "content": anth_doc + "\nReply OK."},
                        {"role": "assistant", "content": "OK"},
                        {"role": "user", "content": "Now reply DONE."},
                    ],
                    "stream": False,
                },
            )
            assert ca2 == 200
            anth_cached = int((ra2.get("usage") or {}).get("cache_read_input_tokens", 0))
            assert anth_cached > 100, f"/v1/messages missing cache_read_input_tokens! usage={ra2.get('usage')}"

            return (
                f"sys_boundary={sys_cached} tok, /v1/responses cached={resp_cached}, /v1/messages cache_read={anth_cached}",
                {"sys_cached": sys_cached, "resp_cached": resp_cached, "anth_cached": anth_cached},
            )

        def g3_fidelity_32k_and_96k_tiered_eviction() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "fidelity")
            try:
                # (a) 32K Needle in fidelity (fp8-tiered)
                filler = "Routine telemetry archive entry: chassis fan nominal, rail voltage steady, bus idle.\n"
                n32 = "PASSKEY-FID-32K-6184"
                p32 = (filler * 1100) + f"\nSECRET AUDIT PASSKEY: {n32}\n" + (filler * 1100) + "\nWhat is the exact SECRET AUDIT PASSKEY?"
                c1, r1 = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": p32}],
                        "temperature": 0.0,
                        "max_tokens": 64,
                        "enable_thinking": False,
                        "stream": False,
                    },
                    timeout=300.0,
                )
                assert c1 == 200, f"Fidelity 32K failed HTTP {c1}: {r1}"
                pt32 = int(r1["usage"]["prompt_tokens"])
                ans32 = r1["choices"][0]["message"]["content"]
                assert "6184" in ans32, f"Fidelity 32K missed needle {n32}: {ans32!r}"

                # (b) 96K prompt crossing >84K fp8-tiered eviction boundary!
                n96 = "PASSKEY-FID-96K-8392"
                p96 = (filler * 3300) + f"\nSECRET AUDIT PASSKEY: {n96}\n" + (filler * 3300) + "\nRepeat the exact SECRET AUDIT PASSKEY."
                t0 = time.monotonic()
                c2, r2 = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": p96}],
                        "temperature": 0.0,
                        "max_tokens": 64,
                        "enable_thinking": False,
                        "stream": False,
                    },
                    timeout=480.0,
                )
                dt96 = time.monotonic() - t0
                assert c2 == 200, f"Fidelity 96K (>84K eviction!) failed HTTP {c2}: {r2}"
                pt96 = int(r2["usage"]["prompt_tokens"])
                assert pt96 > 86000, f"96K prompt was only {pt96} tokens (must exceed 84K tiered eviction!)"
                ans96 = r2["choices"][0]["message"]["content"]
                assert "8392" in ans96, f"Fidelity 96K missed needle {n96} after tiered eviction: {ans96!r}"

                # Follow-up B=2 in fidelity immediately after >84K eviction to ensure clean hot-slot reset!
                d_b2, _ = self._run_concurrent_batch("fidelity", 2, max_tokens=96)
                return (
                    f"fidelity 32K ({pt32} tok -> 6184) + 96K ({pt96} tok in {dt96:.1f}s -> 8392) + post-eviction {d_b2}",
                    {"pt32": pt32, "pt96": pt96, "dt96_s": dt96},
                )
            finally:
                switch_profile(self.client, self.target_profile)

        def g4_speed_256k_context_check() -> Tuple[str, Dict[str, Any]]:
            switch_profile(self.client, "speed")
            if self.skip_256k:
                return "skipped via --skip-256k", {"skipped": True}
            # Real ~245K-token prompt (fits safely under 262,144 with >16K generation headroom!)
            filler = "Archive telemetry line: node nominal, voltage stable, checksum verified, sensor nominal.\n"
            needle = "ORBIT-256K-E2E-7491"
            p250 = (filler * 7200) + f"\nCRITICAL PASSKEY: {needle}\n" + (filler * 7200) + "\nWhat is the exact CRITICAL PASSKEY?"
            t0 = time.monotonic()
            c, r = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": p250}],
                    "temperature": 0.0,
                    "max_tokens": 48,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=480.0,
            )
            dt = time.monotonic() - t0
            assert c == 200, f"Speed 256K check failed HTTP {c}: {r}"
            pt = int(r["usage"]["prompt_tokens"])
            ans = r["choices"][0]["message"]["content"]
            assert pt >= 230000, f"Expected near-256K prompt (>=230K tok), got {pt}"
            assert "7491" in ans, f"Speed 256K missed needle {needle}: {ans!r}"
            _, tel = self.client.get_json("/api/telemetry")
            vrams = [float(g.get("vram_used_mb", 0.0)) for g in (tel.get("gpus") or [])]
            assert all(v < 11800.0 for v in vrams), f"VRAM exceeded safe cap: {vrams}"
            self.assert_clean_idle("G4 speed 256K")
            return f"speed {pt:,} tok in {dt:.1f}s -> recalled 7491, vram={[round(v) for v in vrams]} MiB", {
                "prompt_tokens": pt,
                "elapsed_s": dt,
                "vram_mb": vrams,
            }

        self.run_case("G", "G1_rapid_profile_pingpong", g1_rapid_profile_pingpong)
        self.run_case("G", "G2_radix_exact_repeat_speedup", g2_radix_exact_repeat_speedup)
        self.run_case("G", "G3_fidelity_32k_and_96k_tiered_eviction", g3_fidelity_32k_and_96k_tiered_eviction)
        self.run_case("G", "G4_speed_256k_context_check", g4_speed_256k_context_check)
        self.run_case("G", "G5_prompt_cache_system_boundary_and_all_endpoints", g5_prompt_cache_system_boundary_and_all_endpoints)

    def run_all(self, suites: List[str]) -> int:
        dispatch = {
            "A": self.suite_a,
            "B": self.suite_b,
            "C": self.suite_c,
            "D": self.suite_d,
            "E": self.suite_e,
            "F": self.suite_f,
            "G": self.suite_g,
        }
        for s in suites:
            s_up = s.strip().upper()
            if s_up in dispatch:
                dispatch[s_up]()
        return self.print_summary()

    def print_summary(self) -> int:
        passed = sum(1 for o in self.outcomes if o.passed)
        failed = sum(1 for o in self.outcomes if not o.passed)
        print("\n" + "=" * 96)
        print(f"E2E TORTURE REPORT: {passed}/{len(self.outcomes)} PASSED, {failed} FAILED")
        print("=" * 96)
        print(f"{'SUITE':<6} {'TEST ID':<44} {'STATUS':<6} {'TIME(ms)':>9}  DETAIL")
        print("-" * 96)
        for o in self.outcomes:
            st = "PASS" if o.passed else "FAIL"
            det = o.detail if len(o.detail) <= 72 else (o.detail[:69] + "...")
            print(f"{o.suite:<6} {o.test_id:<44} {st:<6} {o.duration_ms:>9.0f}  {det}")
        print("=" * 96)
        return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="AnotherInferencetool Full Real-World E2E Torture Suite (Suites A-G)")
    ap.add_argument("--base-url", default="http://192.168.121.3:8080", help="Target server base URL")
    ap.add_argument("--suites", default="A,B,C,D,E,F,G", help="Comma-separated suite letters to run")
    ap.add_argument("--ffmpeg-cmd", default="", help="Optional ffmpeg command prefix (e.g. 'ssh root@192.168.121.3 ffmpeg')")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    ap.add_argument("--skip-256k", action="store_true", help="Skip 250K speed needle during quick dev loops")
    args = ap.parse_args()

    ff = shlex.split(args.ffmpeg_cmd) if args.ffmpeg_cmd else None
    runner = FullE2ERunner(args.base_url, ffmpeg_cmd=ff, skip_256k=args.skip_256k)
    rc = runner.run_all([s for s in args.suites.split(",") if s.strip()])

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_url": args.base_url,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "passed": sum(1 for o in runner.outcomes if o.passed),
            "failed": sum(1 for o in runner.outcomes if not o.passed),
            "total": len(runner.outcomes),
            "outcomes": [asdict(o) for o in runner.outcomes],
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report -> {out_p}")

    return rc


if __name__ == "__main__":
    sys.exit(main())
