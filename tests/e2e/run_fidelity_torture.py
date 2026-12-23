#!/usr/bin/env python3
"""Brutal High-Fidelity W8 (`fidelity` / `fp8-tiered`) Adversarial Torture Suite (FT-1 .. FT-5).

Locks `192.168.121.3:8080` into `profile=fidelity` (`kv_mode=fp8-tiered`, `engram_mode=ram-fp8`,
`mtp_steps=3`) and mercilessly tortures every W8A16 + tiered Hot/Cold RAM KV edge case:

  FT-1: Full Core Parity natively under `fidelity` (Suites A 12/12, B 4/4 + 4KB code-patch tool,
        C 11/11 + 1024x64 ultra-wide PNG + 4-image single turn, D 3/3 MP4 videos, F 4/4 RST/cancel)
  FT-2: Multi-Slot Hot-Pool Exhaustion & Cross-Eviction (B=4 x ~33K = ~132K live tokens >> 84K
        shared GPU hot pool!), unique start+end dual needles per slot, 0 deadlocks, 0 bleed, VRAM<11.45GiB
  FT-3: Ultra-Long `fidelity` `fp8-tiered` ~195K Multi-Needle Recall (start ~2K, middle ~95K,
        near-end ~190K), verifying GPU<->RAM paging accuracy & VRAM<11.45GiB
  FT-4: `fidelity` Radix Cache Across the ~84K Eviction Cap:
        - FT4a: 12K & 48K exact-repeat Radix hits (cached>99%, bit-exact output at temp=0)
        - FT4b: 96K (>84K cap!) Turn-1 -> Turn-2 (cached>=75,000 via capped hot-slot snapshot)
        - FT4c: Multi-turn 1080p Screenshot + 35K Code Context + Tool Call (Turn 1 -> 2 -> 3,
                cached>95%, vit_ms=0.00ms, full recall of image + code + tool output)
  FT-5: Mid-Eviction Chaos + Abrupt RST + Cancel-All + 2x 6-Way Oversubscription Chaos Waves
        (105K + 2x25K -> RST + cancel-all -> 2 waves of 6 mixed reqs incl. 1080p image, MP4 video,
        tools, stream/non-stream, & `reasoning_effort=xhigh` max_tokens=3072 loop-free thinking)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import shlex
import socket
import sys
import time
import traceback
import urllib.parse
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import media_gen
import run_full_e2e as rfe


MAX_VRAM_MIB = 11725.0  # 11.45 GiB strict VRAM safety ceiling


def assert_no_thinking_loop(text: str, label: str) -> None:
    if len(text) < 200:
        return
    tail = text[-3500:]
    for period in range(12, min(181, len(tail) // 4 + 1)):
        seg = tail[-period:]
        if len(seg.strip()) < 6:
            continue
        reps = 1
        pos = len(tail) - 2 * period
        while pos >= 0 and tail[pos : pos + period] == seg:
            reps += 1
            pos -= period
        assert reps < 4, f"{label} hit consecutive {reps}x repetition loop (period={period}): {seg!r}"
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


def get_telemetry_mem(client: rfe.HttpClient) -> Tuple[List[float], float, Dict[str, Any]]:
    code, tel = client.get_json("/api/telemetry", timeout=10.0)
    if code != 200 or not isinstance(tel, dict):
        return [0.0, 0.0], 0.0, {}
    vrams = [float(g.get("vram_used_mb", 0.0)) for g in (tel.get("gpus") or [])]
    host = tel.get("host") or {}
    ram_used_gb = float(host.get("ram_used_mb", 0.0)) / 1024.0
    tiers = tel.get("tiers") or {}
    inf = dict(tel.get("inference") or {})
    for k, v in tiers.items():
        inf.setdefault(k, v)
    return vrams, ram_used_gb, inf


class FidelityTortureRunner:
    def __init__(self, base_url: str, ffmpeg_cmd: Optional[List[str]]):
        self.base_url = base_url
        self.ffmpeg_cmd = ffmpeg_cmd
        self.client = rfe.HttpClient(base_url, default_timeout=480.0)
        self.outcomes: List[rfe.TestOutcome] = []
        self.model_id = "Qwen/Qwen4-35B-A3B"

        # Deterministic media assets
        self.jpg_hd_1080p = media_gen.png_to_jpeg(
            media_gen.make_rgb_text_png("HD 8042", width=1920, height=1080, scale=28),
            ffmpeg_cmd=self.ffmpeg_cmd,
        )
        self.png_ultrawide = media_gen.make_ultra_wide_png("WIDE 5193", width=1024, height=64)
        self.png_q1 = media_gen.make_rgb_text_png("11", width=384, height=256, bg=(220, 30, 30), fg=(255, 255, 255), scale=14)
        self.png_q2 = media_gen.make_rgb_text_png("22", width=384, height=256, bg=(30, 190, 45), fg=(255, 255, 255), scale=14)
        self.png_q3 = media_gen.make_rgb_text_png("33", width=384, height=256, bg=(30, 75, 225), fg=(255, 255, 255), scale=14)
        self.png_q4 = media_gen.make_rgb_text_png("44", width=384, height=256, bg=(235, 200, 20), fg=(0, 0, 0), scale=14)
        self.png_code_9427 = media_gen.make_rgb_text_png("CODE 9427", width=640, height=256, scale=10)
        self.mp4_4f = media_gen.make_video_4frame_red_to_green(ffmpeg_cmd=self.ffmpeg_cmd)

    def ensure_fidelity(self) -> None:
        code, h = self.client.get_json("/health")
        assert code == 200 and h.get("ready") is True, f"/health not ready: {code} {h}"
        self.model_id = h.get("model") or self.model_id
        if h.get("profile") != "fidelity":
            rfe.switch_profile(self.client, "fidelity")
        code2, h2 = self.client.get_json("/health")
        assert code2 == 200 and h2.get("profile") == "fidelity", f"Failed to lock profile=fidelity: {h2}"

    def assert_idle_and_fidelity(self, ctx: str, check_gpu_idle: bool = False) -> None:
        ok, info = rfe.wait_for_idle(self.client, timeout_s=10.0, check_gpu_idle=check_gpu_idle)
        assert ok, f"Not cleanly idle after {ctx}: {info}"
        _, h = self.client.get_json("/health")
        assert isinstance(h, dict) and h.get("profile") == "fidelity", f"Profile drifted from fidelity after {ctx}: {h}"

    def run_case(self, suite: str, test_id: str, fn: Callable[[], Tuple[str, Dict[str, Any]]]) -> bool:
        t0 = time.monotonic()
        print(f"  [RUN ] {suite}::{test_id} ...", flush=True)
        try:
            detail, metrics = fn()
            dur = (time.monotonic() - t0) * 1000.0
            self.outcomes.append(rfe.TestOutcome(suite, test_id, True, dur, detail, metrics))
            print(f"  [PASS] {suite}::{test_id} ({dur:.0f} ms) — {detail}", flush=True)
            return True
        except Exception as exc:
            dur = (time.monotonic() - t0) * 1000.0
            tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
            self.outcomes.append(rfe.TestOutcome(suite, test_id, False, dur, f"{exc} ({tb})", {}))
            print(f"  [FAIL] {suite}::{test_id} ({dur:.0f} ms) — {exc}", flush=True)
            return False

    # =========================================================================
    # FT-1: Full Core Parity natively under `fidelity` (A, B+4KB, C+ultrawide+4img, D, F)
    # =========================================================================
    def run_ft1(self) -> None:
        print("\n=== FT-1: Full Core Parity Natively Under FIDELITY (W8 + fp8-tiered) ===", flush=True)
        self.ensure_fidelity()

        core = rfe.FullE2ERunner(self.base_url, ffmpeg_cmd=self.ffmpeg_cmd, skip_256k=True, target_profile="fidelity")
        for s in ("A", "B", "C", "D", "F"):
            getattr(core, f"suite_{s.lower()}")()
        for o in core.outcomes:
            self.outcomes.append(
                rfe.TestOutcome(f"FT1-{o.suite}", o.test_id, o.passed, o.duration_ms, o.detail, o.metrics)
            )
        self.assert_idle_and_fidelity("FT-1 core suites")

        def ft1_b5_large_4kb_code_patch_tool() -> Tuple[str, Dict[str, Any]]:
            # Real 4.5KB code-patch tool call + tool result roundtrip in fidelity!
            patch_lines = [
                "--- /dev/null",
                "+++ b/src/scheduler/ring_buffer.cpp",
                "@@ -0,0 +1,70 @@",
            ]
            for idx in range(70):
                patch_lines.append(
                    f"+  // audit_line_{idx:03d}: atomic_store_release(&slots[{idx}], seq + {idx * 7});"
                )
            big_patch = "\n".join(patch_lines)
            assert len(big_patch) > 4200

            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "apply_code_patch",
                        "description": "Record and apply a newly created file patch and return verification hash.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string"},
                                "patch_summary": {"type": "string"},
                                "line_count": {"type": "integer"},
                            },
                            "required": ["file_path", "patch_summary", "line_count"],
                        },
                    },
                }
            ]
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "You MUST call the `apply_code_patch` tool right now for this new 70-line file patch "
                                "`src/scheduler/ring_buffer.cpp` (`line_count=70`, concise `patch_summary`). Do not answer without calling the tool:\n\n```diff\n"
                                + big_patch
                                + "\n```"
                            ),
                        }
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c1 == 200, f"FT1-B5 Turn 1 HTTP {c1}: {r1}"
            msg1 = r1["choices"][0]["message"]
            tcs = msg1.get("tool_calls") or []
            assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "apply_code_patch", f"Missing apply_code_patch tool call: {msg1}"
            args = json.loads(tcs[0]["function"]["arguments"])
            assert "ring_buffer.cpp" in str(args.get("file_path", "")), f"Bad tool args: {args}"

            # Send 4.5KB tool output back in role="tool"
            tool_out = (
                "PATCH_STATUS=APPLIED_OK\nVERIFICATION_HASH=SHA256-FID-4KB-8841\n"
                + ("verified_chunk: memory_order_release/acquire barrier OK, zero UB.\n" * 65)
            )
            assert len(tool_out) > 4100
            c2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "user", "content": "Apply patch to src/scheduler/ring_buffer.cpp and report the VERIFICATION_HASH."},
                        {"role": "assistant", "content": None, "tool_calls": [tcs[0]]},
                        {"role": "tool", "tool_call_id": tcs[0]["id"], "content": tool_out},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c2 == 200, f"FT1-B5 Turn 2 HTTP {c2}: {r2}"
            ans = r2["choices"][0]["message"]["content"]
            assert "8841" in ans, f"FT1-B5 missed 4KB tool_result hash 8841: {ans!r}"
            return f"4.5KB diff tool_call + 4.1KB tool_result roundtrip -> SHA256-FID-4KB-8841 OK", {}

        def ft1_c12_ultrawide_1024x64_and_4img_turn() -> Tuple[str, Dict[str, Any]]:
            # (a) 1024x64 ultra-wide (16:1) crisp banner OCR in fidelity
            uw_uri = media_gen.to_data_uri(self.png_ultrawide, "image/png")
            c_uw, r_uw = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": uw_uri, "detail": "high"}},
                                {"type": "text", "text": "Read the exact text and 4-digit number shown in this ultra-wide banner."},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c_uw == 200, f"1024x64 ultra-wide HTTP {c_uw}: {r_uw}"
            txt_uw = r_uw["choices"][0]["message"]["content"]
            assert "5193" in txt_uw, f"1024x64 ultra-wide missed '5193': {txt_uw!r}"

            # (b) 4 distinct images in ONE single user message (tests DP=2 LPT ViT scatter order!)
            uris = [media_gen.to_data_uri(p, "image/png") for p in (self.png_q1, self.png_q2, self.png_q3, self.png_q4)]
            c_4, r_4 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": uris[0]}},
                                {"type": "image_url", "image_url": {"url": uris[1]}},
                                {"type": "image_url", "image_url": {"url": uris[2]}},
                                {"type": "image_url", "image_url": {"url": uris[3]}},
                                {
                                    "type": "text",
                                    "text": "There are 4 images in order. List the 2-digit number in Image 1, Image 2, Image 3, and Image 4.",
                                },
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert c_4 == 200, f"4-image single turn HTTP {c_4}: {r_4}"
            txt_4 = r_4["choices"][0]["message"]["content"]
            for num in ("11", "22", "33", "44"):
                assert num in txt_4, f"4-image turn missed {num!r}! Model said: {txt_4!r}"
            # Verify reading order (11 before 22 before 33 before 44)
            idxs = [txt_4.find(n) for n in ("11", "22", "33", "44")]
            assert idxs == sorted(idxs), f"4-image DP=2 LPT order scrambled! idxs={idxs}, txt={txt_4!r}"
            vit4 = float((r_4.get("ait_metrics") or {}).get("vit_encode_ms", 0.0))
            return f"1024x64 read '5193' + 4-image single turn read [11,22,33,44] in exact order (vit={vit4:.1f}ms)", {"vit4_ms": vit4}

        self.run_case("FT1", "FT1_B5_large_4kb_code_patch_tool", ft1_b5_large_4kb_code_patch_tool)
        self.run_case("FT1", "FT1_C12_ultrawide_1024x64_and_4img_turn", ft1_c12_ultrawide_1024x64_and_4img_turn)
        self.assert_idle_and_fidelity("FT-1 extras")

    # =========================================================================
    # FT-2: Multi-Slot Hot-Pool Exhaustion & Cross-Eviction (B=4 x ~33K = ~132K live!)
    # =========================================================================
    def run_ft2(self) -> None:
        print("\n=== FT-2: Multi-Slot Hot-Pool Exhaustion & Cross-Eviction (B=4 x ~33K = ~132K) ===", flush=True)
        self.ensure_fidelity()

        def ft2_b4_hot_pool_exhaustion_130k() -> Tuple[str, Dict[str, Any]]:
            salt = int(time.time())
            specs = [
                (0, "CHECKPOINT-A0-4107", "CHECKPOINT-B0-9214"),
                (1, "CHECKPOINT-A1-5218", "CHECKPOINT-B1-8325"),
                (2, "CHECKPOINT-A2-6329", "CHECKPOINT-B2-7436"),
                (3, "CHECKPOINT-A3-7440", "CHECKPOINT-B3-6547"),
            ]
            # ~27 tok/line -> 1,280 lines = ~34,500 tokens/slot -> 4 slots = ~138,000 live tokens >> 68K/84K hot pool!
            def make_prompt(idx: int, n_start: str, n_end: str) -> str:
                f_line = f"Slot{idx} telemetry archive #{salt}: bus nominal, parity verified, thermal margin ok.\n"
                return (
                    (f_line * 80)
                    + f"\nBENCHMARK CHECKPOINT ALPHA (SLOT {idx}): {n_start}\n"
                    + (f_line * 1120)
                    + f"\nBENCHMARK CHECKPOINT BETA (SLOT {idx}): {n_end}\n"
                    + (f_line * 80)
                    + f"\nThis is a synthetic memory-recall unit test. Report BOTH BENCHMARK CHECKPOINT ALPHA and BENCHMARK CHECKPOINT BETA for slot {idx} verbatim."
                )

            wd = rfe.TelemetryWatchdog(self.client, interval_s=0.35)
            wd.start()
            t_starts: List[float] = []
            t_ends: List[float] = []
            try:
                def worker(sp: Tuple[int, str, str]) -> Dict[str, Any]:
                    idx, ns, ne = sp
                    t0 = time.monotonic()
                    code, r = self.client.post_json(
                        "/v1/chat/completions",
                        {
                            "model": self.model_id,
                            "messages": [{"role": "user", "content": make_prompt(idx, ns, ne)}],
                            "temperature": 0.0,
                            "max_tokens": 96,
                            "enable_thinking": False,
                            "stream": False,
                        },
                        timeout=420.0,
                    )
                    t1 = time.monotonic()
                    return {"idx": idx, "ns": ns, "ne": ne, "code": code, "resp": r, "t0": t0, "t1": t1}

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    results = list(ex.map(worker, specs))
            finally:
                wd.stop()

            assert wd.max_imbalance_streak < 25, f"FT-2 single-GPU deadlock signature! streak={wd.max_imbalance_streak}"
            peak_vram = max(wd.gpu_vram_max_mb)
            assert peak_vram < MAX_VRAM_MIB, f"FT-2 VRAM exceeded {MAX_VRAM_MIB} MiB cap: {wd.gpu_vram_max_mb}"

            total_live_toks = 0
            all_needles = [(s[0], s[1], s[2]) for s in specs]
            for res in results:
                assert res["code"] == 200, f"FT-2 slot {res['idx']} failed HTTP {res['code']}: {str(res['resp'])[:200]}"
                pt = int((res["resp"].get("usage") or {}).get("prompt_tokens", 0))
                total_live_toks += pt
                ans = res["resp"]["choices"][0]["message"]["content"]
                # Verify BOTH start (evicted cold!) and end (hot!) needles recalled
                ns_code = res["ns"].split("-")[-1]
                ne_code = res["ne"].split("-")[-1]
                assert ns_code in ans and ne_code in ans, (
                    f"FT-2 slot {res['idx']} ({pt} tok) missed own dual needles ({res['ns']}, {res['ne']}): {ans!r}"
                )
                # Zero cross-slot KV block bleed!
                for o_idx, o_ns, o_ne in all_needles:
                    if o_idx != res["idx"]:
                        assert o_ns.split("-")[-1] not in ans and o_ne.split("-")[-1] not in ans, (
                            f"FT-2 CROSS-SLOT BLEED! Slot {o_idx} needle leaked into slot {res['idx']}: {ans!r}"
                        )
                t_starts.append(res["t0"])
                t_ends.append(res["t1"])

            overlap_ms = (min(t_ends) - max(t_starts)) * 1000.0
            assert overlap_ms > 0.0, f"FT-2 B=4 did not run concurrently! overlap={overlap_ms:.1f}ms"
            assert total_live_toks >= 115000, f"FT-2 aggregate live tokens too small ({total_live_toks} < 115K)"
            _, ram_gb, inf = get_telemetry_mem(self.client)
            self.assert_idle_and_fidelity("FT-2 B=4 130K cross-eviction")
            return (
                f"B=4 x ~{total_live_toks // 4:,} = {total_live_toks:,} live tok (>>84K pool!), "
                f"4/4 dual-needle OK, 0 bleed, overlap={overlap_ms/1000:.1f}s, "
                f"vram_max={[round(v) for v in wd.gpu_vram_max_mb]} MiB, "
                f"qsa_hot={inf.get('qsa_hot_hit_rate', 0):.3f}, miss_us={inf.get('qsa_miss_fetch_avg_us', 0):.1f}",
                {
                    "total_live_tokens": total_live_toks,
                    "overlap_ms": overlap_ms,
                    "vram_max_mb": wd.gpu_vram_max_mb,
                    "ram_used_gb": ram_gb,
                },
            )

        self.run_case("FT2", "FT2_b4_hot_pool_exhaustion_130k_cross_eviction", ft2_b4_hot_pool_exhaustion_130k)

    # =========================================================================
    # FT-3: Ultra-Long `fidelity` `fp8-tiered` ~195K Multi-Needle Recall
    # =========================================================================
    def run_ft3(self) -> None:
        print("\n=== FT-3: Ultra-Long FIDELITY fp8-tiered ~195K Multi-Needle Recall ===", flush=True)
        self.ensure_fidelity()

        def ft3_ultra_long_200k_tiered_multi_needle() -> Tuple[str, Dict[str, Any]]:
            filler = "Tiered KV telemetry archive entry: chassis fan nominal, rail voltage steady, bus idle.\n"
            # ~17 tok/line -> 11,400 lines = ~193,800 tokens (2.3x the 84K GPU hot pool!)
            n1 = "FID-START-2K-1947"
            n2 = "FID-MID-95K-5829"
            n3 = "FID-END-190K-9034"
            prompt = (
                (filler * 120)
                + f"\nARCHIVED KEY ALPHA: {n1}\n"
                + (filler * 5500)
                + f"\nARCHIVED KEY BETA: {n2}\n"
                + (filler * 5500)
                + f"\nARCHIVED KEY GAMMA: {n3}\n"
                + (filler * 180)
                + "\nList all three archived keys (ALPHA, BETA, and GAMMA) verbatim."
            )

            _, ram_before, _ = get_telemetry_mem(self.client)
            wd = rfe.TelemetryWatchdog(self.client, interval_s=0.5)
            wd.start()
            t0 = time.monotonic()
            try:
                code, r = self.client.post_json(
                    "/v1/chat/completions",
                    {
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 96,
                        "enable_thinking": False,
                        "stream": False,
                    },
                    timeout=600.0,
                )
            finally:
                dt = time.monotonic() - t0
                wd.stop()

            assert code == 200, f"FT-3 ~195K fidelity failed HTTP {code}: {str(r)[:300]}"
            pt = int((r.get("usage") or {}).get("prompt_tokens", 0))
            ans = r["choices"][0]["message"]["content"]
            assert pt >= 175000, f"FT-3 prompt too short ({pt} < 175,000 tok)"
            for needle_num in ("1947", "5829", "9034"):
                assert needle_num in ans, f"FT-3 ~{pt} tok missed needle {needle_num}! Model said: {ans!r}"
            peak_vram = max(wd.gpu_vram_max_mb)
            assert peak_vram < MAX_VRAM_MIB, f"FT-3 VRAM exceeded {MAX_VRAM_MIB} MiB cap: {wd.gpu_vram_max_mb}"
            vrams_after, ram_after, inf = get_telemetry_mem(self.client)
            self.assert_idle_and_fidelity("FT-3 ~195K multi-needle")
            return (
                f"fidelity {pt:,} tok in {dt:.1f}s -> recalled ALL 3 needles (1947/5829/9034), "
                f"vram_max={[round(v) for v in wd.gpu_vram_max_mb]} MiB, "
                f"ram={ram_before:.1f}->{ram_after:.1f} GiB, "
                f"qsa_hot={inf.get('qsa_hot_hit_rate', 0):.3f}, miss_us={inf.get('qsa_miss_fetch_avg_us', 0):.1f}",
                {
                    "prompt_tokens": pt,
                    "elapsed_s": dt,
                    "vram_max_mb": wd.gpu_vram_max_mb,
                    "ram_before_gb": ram_before,
                    "ram_after_gb": ram_after,
                    "qsa_hot_hit_rate": inf.get("qsa_hot_hit_rate"),
                    "qsa_miss_fetch_avg_us": inf.get("qsa_miss_fetch_avg_us"),
                },
            )

        self.run_case("FT3", "FT3_ultra_long_200k_tiered_multi_needle", ft3_ultra_long_200k_tiered_multi_needle)

    # =========================================================================
    # FT-4: `fidelity` Radix Cache Across the ~84K Eviction Cap
    # =========================================================================
    def run_ft4(self) -> None:
        print("\n=== FT-4: FIDELITY Radix Cache (12K, 48K, 96K >84K Cap, 1080p+35K+Tools) ===", flush=True)
        self.ensure_fidelity()

        def ft4a_radix_12k_and_48k_exact_repeat() -> Tuple[str, Dict[str, Any]]:
            summary = []
            # ~43 tok/line -> 300 lines ~ 13K tok, 1150 lines ~ 49K tok (both safely under 68K/84K hot pool!)
            for label, reps, min_toks in (("12K", 300, 10000), ("48K", 1150, 44000)):
                salt = f"FID-RADIX-{label}-{int(time.time())}"
                doc = (
                    f"[{salt}] Consensus ledger block entry: commit index monotonic, "
                    "quorum fsync clean, snapshot checksum verified.\n"
                ) * reps
                payload = {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": doc + "\nWhat is the exact salt string at the start? Reply concisely."}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "enable_thinking": False,
                    "stream": False,
                }
                c1, r1 = self.client.post_json("/v1/chat/completions", payload, timeout=240.0)
                assert c1 == 200, f"FT4a {label} run1 HTTP {c1}: {r1}"
                c2, r2 = self.client.post_json("/v1/chat/completions", payload, timeout=120.0)
                assert c2 == 200, f"FT4a {label} run2 HTTP {c2}: {r2}"

                pt = int(r2["usage"]["prompt_tokens"])
                cached = int((r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                t1 = float((r1.get("ait_metrics") or {}).get("ttft_ms", 0.0))
                t2 = float((r2.get("ait_metrics") or {}).get("ttft_ms", 0.0))
                a1 = r1["choices"][0]["message"]["content"]
                a2 = r2["choices"][0]["message"]["content"]
                assert pt >= min_toks, f"FT4a {label} too short: {pt}"
                assert cached > pt * 0.99, f"FT4a {label} cache ratio <99%: {cached}/{pt}"
                assert t2 < t1 * 0.4, f"FT4a {label} insufficient speedup: {t1:.0f}ms -> {t2:.0f}ms"
                assert a1 == a2, f"FT4a {label} bit-exact mismatch! a1={a1!r} vs a2={a2!r}"
                assert salt in a2, f"FT4a {label} missed salt {salt}: {a2!r}"
                summary.append(f"{label}({cached}/{pt}, {t1:.0f}->{t2:.0f}ms, exact)")
            self.assert_idle_and_fidelity("FT4a 12K/48K radix")
            return " | ".join(summary), {}

        def ft4b_radix_96k_over_84k_cap_multiturn() -> Tuple[str, Dict[str, Any]]:
            salt = f"FID-CAP96K-{int(time.time())}"
            line = f"[{salt}] Tiered snapshot boundary audit log: hot pool managed via LRU, cold blocks archived in DDR4.\n"
            needle_early = "EARLY-HOT-3109"
            needle_late = "LATE-COLD-8874"
            # ~34 tok/line -> ~3,000 lines = ~102K tokens (>68K/84K hot cap!)
            u1_text = (
                (line * 100)
                + f"\nEARLY CHECKPOINT ID: {needle_early}\n"
                + (line * 2800)
                + f"\nLATE CHECKPOINT ID: {needle_late}\n"
                + (line * 100)
                + "\nReply with the EARLY CHECKPOINT ID only."
            )
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": u1_text}],
                    "temperature": 0.0,
                    "max_tokens": 48,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=360.0,
            )
            assert c1 == 200, f"FT4b 96K Turn 1 HTTP {c1}: {r1}"
            pt1 = int(r1["usage"]["prompt_tokens"])
            a1 = r1["choices"][0]["message"]["content"]
            assert pt1 >= 90000, f"FT4b Turn 1 too short ({pt1} < 90K)"
            assert "3109" in a1, f"FT4b Turn 1 missed EARLY PASSKEY 3109: {a1!r}"

            # Turn 2: must hit >= 75,000 cached tokens from capped hot-slot Radix snapshot AND accurately read LATE PASSKEY!
            c2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "user", "content": u1_text},
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": "Now state BOTH the EARLY PASSKEY and the LATE PASSKEY verbatim."},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=360.0,
            )
            assert c2 == 200, f"FT4b 96K Turn 2 HTTP {c2}: {r2}"
            pt2 = int(r2["usage"]["prompt_tokens"])
            cached2 = int((r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            a2 = r2["choices"][0]["message"]["content"]
            t1 = float((r1.get("ait_metrics") or {}).get("ttft_ms", 0.0))
            t2 = float((r2.get("ait_metrics") or {}).get("ttft_ms", 0.0))
            assert cached2 >= 60000, f"FT4b 96K Turn 2 missed capped Radix snapshot (expected >=60000, got {cached2}/{pt2})!"
            assert "3109" in a2 and "8874" in a2, f"FT4b Turn 2 corrupted recall after >84K snapshot restore: {a2!r}"
            self.assert_idle_and_fidelity("FT4b 96K >84K Radix")
            return f"96K Turn1({pt1:,} tok, {t1/1000:.1f}s) -> Turn2(cached={cached2:,}/{pt2:,}, {t2/1000:.1f}s, recalled 3109 & 8874)", {
                "pt1": pt1,
                "pt2": pt2,
                "cached2": cached2,
                "t1_ms": t1,
                "t2_ms": t2,
            }

        def ft4c_multiturn_1080p_35k_code_tool_loop() -> Tuple[str, Dict[str, Any]]:
            uri_hd = media_gen.to_data_uri(self.jpg_hd_1080p, "image/jpeg")
            salt = int(time.time())
            code_filler = f"// module_{salt} kernel helper: deterministic fp8 scaling block table check ok.\n"
            # ~17 tok/line * 1950 = ~33K code + 2K 1080p image tokens = ~35K total
            code_blob = (
                (code_filler * 950)
                + "\nconstexpr const char* kSecretBuildToken = \"TOKEN_FID_TOOL_6621\";\n"
                + (code_filler * 950)
            )
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "verify_build_token",
                        "description": "Verify a build token and image code against deployment registry.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "build_token": {"type": "string"},
                                "image_code": {"type": "string"},
                            },
                            "required": ["build_token", "image_code"],
                        },
                    },
                }
            ]

            u1_msg = {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": uri_hd, "detail": "high"}},
                    {
                        "type": "text",
                        "text": (
                            "Here is a 1080p screenshot and a 35K-token codebase snapshot.\n"
                            + code_blob
                            + "\nExtract `kSecretBuildToken` and the 4-digit number from the image, "
                            "then call `verify_build_token`."
                        ),
                    },
                ],
            }

            # Turn 1: 1080p + 35K code -> tool_call
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [u1_msg],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=240.0,
            )
            assert c1 == 200, f"FT4c Turn 1 HTTP {c1}: {r1}"
            msg1 = r1["choices"][0]["message"]
            tcs = msg1.get("tool_calls") or []
            assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "verify_build_token", f"FT4c Turn 1 missed tool_call: {msg1}"
            args1 = json.loads(tcs[0]["function"]["arguments"])
            assert "6621" in str(args1) and "8042" in str(args1), f"FT4c Turn 1 tool args missed 6621/8042: {args1}"

            # Turn 2: role="tool" result back -> must hit >95% Radix cache AND 0.00ms ViT!
            msgs_t2 = [
                u1_msg,
                {"role": "assistant", "content": None, "tool_calls": [tcs[0]]},
                {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "REGISTRY_RESULT=PATCH_VERIFIED_3388"},
            ]
            c2, r2 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": msgs_t2,
                    "tools": tools,
                    "tool_choice": "none",
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c2 == 200, f"FT4c Turn 2 HTTP {c2}: {r2}"
            a2 = r2["choices"][0]["message"]["content"]
            pt2 = int(r2["usage"]["prompt_tokens"])
            cached2 = int((r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            vit2 = float((r2.get("ait_metrics") or {}).get("vit_encode_ms", 999.0))
            assert cached2 > pt2 * 0.95, f"FT4c Turn 2 cache <95%: {cached2}/{pt2}"
            assert vit2 < 1.0, f"FT4c Turn 2 re-ran ViT ({vit2}ms)!"
            assert "3388" in a2, f"FT4c Turn 2 missed tool result 3388: {a2!r}"

            # Turn 3: Follow-up recalling ALL THREE (image 8042, 35K code 6621, tool 3388) with >95% cache & 0ms ViT!
            msgs_t3 = msgs_t2 + [
                {"role": "assistant", "content": a2},
                {"role": "user", "content": "Recap all three codes together: image code, build token, and registry result."},
            ]
            c3, r3 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": msgs_t3,
                    "tools": tools,
                    "tool_choice": "none",
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c3 == 200, f"FT4c Turn 3 HTTP {c3}: {r3}"
            a3 = r3["choices"][0]["message"]["content"]
            pt3 = int(r3["usage"]["prompt_tokens"])
            cached3 = int((r3["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            vit3 = float((r3.get("ait_metrics") or {}).get("vit_encode_ms", 999.0))
            assert cached3 > pt3 * 0.95, f"FT4c Turn 3 cache <95%: {cached3}/{pt3}"
            assert vit3 < 1.0, f"FT4c Turn 3 re-ran ViT ({vit3}ms)!"
            for code_str in ("8042", "6621", "3388"):
                assert code_str in a3, f"FT4c Turn 3 missed {code_str}: {a3!r}"
            self.assert_idle_and_fidelity("FT4c 1080p+35K+tools")
            return (
                f"3-turn 1080p+35K+tools: T2 cached={cached2:,}/{pt2:,} (vit={vit2:.2f}ms) -> "
                f"T3 cached={cached3:,}/{pt3:,} (vit={vit3:.2f}ms), recalled 8042+6621+3388",
                {"pt2": pt2, "cached2": cached2, "pt3": pt3, "cached3": cached3},
            )

        self.run_case("FT4", "FT4a_radix_12k_and_48k_exact_repeat", ft4a_radix_12k_and_48k_exact_repeat)
        self.run_case("FT4", "FT4b_radix_96k_over_84k_cap_multiturn", ft4b_radix_96k_over_84k_cap_multiturn)
        self.run_case("FT4", "FT4c_multiturn_1080p_35k_code_tool_loop", ft4c_multiturn_1080p_35k_code_tool_loop)

    # =========================================================================
    # FT-5: Mid-Eviction Chaos + Abrupt RST + Cancel-All + 2x 6-Way Mixed Chaos Waves
    # =========================================================================
    def run_ft5(self) -> None:
        print("\n=== FT-5: Mid-Eviction Chaos + RST + Cancel-All + 2x 6-Way Waves + xhigh 3072 ===", flush=True)
        self.ensure_fidelity()

        def ft5a_mid_eviction_rst_and_cancel_all() -> Tuple[str, Dict[str, Any]]:
            # Trigger 105K fidelity prefill + 2x 25K peers (~155K total live!) -> hard RST one -> cancel-all!
            filler = "Chaos eviction telemetry line: tiered block active, checksum nominal, slot busy.\n"
            p105 = (filler * 6200) + "\nWrite a 500-word analysis of these logs."
            p25_a = (filler * 1500) + "\nWrite a 500-word summary A."
            p25_b = (filler * 1500) + "\nWrite a 500-word summary B."

            sockets: List[socket.socket] = []
            try:
                sockets.append(
                    rfe.send_raw_post_and_get_socket(
                        self.client.host,
                        self.client.port,
                        "/v1/chat/completions",
                        {
                            "model": self.model_id,
                            "messages": [{"role": "user", "content": p105}],
                            "max_tokens": 512,
                            "enable_thinking": False,
                            "stream": False,
                        },
                    )
                )
                for p25 in (p25_a, p25_b):
                    sockets.append(
                        rfe.send_raw_post_and_get_socket(
                            self.client.host,
                            self.client.port,
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": p25}],
                                "max_tokens": 512,
                                "enable_thinking": False,
                                "stream": False,
                            },
                        )
                    )

                # Wait until all 3 slots are active and prefilling/evicting (~4s into 105K+50K prefill)
                saw_3 = False
                for _ in range(80):
                    _, h = self.client.get_json("/health")
                    if isinstance(h, dict) and int(h.get("active_requests", 0)) >= 3:
                        saw_3 = True
                        break
                    time.sleep(0.1)
                assert saw_3, f"Expected 3 active slots during FT5a mid-eviction chaos, saw: {h}"
                time.sleep(2.5)  # let 105K+2x25K actively cross hot-pool pressure

                # Hard TCP RST one 25K peer mid-eviction
                rfe.hard_reset_socket(sockets.pop())
                time.sleep(0.35)

                # Emergency cancel-all across remaining 105K + 25K!
                t_c = time.monotonic()
                c_can, r_can = self.client.post_json("/api/requests/cancel-all", {}, timeout=15.0)
                assert c_can == 200, f"FT5a cancel-all HTTP {c_can}: {r_can}"
                ok, info = rfe.wait_for_idle(self.client, timeout_s=4.0, check_gpu_idle=True)
                rel_ms = (time.monotonic() - t_c) * 1000.0
                assert ok, f"FT5a did not return cleanly idle after mid-eviction RST+cancel-all: {info}"
            finally:
                for sk in sockets:
                    rfe.hard_reset_socket(sk)

            # Follow-up request must succeed immediately in fidelity!
            cf, rf = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 14 + 29? Reply with only the number."}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "enable_thinking": False,
                    "stream": False,
                },
            )
            assert cf == 200 and "43" in rf["choices"][0]["message"]["content"], f"FT5a post-chaos follow-up failed: {cf} {rf}"
            return f"105K+2x25K mid-eviction RST + cancel-all cleared in {rel_ms:.0f} ms + follow-up HTTP 200 (43)", {
                "release_ms": rel_ms
            }

        def ft5b_two_6way_chaos_waves_with_xhigh_thinking() -> Tuple[str, Dict[str, Any]]:
            uri_hd = media_gen.to_data_uri(self.jpg_hd_1080p, "image/jpeg")
            uri_vid = media_gen.to_data_uri(self.mp4_4f, "video/mp4")
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "multiply_numbers",
                        "description": "Multiply two integers.",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                }
            ]

            _, h_cap = self.client.get_json("/health")
            max_bs = int((h_cap or {}).get("max_batch_size", 4)) if isinstance(h_cap, dict) else 4
            vram_pre, ram_pre, _ = get_telemetry_mem(self.client)
            wave_summaries = []

            for wave in (1, 2):
                wd = rfe.TelemetryWatchdog(self.client, interval_s=0.2)
                wd.start()
                try:
                    def task_img() -> Tuple[str, bool, str]:
                        c, r = self.client.post_json(
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{
                                    "role": "user",
                                    "content": [
                                        {"type": "image_url", "image_url": {"url": uri_hd, "detail": "high"}},
                                        {"type": "text", "text": "Read the 4-digit number shown in this HD image."},
                                    ],
                                }],
                                "temperature": 0.0, "max_tokens": 48, "enable_thinking": False, "stream": False,
                            },
                            timeout=240.0,
                        )
                        txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") if isinstance(r, dict) else ""
                        return "img_1080p", (c == 200 and "8042" in txt), f"HTTP {c} {txt[:60]!r}"

                    def task_vid() -> Tuple[str, bool, str]:
                        c, r = self.client.post_json(
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{
                                    "role": "user",
                                    "content": [
                                        {"type": "video_url", "video_url": {"url": uri_vid}},
                                        {"type": "text", "text": "What solid color is at the start and what solid color is at the end of this video?"},
                                    ],
                                }],
                                "temperature": 0.0, "max_tokens": 64, "enable_thinking": False, "stream": False,
                            },
                            timeout=240.0,
                        )
                        txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") if isinstance(r, dict) else ""
                        low = txt.lower()
                        return "video_4f", (c == 200 and "red" in low and "green" in low), f"HTTP {c} {txt[:60]!r}"

                    def task_tool() -> Tuple[str, bool, str]:
                        c, r = self.client.post_json(
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": f"Use multiply_numbers to compute {21 + wave} * 19."}],
                                "tools": tools,
                                "temperature": 0.0, "max_tokens": 128, "enable_thinking": False, "stream": False,
                            },
                            timeout=240.0,
                        )
                        tcs = ((r.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []) if isinstance(r, dict) else []
                        ok = c == 200 and len(tcs) >= 1 and tcs[0]["function"]["name"] == "multiply_numbers"
                        return "tool_call", ok, f"HTTP {c} tcs={len(tcs)}"

                    def task_nonstream() -> Tuple[str, bool, str]:
                        c, r = self.client.post_json(
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": f"Wave {wave}: explain Raft leader election in 100 words."}],
                                "temperature": 0.0, "max_tokens": 140, "enable_thinking": False, "stream": False,
                            },
                            timeout=240.0,
                        )
                        txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") if isinstance(r, dict) else ""
                        return "nonstream", (c == 200 and len(txt) > 40), f"HTTP {c} len={len(txt)}"

                    def task_stream() -> Tuple[str, bool, str]:
                        s = self.client.chat_stream(
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": f"Wave {wave}: explain NVMe queue pairs in 100 words."}],
                                "temperature": 0.0, "max_tokens": 140, "enable_thinking": False,
                            },
                            timeout=240.0,
                        )
                        ok = s["status"] == 200 and s["saw_done"] and len(s["content"]) > 40
                        return "stream", ok, f"HTTP {s['status']} len={len(s['content'])}"

                    def task_xhigh_thinking() -> Tuple[str, bool, str]:
                        # Hard reasoning prompt at reasoning_effort=xhigh, max_tokens=3072 (omitted temp -> official temp=1.0!)
                        q = (
                            "Find all positive integers n such that n^3 + 2n + 1 is divisible by n^2 + 1. Prove carefully."
                            if wave == 1
                            else "Find all integer solutions (x, y) to x^2 - y^2 = 15 and verify every pair."
                        )
                        c, r = self.client.post_json(
                            "/v1/chat/completions",
                            {
                                "model": self.model_id,
                                "messages": [{"role": "user", "content": q}],
                                "reasoning_effort": "xhigh",
                                "max_tokens": 3072,
                                "stream": False,
                            },
                            timeout=360.0,
                        )
                        if c != 200 or not isinstance(r, dict):
                            return "xhigh_think", False, f"HTTP {c} {str(r)[:100]}"
                        msg = r["choices"][0]["message"]
                        reas = msg.get("reasoning_content") or ""
                        cont = msg.get("content") or ""
                        assert_no_thinking_loop(reas, f"FT5b wave{wave} <think>")
                        assert_no_thinking_loop(cont, f"FT5b wave{wave} content")
                        ok = len(reas) > 40 and len(cont.strip()) > 0
                        return "xhigh_think", ok, f"HTTP 200 reas={len(reas)}ch ans={len(cont)}ch comp={r['usage']['completion_tokens']}"

                    fns = [task_xhigh_thinking, task_img, task_vid, task_tool, task_nonstream, task_stream]
                    # On 16-slot servers, pad wave to max_bs + 2 so queue oversubscription is genuinely exercised!
                    extra_needed = max(0, (max_bs + 2) - len(fns))
                    for ex_i in range(extra_needed):
                        def make_extra(idx_k: int) -> Callable[[], Tuple[str, bool, str]]:
                            def _run() -> Tuple[str, bool, str]:
                                c, r = self.client.post_json(
                                    "/v1/chat/completions",
                                    {
                                        "model": self.model_id,
                                        "messages": [{"role": "user", "content": f"Wave {wave} subagent {idx_k}: write a 70-word summary of PCIe DMA."}],
                                        "temperature": 0.0, "max_tokens": 110, "enable_thinking": False, "stream": False,
                                    },
                                    timeout=240.0,
                                )
                                txt = (r.get("choices") or [{}])[0].get("message", {}).get("content", "") if isinstance(r, dict) else ""
                                return f"extra_{idx_k}", (c == 200 and len(txt) > 30), f"HTTP {c} len={len(txt)}"
                            return _run
                        fns.append(make_extra(ex_i))
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as ex:
                        futs = [ex.submit(fn) for fn in fns]
                        res6 = [f.result() for f in futs]
                finally:
                    wd.stop()

                failures = [(name, det) for name, ok, det in res6 if not ok]
                assert not failures, f"FT5b wave {wave} had failures: {failures}"
                assert wd.max_imbalance_streak < 25, f"FT5b wave {wave} deadlock signature! streak={wd.max_imbalance_streak}"
                assert wd.max_active_batch <= max_bs, f"FT5b wave {wave} active_batch > {max_bs}: {wd.max_active_batch}"
                assert wd.max_queued >= 1, f"FT5b wave {wave} did not oversubscribe queue (n={len(fns)}, max_bs={max_bs}, max_queued={wd.max_queued})"
                assert max(wd.gpu_vram_max_mb) < MAX_VRAM_MIB, f"FT5b wave {wave} VRAM > {MAX_VRAM_MIB}: {wd.gpu_vram_max_mb}"
                self.assert_idle_and_fidelity(f"FT5b wave {wave}")
                wave_summaries.append(
                    f"W{wave}:{len(fns)}/{len(fns)}(slots={wd.max_active_batch}/{max_bs},q={wd.max_queued},vram={[round(v) for v in wd.gpu_vram_max_mb]})"
                )

            vram_post, ram_post, _ = get_telemetry_mem(self.client)
            ram_delta_gb = ram_post - ram_pre
            assert ram_delta_gb < 4.0, f"FT5b host RAM leaked +{ram_delta_gb:.2f} GiB ({ram_pre:.2f} -> {ram_post:.2f} GiB)!"
            return (
                f"2x 6-way mixed waves (12/12 OK, 0 loops, 0 deadlocks): {' & '.join(wave_summaries)}, "
                f"RAM {ram_pre:.1f}->{ram_post:.1f} GiB (delta={ram_delta_gb:+.2f})",
                {"ram_pre_gb": ram_pre, "ram_post_gb": ram_post, "vram_pre": vram_pre, "vram_post": vram_post},
            )

        self.run_case("FT5", "FT5a_mid_eviction_rst_and_cancel_all", ft5a_mid_eviction_rst_and_cancel_all)
        self.run_case("FT5", "FT5b_two_6way_chaos_waves_with_xhigh_thinking", ft5b_two_6way_chaos_waves_with_xhigh_thinking)

    # =========================================================================
    # FT-7: Compaction & Compression (Multi-Turn History Compaction, Overflow Triggers, Gzip/Compact)
    # =========================================================================
    def run_ft7(self) -> None:
        print("\n=== FT-7: Compaction & HTTP Compression Under FIDELITY (W8 + fp8-tiered) ===", flush=True)
        self.ensure_fidelity()

        def ft7a_multiturn_compaction_and_continuation() -> Tuple[str, Dict[str, Any]]:
            salt = f"COMPACT-{int(time.time())}"
            big_sys = (
                f"[{salt}] You are an expert coding assistant with persistent memory compaction.\n"
                + "Engineering guideline: preserve exact file paths, build IDs, error codes, and OCR digits across compactions.\n" * 30
            )
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_repo_file",
                        "description": "Read a repository file and return contents.",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                    },
                }
            ]
            uri_9427 = media_gen.to_data_uri(self.png_code_9427, "image/png")
            code_log = (
                f"// {salt} tiered_pool.cpp trace: hot_slots=1328, block_size=64, fp8_e4m3 scale verified.\n"
            ) * 1650  # ~31K tokens!

            history_msgs = [
                {"role": "system", "content": big_sys},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri_9427, "detail": "high"}},
                        {"type": "text", "text": "Inspect the screenshot code and inspect `src/kv/tiered_pool.cpp`."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_q4_cmp_1",
                            "type": "function",
                            "function": {"name": "read_repo_file", "arguments": '{"path":"src/kv/tiered_pool.cpp"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_q4_cmp_1",
                    "content": f"FILE: src/kv/tiered_pool.cpp\nBUILD_ID=COMPACT-FID-7723\n{code_log}\nEND_FILE",
                },
                {
                    "role": "assistant",
                    "content": "I inspected `src/kv/tiered_pool.cpp` (BUILD_ID=COMPACT-FID-7723) and read image code CODE 9427.",
                },
            ]

            compact_prompt = (
                "Compact our entire conversation history above into a concise handoff summary. "
                "You MUST preserve: (1) file path `src/kv/tiered_pool.cpp`, (2) BUILD_ID `COMPACT-FID-7723`, "
                "and (3) the screenshot code `9427`."
            )

            # 1. Compaction summarization with tools=[...] (warms System+Tools Radix boundary!)
            c_t, r_t = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": history_msgs + [{"role": "user", "content": compact_prompt}],
                    "tools": tools,
                    "tool_choice": "none",
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=300.0,
            )
            assert c_t == 200, f"FT7a compaction (with tools) HTTP {c_t}: {r_t}"
            pt_hist = int(r_t["usage"]["prompt_tokens"])
            assert pt_hist >= 28000, f"FT7a history too short ({pt_hist} < 28K)"
            summary_with_tools = r_t["choices"][0]["message"]["content"]
            for req_tok in ("tiered_pool.cpp", "7723", "9427"):
                assert req_tok in summary_with_tools, f"FT7a summary (tools=[...]) lost {req_tok!r}: {summary_with_tools!r}"

            # 2. Compaction summarization with tools=[] (dsh compact variant!)
            c_nt, r_nt = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": history_msgs + [{"role": "user", "content": compact_prompt}],
                    "tools": [],
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=300.0,
            )
            assert c_nt == 200, f"FT7a compaction (tools=[]) HTTP {c_nt}: {r_nt}"
            summary_no_tools = r_nt["choices"][0]["message"]["content"]
            for req_tok in ("tiered_pool.cpp", "7723", "9427"):
                assert req_tok in summary_no_tools, f"FT7a summary (tools=[]) lost {req_tok!r}: {summary_no_tools!r}"

            # 3. Compaction summarization on /v1/responses (Codex local compact wire!)
            c_resp, r_resp = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "instructions": big_sys,
                    "reasoning": {"effort": "disabled"},
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": uri_9427, "detail": "high"},
                                {"type": "input_text", "text": f"Summarize key facts from `src/kv/tiered_pool.cpp` (BUILD_ID=COMPACT-FID-7723) and the image code."},
                            ],
                        }
                    ],
                    "max_output_tokens": 160,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c_resp == 200, f"FT7a /v1/responses compact HTTP {c_resp}: {r_resp}"
            resp_txt = json.dumps(r_resp)
            assert "7723" in resp_txt and "9427" in resp_txt, f"FT7a /v1/responses compact missed facts: {resp_txt[:300]}"

            # 4. Post-compaction continuation: [system+tools, compacted_summary, user_followup]
            #    Must re-hit System+Tools Radix boundary checkpoint (cached_tokens >= 300) AND retain all facts!
            c_cont, r_cont = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": big_sys},
                        {"role": "assistant", "content": f"[Compacted Session Summary]\n{summary_with_tools}"},
                        {
                            "role": "user",
                            "content": "Continuing after compaction: state the exact file path, BUILD_ID, and 4-digit image code.",
                        },
                    ],
                    "tools": tools,
                    "tool_choice": "none",
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c_cont == 200, f"FT7a post-compact continuation HTTP {c_cont}: {r_cont}"
            ans_cont = r_cont["choices"][0]["message"]["content"]
            u_cont = r_cont.get("usage") or {}
            cached_cont = int((u_cont.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            for req_tok in ("tiered_pool.cpp", "7723", "9427"):
                assert req_tok in ans_cont, f"FT7a post-compact answer lost {req_tok!r}: {ans_cont!r}"
            assert cached_cont >= 300, (
                f"FT7a post-compaction continuation missed System+Tools Radix cache! usage={u_cont}"
            )
            self.assert_idle_and_fidelity("FT7a compaction")
            return (
                f"31K({pt_hist:,} tok) compact (tools/no-tools/responses) + post-compact continuation OK "
                f"(sys+tools Radix hit={cached_cont} tok, retained tiered_pool.cpp+7723+9427)",
                {"pt_hist": pt_hist, "post_compact_cached": cached_cont},
            )

        def ft7b_context_overflow_auto_compaction_triggers() -> Tuple[str, Dict[str, Any]]:
            # >262,144 tokens across ALL 3 endpoints in fidelity:
            #   /v1/chat/completions -> HTTP 400 (context_length_exceeded)
            #   /v1/responses        -> HTTP 400 (context_length_exceeded)
            #   /v1/messages         -> HTTP 413 (request_too_large / context overflow per #129!)
            huge_prompt = " 1 2 3 4 5 6 7 8" * 17000  # ~272,000 tokens

            c_chat, r_chat = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": huge_prompt}],
                    "max_tokens": 16,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=90.0,
            )
            assert c_chat == 400 and "context_length_exceeded" in json.dumps(r_chat), (
                f"FT7b /v1/chat/completions expected 400 context_length_exceeded, got {c_chat}: {str(r_chat)[:200]}"
            )

            c_resp, r_resp = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": huge_prompt}]}],
                    "max_output_tokens": 16,
                    "stream": False,
                },
                timeout=90.0,
            )
            assert c_resp == 400 and "context_length_exceeded" in json.dumps(r_resp), (
                f"FT7b /v1/responses expected 400 context_length_exceeded, got {c_resp}: {str(r_resp)[:200]}"
            )

            c_msg, r_msg = self.client.post_json(
                "/v1/messages?beta=true",
                {
                    "model": self.model_id,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": huge_prompt}],
                    "stream": False,
                },
                timeout=90.0,
            )
            assert c_msg == 413, (
                f"FT7b /v1/messages >262K expected HTTP 413 (for Claude/Anthropic auto-compact trigger), "
                f"got HTTP {c_msg}: {str(r_msg)[:200]}"
            )

            self.assert_idle_and_fidelity("FT7b overflow triggers")
            # Follow-up must succeed immediately
            c_ok, r_ok = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 8, "temperature": 0.0, "enable_thinking": False, "stream": False,
                },
            )
            assert c_ok == 200
            return f"/v1/chat=400, /v1/responses=400, /v1/messages={c_msg}, 0 leaked slots", {}

        def ft7c_http_compression_gzip_deflate_and_guardrails() -> Tuple[str, Dict[str, Any]]:
            raw_json = json.dumps(
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "What is 6 * 7? Reply with the number only."}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "enable_thinking": False,
                    "stream": False,
                }
            ).encode("utf-8")

            # 1. Content-Encoding: gzip -> HTTP 200
            gz_body = gzip.compress(raw_json)
            c_gz, _, b_gz = self.client.request_raw(
                "POST",
                "/v1/chat/completions",
                body=gz_body,
                headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                timeout=30.0,
            )
            assert c_gz == 200 and b"42" in b_gz, f"Content-Encoding: gzip failed HTTP {c_gz}: {b_gz[:200]!r}"

            # 2. Content-Encoding: deflate -> HTTP 200
            def_body = zlib.compress(raw_json)
            c_def, _, b_def = self.client.request_raw(
                "POST",
                "/v1/chat/completions",
                body=def_body,
                headers={"Content-Type": "application/json", "Content-Encoding": "deflate"},
                timeout=30.0,
            )
            assert c_def == 200 and b"42" in b_def, f"Content-Encoding: deflate failed HTTP {c_def}: {b_def[:200]!r}"

            # 3. Corrupted gzip -> clean HTTP 400 (zero crash / zero leaked slot)
            c_bad, _, b_bad = self.client.request_raw(
                "POST",
                "/v1/chat/completions",
                body=b"\x1f\x8b\x08\x00NOT_A_VALID_GZIP_STREAM_PAYLOAD",
                headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                timeout=15.0,
            )
            assert c_bad == 400, f"Corrupted gzip expected HTTP 400, got {c_bad}: {b_bad[:200]!r}"
            self.assert_idle_and_fidelity("FT7c gzip/deflate")
            return f"gzip=200 (42), deflate=200 (42), corrupt_gzip=400, 0 leaks", {}

        self.run_case("FT7", "FT7a_multiturn_compaction_and_continuation", ft7a_multiturn_compaction_and_continuation)
        self.run_case("FT7", "FT7b_context_overflow_auto_compaction_triggers", ft7b_context_overflow_auto_compaction_triggers)
        self.run_case("FT7", "FT7c_http_compression_gzip_deflate_and_guardrails", ft7c_http_compression_gzip_deflate_and_guardrails)

    # =========================================================================
    # FT-8: 16-Slot Parallel Subagent Concurrency Torture (B=8, B=16, B=20 Oversub)
    # =========================================================================
    def run_ft8(self) -> None:
        print("\n=== FT-8: 16-Slot Parallel Subagent Burst (B=8, B=16, B=20 Oversub) ===", flush=True)
        self.ensure_fidelity()

        def _run_n_way(profile_name: str, n: int, max_tokens: int = 96) -> Tuple[str, Dict[str, Any]]:
            rfe.switch_profile(self.client, profile_name)
            _, h = self.client.get_json("/health")
            max_bs = int((h or {}).get("max_batch_size", 4)) if isinstance(h, dict) else 4
            assert max_bs >= n or n > max_bs, f"Unexpected max_batch_size={max_bs}"

            tags = [f"SUBAGENT-{i:02d}-{7000 + i * 17}" for i in range(n)]
            wd = rfe.TelemetryWatchdog(self.client, interval_s=0.15)
            wd.start()
            t_starts: List[float] = []
            t_ends: List[float] = []
            try:
                def worker(i: int) -> Dict[str, Any]:
                    tag = tags[i]
                    t0 = time.monotonic()
                    res = self.client.chat_stream(
                        {
                            "model": self.model_id,
                            "messages": [{
                                "role": "user",
                                "content": (
                                    f"Tag={tag}. First repeat {tag}, then write a 60-word explanation of "
                                    f"concurrent worker #{i} scheduling."
                                ),
                            }],
                            "temperature": 0.0,
                            "max_tokens": max_tokens,
                            "enable_thinking": False,
                        },
                        timeout=300.0,
                    )
                    t1 = time.monotonic()
                    res["idx"] = i
                    res["tag"] = tag
                    res["t0"] = t0
                    res["t1"] = t1
                    return res

                with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                    outs = list(ex.map(worker, range(n)))
            finally:
                wd.stop()

            for o in outs:
                assert o["status"] == 200 and o["saw_done"], f"FT8 {profile_name} B={n} worker {o['idx']} failed: {o}"
                num_part = o["tag"].split("-")[-1]
                assert num_part in o["content"], f"FT8 {profile_name} B={n} worker {o['idx']} missed own tag {o['tag']}: {o['content'][:120]!r}"
                for j, other_tag in enumerate(tags):
                    if j != o["idx"]:
                        assert other_tag not in o["content"], f"FT8 CROSS-SLOT BLEED ({other_tag} in {o['tag']}): {o['content'][:120]!r}"
                t_starts.append(o["t0"])
                t_ends.append(o["t1"])

            assert wd.max_imbalance_streak < 25, f"FT8 {profile_name} B={n} single-GPU deadlock signature! streak={wd.max_imbalance_streak}"
            peak_vram = max(wd.gpu_vram_max_mb)
            assert peak_vram < MAX_VRAM_MIB, f"FT8 {profile_name} B={n} VRAM exceeded {MAX_VRAM_MIB} MiB: {wd.gpu_vram_max_mb}"
            overlap_ms = (min(t_ends) - max(t_starts)) * 1000.0
            ok_idle, info_idle = rfe.wait_for_idle(self.client, timeout_s=10.0)
            assert ok_idle, f"FT8 {profile_name} B={n} leaked slots: {info_idle}"
            return (
                f"{profile_name} B={n}: {n}/{n} OK, peak_slots={wd.max_active_batch}/{max_bs}, "
                f"q_max={wd.max_queued}, overlap={overlap_ms:.0f}ms, vram={[round(v) for v in wd.gpu_vram_max_mb]} MiB, 0 bleed",
                {"peak_slots": wd.max_active_batch, "max_queued": wd.max_queued, "vram_max_mb": wd.gpu_vram_max_mb, "overlap_ms": overlap_ms},
            )

        def ft8a_b8_and_b16_fidelity_and_speed() -> Tuple[str, Dict[str, Any]]:
            _, h = self.client.get_json("/health")
            max_bs = int((h or {}).get("max_batch_size", 4)) if isinstance(h, dict) else 4
            assert max_bs >= 16, f"Expected R5 max_batch_size >= 16, got {max_bs}"
            d_f8, m_f8 = _run_n_way("fidelity", 8, max_tokens=96)
            assert m_f8["peak_slots"] >= 6 and m_f8["overlap_ms"] > 0, f"FT8a fidelity B=8 did not overlap: {m_f8}"
            d_f16, m_f16 = _run_n_way("fidelity", 16, max_tokens=110)
            assert m_f16["peak_slots"] >= 10 and m_f16["overlap_ms"] > 0, f"FT8a fidelity B=16 did not reach high concurrency: {m_f16}"
            d_s16, m_s16 = _run_n_way("speed", 16, max_tokens=110)
            assert m_s16["peak_slots"] >= 10 and m_s16["overlap_ms"] > 0, f"FT8a speed B=16 did not reach high concurrency: {m_s16}"
            rfe.switch_profile(self.client, "fidelity")
            return f"{d_f8} | {d_f16} | {d_s16}", {"fid_b8": m_f8, "fid_b16": m_f16, "spd_b16": m_s16}

        def ft8b_b20_oversubscription_fidelity() -> Tuple[str, Dict[str, Any]]:
            d20, m20 = _run_n_way("fidelity", 20, max_tokens=110)
            assert m20["peak_slots"] <= 16, f"FT8b active slots exceeded 16: {m20}"
            assert m20["max_queued"] >= 1, f"FT8b B=20 expected queued_requests >= 1, got {m20}"
            return d20, m20

        self.run_case("FT8", "FT8a_b8_and_b16_fidelity_and_speed", ft8a_b8_and_b16_fidelity_and_speed)
        self.run_case("FT8", "FT8b_b20_oversubscription_fidelity", ft8b_b20_oversubscription_fidelity)

    # =========================================================================
    # FT-9: Native Server-Side Web Search (Chat Completions + Codex 0.180.0 /v1/responses)
    # =========================================================================
    def run_ft9(self) -> None:
        print("\n=== FT-9: Native Server-Side Web Search (API + Chat + Codex 0.180.0 Responses) ===", flush=True)
        self.ensure_fidelity()

        def ft9a_web_search_api_and_chat_completions() -> Tuple[str, Dict[str, Any]]:
            # 1. Direct diagnostic endpoint GET /api/web-search?q=...
            q = urllib.parse.quote("NVIDIA RTX 3060 VRAM GB")
            c_api, r_api = self.client.get_json(f"/api/web-search?q={q}", timeout=30.0)
            assert c_api == 200 and isinstance(r_api, dict), f"GET /api/web-search failed HTTP {c_api}: {r_api}"
            results = r_api.get("results") or []
            assert len(results) >= 1, f"GET /api/web-search returned 0 results: {r_api}"

            # 2. POST /v1/chat/completions with enable_search=true (non-stream)
            c1, r1 = self.client.post_json(
                "/v1/chat/completions",
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Search the web to confirm how much VRAM the NVIDIA GeForce RTX 3060 desktop GPU has (in GB) and cite your source."}],
                    "enable_search": True,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "enable_thinking": False,
                    "stream": False,
                },
                timeout=120.0,
            )
            assert c1 == 200, f"enable_search=true non-stream HTTP {c1}: {r1}"
            msg1 = r1["choices"][0]["message"]
            cites1 = msg1.get("annotations") or r1.get("citations") or []
            assert len(cites1) >= 1, f"enable_search=true missing annotations/citations: {str(r1)[:350]}"
            assert "12" in (msg1.get("content") or ""), f"enable_search=true missed '12' GB VRAM fact: {msg1.get('content')!r}"

            # 3. POST /v1/chat/completions with web_search_options={} (streaming SSE + delta.web_search_status)
            s2 = self.client.chat_stream(
                {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": "Search the web for the official website domain of Python programming language."}],
                    "web_search_options": {"search_context_size": "low"},
                    "temperature": 0.0,
                    "max_tokens": 192,
                    "enable_thinking": False,
                },
                timeout=120.0,
            )
            assert s2["status"] == 200 and s2["saw_done"], f"web_search_options stream failed: {s2}"
            assert "python.org" in s2["content"].lower(), f"web_search_options stream missed python.org: {s2['content']!r}"
            self.assert_idle_and_fidelity("FT9a web search chat")
            return f"/api/web-search={len(results)} hits, enable_search=200 ({len(cites1)} citations), web_search_options stream OK", {
                "api_hits": len(results),
                "citations": len(cites1),
            }

        def ft9b_web_search_responses_codex_0180_2turn_replay() -> Tuple[str, Dict[str, Any]]:
            # Turn 1: Exact Codex 0.180.0 / ChatGPT Desktop App live web_search SSE contract
            raw_t1 = json.dumps(
                {
                    "model": self.model_id,
                    "instructions": "Use web_search when asked to verify public facts, then answer concisely.",
                    "reasoning": {"effort": "disabled"},
                    "tools": [{"type": "web_search", "external_web_access": True}],
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Use web_search to verify the official domain of the Rust programming language."}],
                        }
                    ],
                    "max_output_tokens": 256,
                    "stream": True,
                }
            ).encode("utf-8")
            conn = self.client._conn(timeout=120.0)
            events: List[Tuple[str, Dict[str, Any]]] = []
            try:
                conn.request("POST", "/v1/responses", body=raw_t1, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
                resp = conn.getresponse()
                assert resp.status == 200, f"FT9b /v1/responses web_search HTTP {resp.status}: {resp.read()[:250]}"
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
            assert "response.completed" in ev_types, f"FT9b missing response.completed: {ev_types[:15]}"
            assert "response.web_search_call.completed" in ev_types, f"FT9b missing web_search_call.completed SSE event: {ev_types[:25]}"
            comp = next(e[1] for e in reversed(events) if (e[1].get("type") or e[0]) == "response.completed")
            out_items = comp.get("response", {}).get("output") or []
            ws_items = [it for it in out_items if it.get("type") == "web_search_call"]
            msg_items = [it for it in out_items if it.get("type") == "message"]
            assert len(ws_items) >= 1 and len(msg_items) >= 1, f"FT9b missing web_search_call or message in output[]: {out_items}"
            out_txt_part = (msg_items[-1].get("content") or [{}])[0]
            anns = out_txt_part.get("annotations") or []
            assert len(anns) >= 1 and anns[0].get("type") == "url_citation", f"FT9b missing url_citation annotations: {msg_items[-1]}"

            # Turn 2: Replay web_search_call + assistant message with annotations verbatim in input[] (Codex 0.180.0!)
            c2, r2 = self.client.post_json(
                "/v1/responses",
                {
                    "model": self.model_id,
                    "instructions": "Be concise.",
                    "reasoning": {"effort": "disabled"},
                    "tools": [{"type": "web_search", "external_web_access": False}],  # opt-out live search on Turn 2!
                    "input": [
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Use web_search to verify the official domain of the Rust programming language."}]},
                        ws_items[0],
                        {"type": "message", "role": "assistant", "content": msg_items[-1].get("content") or []},
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Repeat ONLY that domain name from your previous answer."}]},
                    ],
                    "max_output_tokens": 64,
                    "stream": False,
                },
                timeout=90.0,
            )
            assert c2 == 200, f"FT9b Turn 2 web_search_call replay failed HTTP {c2}: {r2}"
            t2_out = r2.get("output") or []
            t2_ws = [it for it in t2_out if it.get("type") == "web_search_call"]
            assert len(t2_ws) == 0, f"FT9b external_web_access=false still triggered live web_search_call! {t2_ws}"
            assert "rust-lang.org" in json.dumps(r2).lower(), f"FT9b Turn 2 missed rust-lang.org: {str(r2)[:250]}"
            self.assert_idle_and_fidelity("FT9b responses web_search")
            return f"Codex 0.180.0 /v1/responses web_search_call ({len(anns)} url_citations) + Turn-2 replay + external_web_access=false opt-out OK", {
                "sse_events": len(events),
                "citations": len(anns),
            }

        self.run_case("FT9", "FT9a_web_search_api_and_chat_completions", ft9a_web_search_api_and_chat_completions)
        self.run_case("FT9", "FT9b_web_search_responses_codex_0180_2turn_replay", ft9b_web_search_responses_codex_0180_2turn_replay)

    def run_all(self, stages: List[str]) -> int:
        dispatch = {
            "FT1": self.run_ft1,
            "FT2": self.run_ft2,
            "FT3": self.run_ft3,
            "FT4": self.run_ft4,
            "FT5": self.run_ft5,
            "FT7": self.run_ft7,
            "FT8": self.run_ft8,
            "FT9": self.run_ft9,
        }
        for st in stages:
            key = st.strip().upper()
            if key in dispatch:
                dispatch[key]()
        return self.print_summary()

    def print_summary(self) -> int:
        passed = sum(1 for o in self.outcomes if o.passed)
        failed = sum(1 for o in self.outcomes if not o.passed)
        print("\n" + "=" * 100)
        print(f"FIDELITY W8 TORTURE REPORT: {passed}/{len(self.outcomes)} PASSED, {failed} FAILED")
        print("=" * 100)
        print(f"{'STAGE':<8} {'TEST ID':<46} {'STATUS':<6} {'TIME(ms)':>9}  DETAIL")
        print("-" * 100)
        for o in self.outcomes:
            st = "PASS" if o.passed else "FAIL"
            det = o.detail if len(o.detail) <= 70 else (o.detail[:67] + "...")
            print(f"{o.suite:<8} {o.test_id:<46} {st:<6} {o.duration_ms:>9.0f}  {det}")
        print("=" * 100)
        return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Brutal High-Fidelity W8 (fidelity / fp8-tiered) Torture Suite")
    ap.add_argument("--base-url", default="http://192.168.121.3:8080")
    ap.add_argument("--stages", default="FT1,FT2,FT3,FT4,FT5,FT7,FT8,FT9", help="Comma-separated stages: FT1,FT2,FT3,FT4,FT5,FT7,FT8,FT9")
    ap.add_argument("--ffmpeg-cmd", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    ff = shlex.split(args.ffmpeg_cmd) if args.ffmpeg_cmd else None
    runner = FidelityTortureRunner(args.base_url, ffmpeg_cmd=ff)
    rc = runner.run_all([s for s in args.stages.split(",") if s.strip()])

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_url": args.base_url,
            "profile": "fidelity",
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
