#!/usr/bin/env python3
"""Ruthless post-E2E server & kernel log auditor for AnotherInferencetool.

Parses full `journalctl -u another-inference-tool.service --since <ts>` and `dmesg`
dumps collected during verbose E2E runs, summarizing `[ait-req]` telemetry and
flagging EVERY unexpected warning, fallback, CUDA Graph failure, Radix/KV-tier
anomaly, slow spike, or kernel/GPU error — even when HTTP tests passed!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


# Expected intentional negative-test / disconnect patterns (still counted & reported separately!)
EXPECTED_NEG_PATTERNS = [
    re.compile(r"\bhttp=400\b", re.I),
    re.compile(r"\bhttp=404\b", re.I),
    re.compile(r"malformed|invalid json|context_length_exceeded|empty messages|unsupported|corrupt|decode.*failed", re.I),
    re.compile(r"cancel=1|client disconnected|cancel-all", re.I),
]

# High-severity anomaly patterns (ANY hit must be inspected & explained or fixed!)
ANOMALY_RULES: List[Tuple[str, re.Pattern[str]]] = [
    ("cuda_graph_fallback", re.compile(r"cuda graph.*(fail|fell back|fallback)|graph_failed", re.I)),
    ("cuda_error", re.compile(r"cudaError|cublas|illegal memory|misaligned address|an illegal instruction", re.I)),
    ("radix_anomaly", re.compile(r"radix.*(fail|err|crc|corrupt|reject|mismatch|evict.*err|unpack.*fail|pack.*fail)", re.I)),
    ("kv_tier_anomaly", re.compile(r"(kv.?tier|tiered).*(fail|err|anom|leak|corrupt|overflow|stall|deadlock)", re.I)),
    ("vision_anomaly", re.compile(r"(vision|vit).*(fail|err|fallback|arena exhausted|overflow)", re.I)),
    ("mtp_fallback", re.compile(r"mtp.*(fail|fallback|disabled|reset.*err|drift)", re.I)),
    ("tool_parse_anomaly", re.compile(r"tool.?(call|parse).*(fail|warn|fallback|truncat|malformed)", re.I)),
    ("nan_or_inf", re.compile(r"\b(nan|-nan|inf|-inf)\b", re.I)),
    ("bogus_timing", re.compile(r"DECODE_LOOP total=0\.000 ms|\d{7,}\.\d+ tok/s")),
    ("http_5xx", re.compile(r"\bhttp=5\d\d\b|HTTP/1\.1 5\d\d", re.I)),
    ("generic_warn_err", re.compile(r"\b(warn|warning|error|fatal|assert|exception|segfault|abort)\b", re.I)),
]

DMESG_CRITICAL = re.compile(
    r"(NVRM: Xid|Xid \(PCI:|AER:.*(Corrected|Uncorrected|error|fatal)|oom-killer|Out of memory|Killed process|segfault|GPU has fallen off|thermal throttl)",
    re.I,
)

REQ_KV_RE = re.compile(r"(\w+)=([^\s]+)")


def parse_req_line(line: str) -> Dict[str, str]:
    idx = line.find("[ait-req]")
    if idx < 0:
        return {}
    tail = line[idx + len("[ait-req]") :]
    return dict(REQ_KV_RE.findall(tail))


def is_expected_negative(line: str) -> bool:
    return any(p.search(line) for p in EXPECTED_NEG_PATTERNS)


def audit_logs(journal_text: str, dmesg_text: str) -> Dict[str, Any]:
    lines = journal_text.splitlines()
    req_records: List[Dict[str, str]] = []
    http_counts: Counter[str] = Counter()
    profile_counts: Counter[str] = Counter()
    finish_counts: Counter[str] = Counter()
    slow_vit: List[Tuple[float, str]] = []
    slow_ttft: List[Tuple[float, str]] = []
    anomalies: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    expected_neg_hits: List[Tuple[int, str]] = []

    for lineno, line in enumerate(lines, start=1):
        # Detect concurrent stderr interleaving (timestamp/tag spliced mid-line!)
        msg_body = line.split("ait-server", 1)[-1]
        if ": " in msg_body:
            msg_body = msg_body.split(": ", 1)[1]
        if "[ait-" in msg_body and not re.match(r"^\[\d\d:\d\d:\d\d\.\d{3}\]\s+\[ait-", msg_body):
            anomalies["interleaved_stderr"].append((lineno, line))

        if "[ait-req]" in line:
            kv = parse_req_line(line)
            if kv:
                req_records.append(kv)
                http_counts[kv.get("http", "?")] += 1
                profile_counts[kv.get("profile", "?")] += 1
                finish_counts[kv.get("finish", "?")] += 1
                try:
                    vit_ms = float(kv.get("vit_ms", "0"))
                    if vit_ms >= 3500.0:
                        slow_vit.append((vit_ms, line))
                except ValueError:
                    pass
                try:
                    ttft_ms = float(kv.get("ttft_ms", "0"))
                    ptok = int(kv.get("prompt", "0"))
                    if ttft_ms >= 5000.0 and ptok < 8000:
                        slow_ttft.append((ttft_ms, line))
                except ValueError:
                    pass

        matched_any = False
        for tag, pat in ANOMALY_RULES:
            if pat.search(line):
                matched_any = True
                if tag in ("generic_warn_err", "vision_anomaly") and is_expected_negative(line):
                    expected_neg_hits.append((lineno, line))
                elif "libpng error:" in line or "vision_preproc failed" in line:
                    expected_neg_hits.append((lineno, line))
                else:
                    anomalies[tag].append((lineno, line))
                break
        if not matched_any and is_expected_negative(line) and "[ait-req]" not in line:
            expected_neg_hits.append((lineno, line))

    dmesg_hits: List[str] = []
    for dline in dmesg_text.splitlines():
        if DMESG_CRITICAL.search(dline):
            dmesg_hits.append(dline)

    return {
        "total_journal_lines": len(lines),
        "ait_req_count": len(req_records),
        "http_counts": dict(http_counts),
        "profile_counts": dict(profile_counts),
        "finish_counts": dict(finish_counts),
        "slow_vit_ge_2000ms": slow_vit,
        "slow_short_ttft_ge_5000ms": slow_ttft,
        "anomalies": {k: v for k, v in anomalies.items() if v},
        "expected_negative_or_cancel_lines": len(expected_neg_hits),
        "dmesg_critical_hits": dmesg_hits,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit verbose AnotherInferencetool server & dmesg logs")
    ap.add_argument("--journal", required=True, help="Path to dumped journalctl log")
    ap.add_argument("--dmesg", default="", help="Optional path to dumped dmesg log")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    j_txt = Path(args.journal).read_text(encoding="utf-8", errors="replace")
    d_txt = Path(args.dmesg).read_text(encoding="utf-8", errors="replace") if args.dmesg and Path(args.dmesg).exists() else ""

    rep = audit_logs(j_txt, d_txt)

    print("=" * 92)
    print("VERBOSE SERVER & KERNEL LOG AUDIT REPORT")
    print("=" * 92)
    print(f"Journal lines   : {rep['total_journal_lines']}")
    print(f"[ait-req] lines : {rep['ait_req_count']}")
    print(f"HTTP statuses   : {rep['http_counts']}")
    print(f"Profiles seen   : {rep['profile_counts']}")
    print(f"Finish reasons  : {rep['finish_counts']}")
    print(f"Expected 4xx/cancel log lines: {rep['expected_negative_or_cancel_lines']}")
    print(f"Slow ViT (>=3500ms)          : {len(rep['slow_vit_ge_2000ms'])}")
    print(f"Slow short TTFT (>=5000ms)   : {len(rep['slow_short_ttft_ge_5000ms'])}")
    print(f"Kernel dmesg critical hits   : {len(rep['dmesg_critical_hits'])}")
    print("-" * 92)

    total_anom = sum(len(v) for v in rep["anomalies"].values())
    if total_anom == 0 and not rep["dmesg_critical_hits"] and not rep["slow_vit_ge_2000ms"] and not rep["slow_short_ttft_ge_5000ms"]:
        print("STATUS: CLEAN (0 unexpected warnings/errors/fallbacks/Xids/slow spikes)")
    else:
        print(f"STATUS: FINDINGS DETECTED ({total_anom} journal anomalies, {len(rep['dmesg_critical_hits'])} dmesg hits)")
        for tag, items in rep["anomalies"].items():
            print(f"\n  [{tag}] ({len(items)} hits):")
            for ln, txt in items[:25]:
                print(f"    L{ln}: {txt[:220]}")
            if len(items) > 25:
                print(f"    ... ({len(items) - 25} more)")
        for vms, txt in rep["slow_vit_ge_2000ms"][:10]:
            print(f"\n  [slow_vit {vms:.1f}ms]: {txt[:220]}")
        for tms, txt in rep["slow_short_ttft_ge_5000ms"][:10]:
            print(f"\n  [slow_short_ttft {tms:.1f}ms]: {txt[:220]}")
        for dl in rep["dmesg_critical_hits"][:20]:
            print(f"\n  [dmesg]: {dl[:220]}")
    print("=" * 92)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")

    return 0 if (total_anom == 0 and not rep["dmesg_critical_hits"] and not rep["slow_vit_ge_2000ms"]) else 1


if __name__ == "__main__":
    sys.exit(main())
