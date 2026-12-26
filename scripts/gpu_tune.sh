#!/usr/bin/env bash
# Safe, headless, idempotent NVIDIA NVML GDDR6 Memory & GPC Core Clock Offset Tuner
# Zero X11 required — calls libnvidia-ml.so.1 directly via Python ctypes (driver >= 550 / 620.x).
#
# Why this exists on Dual RTX 3060 12GB (GA106 / sm_86):
#   CUDA compute workloads drop RTX 3060 into P2 state (7501 -> 7301 MHz GDDR6, -200 MHz).
#   Note on NVML units (verified on R620.70.10 / GA106):
#     nvmlDeviceSetMemClkVfOffset uses 2x GDDR6 effective transfer-rate MHz (same as nvidia-settings
#     GPUMemoryTransferRateOffset), so +400/+600/+800 MHz in nvidia-smi MEM clock corresponds to
#     +800/+1200/+1600 MHz in NVML MemClkVfOffset (lifting P2 7301 -> 7701 / 7901 / 8101 MHz).
#     --mem-offset accepts nvidia-smi memory clock MHz directly and converts cleanly (x2 for NVML).
#
# Usage:
#   scripts/gpu_tune.sh status [--gpus all|0,1] [--json]
#   sudo scripts/gpu_tune.sh apply [--mem-offset 600] [--gpc-offset 0] [--power-limit 0] [--gpus all|0,1]
#   sudo scripts/gpu_tune.sh reset [--gpus all|0,1]
#   scripts/gpu_tune.sh systemd-unit [--mem-offset 600] [--gpc-offset 0]

set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

exec python3 - "$SCRIPT_PATH" "$@" <<'PY'
import argparse
import ctypes
import json
import os
import sys

# NVML constants
NVML_SUCCESS = 0
NVML_ERROR_NOT_SUPPORTED = 3
NVML_ERROR_NO_PERMISSION = 4
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0
NVML_FEATURE_ENABLED = 1

# NVML v2 clock offsets struct (nvmlClockOffset_v1)
# Matches nvml.h (CUDA 12.6+ / R555+ / R620+):
#   typedef struct { unsigned int version; nvmlClockType_t type; nvmlPstates_t pstate; int clockOffsetMHz; }
class NvmlClockOffsetV1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("type", ctypes.c_uint),
        ("pstate", ctypes.c_uint),
        ("clockOffsetMHz", ctypes.c_int),
    ]

NVML_CLOCK_OFFSET_V1 = ctypes.sizeof(NvmlClockOffsetV1) | (1 << 24)


def load_nvml():
    for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            lib = ctypes.CDLL(name)
            return lib
        except OSError:
            continue
    print("ERROR: Could not load libnvidia-ml.so.1 (NVIDIA driver / NVML unavailable).", file=sys.stderr)
    sys.exit(2)


def nvml_err_str(lib, rc):
    fn = getattr(lib, "nvmlErrorString", None)
    if fn is not None:
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
        s = fn(rc)
        if s:
            return s.decode("utf-8", errors="replace")
    return f"NVML error code {rc}"


def get_fn(lib, name, argtypes, restype=ctypes.c_int):
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def parse_gpu_indices(spec, count):
    if spec == "all":
        return list(range(count))
    idxs = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        i = int(part)
        if i < 0 or i >= count:
            raise ValueError(f"GPU index {i} out of range [0..{count - 1}]")
        if i not in idxs:
            idxs.append(i)
    return idxs


def query_gpu(lib, idx):
    handle = ctypes.c_void_p()
    fn_get = get_fn(lib, "nvmlDeviceGetHandleByIndex_v2", [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)])
    if fn_get is None:
        fn_get = get_fn(lib, "nvmlDeviceGetHandleByIndex", [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)])
    rc = fn_get(idx, ctypes.byref(handle))
    if rc != NVML_SUCCESS:
        raise RuntimeError(f"nvmlDeviceGetHandleByIndex({idx}): {nvml_err_str(lib, rc)}")

    name_buf = ctypes.create_string_buffer(96)
    fn_name = get_fn(lib, "nvmlDeviceGetName", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint])
    fn_name(handle, name_buf, 96)

    sm_clk = ctypes.c_uint(0)
    mem_clk = ctypes.c_uint(0)
    max_sm = ctypes.c_uint(0)
    max_mem = ctypes.c_uint(0)
    fn_clk = get_fn(lib, "nvmlDeviceGetClockInfo", [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)])
    fn_max_clk = get_fn(lib, "nvmlDeviceGetMaxClockInfo", [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)])
    if fn_clk:
        fn_clk(handle, NVML_CLOCK_SM, ctypes.byref(sm_clk))
        fn_clk(handle, NVML_CLOCK_MEM, ctypes.byref(mem_clk))
    if fn_max_clk:
        fn_max_clk(handle, NVML_CLOCK_SM, ctypes.byref(max_sm))
        fn_max_clk(handle, NVML_CLOCK_MEM, ctypes.byref(max_mem))

    pstate = ctypes.c_uint(99)
    fn_ps = get_fn(lib, "nvmlDeviceGetPerformanceState", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)])
    if fn_ps:
        fn_ps(handle, ctypes.byref(pstate))

    temp = ctypes.c_uint(0)
    fn_temp = get_fn(lib, "nvmlDeviceGetTemperature", [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)])
    if fn_temp:
        fn_temp(handle, NVML_TEMPERATURE_GPU, ctypes.byref(temp))

    pwr_mw = ctypes.c_uint(0)
    pwr_lim_mw = ctypes.c_uint(0)
    fn_pwr = get_fn(lib, "nvmlDeviceGetPowerUsage", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)])
    fn_plim = get_fn(lib, "nvmlDeviceGetEnforcedPowerLimit", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)])
    if fn_pwr:
        fn_pwr(handle, ctypes.byref(pwr_mw))
    if fn_plim:
        fn_plim(handle, ctypes.byref(pwr_lim_mw))

    pmode = ctypes.c_uint(0)
    fn_pm = get_fn(lib, "nvmlDeviceGetPersistenceMode", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)])
    if fn_pm:
        fn_pm(handle, ctypes.byref(pmode))

    mem_off = ctypes.c_int(0)
    mem_off_ok = False
    fn_get_mem = get_fn(lib, "nvmlDeviceGetMemClkVfOffset", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])
    if fn_get_mem and fn_get_mem(handle, ctypes.byref(mem_off)) == NVML_SUCCESS:
        mem_off_ok = True

    gpc_off = ctypes.c_int(0)
    gpc_off_ok = False
    fn_get_gpc = get_fn(lib, "nvmlDeviceGetGpcClkVfOffset", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)])
    if fn_get_gpc and fn_get_gpc(handle, ctypes.byref(gpc_off)) == NVML_SUCCESS:
        gpc_off_ok = True

    mem_min = ctypes.c_int(0)
    mem_max = ctypes.c_int(0)
    mem_bounds = None
    fn_mem_mm = get_fn(lib, "nvmlDeviceGetMemClkMinMaxVfOffset",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)])
    if fn_mem_mm and fn_mem_mm(handle, ctypes.byref(mem_min), ctypes.byref(mem_max)) == NVML_SUCCESS:
        mem_bounds = [mem_min.value, mem_max.value]

    gpc_min = ctypes.c_int(0)
    gpc_max = ctypes.c_int(0)
    gpc_bounds = None
    fn_gpc_mm = get_fn(lib, "nvmlDeviceGetGpcClkMinMaxVfOffset",
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)])
    if fn_gpc_mm and fn_gpc_mm(handle, ctypes.byref(gpc_min), ctypes.byref(gpc_max)) == NVML_SUCCESS:
        gpc_bounds = [gpc_min.value, gpc_max.value]

    return handle, {
        "gpu": idx,
        "name": name_buf.value.decode("utf-8", errors="replace"),
        "pstate": f"P{pstate.value}" if pstate.value <= 15 else "unknown",
        "sm_clock_mhz": sm_clk.value,
        "max_sm_clock_mhz": max_sm.value,
        "mem_clock_mhz": mem_clk.value,
        "max_mem_clock_mhz": max_mem.value,
        "mem_clock_offset_mhz": (mem_off.value // 2) if mem_off_ok else None,
        "mem_vf_offset_nvml_mhz": mem_off.value if mem_off_ok else None,
        "gpc_vf_offset_mhz": gpc_off.value if gpc_off_ok else None,
        "mem_vf_bounds_nvml_mhz": mem_bounds,
        "gpc_vf_bounds_mhz": gpc_bounds,
        "temp_c": temp.value,
        "power_w": round(pwr_mw.value / 1000.0, 1),
        "power_limit_w": round(pwr_lim_mw.value / 1000.0, 1),
        "persistence_mode": bool(pmode.value),
    }


def set_mem_offset(lib, handle, offset_mhz):
    fn = get_fn(lib, "nvmlDeviceSetMemClkVfOffset", [ctypes.c_void_p, ctypes.c_int])
    if fn is not None:
        rc = fn(handle, int(offset_mhz))
        if rc == NVML_SUCCESS:
            return "nvmlDeviceSetMemClkVfOffset"
        if rc != NVML_ERROR_NOT_SUPPORTED:
            raise RuntimeError(f"nvmlDeviceSetMemClkVfOffset({offset_mhz}): {nvml_err_str(lib, rc)}")
    # Fallback to NVML v2 ClockOffsets across P0 and P2
    fn_v2 = get_fn(lib, "nvmlDeviceSetClockOffsets", [ctypes.c_void_p, ctypes.POINTER(NvmlClockOffsetV1)])
    if fn_v2 is not None:
        for ps in (0, 2):
            cfg = NvmlClockOffsetV1(NVML_CLOCK_OFFSET_V1, NVML_CLOCK_MEM, ps, int(offset_mhz))
            rc = fn_v2(handle, ctypes.byref(cfg))
            if rc != NVML_SUCCESS and ps == 0:
                raise RuntimeError(f"nvmlDeviceSetClockOffsets(MEM, P{ps}, {offset_mhz}): {nvml_err_str(lib, rc)}")
        return "nvmlDeviceSetClockOffsets"
    raise RuntimeError("Driver exports neither nvmlDeviceSetMemClkVfOffset nor nvmlDeviceSetClockOffsets")


def set_gpc_offset(lib, handle, offset_mhz):
    fn = get_fn(lib, "nvmlDeviceSetGpcClkVfOffset", [ctypes.c_void_p, ctypes.c_int])
    if fn is not None:
        rc = fn(handle, int(offset_mhz))
        if rc == NVML_SUCCESS:
            return "nvmlDeviceSetGpcClkVfOffset"
        if rc != NVML_ERROR_NOT_SUPPORTED:
            raise RuntimeError(f"nvmlDeviceSetGpcClkVfOffset({offset_mhz}): {nvml_err_str(lib, rc)}")
    fn_v2 = get_fn(lib, "nvmlDeviceSetClockOffsets", [ctypes.c_void_p, ctypes.POINTER(NvmlClockOffsetV1)])
    if fn_v2 is not None:
        for ps in (0, 2):
            cfg = NvmlClockOffsetV1(NVML_CLOCK_OFFSET_V1, NVML_CLOCK_GRAPHICS, ps, int(offset_mhz))
            rc = fn_v2(handle, ctypes.byref(cfg))
            if rc != NVML_SUCCESS and ps == 0:
                raise RuntimeError(f"nvmlDeviceSetClockOffsets(GPC, P{ps}, {offset_mhz}): {nvml_err_str(lib, rc)}")
        return "nvmlDeviceSetClockOffsets"
    raise RuntimeError("Driver exports neither nvmlDeviceSetGpcClkVfOffset nor nvmlDeviceSetClockOffsets")


def ensure_persistence(lib, handle):
    fn_pm = get_fn(lib, "nvmlDeviceSetPersistenceMode", [ctypes.c_void_p, ctypes.c_uint])
    if fn_pm is not None:
        fn_pm(handle, NVML_FEATURE_ENABLED)


def set_power_limit(lib, handle, watts):
    fn_pl = get_fn(lib, "nvmlDeviceSetPowerManagementLimit", [ctypes.c_void_p, ctypes.c_uint])
    if fn_pl is None:
        raise RuntimeError("nvmlDeviceSetPowerManagementLimit unavailable")
    rc = fn_pl(handle, int(round(watts * 1000)))
    if rc != NVML_SUCCESS:
        raise RuntimeError(f"nvmlDeviceSetPowerManagementLimit({watts}W): {nvml_err_str(lib, rc)}")


def print_table(driver_ver, rows):
    print(f"NVIDIA Driver: {driver_ver}")
    for r in rows:
        mo = (
            f"{r['mem_clock_offset_mhz']:+d} MHz (nvml {r['mem_vf_offset_nvml_mhz']:+d})"
            if r["mem_clock_offset_mhz"] is not None
            else "n/a"
        )
        go = f"{r['gpc_vf_offset_mhz']:+d} MHz" if r["gpc_vf_offset_mhz"] is not None else "n/a"
        mb = f" nvml_mem_bounds={r['mem_vf_bounds_nvml_mhz']}" if r["mem_vf_bounds_nvml_mhz"] else ""
        gb = f" gpc_bounds={r['gpc_vf_bounds_mhz']}" if r["gpc_vf_bounds_mhz"] else ""
        print(
            f"  GPU {r['gpu']} ({r['name']}): {r['pstate']} | "
            f"SM {r['sm_clock_mhz']}/{r['max_sm_clock_mhz']} MHz (off {go}) | "
            f"MEM {r['mem_clock_mhz']}/{r['max_mem_clock_mhz']} MHz (off {mo}) | "
            f"{r['temp_c']}C | {r['power_w']}/{r['power_limit_w']}W | "
            f"PM={'ON' if r['persistence_mode'] else 'OFF'}{mb}{gb}"
        )


def main():
    script_path = sys.argv[1]
    parser = argparse.ArgumentParser(
        prog="gpu_tune.sh",
        description="Safe headless NVML GDDR6 memory & GPC core VF clock tuner (zero X11).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Read-only GPU clock, VF offset, temp, and power status")
    p_st.add_argument("--gpus", default="all", help="GPU indices: 'all' or comma-separated (e.g. '0,1')")
    p_st.add_argument("--json", action="store_true", help="Emit JSON output")

    p_ap = sub.add_parser("apply", help="Idempotently apply safe NVML memory/core VF clock offsets")
    p_ap.add_argument(
        "--mem-offset",
        type=int,
        default=600,
        help="Memory clock offset in nvidia-smi MHz (applied as 2x transfer-rate in NVML; default: +600 -> P2 7901 MHz)",
    )
    p_ap.add_argument("--gpc-offset", type=int, default=0, help="NVML GpcClk VF offset in MHz (default: 0)")
    p_ap.add_argument("--power-limit", type=float, default=0.0, help="Optional power limit in Watts (0 = unchanged)")
    p_ap.add_argument("--gpus", default="all", help="GPU indices: 'all' or comma-separated")
    p_ap.add_argument("--force", action="store_true", help="Bypass conservative safety guardrails")
    p_ap.add_argument("--json", action="store_true", help="Emit JSON output")

    p_rs = sub.add_parser("reset", help="Reset NVML memory & core VF clock offsets cleanly back to 0")
    p_rs.add_argument("--gpus", default="all", help="GPU indices: 'all' or comma-separated")
    p_rs.add_argument("--json", action="store_true", help="Emit JSON output")

    p_su = sub.add_parser("systemd-unit", help="Print a systemd unit template to persist verified clocks")
    p_su.add_argument("--mem-offset", type=int, default=600, help="Memory clock offset in nvidia-smi MHz")
    p_su.add_argument("--gpc-offset", type=int, default=0, help="GpcClk VF offset in MHz")
    p_su.add_argument("--gpus", default="all", help="GPU indices")
    p_su.add_argument("--script-path", default=script_path, help="Installed path of gpu_tune.sh")

    args = parser.parse_args(sys.argv[2:])

    if args.cmd == "systemd-unit":
        print(f"""# Install to /etc/systemd/system/ait-gpu-tune.service:
#   sudo cp <this-file> /etc/systemd/system/ait-gpu-tune.service
#   sudo systemctl daemon-reload && sudo systemctl enable --now ait-gpu-tune.service
[Unit]
Description=AnotherInferencetool Headless NVML GPU Clock Tuning
After=nvidia-persistenced.service multi-user.target
Before=another-inference-tool.service ait-server.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={args.script_path} apply --gpus {args.gpus} --mem-offset {args.mem_offset} --gpc-offset {args.gpc_offset}
ExecStop={args.script_path} reset --gpus {args.gpus}

[Install]
WantedBy=multi-user.target""")
        return 0

    if args.cmd == "apply" and not args.force:
        if not (-500 <= args.mem_offset <= 1000):
            print(
                f"ERROR: --mem-offset {args.mem_offset} outside safe range [-500, +1000] MHz "
                f"(nvidia-smi MEM clock, i.e. [-1000, +2000] NVML transfer-rate; use --force to override).",
                file=sys.stderr,
            )
            return 2
        if not (-200 <= args.gpc_offset <= 150):
            print(f"ERROR: --gpc-offset {args.gpc_offset} outside safe range [-200, +150] MHz (use --force to override).",
                  file=sys.stderr)
            return 2

    lib = load_nvml()
    fn_init = get_fn(lib, "nvmlInit_v2", []) or get_fn(lib, "nvmlInit", [])
    fn_shut = get_fn(lib, "nvmlShutdown", [])
    rc = fn_init()
    if rc != NVML_SUCCESS:
        print(f"ERROR: nvmlInit failed: {nvml_err_str(lib, rc)}", file=sys.stderr)
        return 1

    try:
        drv_buf = ctypes.create_string_buffer(80)
        fn_drv = get_fn(lib, "nvmlSystemGetDriverVersion", [ctypes.c_char_p, ctypes.c_uint])
        if fn_drv:
            fn_drv(drv_buf, 80)
        driver_ver = drv_buf.value.decode("utf-8", errors="replace")

        dev_cnt = ctypes.c_uint(0)
        fn_cnt = get_fn(lib, "nvmlDeviceGetCount_v2", [ctypes.POINTER(ctypes.c_uint)])
        if fn_cnt is None:
            fn_cnt = get_fn(lib, "nvmlDeviceGetCount", [ctypes.POINTER(ctypes.c_uint)])
        rc = fn_cnt(ctypes.byref(dev_cnt))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlDeviceGetCount: {nvml_err_str(lib, rc)}")

        idxs = parse_gpu_indices(args.gpus, dev_cnt.value)

        if args.cmd == "apply":
            nvml_mem_off = args.mem_offset * 2
            for i in idxs:
                handle, _ = query_gpu(lib, i)
                ensure_persistence(lib, handle)
                set_mem_offset(lib, handle, nvml_mem_off)
                set_gpc_offset(lib, handle, args.gpc_offset)
                if args.power_limit > 0.0:
                    set_power_limit(lib, handle, args.power_limit)
        elif args.cmd == "reset":
            for i in idxs:
                handle, _ = query_gpu(lib, i)
                set_mem_offset(lib, handle, 0)
                set_gpc_offset(lib, handle, 0)

        rows = [query_gpu(lib, i)[1] for i in idxs]
        if getattr(args, "json", False):
            print(json.dumps({"driver": driver_ver, "gpus": rows}, indent=2))
        else:
            print_table(driver_ver, rows)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if "Insufficient Permissions" in str(exc) or "NO_PERMISSION" in str(exc):
            print("HINT: Re-run with sudo (root / CAP_SYS_ADMIN required for NVML clock writes).", file=sys.stderr)
        return 1
    finally:
        if fn_shut:
            fn_shut()


if __name__ == "__main__":
    sys.exit(main())
PY
