#!/usr/bin/env python3
"""Verify the captured results without the model, CUDA, or a live service."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def check(condition, case):
    if not condition:
        raise ValueError(f"check failed in {case}")


def read(name):
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()]


def output(row, steps, cached, ref, case):
    check(row["finish"] == "length" and row["generated"] == 64, case)
    check(row["steps"] == steps and 0 <= row["acceptance"] <= 1, case)
    check((row["acceptance"] > 0) == (steps > 0), f"{case} actual draft activity")
    check(all(len(bytes.fromhex(row[k])) == 32 for k in ("prompt_sha256", "sha256")), case)
    check(row["recall"] and row["same"] and row["cached"] == cached, case)
    check(0 < row["first_content_ms"] <= row["second_content_ms"] <= row["wall_ms"], case)
    check(row["decode_tps"] > 0 and row["ttft_ms"] >= 0, case)
    for field in ("prompt", "prompt_sha256", "sha256"):
        check(row[field] == ref[field], f"{case} {field}")


def verify_replay(length, steps, variant="replay"):
    case = f"{'128k' if length == 131072 else '256k'}.k{steps}"
    cold = read("cold." + case)
    check([r["name"] for r in cold] == ["initial", "suffix"], case)
    for r in cold:
        check(r["prompt"] == length and r["profile"] == "fidelity" and r["kv_mode"] == "fp8-tiered", case)
        output(r, steps, 0, r, case)
    check(cold[0]["sha256"] != cold[1]["sha256"], case)
    check(cold[0]["prompt_sha256"] != cold[1]["prompt_sha256"], case)
    if length == 131072:
        base = read("baseline." + case)
        check([r["name"] for r in base] == ["initial", "exact1", "suffix"], case)
        for r in base:
            output(r, steps, 0 if r["name"] == "initial" else 94208, cold[int(r["name"] == "suffix")], case)
    rows = read(variant + "." + case)
    cut = (length - 1) // 2048 * 2048
    if length == 262080 and variant == "replay":
        verify_interruptions(rows[8:], cold, steps, length, cut)
        rows = rows[:8]
    check([r["name"] for r in rows] == ["initial", "exact1", "exact2", "exact3",
                                         "suffix", "suffix-exact", "original", "after-suffix"], case)
    for r, hit in zip(rows, [0, length, length, length, cut, length, cut, length]):
        check(r["profile"] == "fidelity" and r["kv_mode"] == "fp8-tiered", case)
        output(r, steps, hit, cold[int(r["name"].startswith("suffix"))], case)
    first, second, decode = (median(r[key] for r in rows[1:4])
                             for key in ("first_content_ms", "second_content_ms", "decode_tps"))
    print(f"{variant} {case}  exact {first:.2f} / {second:.2f} ms  {decode:.2f} tok/s  "
          f"edit {rows[4]['first_content_ms']:.2f} ms  initial {rows[0]['first_content_ms']:.2f} ms")
    return cold


def verify_live(ref):
    first, = read("live.256k.initial")
    repeat, = read("live.256k.repeat")
    check(first["usage"]["prompt_tokens"] == repeat["prompt"] == 262080, "live length")
    check(first["usage"]["completion_tokens"] == repeat["generated"] == 64, "live output")
    check(first["usage"]["prompt_cache_hit_tokens"] == 0 and repeat["cached"] == 94208, "live prefix")
    check(first["valid"] and first["exact"] and first["recall"] and repeat["recall"]
          and repeat["same"] and first["finish"] == repeat["finish"] == "length", "live recall")
    check(first["steps"] == first["metrics"]["mtp_accept_rate"] == repeat["acceptance"] == 0, "live K=0")
    check(first["prompt_sha256"] == ref["prompt_sha256"], "live prompt")
    check(first["response_sha256"] == repeat["sha256"] == ref["sha256"], "live response")


def verify_cpu():
    with (ROOT / "tokenizer.csv").open() as source:
        rows = list(csv.DictReader(source))
    check(len(rows) == 30, "CPU trials")
    for name in ("ledger_json", "zh_repeated", "cpp", "cjk_random", "short"):
        group = [r for r in rows if r["case"] == name]
        check(len({(r["bytes"], r["tokens"]) for r in group}) == 1, name)
        values = []
        for version, order in (("baseline", [1, 4, 6]), ("new", [2, 3, 5])):
            timings = [r for r in group if r["version"] == version]
            check([int(r["order"]) for r in timings] == order, name)
            values.append(median(float(r["median_ms"]) for r in timings))
        print(f"{name} {values[0]:.4f} -> {values[1]:.4f} ms")


def verify_isolation(steps, repair):
    variant = "repaired" if repair else "isolation"
    rows = read(f"{variant}.k{steps}")
    by_name = {r["name"]: r for r in rows}
    check(len(rows) == len(by_name), "unique test cases")
    cancel = by_name.pop("cancelled")
    check(cancel["steps"] == steps and cancel["cancelled_active"] == 1 and not cancel["cancelled_queued"],
          "one cancellation")
    expected = {"fresh": 0, "exact": 131072, "sample": 131072, "unrelated": 0,
                "after-unrelated": 94208, "back-to-greedy": 131072, "longer": 129024,
                "repeat-longer": 131073, "shorter": 94208, "repeat-shorter": 131072,
                "long-concurrent": 131072, "short-concurrent": 36, "after-concurrent": 94208,
                "after-cancel": 94208, "recovered": 131072, "other-mtp": 0,
                "back-to-original-mtp": 94208, "recovered-again": 131072}
    if repair:
        expected.update({"after-unrelated": 131072, "medium": 0, "short-again": 36,
                         "medium-again": by_name["medium"]["prompt"], "after-three": 131072})
    check(set(by_name) == set(expected), "isolation cases")
    reference = read(f"cold.128k.k{steps}")[0]
    for name, hit in expected.items():
        row = by_name[name]
        short = name in ("unrelated", "short-concurrent", "short-again")
        medium = name in ("medium", "medium-again")
        changed = name in ("longer", "repeat-longer")
        sample = name in ("sample", "after-unrelated")
        length = 36 if short else by_name["medium"]["prompt"] if medium else 131072 + int(changed)
        if medium:
            check(9216 < length < 9344, name)
        k = 0 if short else 4 if medium else 4 - steps if name == "other-mtp" else steps
        check(row["prompt"] == length and row["steps"] == k and row["cached"] == hit, name)
        check(row["same"] and (short or medium or row["recall"]), name)
        check(row["generated"] == 64 and row["finish"] == "length", name)
        ref = (by_name["unrelated"] if short else by_name["medium"] if medium else by_name["longer"] if changed
               else by_name["sample"] if sample else reference)
        check(row["sha256"] == ref["sha256"], name)


def verify_interruptions(rows, cold, steps, length, cut):
    case = f"interrupted k{steps}"
    check([r["name"] for r in rows] ==
          ["unrelated", "after-short", "medium", "unrelated-again", "edit-after-chats", "edited-exact"], case)
    for idx in (0, 2, 3):
        short = rows[idx]
        check(short["generated"] == 64 and short["finish"] == "length" and not short["acceptance"], case)
        check(9216 < short["prompt"] < 9344 if idx == 2 else short["prompt"] == 36, case)
    check(rows[0]["sha256"] == rows[3]["sha256"] != rows[2]["sha256"], case)
    for idx, hit, ref in ((1, length, 0), (4, cut, 1), (5, length, 1)):
        output(rows[idx], steps, hit, cold[ref], case)
    print(f"{case} repeat {rows[1]['first_content_ms']:.2f} ms, edit {rows[4]['first_content_ms']:.2f} ms")


def verify_retention():
    for name in ("old", "new"):
        with (ROOT / f"retained-{name}.csv").open() as source:
            rows = list(csv.DictReader(source))
        check(len(rows) == 18, name)
        for mode in ("unique", "replace", "oversize"):
            group = [r for r in rows if r["mode"] == mode]
            check([int(r["insertions"]) for r in group] == [0, 1, 1024, 2048, 3072, 4096], mode)
            check([int(r["ram_bytes"]) for r in group] ==
                  [0] + [0 if mode == "oversize" else 1024] * 5, mode)
            peaks = [int(r["peak_kib"]) for r in group]
            check(peaks == sorted(peaks) and peaks[0] > 0, mode)
            growth = peaks[-1] - peaks[1]
            check(growth < 1024 if name == "new" else growth > 120 * 1024, mode)
            print(f"{name} {mode} {peaks[1]} -> {peaks[-1]} KiB")


def result(row):
    check(len(bytes.fromhex(row["sha256"])) == 32 and row["finish"] == "length", row["name"])
    return row["prompt"], row["generated"], row["sha256"]


def verify_wide(profile, switch):
    case = ("switch." if switch else "") + profile + ".wide"
    header, *groups = read(case)
    sizes = [16] if switch else [8, 16]
    tokens = 32 if switch else 40
    check(header["engine"]["profile"] == profile and header["steps"] == [0, 4]
          and header["sizes"] == sizes and header["mixed_sampling"] != switch, case)
    expected = []
    for k in (0, 4):
        if k == 0 or not switch:
            expected.extend([(k, 1)] * 16)
        expected.extend((k, n) for n in sizes)
    check([(g["steps"], g["batch"]) for g in groups] == expected, case)
    solo = {}
    total = 0
    for group in groups:
        k, n = group["steps"], group["batch"]
        messages = group["messages"]
        check(len({r["name"] for r in messages}) == len(messages) == n, case)
        for r in messages:
            key = (0 if switch else k), r["name"]
            check(r["exact"] and r["generated"] == tokens and (k or not r["acceptance"]), case)
            if n == 1:
                check(key not in solo, key)
                solo[key] = result(r)
            else:
                check(solo[key] == result(r), key)
                total += 1
    print(f"{case} {total} replies matched solo references")
    return total


def verify_states(profile):
    header, *rows = read(profile + ".state")
    check(len(rows) == 33 and header["engine"]["profile"] == profile and header["require_full_hits"], profile)
    for i in range(3):
        group = {r["name"]: r for r in rows if r["trial"] == i}
        cold = group["cold"]
        check(len(group) == 11 and cold["cached"] == 0, profile)
        for name in ("repeat", "restored_greedy", "concurrent_greedy", "enable_draft",
                     "repeat_draft", "disable_draft"):
            check(result(group[name]) == result(cold), (profile, i, name))
        for name in ("restored_sample", "concurrent_sample"):
            check(result(group[name]) == result(group["resample"]), (profile, i, name))
        for name in ("repeat", "resample", "restored_greedy", "concurrent_greedy",
                     "concurrent_sample", "repeat_draft"):
            check(group[name]["cached"] == cold["prompt"], (profile, i, name))
    a, repeat, b, final = read(profile + ".prefix")
    check(a["sha256"] == repeat["sha256"] == final["sha256"] != b["sha256"]
          and not a["cached"] and not b["cached"] and repeat["cached"] == final["cached"] == a["prompt"], profile)


def verify_consistency(profile):
    header, *rows = read(profile + ".consistent")
    check(header["wide"] and header["engine"]["profile"] == profile and header["steps"] == [0, 4], profile)
    solo = {r["name"]: result(r) for r in rows if r["case"] == "solo"}
    sizes = {"b2": 2, "b3": 3, "b4": 4, "short_first": 2, "long_first": 2,
             "b5": 5, "b8": 8, "b16": 16}
    cases = [(k, name, i) for k in (0, 4) for name, n in sizes.items() for i in range(n)]
    check(len(solo) == 5 and len(rows) == len(cases) + len(solo), profile)
    check([(r["steps"], r["case"], r["index"]) for r in rows[len(solo):]] == cases, profile)
    for r in rows:
        check(r["exact"] and not r["cached"] and r["generated"] == 64 and
              result(r) == solo[r["name"]] and r["sha256"] == r["reference"], (profile, r["name"]))
    print(f"{profile} {len(cases)} uncached replies matched solo references")
    return len(cases)


def verify_cold(profile):
    base = read(f"../round4/opt.{profile}.native")[1:]
    solo = {r["name"]: result(r) for r in base}
    check(set(solo) == {"python", "moon"}, profile)
    for suffix, limit in (("native", 0), ("decode", 4)):
        name = f"{profile}.{suffix}"
        header, *rows = read(name)
        check(header["engine"]["profile"] == profile and header["engine"]["mtp_steps"] == limit
              and header["steps"] == 0 and header["tokens"] == 256, name)
        check(len(rows) == 8 and {(r["name"], r["trial"]) for r in rows} ==
              {(k, trial) for k in solo for trial in range(-1, 3)}, name)
        for row in rows:
            check(result(row) == solo[row["name"]] and row["cached"] == row["acceptance"] == 0
                  and row["decode_tps"] > 0, name)
        for key in solo:
            rates = [r["decode_tps"] for r in rows if r["trial"] >= 0 and r["name"] == key]
            print(f"{name} {key} median {median(rates):.2f} tok/s")
    references = {r["target"]: r for r in read(f"../round4/opt.{profile}.long")}
    long_rows = read(profile + ".long")
    check([r["target"] for r in long_rows] == [131072, 262080], profile)
    for row in long_rows:
        length = row["target"]
        ref, stats, usage = references[length], row["metrics"], row["usage"]
        for key in ("profile", "kv_mode", "steps", "prompt_sha256", "response_sha256", "max_context"):
            check(row[key] == ref[key], (profile, length, key))
        check(row["valid"] and row["exact"] and row["recall"] and row["finish"] == "length"
              and row["steps"] == stats["mtp_accept_rate"] == usage["prompt_cache_hit_tokens"] == 0
              and usage["prompt_tokens"] == length and usage["completion_tokens"] == 64
              and length + 64 <= row["max_context"] == 262144, (profile, length))
        check(abs(stats["prefill_tps"] - 1000 * length / stats["ttft_ms"]) < .001, (profile, length))
        print(f"{profile} {length} tokens prefill {stats['prefill_tps']:.2f}, "
              f"decode {stats['decode_tps']:.2f} tok/s, first {row['first_content_ms']:.2f} ms")


def verify_low_memory():
    rows = read("low-memory")
    check([r["name"] for r in rows] ==
          ["initial", "exact", "unrelated", "recompute", "recovered"], "low RAM cases")
    ref = read("cold.128k.k0")[0]
    for index, hit in ((0, 0), (1, 131072), (3, 0), (4, 131072)):
        output(rows[index], 0, hit, ref, "low RAM " + rows[index]["name"])
    check(result(rows[2]) == result(read("repaired.k0")[3]), "short interruption")


def verify_long_sampling():
    cold_header, *cold = read("cold.state")
    header, *rows = read("replay.state")
    check(cold_header["cold_only"] and cold_header["lengths"] == header["lengths"] == [98304],
          "long state config")
    check([r["name"] for r in cold] == ["cold", "resample", "enable_draft"] and
          all(not r["cached"] and r["prompt"] == 98352 and r["generated"] == 64 for r in cold),
          "long state control")
    check(result(cold[0]) == result(cold[2]) != result(cold[1]), "fresh sampling")
    group = {r["name"]: r for r in rows}
    check(len(rows) == len(group) == 11 and group["displace"]["prompt"] == 47, "long sample set")
    sampled = {"resample", "restored_sample", "concurrent_sample"}
    for name, row in group.items():
        if name == "displace":
            continue
        check(result(row) == result(cold[int(name in sampled)]), name)
        check(row["seed"] == (8765 if name in sampled else None), name)
        check(row["steps"] == (4 if name in ("enable_draft", "repeat_draft") else 0), name)
    for name in ("repeat", "resample", "restored_sample", "restored_greedy", "repeat_draft"):
        check(group[name]["cached"] == 98352, name)
    check(sorted(group[name]["cached"] for name in ("concurrent_greedy", "concurrent_sample")) ==
          [94208, 98352], "two long parallel streams")


def verify_stages():
    with (ROOT / "stages.csv").open() as source:
        records = list(csv.DictReader(source))
    check(len(records) == 4 and {(r["profile"], int(r["tokens"])) for r in records} ==
          {(p, n) for p in ("fidelity", "speed") for n in (131072, 262080)}, "stage coverage")
    parts = ("H2D", "PLE", "HC4", "DeltaNet", "QSA+Idx", "MoE", "AllReduce", "lm_head")
    for row in records:
        case = row["profile"], int(row["tokens"])
        calls = int(row["calls"])
        check(calls == (case[1] + 2047) // 2048, case)
        total = float(row["gpu_total/call"])
        wall = float(row["wall/call"])
        check(abs(sum(float(row[k]) for k in parts) - total) < .01, case)
        check(abs(total + float(row["host_overhead/call"]) - wall) < .01, case)
        match, = (r for r in read(case[0] + ".long") if r["target"] == case[1])
        check(abs(wall * calls - match["metrics"]["ttft_ms"]) < 100, case)


def verify_conversation(variant, steps):
    suffix = ".conversation" + (".k4" if steps else "")
    base, rows = read("cold" + suffix), read(variant + suffix)
    for items in (base, rows):
        check([r["name"] for r in items] == ["initial", "turn2", "turn3"], "chat turns")
        check(len({r["sha256"] for r in items}) == 3, "different turns")
    for index, (ref, row) in enumerate(zip(base, rows)):
        output(ref, steps, 0, ref, "conversation reference")
        if steps:
            k0 = read("cold.conversation")[index]
            check(ref["sha256"] == k0["sha256"] and ref["prompt_sha256"] == k0["prompt_sha256"],
                  "conversation MTP parity")
        hit = (base[index - 1]["prompt"] - int(variant == "early")) // 2048 * 2048 if index else 0
        output(row, steps, hit, ref, row["name"])
        print(f"{variant} k{steps} {row['name']} {hit}/{row['prompt']} "
              f"{ref['first_content_ms']:.2f} -> {row['first_content_ms']:.2f} ms")


def main():
    for length in (131072, 262080):
        baseline = verify_replay(length, 0)
        draft = verify_replay(length, 4)
        for ref, other in zip(baseline, draft):
            check(ref["prompt_sha256"] == other["prompt_sha256"] and
                  ref["sha256"] == other["sha256"], "MTP parity")
        if length == 262080:
            verify_live(baseline[0])
    for steps in (0, 4):
        verify_isolation(steps, False)
        verify_isolation(steps, True)
        verify_replay(262080, steps, "early")
    verify_conversation("early", 0)
    for steps in (0, 4):
        verify_conversation("replay", steps)
    verify_retention()
    matches = 0
    for profile in ("fidelity", "speed"):
        verify_states(profile)
        matches += verify_wide(profile, False)
        matches += verify_wide(profile, True)
        matches += verify_consistency(profile)
        verify_cold(profile)
    check(matches == 328, "number of concurrent replies")
    verify_low_memory()
    verify_long_sampling()
    verify_stages()
    verify_cpu()
    print("All stored output, timing and cache checks passed.")


if __name__ == "__main__":
    main()
