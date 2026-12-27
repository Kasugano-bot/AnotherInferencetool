#!/usr/bin/env python3
"""Check the published dual 3060 results offline with the Python standard library."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "round3"
PROFILES = ("fidelity", "speed")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(name, root=HERE):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def index(rows, *keys):
    by_key = {tuple(row[k] for k in keys): row for row in rows}
    require(len(rows) == len(by_key), f"duplicated {keys}")
    return by_key


def response(row):
    require(len(bytes.fromhex(row["sha256"])) == 32, "missing or invalid response digest")
    return tuple(row[k] for k in ("prompt", "generated", "finish", "sha256"))


def check_decode(profile):
    baseline = {}
    for version in ("base", "opt"):
        samples = {"python": [], "moon": []}
        for run in (0, 1):
            file = f"{version}.{profile}.decode{run}"
            header, *rows = read(file)
            require(header["engine"]["profile"] == profile and header["engine"]["max_batch_size"] == 16
                    and header["engine"]["mtp_steps"] == 4
                    and header["steps"] == 0 and header["tokens"] == 256 and header["repeats"] == 3, file)
            require(set(index(rows, "trial", "name")) ==
                    {(i, name) for i in range(-1, 3) for name in samples}, file)
            for row in rows:
                name = row["name"]
                require(row["cached"] == row["acceptance"] == 0 and row["generated"] == 256
                        and row["finish"] == "length" and row["decode_tps"] > 0
                        and response(row) == baseline.setdefault(name, response(row)), (file, name))
                if row["trial"] >= 0:
                    samples[name].append(row["decode_tps"])
        for name, rates in samples.items():
            require(len(rates) == 6, name)
            print(f"  {version}.{name} K=0, zero hits, n=6, median {median(rates):.2f}, "
                  f"range {min(rates):.2f}..{max(rates):.2f} tok/s")
        file = f"{version}.{profile}.native"
        header, *rows = read(file)
        require(header["engine"]["profile"] == profile and header["engine"]["max_batch_size"] == 16
                and header["engine"]["mtp_steps"] == header["steps"] == 0 and
                header["tokens"] == 256 and header["repeats"] == 3, file)
        require(set(index(rows, "trial", "name")) ==
                {(i, name) for i in range(-1, 3) for name in samples}, file)
        for row in rows:
            require(response(row) == baseline[row["name"]] and row["decode_tps"] > 0 and
                    row["cached"] == row["acceptance"] == 0, (file, row["name"]))
        for name in samples:
            rates = [r["decode_tps"] for r in rows if r["name"] == name and r["trial"] >= 0]
            print(f"  {file} {name} server K=0, n=3, median {median(rates):.2f} tok/s")


def check_long(profile):
    old, new = [index(read(f"opt.{profile}.long", root), "target") for root in (OLD, HERE)]
    require(old.keys() == {(4096,), (131072,), (262080,)} and new.keys() == old.keys() | {(32768,)}, "incomplete lengths")
    extra, = read(f"base.{profile}.32k")
    native, = read(f"opt.{profile}.32k")
    require(all(r["target"] == 32768 and r["exact"] for r in (extra, native)), f"32K control for {profile}")
    old[32768,] = extra
    for (n,), row in new.items():
        ref = old[n,]
        require(row["exact"], (profile, n, "response changed since the initial uncached run"))
        pair = (ref, native, row) if n == 32768 else (ref, row)
        for x in pair:
            u = x["usage"]
            metrics = x["metrics"]
            require(metrics["mtp_accept_rate"] == metrics["prefix_cache_hit_tokens"] == 0
                    and abs(metrics["prefill_tps"] - 1000 * n / metrics["ttft_ms"]) < .001
                    and metrics["decode_tps"] > 0, (profile, n))
            require(x["profile"] == profile and x["max_context"] == 262144 and x["steps"] == 0
                    and x["recall"] and x["valid"] and x["finish"] == "length" and
                    u["prompt_tokens"] == u["prompt_cache_miss_tokens"] == n
                    and u["prompt_cache_hit_tokens"] == 0 and u["completion_tokens"] == 64
                    and u["total_tokens"] == n + 64 <= x["max_context"], (profile, n))
        for sample in pair[1:]:
            require(all(ref[k] == sample[k] for k in ("kv_mode", "label", "rows", "prompt_sha256",
                                                      "response_sha256")), f"long mismatch at {n}")
        print(f"  {n:6d} in + 64 out", *(f"{x['metrics']['prefill_tps']:.1f} prefill, "
              f"{x['metrics']['decode_tps']:.1f} decode, {x['first_content_ms'] / 1000:.3f}s"
              for x in pair), sep=" | ")


def check_consistency(file, profile, count, differences=0):
    header, *rows = read(file)
    require(header["engine"]["profile"] == profile, file)
    sampled = header.get("temperature", 0) > 0
    refs = {(r["name"], r["steps"]): r for r in rows if r["case"] == "solo"}
    groups = [r for r in rows if r["case"] != "solo"]
    require(len(refs) == (10 if sampled else 5) and len(groups) == count
            and len(refs) + len(groups) == len(rows), file)
    index(rows, "case", "trial", "steps", "name", *(["index"] if "index" in rows[0] else []))
    errors = 0
    for r in rows:
        ref = refs[r["name"], r["steps"] if sampled else 0]
        match = response(r) == response(ref)
        require(r["reference"] == ref["sha256"] and r["exact"] == match
                and r["cached"] == 0 and r["generated"] == header["tokens"], file)
        errors += not match
    require(errors == differences, f"{file} has {errors} differences")
    old_rows = read(file, OLD)[1:]
    require(len(old_rows) == len(rows), file)
    for x, y in zip(rows, old_rows):
        require(x["case"] == y["case"] and x["name"] == y["name"] and
                response(x) == response(y), (file, x["case"], x["name"]))
    print(f"  {file} {count - errors}/{count} concurrent messages match solo")
    return {name: r for (name, k), r in refs.items() if k == 0}


def check_isolation(profile):
    labels = ("ALPHA", "BRAVO", "DELTA", "GAMMA")
    samples = index(read(f"opt.{profile}.isolated"), "mode", "batch", "mtp", "name")
    require(len(samples) == 15, profile)
    for size, steps in ((1, 0), (2, 4), (4, 4), (4, 0), (4, None)):
        for i, label in enumerate(labels[:size]):
            mode = "fixed" if steps is not None else "mixed"
            k = steps if steps is not None else 4 * (i % 2)
            row = samples[mode, size, k, label]
            target = "\n".join(f"{j}. {label}" for j in range(1, 10 + 2 * i)).encode()
            require(row["exact"] and row["cached"] == 0 and row["finish"] == "stop"
                    and row["bytes"] == len(target)
                    and row["sha256"] == hashlib.sha256(target).hexdigest(), (profile, size, label))
    print(f"  {profile} {len(samples)} exact label responses")


def check_states(profile):
    head, *rows = read(f"opt.{profile}.state")
    require(len(rows) == 33 and head["engine"]["profile"] == profile, profile)
    samples = index(rows, "trial", "name")
    for i in range(3):
        cold = samples[i, "cold"]
        hot = samples[i, "repeat"]
        require(cold["cached"] == 0, "cold prompt unexpectedly cached")
        for name in ("repeat", "restored_greedy", "concurrent_greedy", "enable_draft",
                     "repeat_draft", "disable_draft"):
            require(response(samples[i, name]) == response(cold), (profile, i, name))
        for name in ("restored_sample", "concurrent_sample"):
            require(response(samples[i, name]) == response(samples[i, "resample"]),
                    (profile, i, name))
        for name in ("repeat", "resample", "restored_greedy", "concurrent_greedy",
                     "concurrent_sample", "repeat_draft"):
            require(samples[i, name]["cached"] == cold["prompt"], (profile, i, name))
        print(f"  {cold['prompt']:5d} tokens cold {cold['first_content_ms']:.2f} ms, "
              f"repeat first {hot['first_content_ms']:.2f}, second {hot['second_content_ms']:.2f} ms")
    for size in ("prefix", "long-prefix"):
        a, repeat, other, restored = read(f"opt.{profile}.{size}")
        require(a["sha256"] == repeat["sha256"] == restored["sha256"] != other["sha256"]
                and a["cached"] == other["cached"] == 0 and repeat["cached"] == a["prompt"]
                and restored["cached"] == a["prompt"], (profile, size))


def check_ttft(profile):
    def samples(version):
        label = "opt" if version == "base" else version
        head, *rows = read(f"{label}.{profile}.ttft", OLD if version == "base" else HERE)
        require(head["engine"]["profile"] == profile and head["engine"]["total_requests"] == 0,
                version)
        return index([r for r in rows if "sha256" in r], "name", "trial")

    old, new, solo = map(samples, ("base", "opt", "solo"))
    require(old.keys() == new.keys() and len(new) == 51 and len(solo) == 10, profile)
    for version in ("base", "opt"):
        head, *rows = read(f"{version}.{profile}.uncached-ttft")
        require(head["engine"]["profile"] == profile and head["solo_mixed"], version)
        cold = index([r for r in rows if "sha256" in r], "name", "trial")
        require(cold.keys() == solo.keys(), version)
        for key, entry in cold.items():
            require(entry["cached"] == solo[key]["cached"] == 0 and
                    response(entry) == response(solo[key]), (profile, version, key))
    changed = [key for key in solo if response(old[key]) != response(solo[key])]
    require(len(changed) == 3 and all(k[0] == "mixed_long" for k in changed), profile)
    print("  Matches cold reference from both versions, changed vs previous cached run", changed)
    for (name, i), row in new.items():
        require(0 < row["first_content_ms"] <= row["second_content_ms"] <= row["wall_ms"]
                and row["generated"] == 32, name)
        if name.startswith("mixed_"):
            require(row["cached"] == 0 and row["exact"]
                    and response(row) == response(solo[name, i]), (profile, name, i))
        else:
            require(response(row) == response(old[name, i]), (profile, name, i))
        if name.endswith("_hit"):
            cold = new[name[:-4], i]
            require(row["cached"] == row["prompt"] and cold["cached"] == 0
                    and response(row) == response(cold), (profile, name, i))
    for tag in sorted({name for name, _ in new}):
        print(f"  {tag:12}", *(f"{median(r['first_content_ms'] for (k, _), r in rows.items() if k == tag):8.2f}"
                               for rows in (old, new)), "ms")


def check_batch(refs):
    for file in ("batch", "k0", "k2"):
        old, new = (read(f"opt.{file}", root) for root in (OLD, HERE))
        for k in ("tokens", "repeats", "steps", "stagger_ms"):
            require(new[0][k] == old[0].get(k, 4 if k == "steps" else 0), k)
        a, b = [index(data[1:], "case", "trial") for data in (old, new)]
        require(a.keys() == b.keys() and len(a) == 4 * new[0]["repeats"], file)
        for key, row in b.items():
            require(row["valid"] and row["batch"] == len(row["messages"]), key)
            for r in row["messages"]:
                require(r["cached"] == 0 and r["generated"] == 96, key)
                # The second long prompt and K=0/2 prompts have their own leading number.
                if r["name"] != "colors" or (key[1] == 0 and file == "batch"):
                    require(response(r) == response(refs[r["name"]]), (key, r["name"]))
        for tag in ("b1", "b2", "b4", "mixed"):
            print(f"  {file:6} {tag:5}", *(f"{median(r['aggregate_tps'] for (k, _), r in group.items() if k == tag):.2f}"
                                           for group in (a, b)), "tok/s")



def check_sequential(profile):
    data = [read(f"opt.{profile}", root) for root in (OLD, HERE)]
    settings = ("model_id", "profile", "kv_mode", "engram_mode", "mtp_steps", "max_context",
                "max_batch_size")
    for key in settings:
        require(data[0][0]["engine"][key] == data[1][0]["engine"][key], key)
    a, b = [index([r for r in rows if "case" in r], "case", "trial") for rows in data]
    require(len(a) == 31 and a.keys() == b.keys(), profile)
    for (name, trial), r in b.items():
        before = a[name, trial]
        require(all(r[k] == before[k] for k in ("prompt", "generated", "mtp", "sha256")),
                (name, trial))
        require(before["cached"] == r["cached"] or
                (name != "cold" and before["cached"] < r["cached"] == r["prompt"]), name)
        if name in ("cold", "warm"):
            require(r["label"] == "ORCHID" and r["cached"] == (0 if name == "cold" else r["prompt"]),
                    name)
    for name in ("greedy", "greedy_mtp", "chinese_mtp", "penalty_mtp", "sample_mtp",
                 "numbers_mtp", "cold", "warm"):
        field = {"cold": "prefill_tps", "warm": "ttft_ms"}.get(name, "decode_tps")
        print(f"  {name:12} {field:12}", *(f"{median(rows[name, i][field] for i in range(3)):.3f}"
                                         for rows in (a, b)))
    tests = [r["benchmark"] for r in data[1] if "benchmark" in r]
    require([t["mtp_steps"] for t in tests] == [0, 0, 4, 0], profile)
    for t in tests:
        rate = 1000 * (t["prompt_len"] - t["prefix_cache_hit_tokens"]) / t["ttft_ms"]
        require(t["status"] == "completed" and abs(t["prefill_tps"] - rate) < .001
                and (t["mtp_steps"] or not t["mtp_accept_rate"]), profile)


def check_depth(profile):
    data = [read(f"{v}.{profile}.depth") for v in ("base", "opt")]
    for header, *rows in data:
        require(len(rows) == 48 and header["engine"]["profile"] == profile, profile)
        refs = {}
        for i, row in enumerate(rows):
            name, k, mode = row["name"], row["steps"], row["mode"]
            require(k == (0, 4, 1, 3, 2, 4)[i // 4 % 6] and
                    mode == ("greedy", "penalty", "top1", "top1-default")[i % 4], (name, k, mode))
            key = name, ("greedy" if mode == "top1" else mode)
            if not k and mode != "top1":
                refs[key] = response(row)
            require(row["exact"] and row["cached"] == 0 and row["generated"] == 64 and
                    response(row) == refs[key], (profile, name, k, mode))
        require(len(refs) == 6, profile)
    for a, b in zip(data[0][1:], data[1][1:]):
        require(a["name"] == b["name"] and response(a) == response(b), (profile, a["mode"]))
    print("  48 cold verification requests match previous release and K=0")


def check_streams(file, profile, batches, steps, tokens, mixed=False, cold=False):
    header, *rows = read(file)
    require(header["engine"]["profile"] == profile and header["mixed_sampling"] == mixed and
            header["steps"] == steps and header["sizes"] == batches and header["tokens"] == tokens, file)
    plan = []
    for i, k in enumerate(steps):
        if mixed or not i:
            plan.extend([(1, k if mixed else 0)] * max(batches))
        plan.extend((b, k) for b in batches)
    require([(r["batch"], r["steps"]) for r in rows] == plan, file)
    solo, results = {}, {}
    for r in rows:
        n = r["batch"]
        k = r["steps"] if mixed else 0
        require(len(r["messages"]) == n and r["wall_ms"] > 0 and
                abs(1000 * n * tokens / r["wall_ms"] - r["group_tps"]) < 1e-6, file)
        names = set()
        for item in r["messages"]:
            key = item["name"], k
            names.add(key)
            if n == 1:
                require(key not in solo, key)
                solo[key] = response(item)
            require(item["generated"] == tokens and item["finish"] == "length" and
                    item["exact"] and response(item) == solo[key] and
                    (not cold or item["cached"] == 0), (file, n, key))
        require(len(names) == n, (file, n))
        if n > 1:
            results[n, r["steps"]] = r["group_tps"]
    print(f"  {file} {sum(batches) * len(steps)} concurrent streams match solo")
    return solo, results


def check_continuous(profile):
    with (HERE / "continuous-gpu.csv").open(newline="") as f:
        samples = index(list(csv.DictReader(f)), "profile", "version", "trial", "gpu", "relative_ms")
    refs = None
    for version in ("base", "opt"):
        file = f"{version}.{profile}.continuous"
        require(read(file)[0]["engine"]["mtp_steps"] == 0, file)
        solo, _ = check_streams(file, profile, [16] * 3, [0], 256, cold=True)
        if refs is None:
            refs = solo
        require(solo == refs, (profile, "256-token continuous output changed"))
        rows = [r for r in read(file)[1:] if r["batch"] == 16]
        rates = [g["group_tps"] for g in rows]
        duration = median(g["wall_ms"] for g in rows) / 1000
        require(len(rates) == 3 and abs(median(rates) * duration - 4096) < .001, file)
        print(f"  {file} 16 x 256, n=3, {median(rates):.2f} tok/s, {duration:.3f}s")
        for gpu in ("0", "1"):
            current = []
            for i, group in enumerate(rows):
                trace = [row for key, row in samples.items() if key[:4] == (profile, version, str(i), gpu)]
                require(len(trace) >= 20, (file, i, gpu))
                for row in trace:
                    require(1000 <= int(row["relative_ms"]) < group["wall_ms"] and
                            0 <= int(row["gpu_busy_pct"]) <= 100 and 0 <= int(row["memory_busy_pct"]) <= 100
                            and 0 < int(row["used_mib"]) <= 12288 and float(row["power_w"]) > 0, row)
                current.extend(trace)
            print(f"  GPU {gpu}, n={len(current)}, "
                  f"power median {median(float(s['power_w']) for s in current):.2f} W, "
                  f"peak {max(float(s['temp_c']) for s in current):.2f} C")


def check_replayed_prompts(profile):
    # Stream IDs differ even for identical prompts. Group by prompt family
    # as an extra check on the per-stream reference calculation.
    file = f"opt.{profile}.repeated"
    require(read(file)[0]["repeat_prompts"], file)
    solo, _ = check_streams(file, profile, list(range(9, 17)), [0, 4], 48, cold=True)
    for tag in ("python", "moon", "cpp", "rain"):
        values = [v for (name, _), v in solo.items() if name.startswith(tag + "-")]
        require(len(values) == 4 and len(set(values)) == 1, tag)
    orig = read(f"opt.{profile}.wide")[1:]
    for prefix in (["opt", "regression"] if profile == "fidelity" else ["opt"]):
        bad = prefix == "regression"
        key = f"{prefix}.{profile}." + ("wide" if bad else "retry")
        header, *rows = read(key)
        require(header["engine"]["profile"] == profile and len(rows) == len(orig), key)
        errors = []
        for row, ref in zip(rows, orig):
            require(all(ref[k] == row[k] for k in ("case", "trial", "index", "steps", "name", "reference"))
                    and row["cached"] == 0 and row["generated"] == 40, key)
            same = response(ref) == response(row)
            require(same == row["exact"] == (row["first_difference"] is None), key)
            if not same:
                errors.append(row)
        require(len(errors) == (14 if bad else 0) and
                all(r["case"] == "b16" and r["name"] in ("moon", "rain") for r in errors), key)
        print(f"  {key} {len(errors)} differences in 84 concurrent streams")


def check_transport(file, trials, fanout):
    rows = read(file)
    pairs = index([r for r in rows if "trial" in r], "mode", "trial")
    require(len(pairs) == 3 * trials, file)
    for trial in range(trials):
        ref = pairs["reference", trial]
        require(not ref["stream"], file)
        for mode in ("fresh", "persistent"):
            row = pairs[mode, trial]
            require(row["reused"] == (mode == "persistent") and row["stream"] and
                    row["prompt"] == row["cached"] and row["steps"] == ref["steps"] == (trial % 2) * 4
                    and 0 < row["first_content_ms"] <= row["wall_ms"] and response(row) == response(ref),
                    (file, trial, mode))
    other = {r["mode"]: r for r in rows if "trial" not in r}
    require(other["close"]["finish"] == "length", file)
    if fanout:
        require(other["long"]["reused"] and other["long"]["comments"] > 0 and
                other["long"]["cached"] == 0 and other["idle"]["count"] == fanout, file)
    print(f"  {file} first content in ms (fresh vs persistent)",
          *(round(median(pairs[mode, i]["first_content_ms"] for i in range(trials)), 3)
            for mode in ("fresh", "persistent")))


def check_throughput(profile):
    sizes = [2, 4, 5, 6, 7, 8, 10, 12, 16]
    pairs = [check_streams(f"{v}.{profile}.throughput", profile, sizes, [0], 64, cold=True)
             for v in ("base", "opt")]
    require(pairs[0][0] == pairs[1][0], f"{profile} K=0 solo output changed")
    for n in sizes:
        print(f"  cold K=0 B={n:2d}", *(f"{data[n, 0]:6.2f}" for _, data in pairs), "tok/s")
    for version in ("base", "single", "opt"):
        file = f"{version}.{profile}.sustained"
        solo, _ = check_streams(file, profile, [8, 16] * 4, [0], 64, cold=True)
        require(solo == pairs[0][0], f"{file} different reference outputs")
        for n in (8, 16):
            groups = [r for r in read(file)[1:] if r["batch"] == n][1:]
            samples = [r["group_tps"] for r in groups]
            ttft = [m["first_content_ms"] for group in groups for m in group["messages"]]
            next_frame = [m["second_content_ms"] for g in groups for m in g["messages"]]
            gaps = sorted(b - a for a, b in zip(ttft, next_frame))
            require(len(ttft) == 3 * n and min(ttft) > 0, file)
            require(gaps[0] >= 0, file)
            print(f"  {version} K=0 B={n:2d}, n=3, median {median(samples):.2f}, "
                  f"range {min(samples):.2f}..{max(samples):.2f} tok/s, "
                  f"first content median {median(ttft):.1f} max {max(ttft):.1f} ms, "
                  f"second content {median(next_frame):.1f}, gap p95 {gaps[len(gaps) * 95 // 100]:.1f} ms")
    for label, batches, steps, tokens, mixed, cold in [
            ("burst", [6, 7, 8, 16], [0, 4], 40, False, False),
            ("mix", [2, 5, 6, 7, 8, 16], [0], 40, True, False),
            ("alt", [6, 7, 8], [4], 32, True, False),
            ("again", [8], [0], 40, False, False),
            ("eager-mix", [2, 6, 7, 8], [0], 20, True, True),
            ("eager-wide", [5, 6, 7, 8], [0], 20, False, True),
            ("staggered", [2, 4, 6, 8, 16], [0, 4], 32, True, True),
            ("odd", [3, 5, 7, 11, 15], [0], 64, False, True)]:
        check_streams(f"opt.{profile}.{label}", profile, batches, steps, tokens, mixed, cold)


def check_resident(file, profile, slots, trials):
    head, *rows = read(file)
    require(head["require_slots"] == slots and head["engine"]["profile"] == profile and
            len(rows) == trials * 21, file)
    cold = {}
    for trial in range(trials):
        current = [r for r in rows if r["trial"] == trial]
        require(len(current) == 21 and sum(r["batch"] for r in current) == 4, file)
        for r in current:
            key = trial, r["name"]
            if not r["distance"]:
                require(not r["cached"] and key not in cold, file)
                cold[key] = response(r)
            if (not r["batch"] and 0 < r["distance"] <= slots) or (r["batch"] and slots == 4):
                require(r["cached"] == r["prompt"], (file, key))
            require(response(r) == cold[key] and r["generated"] == head["tokens"] and
                    0 < r["first_content_ms"] <= r["second_content_ms"], (file, key))
        times = [r["first_content_ms"] for r in current if not r["batch"] and 2 <= r["distance"] <= 4]
        print(f"  {file} trial {trial} reuse 2-4 median {median(times):.3f} ms")
    require(len(cold) == trials * 5, file)
    return cold


def check_media(profile):
    rows = index(read(f"opt.{profile}.media"), "case", "trial")
    require(len(rows) == 6, profile)
    for tag, words in (("color", ["red", "blue"]), ("ocr", ["9427"]), ("video", ["red", "green"])):
        a, b = rows[tag, 0], rows[tag, 1]
        require(a["profile"] == b["profile"] == profile and a["answer"] == b["answer"] and
                re.findall(r"[a-z]+|[0-9]+", b["answer"]) == words, (profile, tag))
        require(a["hit"] == 0 and a["prompt"] == b["prompt"] and 0 < b["hit"] <= b["prompt"]
                and b["vit"] == 0 and 0 < b["ttft"] < a["ttft"], (profile, tag))
        print(f"  {tag} repeated, {b['hit']}/{b['prompt']} tokens cached, "
              f"TTFT {a['ttft']:.2f} -> {b['ttft']:.2f} ms")


def check_envelope(profile):
    file = f"opt.{profile}.load-"
    other = PROFILES[1 - PROFILES.index(profile)]
    check_resident(file + "other", other, 4, 1)
    ref = None
    for tag in ("first", "back", "post"):
        solo, _ = check_streams(file + tag, profile, [16], [0, 4], 32)
        if ref is None:
            ref = solo
        require(ref == solo, f"{file}{tag} changed after profile switch or full context")
    expected = read(f"opt.{profile}.long")[-1]
    result, = read(file + "after")
    keys = ("usage", "finish", "target", "label", "max_context", "valid", "recall",
            "steps", "profile", "kv_mode", "prompt_sha256", "response_sha256")
    require(all(expected[k] == result[k] for k in keys) and result["target"] == 262080, file)
    control, = read(f"regression.{profile}.load-after")
    require(all(control[k] == result[k] for k in keys if k != "response_sha256") and
            control["response_sha256"] != expected["response_sha256"], "missing unaligned control")
    print(f"  {profile} cached service, cold 256K after profile swaps, "
          f'{result["first_content_ms"] / 1000:.3f}s with identical output')


def check_devices():
    with (HERE / "loaded-gpu.csv").open(newline="") as f:
        rows = index(list(csv.DictReader(f)), "start_profile", "gpu")
        for mode in ("mixed", *PROFILES):
            for device in ("0", "1"):
                row = rows[mode, device]
                require(int(row["samples"]) > 0 and 0 < int(row["peak_mib"]) <= 12288,
                        (mode, device))
    flags = ("sw_power_cap", "hw_thermal_slowdown", "sw_thermal_slowdown")
    with (HERE / "decode-events.csv").open(newline="") as f:
        events = index(list(csv.DictReader(f)), "gpu", "time_hkt")
    for event in events.values():
        require(event["run"] == "base0" and event["gpu"] == "0" and
                90 <= int(event["utilization"]) <= 100 and
                tuple(int(event[k]) for k in flags) == (1, 0, 1), event)
    require(len(events) == 2, "missing GPU clock event samples")
    with (HERE / "decode-gpu.csv").open(newline="") as f:
        rows = index(list(csv.DictReader(f)), "gpu")
        require(set(rows) == {("0",), ("1",)}, "decode devices")
        for row in rows.values():
            require(int(row["busy_ge90"]) > 0 and float(row["median_busy_w"]) > 0, row["gpu"])
            for flag in flags:
                count = sum(int(e[flag]) for e in events.values() if e["gpu"] == row["gpu"])
                require(count == int(row[flag]), (row["gpu"], flag))
    with (HERE / "gpu.csv").open(newline="") as f:
        gpu = index(list(csv.DictReader(f)), "profile", "gpu")
    for p in PROFILES:
        for g in ("0", "1"):
            row = gpu[p, g]
            require(0 < int(row["busy_ge90"]) <= int(row["samples"]) and
                    0 < int(row["peak_mib"]) <= 12288 and int(row["min_busy_link_gen"]) == 4 and
                    int(row["min_busy_link_width"]) == 8, (p, g))
    with (HERE / "hc.csv").open(newline="") as f:
        results = index(list(csv.DictReader(f)), "path", "trial", "format", "rows")
    for weights in ("W8A16-g128", "W4A16-g64"):
        for n in (1, 2, 4, 5, 6, 7, 8, 12, 16):
            print("  HC", weights, n, *(median(float(results[path, str(i), weights, str(n)]["ms_per_79"])
                                               for i in range(3)) for path in ("off", "nopref", "on")))
    with (HERE / "tokenizer.csv").open(newline="") as f:
        tests = list(csv.DictReader(f))
        require(len(tests) == 5, "tokenizer")
        for r in tests:
            require(len(bytes.fromhex(r["ids_sha256"])) == 32 and
                    float(r["base_ms"]) > 0 and float(r["opt_ms"]) > 0, "tokenizer")
            print("  tokenizer", r["case"], r["base_ms"], r["opt_ms"], "ms")


def main():
    check_devices()
    check_transport("opt.fidelity.keepalive", 10, 56)
    for p in PROFILES:
        print(p)
        check_decode(p)
        check_sequential(p)
        check_long(p)
        check_ttft(p)
        check_states(p)
        solo = check_consistency(f"opt.{p}.consistency", p, 26)
        check_consistency(f"opt.{p}.seeded", p, 26)
        check_consistency(f"opt.{p}.wide", p, 84)
        check_replayed_prompts(p)
        check_isolation(p)
        if p == "fidelity":
            check_batch(solo)
        check_depth(p)
        check_throughput(p)
        check_continuous(p)
        check_media(p)
        check_envelope(p)
        require(check_resident(f"opt.{p}.hot1", p, 1, 2) ==
                check_resident(f"opt.{p}.hot4", p, 4, 2), f"{p} resident outputs changed")
    for tag, p in zip(("back", "back2", "back3"), ("fidelity", "speed", "fidelity")):
        check_resident(f"opt.{tag}", p, 4, 1)
    print("All recorded comparisons passed.")


if __name__ == "__main__":
    main()
