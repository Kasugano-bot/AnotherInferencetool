#!/usr/bin/env python3
"""Check the published dual 3060 results offline with the Python standard library."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "round2"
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
    return tuple(row[k] for k in ("prompt", "generated", "finish", "sha256"))


def check_long(profile):
    old, new = [index(read(f"{v}.{profile}.long"), "target") for v in ("base", "opt")]
    require(old.keys() == new.keys() == {(4096,), (131072,), (262080,)}, "incomplete lengths")
    for (n,), row in new.items():
        ref = old[n,]
        for x in (ref, row):
            u = x["usage"]
            require(x["profile"] == profile and x["max_context"] == 262144 and x["steps"] == 0
                    and x["recall"] and x["valid"] and x["finish"] == "length" and
                    u["prompt_tokens"] == u["prompt_cache_miss_tokens"] == n
                    and u["prompt_cache_hit_tokens"] == 0 and u["completion_tokens"] == 64
                    and u["total_tokens"] == n + 64 <= x["max_context"], (profile, n))
        require(all(ref[k] == row[k] for k in ("kv_mode", "label", "rows", "prompt_sha256",
                                               "response_sha256")), f"long mismatch at {n}")
        print(f"  {n:6d} in + 64 out", *(f"{x['metrics']['prefill_tps']:.1f} prefill, "
              f"{x['metrics']['decode_tps']:.1f} decode, {x['first_content_ms'] / 1000:.3f}s"
              for x in (ref, row)), sep=" | ")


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
                and 0 < restored["cached"] < a["prompt"], (profile, size))


def check_hc():
    with (HERE / "hc.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 8 * 59, "missing HC rows")
    for v in ("base", "control-off", "control-on", "candidate"):
        for p in PROFILES:
            group = [r for r in rows if (r["version"], r["profile"]) == (v, p)]
            require(sorted(int(r["step"]) for r in group) == list(range(59)), (v, p))
            for r in group:
                require(int(r["calls"]) == 79 and
                        int(r["span_ns"]) == int(r["skew_ns"]) + int(r["joint_ns"]), (v, p))
            print(v, p, "HC means (us)", *(f"{k}={sum(int(r[k + '_ns']) for r in group) / (59 * 79 * 1000):.3f}"
                                          for k in ("span", "skew", "joint")))


def check_ttft(profile):
    def samples(version):
        head, *rows = read(f"{version}.{profile}.ttft")
        require(head["engine"]["profile"] == profile and head["engine"]["total_requests"] == 0,
                version)
        return index([r for r in rows if "sha256" in r], "name", "trial")

    old, new, solo = map(samples, ("base", "opt", "solo"))
    require(old.keys() == new.keys() and len(new) == 51 and len(solo) == 10, profile)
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


def check_admission():
    with (HERE / "admission.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    key = ("profile", "source", "trial", "steps", "name")
    before, after = (index([r for r in rows if r["version"] == v], *key)
                     for v in ("b841c5d", "7f47043"))
    require(before.keys() == after.keys() and len(after) == 26, "admission cases")
    for k, r in before.items():
        require(r["sha256"] == after[k]["sha256"] and r["prompt"] == after[k]["prompt"], k)
    for p in PROFILES:
        for source, name in (("single", "medium"), ("greedy", "moon"), ("greedy", "colors")):
            print(p, source, name, *(round(median(float(r["first_content_ms"]) for r in data.values()
                                                  if r["profile"] == p and r["source"] == source
                                                  and r["name"] == name), 2)
                                      for data in (before, after)), "ms")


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
    for name in ("greedy", "greedy_mtp", "chinese_mtp", "cold", "warm"):
        field = {"cold": "prefill_tps", "warm": "ttft_ms"}.get(name, "decode_tps")
        print(f"  {name:12} {field:12}", *(f"{median(rows[name, i][field] for i in range(3)):.3f}"
                                         for rows in (a, b)))
    tests = [r["benchmark"] for r in data[1] if "benchmark" in r]
    require([t["mtp_steps"] for t in tests] == [0, 0, 4, 0], profile)
    for t in tests:
        rate = 1000 * (t["prompt_len"] - t["prefix_cache_hit_tokens"]) / t["ttft_ms"]
        require(t["status"] == "completed" and abs(t["prefill_tps"] - rate) < .001
                and (t["mtp_steps"] or not t["mtp_accept_rate"]), profile)
    with (HERE / "long-gpu.csv").open(newline="") as f:
        records = [r for r in csv.DictReader(f)
                   if r["profile"] == profile and r["version"] == "opt"]
    print("  peak sampled MiB", *(max(int(r["used_MiB"]) for r in records if r["gpu"] == g)
                                 for g in ("0", "1")))



def check_cpu():
    with (HERE / "engram.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    records = index(samples, "version", "workers", "tokens")
    for length in ("1", "37", "257", "1021", "2048"):
        before = records["before-cpu", "1", length]
        after = records["opt", "4", length]
        for r in (before, after):
            require(0 < float(r["median_us"]) <= float(r["p95_us"]), length)
        print(f"Engram {length:4} rows {before['median_us']} -> {after['median_us']} us")
    with (HERE / "staging.csv").open(newline="") as f:
        stages = list(csv.DictReader(f))
    for p in PROFILES:
        old, new = [index(read(f"{v}.{p}.long"), "target") for v in ("before-cpu", "opt")]
        require(old.keys() == new.keys(), p)
        for key, x in old.items():
            y = new[key]
            require(x["valid"] and x["recall"] and all(x[k] == y[k] for k in
                    ("prompt_sha256", "response_sha256", "usage", "profile", "steps")), (p, key))
        for n, chunks in [(131072, 64), (262080, 128)]:
            pair = [r for r in stages if r["profile"] == p and int(r["prompt"]) == n]
            require([r["version"] for r in pair] == ["before-cpu", "opt"] and
                    all(int(r["chunks"]) == chunks for r in pair), (p, n))
            print(p, n, "Engram wait per chunk", *(r["engram_wait_ms"] for r in pair), "ms")
        def seq(v):
            return index([r for r in read(f"{v}.{p}") if "case" in r], "case", "trial")
        a, b = seq("before-cpu"), seq("opt")
        require(a.keys() == b.keys() and all(a[k]["sha256"] == b[k]["sha256"] for k in a), p)
    for file in ("batch", "k0", "k2"):
        a, b = [index(read(f"{v}.{file}")[1:], "case", "trial") for v in ("before-cpu", "opt")]
        require(a.keys() == b.keys(), file)
        for key, row in a.items():
            require([response(x) for x in row["messages"]] ==
                    [response(x) for x in b[key]["messages"]], (file, key))


def main():
    check_hc()
    check_cpu()
    check_admission()
    old_solo = check_consistency("base.fidelity.consistency", "fidelity", 26, 22)
    for p in PROFILES:
        print(p)
        check_sequential(p)
        check_long(p)
        check_ttft(p)
        check_states(p)
        solo = check_consistency(f"opt.{p}.consistency", p, 26)
        check_consistency(f"opt.{p}.seeded", p, 26)
        check_consistency(f"opt.{p}.wide", p, 84)
        check_isolation(p)
        if p == "fidelity":
            require(all(response(solo[k]) == response(r) for k, r in old_solo.items()), "solo")
            check_batch(solo)
    print("All recorded comparisons passed.")


if __name__ == "__main__":
    main()
