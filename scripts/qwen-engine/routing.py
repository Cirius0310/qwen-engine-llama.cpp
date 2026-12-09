#!/usr/bin/env python3
"""Summarize expert-routing logs (LLAMA_ROUTING_LOG, ~/.qwen/logs/routing/routing-*.bin[.zst]).

Format, little endian int16 records: layer, n_tokens, n_used, then n_tokens*n_used expert ids. A sampled
generation step starts with a record of layer -1, 1, 4 whose 4 ids hold the wall clock (int64 microseconds
since the epoch). The records of a step follow it, one per cached layer.

  routing.py FILE...                   steps, experts per layer and step, how much a hot set would catch
  routing.py FILE... --slots 735,1470  hot-set sizes in experts (735 = the 2.4 GiB layer-major reserve)

"Hot set (oracle)" picks the most used (layer, expert) pairs of all the steps given; "learned on the first
half" picks them on the first half and is scored on the second, closer to what an online cache can do.
"""

import argparse
import collections
import datetime
import struct
import subprocess
import sys


def read(path):
    if path.endswith(".zst"):
        return subprocess.run(["zstd", "-dc", path], check=True, capture_output=True).stdout
    with open(path, "rb") as f:
        return f.read()


def steps_of(data):
    """[(time_us or None, [(layer, n_tokens, set of experts)])]"""
    steps = []
    o = 0
    while o + 6 <= len(data):
        layer, nt, nu = struct.unpack_from("<hhh", data, o)
        o += 6
        n = nt * nu
        if o + 2 * n > len(data):
            break  # a record cut by a crash
        if layer < 0:
            (t_us,) = struct.unpack_from("<q", data, o)
            steps.append((t_us, []))
        else:
            ids = struct.unpack_from(f"<{n}h", data, o)
            if not steps:
                steps.append((None, []))
            steps[-1][1].append((layer, nt, frozenset(i for i in ids if i >= 0)))
        o += 2 * n
    return steps


def hit_rate(steps, top):
    hits = total = 0
    for _, recs in steps:
        for layer, _, experts in recs:
            for e in experts:
                total += 1
                hits += (layer, e) in top
    return hits / total if total else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--slots", default="735,1470,2205", help="hot-set sizes in experts, comma separated")
    args = p.parse_args()

    steps = []
    for f in args.files:
        steps.extend(steps_of(read(f)))
    if not steps:
        sys.exit("no steps")

    times = [t for t, _ in steps if t]
    layers = sorted({layer for _, recs in steps for layer, _, _ in recs})
    tokens = [recs[0][1] for _, recs in steps if recs]
    uniq = collections.defaultdict(list)
    for _, recs in steps:
        for layer, _, experts in recs:
            uniq[layer].append(len(experts))
    print(f"{len(steps)} sampled steps", end="")
    if times:
        t0 = datetime.datetime.fromtimestamp(min(times) / 1e6)
        t1 = datetime.datetime.fromtimestamp(max(times) / 1e6)
        print(f", {t0:%Y-%m-%d %H:%M} to {t1:%Y-%m-%d %H:%M}", end="")
    print(f"; {len(layers)} cached layers ({layers[0]}..{layers[-1]}); tokens per step {sum(tokens)/max(1,len(tokens)):.2f}")
    all_u = [u for v in uniq.values() for u in v]
    print(f"distinct experts per layer and step: {sum(all_u)/len(all_u):.1f} (per layer: "
          + " ".join(f"{layer}:{sum(uniq[layer])/len(uniq[layer]):.1f}" for layer in layers) + ")")

    count = collections.Counter((layer, e) for _, recs in steps for layer, _, experts in recs for e in experts)
    half = len(steps) // 2
    count_first = collections.Counter((layer, e) for _, recs in steps[:half] for layer, _, experts in recs for e in experts)
    print(f"{'hot set (experts)':>18} {'oracle':>8} {'learned on the first half':>26}")
    for n in (int(x) for x in args.slots.split(",")):
        oracle = hit_rate(steps, {k for k, _ in count.most_common(n)})
        learned = hit_rate(steps[half:], {k for k, _ in count_first.most_common(n)}) if half else 0.0
        print(f"{n:18d} {oracle:8.3f} {learned:26.3f}")


if __name__ == "__main__":
    main()
