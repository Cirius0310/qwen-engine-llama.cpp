#!/usr/bin/env python3
"""Replay recorded Qwen Code sessions against llama-server, started the way Llama Code starts it.

Qwen Code writes every request and its reply to ~/.qwen/logs/openai/ (model.enableOpenAILogging, see
~/.local/bin/qwen). This script sends the requests of one or more sessions again, in order, with the same
messages, tools and sampling, to a server started by `llama-code serve` with Llama Code's exact arguments.
The prompt cache sees the same prefixes as in the session, so prefill and decode behave as in real use.

  replay.py list                         sessions in the log directory, newest last
  replay.py run SESSION... [options]     replay, print per-request timings and a summary, -o saves them
  replay.py compare A.json B.json        two saved runs side by side

SESSION is a session id (or a prefix of one), a request log file, or a directory of them.

The server: --engine DIR runs the llama-server in DIR (an installed build in ~/.local/share/qwen-engine/builds,
or llama.cpp/build/bin) through the same wrapper as the installed engine (GGML_OP_OFFLOAD_MIN_BATCH=850,
-b 16384); the default is the installed engine. --stock runs Llama Code's own llama.cpp build.
The engine writes a per-request record (LLAMA_REQUEST_LOG) with where the time went; it is merged into the
results. Generation is capped at --gen-cap tokens per request (default 256, 0 = the recorded length).
"""

import argparse
import glob
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HOME = os.path.expanduser("~")
LOG_DIR = os.path.join(HOME, ".qwen", "logs", "openai")
LLAMA_CODE = os.path.join(HOME, ".local", "bin", "llama-code")
ENGINE_CURRENT = os.path.join(HOME, ".local", "share", "qwen-engine", "current")
MODEL = os.path.join(HOME, ".local", "share", "llama_code", "models", "unsloth__Qwen4-35B-A3B-GGUF",
                     "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf")

WRAPPER = """#!/usr/bin/env bash
# replay.py: the engine wrapper of install.sh, for {engine}
D="{engine}"
export LD_LIBRARY_PATH="$D${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export GGML_OP_OFFLOAD_MIN_BATCH="${{QWEN_ENGINE_OFFLOAD_MIN_BATCH:-850}}"
case " $* " in
    *" --list-devices "* | *" --version "* | *" --help "* | *" -h "*) exec "$D/llama-server" "$@" ;;
esac
exec "$D/llama-server" "$@" -b 16384{extra}
"""


def read_log(path):
    if path.endswith(".zst"):
        data = subprocess.run(["zstd", "-dc", path], check=True, capture_output=True).stdout
    else:
        with open(path, "rb") as f:
            data = f.read()
    return json.loads(data)


def log_files(directory):
    return sorted(glob.glob(os.path.join(directory, "openai-*.json")) + glob.glob(os.path.join(directory, "openai-*.json.zst")))


def session_of(rec):
    return (rec.get("context") or {}).get("sessionId") or "?"


def collect(args_sessions, log_dir):
    """The request logs of the given sessions, files or directories, in time order."""
    recs = []
    wanted = []
    for s in args_sessions:
        if os.path.isfile(s):
            recs.append(read_log(s))
        elif os.path.isdir(s):
            recs.extend(read_log(p) for p in log_files(s))
        else:
            wanted.append(s)
    if wanted:
        for p in log_files(log_dir):
            rec = read_log(p)
            if any(session_of(rec).startswith(w) for w in wanted):
                recs.append(rec)
    recs.sort(key=lambda r: r.get("timestamp", ""))
    return recs


def cmd_list(args):
    sessions = {}
    for p in log_files(args.log_dir):
        try:
            rec = read_log(p)
        except Exception as e:  # a file being written
            print(f"skipping {p}: {e}", file=sys.stderr)
            continue
        s = sessions.setdefault(session_of(rec), {"n": 0, "first": rec.get("timestamp", ""), "last": "", "prompt": 0, "gen": 0})
        s["n"] += 1
        s["last"] = max(s["last"], rec.get("timestamp", ""))
        s["first"] = min(s["first"], rec.get("timestamp", ""))
        usage = (rec.get("response") or {}).get("usage") or {}
        s["prompt"] += usage.get("prompt_tokens", 0)
        s["gen"] += usage.get("completion_tokens", 0)
    print(f"{'session':36}  {'first request':24}  {'last request':24}  {'requests':>8}  {'prompt tok':>11}  {'gen tok':>8}")
    for sid, s in sorted(sessions.items(), key=lambda kv: kv[1]["first"]):
        print(f"{sid:36}  {s['first'][:24]:24}  {s['last'][:24]:24}  {s['n']:8d}  {s['prompt']:11d}  {s['gen']:8d}")


def post(port, body, timeout=7200):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_health(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    raise RuntimeError("the server did not load in time")


def engine_commit(engine):
    info = os.path.join(engine, "BUILD_INFO")
    if os.path.exists(info):
        for line in open(info):
            if line.startswith("commit="):
                return line.strip().split("=", 1)[1]
    try:
        src = os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(engine, "llama-server"))))
        out = subprocess.run(["git", "-C", src, "describe", "--always", "--dirty"], capture_output=True, text=True)
        return out.stdout.strip() or "?"
    except Exception:
        return "?"


def summarize(results):
    s = {"requests": len(results), "errors": sum(1 for r in results if r.get("error"))}
    ok = [r for r in results if not r.get("error")]
    s["prompt_tokens"] = sum(r["prompt_n"] for r in ok)
    s["prompt_ms"] = sum(r["prompt_ms"] for r in ok)
    s["gen_tokens"] = sum(r["gen_n"] for r in ok)
    s["gen_ms"] = sum(r["gen_ms"] for r in ok)
    s["draft"] = sum(r["draft_n"] for r in ok)
    s["accepted"] = sum(r["draft_accepted"] for r in ok)
    s["target_steps"] = sum(r["gen_n"] - r["draft_accepted"] for r in ok)
    s["prompt_tok_s"] = s["prompt_tokens"] / (s["prompt_ms"] / 1000) if s["prompt_ms"] else 0
    s["gen_tok_s"] = s["gen_tokens"] / (s["gen_ms"] / 1000) if s["gen_ms"] else 0
    s["ms_per_step"] = s["gen_ms"] / s["target_steps"] if s["target_steps"] else 0
    s["draft_acceptance"] = s["accepted"] / s["draft"] if s["draft"] else 0
    s["wall_s"] = sum(r["wall_ms"] for r in results) / 1000

    eng = [r["engine"] for r in ok if r.get("engine")]
    if eng:
        def tot(path):
            v = 0.0
            for e in eng:
                x = e
                for k in path:
                    x = x[k]
                v += x
            return v
        steps = max(1, s["target_steps"])
        e = {}
        for phase in ("gen", "draft_gen"):
            for k in ("wall_ms", "host_ms", "inputs_ms", "device_ms", "sync_ms", "other_ms"):
                e[f"{phase}.{k}_per_step"] = tot([phase, k]) / steps
            e[f"{phase}.splits_per_step"] = tot([phase, "splits"]) / steps
            e[f"{phase}.builds"] = tot([phase, "builds"])
        for phase in ("prompt", "draft_prompt"):
            e[f"{phase}.wall_ms"] = tot([phase, "wall_ms"])
        for k in ("runs", "groups", "ms", "staged_gib", "wait_ms"):
            e[f"layer_major.{k}"] = tot(["layer_major", k])
        hits, misses = tot(["hot", "hits"]), tot(["hot", "misses"])
        e["hot.hit_rate"] = hits / (hits + misses) if hits + misses else 0
        for k in ("refills", "refill_ms", "swapped", "swap_ms"):
            e[f"hot.{k}"] = tot(["hot", k])
        s["engine"] = e
    return s


def print_summary(label, s):
    print(f"\n== {label}")
    print(f"requests {s['requests']} ({s['errors']} errors), wall {s['wall_s']:.1f} s")
    print(f"prefill  {s['prompt_tokens']} tokens in {s['prompt_ms']/1000:.1f} s = {s['prompt_tok_s']:.0f} tok/s")
    print(f"decode   {s['gen_tokens']} tokens in {s['gen_ms']/1000:.1f} s = {s['gen_tok_s']:.1f} tok/s, "
          f"{s['ms_per_step']:.1f} ms per target step, draft acceptance {s['draft_acceptance']:.2f}")
    e = s.get("engine")
    if e:
        print(f"step     target {e['gen.wall_ms_per_step']:.1f} ms (CPU experts {e['gen.host_ms_per_step']:.1f}, inputs/waits "
              f"{e['gen.inputs_ms_per_step']:.1f}, sync {e['gen.sync_ms_per_step']:.1f}, GPU queueing {e['gen.device_ms_per_step']:.1f}, "
              f"other {e['gen.other_ms_per_step']:.1f}), {e['gen.splits_per_step']:.0f} splits; "
              f"drafts {e['draft_gen.wall_ms_per_step']:.1f} ms (CPU {e['draft_gen.host_ms_per_step']:.1f}, "
              f"{e['draft_gen.builds']:.0f} graph builds)")
        print(f"prefill  layer-major {e['layer_major.runs']:.0f} runs, {e['layer_major.groups']:.0f} groups, "
              f"{e['layer_major.staged_gib']:.1f} GiB staged, {e['layer_major.ms']/1000:.1f} s; target prompt batches "
              f"{e['prompt.wall_ms']/1000:.1f} s, MTP prompt batches {e['draft_prompt.wall_ms']/1000:.1f} s")
        print(f"hot      hit rate {e['hot.hit_rate']:.3f}, {e['hot.refills']:.0f} refills ({e['hot.refill_ms']/1000:.1f} s), "
              f"{e['hot.swapped']:.0f} experts swapped in ({e['hot.swap_ms']/1000:.1f} s)")


def cmd_run(args):
    recs = collect(args.sessions, args.log_dir)
    if args.first:
        recs = recs[:args.first]
    if not recs:
        sys.exit("no request logs found")
    print(f"{len(recs)} requests from {len(set(session_of(r) for r in recs))} session(s)")

    if not args.force:
        others = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
        if others:
            sys.exit(f"another llama-server is running (pid {' '.join(others)}): two copies of the model do not fit in VRAM")

    tmp = tempfile.mkdtemp(prefix="qwen-replay-")
    env = os.environ.copy()
    req_log = os.path.join(tmp, "requests.jsonl")
    env["LLAMA_REQUEST_LOG"] = req_log
    env.pop("LLAMA_ROUTING_LOG", None)
    if args.stock:
        env.pop("LLAMA_CODE_SERVER_BIN", None)
        engine, commit = "stock", "stock"
    else:
        engine = os.path.realpath(args.engine)
        if not os.path.exists(os.path.join(engine, "llama-server")):
            sys.exit(f"no llama-server in {engine}")
        commit = engine_commit(engine)
        wrapper = os.path.join(tmp, "llama-server")
        with open(wrapper, "w") as f:
            f.write(WRAPPER.format(engine=engine, extra="".join(" " + shlex.quote(a) for a in shlex.split(args.args))))
        os.chmod(wrapper, 0o755)
        env["LLAMA_CODE_SERVER_BIN"] = wrapper
    for kv in args.env:
        k, _, v = kv.partition("=")
        env[k] = v

    server_log = os.path.join(tmp, "llama-server.log")
    print(f"server: {engine} ({commit}), log {server_log}")
    with open(server_log, "w") as logf:
        proc = subprocess.Popen([LLAMA_CODE, "serve", "--model", args.model, "--port", str(args.port)],
                                env=env, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    results = []
    try:
        t_load = wait_health(args.port, proc)
        print(f"loaded in {t_load:.0f} s")
        print(f"{'#':>4}  {'prompt':>7} {'new':>7} {'prefill ms':>10}  {'gen':>5} {'gen ms':>8} {'ms/step':>7} {'draft':>9}")
        for i, rec in enumerate(recs):
            body = dict(rec["request"])
            body["stream"] = False
            body.pop("stream_options", None)
            usage = (rec.get("response") or {}).get("usage") or {}
            n_gen = usage.get("completion_tokens") or body.get("max_tokens") or 256
            if args.gen_cap:
                n_gen = min(n_gen, args.gen_cap)
            body["max_tokens"] = max(1, n_gen)
            body["seed"] = args.seed
            t0 = time.time()
            r = {"index": i, "session": session_of(rec), "timestamp": rec.get("timestamp")}
            try:
                resp = post(args.port, body)
                t = resp.get("timings", {})
                r.update({
                    "prompt_n": t.get("prompt_n", 0), "cache_n": t.get("cache_n", 0), "prompt_ms": t.get("prompt_ms", 0.0),
                    "gen_n": t.get("predicted_n", 0), "gen_ms": t.get("predicted_ms", 0.0),
                    "draft_n": t.get("draft_n", 0), "draft_accepted": t.get("draft_n_accepted", 0),
                })
            except Exception as e:
                r["error"] = str(e)
            r["wall_ms"] = (time.time() - t0) * 1000
            results.append(r)
            if r.get("error"):
                print(f"{i:4d}  error: {r['error']}")
            else:
                steps = max(1, r["gen_n"] - r["draft_accepted"])
                print(f"{i:4d}  {r['prompt_n'] + r['cache_n']:7d} {r['prompt_n']:7d} {r['prompt_ms']:10.0f}  {r['gen_n']:5d} "
                      f"{r['gen_ms']:8.0f} {r['gen_ms']/steps:7.1f} {r['draft_accepted']:4d}/{r['draft_n']:<4d}", flush=True)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass

    # the engine records, one per request in the same order (cancelled ones included)
    if os.path.exists(req_log):
        eng = [json.loads(l) for l in open(req_log) if l.strip()]
        if len(eng) == len(results):
            for r, e in zip(results, eng):
                r["engine"] = e.get("engine")
        else:
            print(f"warning: {len(eng)} engine records for {len(results)} requests, not merged", file=sys.stderr)

    s = summarize(results)
    print_summary(f"{engine} ({commit})", s)
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"engine": engine, "commit": commit, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "sessions": args.sessions, "gen_cap": args.gen_cap, "summary": s, "requests": results}, f, indent=1)
        print(f"saved {args.output}")


def cmd_compare(args):
    a, b = json.load(open(args.a)), json.load(open(args.b))
    sa, sb = a["summary"], b["summary"]
    print(f"{'':28} {'A':>12} {'B':>12} {'B/A':>7}")
    print(f"{'':28} {a['commit'][:12]:>12} {b['commit'][:12]:>12}")
    rows = [("requests", "requests"), ("prefill tokens", "prompt_tokens"), ("prefill s", "prompt_ms"),
            ("prefill tok/s", "prompt_tok_s"), ("decode tokens", "gen_tokens"), ("decode s", "gen_ms"),
            ("decode tok/s", "gen_tok_s"), ("ms per target step", "ms_per_step"), ("draft acceptance", "draft_acceptance"),
            ("wall s", "wall_s")]
    for label, k in rows:
        va, vb = sa.get(k, 0), sb.get(k, 0)
        if k.endswith("_ms"):
            va, vb = va / 1000, vb / 1000
        ratio = f"{vb/va:7.3f}" if va else "      -"
        print(f"{label:28} {va:12.2f} {vb:12.2f} {ratio}")
    ea, eb = sa.get("engine", {}), sb.get("engine", {})
    for k in sorted(set(ea) & set(eb)):
        va, vb = ea[k], eb[k]
        ratio = f"{vb/va:7.3f}" if va else "      -"
        print(f"{k:28} {va:12.2f} {vb:12.2f} {ratio}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dir", default=LOG_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("sessions", nargs="+")
    r.add_argument("--args", default="", help="extra server arguments, after Llama Code's (the last value of an option wins)")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--engine", default=ENGINE_CURRENT, help="directory with llama-server and its libraries")
    g.add_argument("--stock", action="store_true", help="Llama Code's own llama.cpp build")
    r.add_argument("--model", default=MODEL)
    r.add_argument("--port", type=int, default=8097)
    r.add_argument("--first", type=int, default=0, help="only the first N requests")
    r.add_argument("--gen-cap", type=int, default=256, help="generated tokens per request at most (0 = as recorded)")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--env", action="append", default=[], help="KEY=VALUE for the server, repeatable")
    r.add_argument("--force", action="store_true", help="start even if another llama-server runs")
    r.add_argument("-o", "--output")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = p.parse_args()
    {"list": cmd_list, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
