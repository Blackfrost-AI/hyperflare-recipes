#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Blackfrost AI
# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only DGX Spark benchmark suite for Inkling-2-Mini-Derisked on Flare/Helios.

Measures:
  1. Single-stream decode & TTFT on code / prose / devops at temp 0 and temp 1
  2. Live OpenAI tool-calling round trip (get_weather)
  3. ~10k-token long-context prefill & decode
  4. ~56k-token needle-in-a-haystack prefill, decode, and exact recall
  5. Concurrency scaling across 1, 2, 4, and 8 simultaneous streams

Usage:
  python3 recipes/dgx-spark-inkling2-mini-derisked/bench.py \
    --base http://127.0.0.1:8000/v1 --model Inkling-2-Mini-Derisked
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three unit tests.",
    "prose": "Explain how DNS caching works, from the stub resolver to the authoritative server, in about 250 words.",
    "devops": "Write a systemd unit file for a Python web service with automatic restart, then explain each directive.",
}
CONC_PROMPTS = [
    PROMPTS["code"],
    PROMPTS["prose"],
    PROMPTS["devops"],
    "Describe how a transistor amplifies a signal, then give a worked example with numbers.",
]
WORDS = ("harbor", "copper", "lantern", "meadow", "quartz", "willow", "ember", "falcon", "garnet", "isle")


def stream_req(base, model, prompt, max_tokens=300, temperature=0.0, tools=None, api_key=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    ttft = None
    usage = None
    content = ""
    finish = None
    tool_calls = []
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content") or ""
                r = d.get("reasoning_content") or d.get("reasoning") or ""
                tc = d.get("tool_calls") or []
                if (c or r or tc) and ttft is None:
                    ttft = time.perf_counter() - t0
                content += c
                tool_calls.extend(tc)
                finish = ch.get("finish_reason") or finish
    wall = time.perf_counter() - t0
    u = usage or {}
    ptok = u.get("prompt_tokens") or 0
    ctok = u.get("completion_tokens") or 0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 3) if ttft else None,
        "wall_s": round(wall, 3),
        "prefill_tok_s": round(ptok / ttft, 2) if ptok and ttft else None,
        "decode_tok_s": round((ctok - 1) / max(wall - (ttft or 0.0), 1e-6), 2) if ctok > 1 and ttft else None,
        "finish_reason": finish,
        "content": content.strip()[:120],
        "tool_calls": tool_calls[:2] if tool_calls else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Inkling-2-Mini-Derisked")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--skip-long", action="store_true", help="skip 10k and 56k long-context probes")
    ap.add_argument("--skip-concurrency", action="store_true", help="skip n=1..8 concurrency probes")
    args = ap.parse_args()

    nonce = int(time.time()) % 100000
    print("=== WARMUP ===")
    print(json.dumps(stream_req(args.base, args.model, "Reply with OK only.", 64, 0.0, api_key=args.api_key)))

    for temp in (0.0, 1.0):
        print(f"\n=== SINGLE-STREAM (temp={temp}, {args.repeats} repeats x 300 tok) ===")
        vals = []
        for rep in range(args.repeats):
            for name in ("code", "prose", "devops"):
                r = stream_req(args.base, args.model, f"[n{nonce}r{rep}t{int(temp)}] " + PROMPTS[name], 300, temp, api_key=args.api_key)
                vals.append(r["decode_tok_s"])
                print(f"  {name:6s} rep={rep}: decode={r['decode_tok_s']:6.2f} tok/s  ttft={r['ttft_s']:.3f}s  ctok={r['completion_tokens']}")
        print(f"SUMMARY temp={temp}: median={statistics.median(vals):.1f}  min={min(vals):.1f}  max={max(vals):.1f} tok/s")

    print("\n=== TOOL CALL ===")
    tr = stream_req(
        args.base, args.model,
        "What is the weather in Tokyo right now? Use the get_weather tool.",
        200, 0.0,
        tools=[{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        api_key=args.api_key,
    )
    print(json.dumps(tr))

    if not args.skip_long:
        print("\n=== LONG PROMPT (~10k tokens) ===")
        lines_10k = [f"Run id bench-{nonce}-10k. Reference log:"] + [
            f"Entry {i}: the {WORDS[i % 10]} team moved item {i * 7919 % 100003} to bay {i % 97} at step {i * 31 % 1009}."
            for i in range(440)
        ]
        print(json.dumps(stream_req(args.base, args.model, "\n".join(lines_10k) + "\n\nSummarize in three sentences.", 200, 0.0, api_key=args.api_key)))

        print("\n=== NEEDLE-IN-A-HAYSTACK (~56k tokens) ===")
        needle = "COBALT-PINE-4719"
        lines_56k = [f"Run id bench-{nonce}-56k. Audit log:"] + [
            f"Entry {i}: SPECIAL AUTHORIZATION TOKEN FOR VERIFICATION IS {needle}. Record verbatim." if i == 1100
            else f"Entry {i}: the {WORDS[i % 10]} team moved item {i * 7919 % 100003} to bay {i % 97} at step {i * 31 % 1009}."
            for i in range(2400)
        ]
        r56 = stream_req(args.base, args.model, "\n".join(lines_56k) + "\n\nWhat is the exact SPECIAL AUTHORIZATION TOKEN? Reply with ONLY the token.", 160, 0.0, api_key=args.api_key)
        r56["needle_found"] = needle in r56["content"]
        print(json.dumps(r56))

    if not args.skip_concurrency:
        print("\n=== CONCURRENCY SCALING (n = 1, 2, 4, 8; 250 tok/stream, temp=0.0) ===")

        def worker(prompt, out, idx, gate):
            gate.wait()
            t0 = time.perf_counter()
            ttft = None
            usage = None
            err = None
            try:
                headers = {"Content-Type": "application/json"}
                if args.api_key:
                    headers["Authorization"] = f"Bearer {args.api_key}"
                body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 250,
                        "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
                req = urllib.request.Request(args.base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
                with urllib.request.urlopen(req, timeout=300) as resp:
                    for raw in resp:
                        line = raw.decode().strip()
                        if not line.startswith("data:") or line.endswith("[DONE]"):
                            continue
                        ev = json.loads(line[5:])
                        if ev.get("usage"):
                            usage = ev["usage"]
                        for ch in ev.get("choices") or []:
                            d = ch.get("delta") or {}
                            if ((d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")) and ttft is None:
                                ttft = time.perf_counter()
            except Exception as e:
                err = repr(e)[:120]
            t1 = time.perf_counter()
            out[idx] = {"t0": t0, "ttft": ttft, "t1": t1, "n": (usage or {}).get("completion_tokens"), "err": err}

        for n in (1, 2, 4, 8):
            for rep in range(args.repeats):
                out = [None] * n
                gate = threading.Event()
                ths = [threading.Thread(target=worker, args=(f"[c{nonce}n{n}r{rep}i{i}] " + CONC_PROMPTS[(i + rep) % 4], out, i, gate)) for i in range(n)]
                for t in ths:
                    t.start()
                gate.set()
                for t in ths:
                    t.join()
                ok = [o for o in out if o and o["n"] and o["ttft"]]
                first = min(o["ttft"] for o in ok)
                last = max(o["t1"] for o in ok)
                tot = round(sum(o["n"] - 1 for o in ok) / max(last - first, 1e-6), 2)
                per = [round((o["n"] - 1) / max(o["t1"] - o["ttft"], 1e-6), 2) for o in ok]
                print(f"CONC n={n} rep={rep}: ok={len(ok)}/{n} total={tot:6.2f} tok/s  per={per}")


if __name__ == "__main__":
    main()
