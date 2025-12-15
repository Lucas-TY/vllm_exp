#!/usr/bin/env python3
import argparse, csv, json, threading, time, random
from queue import Queue, Empty
import requests

def load_prompts(path):
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line)["prompt"])
    return prompts

def worker(rank, url, prompts, qps_worker, duration, max_tokens, out_q):
    interval = 1.0 / qps_worker if qps_worker > 0 else 0
    rnd = random.Random(rank)
    end_t = time.time() + duration

    while time.time() < end_t:
        prompt = rnd.choice(prompts)
        t0 = time.time()
        try:
            r = requests.post(url, json={"prompt": prompt, "max_tokens": max_tokens}, timeout=60)
            t1 = time.time()
            ok = (r.status_code == 200)
            out_q.put({"ok": ok, "latency": t1 - t0})
        except Exception:
            t1 = time.time()
            out_q.put({"ok": False, "latency": t1 - t0})

        now = time.time()
        if now < t0 + interval:
            time.sleep((t0 + interval) - now)

def percentile(xs, p):
    xs = sorted(xs)
    k = int(len(xs) * p / 100)
    k = min(max(k, 0), len(xs) - 1)
    return xs[k]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--qps", type=float, default=5)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    prompts = load_prompts(args.dataset)
    qps_worker = args.qps / args.concurrency

    out_q = Queue()
    threads = []

    start = time.time()
    for r in range(args.concurrency):
        t = threading.Thread(
            target=worker,
            args=(r, args.server_url, prompts, qps_worker,
                  args.duration, args.max_tokens, out_q),
            daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    results = []
    try:
        while True:
            results.append(out_q.get_nowait())
    except Empty:
        pass

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ok", "latency"])
        w.writeheader()
        for r in results: w.writerow(r)

    oks = [r["latency"] for r in results if r["ok"]]
    if oks:
        print("avg latency:", sum(oks)/len(oks))
        print("p95 latency:", percentile(oks, 95))
    print("total requests:", len(results))

if __name__ == "__main__":
    main()
