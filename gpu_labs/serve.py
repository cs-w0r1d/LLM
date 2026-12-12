"""仅连接本机的 vLLM 选修实验。服务端与请求发送端分别在两个终端启动。"""
import argparse
import http.client
import json
import math
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "atlas"
DOCS = {"east": "东店周日闭店时间为 16:30。", "west": "西店周日闭店时间为 18:30。"}


def launch(model, port, chunk, cache):
    # 0.10.2 的 V1 生成引擎强制启用分块，选 V0 才能做开关对照。
    argv = ["vllm", "serve", str(model.resolve()), "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", MODEL, "--dtype", "bfloat16", "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.88", "--max-num-seqs", "16", "--enforce-eager",
            "--max-num-batched-tokens", "512" if chunk else "4096",
            "--enable-chunked-prefill" if chunk else "--no-enable-chunked-prefill",
            "--enable-prefix-caching" if cache else "--no-enable-prefix-caching"]
    print(json.dumps(argv), flush=True)
    subprocess.run(argv, env=dict(os.environ, VLLM_USE_V1="0"), check=True)


def tokens(i, shared):
    # 固定长度交错，长请求可跨多个 512-token 块。所有 ID 均落在示例 Qwen 词表内。
    length = 2048 if i % 2 == 0 else 128
    prefix = 1536 if length == 2048 and shared else 0
    head = random.Random(336)
    tail = random.Random(10000 + i)
    return ([head.randint(100, 20000) for _ in range(prefix)] +
            [tail.randint(100, 20000) for _ in range(length-prefix)])


def post(port, route, payload, parse):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        conn.request("POST", "/v1/"+route, json.dumps({"model": MODEL, **payload}),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(300)!r}")
        return parse(response)
    finally:
        conn.close()


def stream(response):
    first, usage = None, {}
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(str(event["error"])[:200])
        if first is None and any(c.get("text") for c in event.get("choices", [])):
            first = time.perf_counter()
        usage = event.get("usage") or usage
    else:
        raise ValueError("流式请求中断")
    if first is None or "completion_tokens" not in usage:
        raise ValueError("缺少首段文本或 token 计数")
    return first, usage


def request(port, ids, due):
    start = time.perf_counter()
    record = dict(prompt=len(ids), lag_ms=(start-due)*1000)
    try:
        first, usage = post(port, "completions",
                            dict(prompt=ids, max_tokens=32, temperature=0, ignore_eos=True,
                                 add_special_tokens=False, stream=True,
                                 stream_options={"include_usage": True}), stream)
        if usage["completion_tokens"] != 32 or usage.get("prompt_tokens") != len(ids):
            raise ValueError("服务端 token 数与请求不同")
        record.update(first_ms=(first-start)*1000, total_ms=(time.perf_counter()-start)*1000,
                      output=usage["completion_tokens"])
    except (OSError, ValueError, http.client.HTTPException) as error:
        record["error"] = str(error)
    return record


def summary(records, elapsed):
    ok = [row for row in records if "error" not in row]

    def p95(rows, key):
        if rows:
            return round(sorted(r[key] for r in rows)[math.ceil(.95*len(rows))-1], 3)

    return dict(requests=len(records), failures=len(records)-len(ok), elapsed=elapsed,
                output_tokens_s=sum(row["output"] for row in ok)/elapsed,
                client_lag_p95_ms=p95(records, "lag_ms"), total_p95_ms=p95(ok, "total_ms"),
                first_p95_ms={str(k): p95([r for r in ok if r["prompt"] == k], "first_ms")
                              for k in (128, 2048)})


def bench(a):
    inputs = [tokens(i, a.shared) for i in range(a.count)]
    # 独立的非共享请求预热，不提前填入正式的公共前缀。
    for i in (-2, -1):
        warm = request(a.port, tokens(i, False), time.perf_counter())
        if "error" in warm:
            raise RuntimeError(warm)
    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = []
        begin = time.perf_counter()
        for i, ids in enumerate(inputs):
            due = begin + i/a.qps
            time.sleep(max(due - time.perf_counter(), 0))
            jobs.append(pool.submit(request, a.port, ids, due))
        records = [job.result() for job in jobs]
        elapsed = time.perf_counter() - begin
    stats = summary(records, elapsed)
    print(json.dumps(dict(qps=a.qps, shared=a.shared, summary=stats, rows=records)))
    if stats["failures"]:
        raise SystemExit(1)


def agent(port):
    def chat(prompt):
        answer = post(port, "chat/completions",
                      dict(messages=[{"role": "user", "content": prompt}], max_tokens=60,
                           temperature=0), json.load)
        return answer["choices"][0]["message"]["content"].strip()

    question = "西店周日几点闭店？"
    key = chat(f"按门店检索。东店只输出 east，西店只输出 west。问题是{question}")
    if key not in DOCS:
        raise ValueError("工具参数未通过白名单校验，停止")
    reply = chat(f"资料 [{key}] {DOCS[key]} 问题是{question} 仅输出时间和方括号出处，例如 09:00 [east]。")
    print(json.dumps(dict(tool="lookup", key=key, evidence=DOCS[key], reply=reply), ensure_ascii=False))
    if key != "west" or reply != "18:30 [west]":
        raise ValueError("路由、答案或引用未通过严格匹配，请检查原始结果")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    modes = p.add_subparsers(dest="mode", required=True)
    server = modes.add_parser("server")
    server.add_argument("--model", type=Path, required=True)
    server.add_argument("--chunk", action="store_true")
    server.add_argument("--cache", action="store_true")
    load = modes.add_parser("bench")
    load.add_argument("--qps", type=float, default=2)
    load.add_argument("--count", type=int, default=32)
    load.add_argument("--shared", action="store_true")
    modes.add_parser("agent")
    a = p.parse_args()
    if a.mode == "server":
        if not a.model.is_dir():
            p.error("请指定本地模型目录")
        launch(a.model, a.port, a.chunk, a.cache)
    elif a.mode == "bench":
        if not (0.1 <= a.qps <= 20 and 2 <= a.count <= 128):
            p.error("教学压测范围为 0.1–20 QPS、2–128 次请求")
        bench(a)
    else:
        agent(a.port)
