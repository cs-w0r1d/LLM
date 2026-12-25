"""从 vLLM 聊天流测量首段正文、结束原因和用量。默认离线回放，--port 连接本机。"""
import argparse
import http.client
import json
import time


def read_chat(lines):
    """单个聊天候选，输入为 (到达时间 ms, 一行 bytes)。仅处理 vLLM 的单行 data 帧。"""
    first_event = first_text = reason = usage = None
    text = []
    for ms, line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if first_text is None or reason is None or not usage or "completion_tokens" not in usage:
                raise ValueError("缺正文、结束原因或用量")
            return dict(text="".join(text), first_event=first_event, first_text=first_text,
                        end=ms, reason=reason, tokens=usage["completion_tokens"])
        event = json.loads(data)
        if "error" in event:
            raise ValueError("服务端报告错误")
        if first_event is None:
            first_event = ms
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice["index"] != 0:
                raise ValueError("示例只支持 n=1")
            delta = choice.get("delta") or {}
            if delta.get("content"):
                if first_text is None:
                    first_text = ms
                text.append(delta["content"])
            if choice.get("finish_reason") is not None:
                reason = choice["finish_reason"]
    raise ValueError("连接在 [DONE] 之前关闭")


def split_lines(chunks):
    """按换行切原始字节，保留半行。不要在中文字符中间单独解码网络块。"""
    pending = b""
    for ms, chunk in chunks:
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            yield ms, line
    if pending:
        raise ValueError("半行数据")


def replay():
    def frame(**event):
        return ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()

    def choice(delta, finish=None):
        return frame(choices=[dict(index=0, delta=delta, finish_reason=finish)])

    first = choice({"role": "assistant", "content": ""})
    second = choice({"content": "北"})
    cut = second.index("北".encode()) + 1
    final = choice({"content": "京"}) + choice({}, "stop")
    stats = frame(choices=[], usage={"completion_tokens": 3})
    done = b"data: [DONE]\n\n"
    chunks = [(9, first), (12, second[:cut]), (17, second[cut:]),
              (25, final), (27, stats), (28, done)]
    result = read_chat(split_lines(chunks))
    assert result == dict(text="北京", first_event=9, first_text=17, end=28, reason="stop", tokens=3)
    print(result)
    wire = b"".join(chunk for _, chunk in chunks)
    for i in range(1, len(wire)):
        other = read_chat(split_lines([(0, wire[:i]), (1, wire[i:])]))
        assert (other["text"], other["tokens"], other["reason"]) == ("北京", 3, "stop")
    for broken in (chunks[:-1], chunks[:-2]+[(28, done)],
                   chunks[:1]+[(15, frame(error={"message": "error"})+done)]):
        try:
            read_chat(split_lines(broken))
        except ValueError:
            continue
        raise AssertionError("不能把错误流当成完成")
    print(f"{len(wire)-1} 种切分、3 种错误流检查通过")


def request(port, model):
    payload = dict(model=model, messages=[{"role": "user", "content": "只回答中国的首都叫什么。"}],
                   temperature=0, max_tokens=64, n=1, stream=True, stream_options={"include_usage": True})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        # HTTPResponse 按行迭代，时间记录在整行到达以后。
        print(read_chat(((time.perf_counter()-start)*1000, line) for line in response))
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, help="指定端口才会请求本机 vLLM 服务")
    parser.add_argument("--model", default="atlas")
    args = parser.parse_args()
    if args.port is None:
        replay()
    else:
        request(args.port, args.model)
