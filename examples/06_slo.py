"""固定到达率、单服务台、先到先服务的合成轨迹，只演示指标口径。"""

from math import ceil
from statistics import mean


def percentile(values, q):
    return sorted(values)[ceil(len(values) * q) - 1]


def trace(rate, seconds=60):
    free = 0.0
    for i in range(rate * seconds):
        sent = i / rate
        start = max(sent, free)
        # 每 10 条中有 1 条长提示，统一生成 4 个词。
        first = start + (0.2 if i % 10 == 0 else 0.04)
        tokens = [first + j * 0.02 for j in range(4)]
        free = tokens[-1]
        yield sent, tokens


def summarize(rate):
    data = list(trace(rate))
    first = [tokens[0] - t for t, tokens in data]
    gaps = [(tokens[-1] - tokens[0]) / (len(tokens) - 1) for _, tokens in data]
    good = sum(a <= 0.8 and b <= 0.06 for a, b in zip(first, gaps))
    # 到达窗口为 60 秒，处理吞吐另计清空积压耗时。
    duration = max(60, data[-1][1][-1])
    print(f"到达 {rate}/s | 处理 {len(data)/duration:.2f}/s | "
          f"p99 TTFT {percentile(first, 0.99):.3f}s | "
          f"平均 TPOT {mean(gaps):.3f}s | 达标 {good/len(data):.1%} | "
          f"到达窗口好吞吐 {good/60:.2f}/s")
    return good / len(data)


if __name__ == "__main__":
    rates = [summarize(rate) for rate in (5, 8, 9, 12)]
    assert rates[0] == rates[1] == 1
    assert rates[2] < 0.99 and rates[3] < rates[2]
