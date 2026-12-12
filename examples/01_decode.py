"""比较 Top-p、贪心和有限集合的语法约束。依赖 NumPy。"""
import json
import numpy as np


def distribution(scores, allowed, temperature=1.0, top_p=1.0):
    if not 0 < top_p <= 1 or temperature < 0:
        raise ValueError("要求 0 < top_p ≤ 1，temperature ≥ 0")
    ids = np.flatnonzero(allowed & np.isfinite(scores))
    if not len(ids):
        raise ValueError("没有合法续写，检查约束和前缀")
    ids = ids[np.argsort(-scores[ids], kind="stable")]
    probs = np.zeros(len(scores))
    if temperature == 0:
        probs[ids[0]] = 1
        return probs
    p = np.exp((scores[ids] - scores[ids[0]]) / temperature)
    p /= p.sum()
    n = len(p) if top_p == 1 else np.searchsorted(p.cumsum(), top_p) + 1
    probs[ids[:n]] = p[:n] / p[:n].sum()
    return probs


def generate(rng):
    choices = ('{"flag":true}', '{"flag":false}')
    vocab = ('{"flag":', 'tru', 'e}', 'false', '}', 'x', '<eos>')
    prefix = ""
    for _ in range(8):
        # 仅演示可完整列举的语言，所有合法前缀都能用本词表补全。
        allowed = np.array([any(s.startswith(prefix + tok) for s in choices)
                            for tok in vocab[:-1]] + [prefix in choices])
        scores = rng.normal(size=len(vocab))
        scores[-2] = 99.0  # 故意让非法 token 成为模型首选
        p = distribution(scores, allowed, top_p=0.9)
        assert p[-2] == 0
        token = rng.choice(vocab, p=p)
        if token == '<eos>':
            return prefix
        prefix += token
    raise RuntimeError("超过生成预算")


def main():
    rng = np.random.default_rng(336)
    logits = np.log([0.5, 0.3, 0.15, 0.05])
    allowed = np.ones(4, dtype=bool)
    p = distribution(logits, allowed, top_p=0.75)
    np.testing.assert_allclose(p, [0.625, 0.375, 0., 0.])
    assert distribution(logits, allowed, temperature=0)[0] == 1
    print(f"top-p=0.75: {p}")
    outputs = [json.loads(generate(rng)) for _ in range(100)]
    assert all(set(o) == {"flag"} and isinstance(o["flag"], bool) for o in outputs)
    print(f"valid JSON: {len(outputs)}, true: {sum(o['flag'] for o in outputs)}")


if __name__ == "__main__":
    main()
