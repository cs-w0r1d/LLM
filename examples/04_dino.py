"""用成对合成视图检验 DINO 的中心、锐化与坍缩诊断，运行时只需 NumPy。"""
import numpy as np


def distribution(logits, temperature, center=0.0):
    if temperature <= 0:
        raise ValueError("温度必须为正")
    z = (logits - center) / temperature
    weights = np.exp(z - z.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=-1)


def measure(teacher, student):
    # 交叉熵使用教师给出的目标，按图像平均，单位为 nat。
    ce = -(teacher * np.log(np.maximum(student, 1e-300))).sum(1).mean()
    within = entropy(teacher).mean()
    marginal = entropy(teacher.mean(axis=0))
    match = (teacher.argmax(1) == student.argmax(1)).mean()
    return np.array([ce, within, marginal, marginal - within, match])


def main():
    # 每种模式出现两次。人为添加与图片无关的第 0 维固定偏移。
    signal = np.tile(np.eye(4), (2, 1))
    logits = signal + np.array([3.0, 0.0, 0.0, 0.0])
    center = logits.mean(axis=0)  # 直接用这批的均值，模拟稳定后的中心
    biased = distribution(logits, 0.25)
    sharp = distribution(logits, 0.25, center)
    warm = distribution(logits, 1.0, center)
    flat = np.full_like(sharp, 0.25)
    repeated = np.tile(sharp[0], (len(sharp), 1))
    trials = {
        "same": (repeated, repeated),
        "uniform": (flat, flat),
        "bias": (biased, biased),
        "warm": (warm, warm),
        "aligned": (sharp, sharp),
        "mismatch": (sharp, np.roll(sharp, shift=1, axis=0)),
    }
    print("case          CE    H_cond    H_mix     gap  agreement")
    results = {}
    for name, pair in trials.items():
        row = measure(*pair)
        results[name] = row
        print(f"{name:9}", *(f"{v:8.4f}" for v in row[:-1]),
              "      n/a" if name == "uniform" else f"{row[-1]:8.4f}")

    np.testing.assert_allclose(results["same"][3], 0, atol=1e-12)
    np.testing.assert_allclose(results["uniform"][1:3], np.log(4))
    np.testing.assert_allclose(results["same"][0], results["aligned"][0])
    assert np.all(biased.argmax(axis=1) == 0)
    assert results["aligned"][3] > results["warm"][3] > results["bias"][3]
    np.testing.assert_allclose(results["mismatch"][1:4], results["aligned"][1:4])
    assert results["mismatch"][0] > results["aligned"][0]
    assert results["mismatch"][4] == 0.0


if __name__ == "__main__":
    main()
