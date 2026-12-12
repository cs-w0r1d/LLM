"""单参数的 AdamW 与 Adam + L2 对照。使用 Python 标准库。"""
from math import isclose, sqrt


def train(w, batches, decoupled, lr=1e-3, weight_decay=0.1, b1=0.9, b2=0.999):
    m = v = 0.0
    path = []
    for t, micros in enumerate(batches, 1):
        # 单样本目标为 0.5*(w-y)^2，每次更新使用所有有效目标的均值
        n = sum(len(ys) for ys in micros)
        g = sum(w - y for ys in micros for y in ys) / n
        if not decoupled:
            g += weight_decay * w
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
        if decoupled:
            w *= 1 - lr * weight_decay
        w -= lr * m_hat / (sqrt(v_hat) + 1e-8)
        path.append(w)
    return path


if __name__ == "__main__":
    stream = [[[0.0], [2.0, 2.0, 2.0]], [[3.0, 1.0], [1.5]]]
    combined = [[[0.0, 2.0, 2.0, 2.0]], [[3.0, 1.0, 1.5]]]
    adamw = train(2.0, stream, True)
    coupled = train(2.0, stream, False)
    assert isclose(adamw[0], 1.9988, abs_tol=1e-10, rel_tol=0)
    assert isclose(coupled[0], 1.999, abs_tol=1e-10, rel_tol=0)
    assert train(2.0, combined, True) == adamw
    assert train(2.0, stream, True, weight_decay=0) == train(2.0, stream, False, weight_decay=0)
    print("AdamW:", adamw)
    print("Adam + L2:", coupled)
