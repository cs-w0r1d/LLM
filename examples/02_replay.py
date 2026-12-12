"""断点回放实验。区分忘记恢复 AdamW 动量和忘记恢复采样随机状态的可见信号。"""
from copy import deepcopy
import numpy as np


def start():
    return dict(w=np.array([0.2, -0.7, 0.6]), m=np.zeros(3), v=np.zeros(3),
                t=0, rng=np.random.default_rng(31))


def step(s, x, y):
    # 先记下本步输入、损失、梯度，再记录更新后的参数。
    ids = s["rng"].choice(len(y), 8, replace=False)
    residual = x[ids] @ s["w"] - y[ids]
    loss = np.mean(residual ** 2) / 2
    grad = x[ids].T @ residual / len(ids)
    s["t"] += 1
    s["m"] = 0.9 * s["m"] + 0.1 * grad
    s["v"] = 0.95 * s["v"] + 0.05 * grad ** 2
    m_hat = s["m"] / (1 - 0.9 ** s["t"])
    v_hat = s["v"] / (1 - 0.95 ** s["t"])
    s["w"] = (1 - 0.01 * 0.1) * s["w"] - 0.01 * m_hat / (np.sqrt(v_hat) + 1e-8)
    return dict(ids=ids, loss=loss, grad=grad, weights=s["w"].copy())


if __name__ == "__main__":
    data = np.random.default_rng(6)
    x = data.normal(size=(64, 3))
    y = x @ [1.0, 0.4, -2.0]
    state = start()
    for _ in range(15):
        step(state, x, y)
    # 内存深拷贝模拟完整检查点，不涉及磁盘或进程。
    checkpoint = deepcopy(state)
    reference = [step(state, x, y) for _ in range(5)]
    for mode in ("complete", "no_moments", "no_sampler"):
        resumed = deepcopy(checkpoint)
        if mode == "no_moments":
            resumed.update(m=np.zeros(3), v=np.zeros(3))
        elif mode == "no_sampler":
            resumed["rng"] = start()["rng"]
        replay = [step(resumed, x, y) for _ in range(5)]
        first = next(((i, key) for i, (a, b) in enumerate(zip(reference, replay), 16)
                      for key in a if not np.array_equal(a[key], b[key])), None)
        assert first == {"complete": None, "no_moments": (16, "weights"),
                         "no_sampler": (16, "ids")}[mode]
        diff = np.max(np.abs(reference[0]["weights"] - replay[0]["weights"]))
        print(f'{mode}: first={first}, loss16={replay[0]["loss"]:.6f}, '
              f'loss17={replay[1]["loss"]:.6f}, max_weight_error16={diff:.6f}')
