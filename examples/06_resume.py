"""模拟随机训练在检查点恢复后的轨迹，分别遗漏动量、随机状态和数据游标。"""

from copy import deepcopy

import numpy as np


def run(stop, saved=None, omit=None):
    rng = np.random.default_rng(336)
    state = {"step": 0, "cursor": 0, "w": np.zeros(3), "velocity": np.zeros(3)}
    if saved is not None:
        for key in state:
            if key != omit:
                state[key] = deepcopy(saved[key])
        if omit != "rng":
            rng.bit_generator.state = deepcopy(saved["rng"])

    trace = []
    while state["step"] < stop:
        ids = np.arange(state["cursor"], state["cursor"] + 4)
        x = np.stack([np.cos(ids), np.sin(ids), (ids % 7) / 7], axis=1)
        target = x @ np.array([0.2, -0.4, 0.6])
        mask = rng.random(x.shape) >= 0.25
        noisy = x * mask / 0.75
        error = noisy @ state["w"] - target
        lr = 0.1 / (1 + 0.05 * state["step"])
        state["velocity"] *= 0.9
        state["velocity"] += noisy.T @ error / len(ids)
        state["w"] -= lr * state["velocity"]
        trace.append((ids.copy(), mask.copy(), error @ error / len(ids), state["w"].copy()))
        state["cursor"] += len(ids)
        state["step"] += 1

    state["rng"] = deepcopy(rng.bit_generator.state)
    return state, trace


def main():
    final, truth = run(20)
    saved, _ = run(10)
    assert saved["cursor"] == 40
    for omitted in (None, "velocity", "rng", "cursor"):
        actual, trace = run(20, saved, omitted)
        delta = np.linalg.norm(actual["w"] - final["w"])
        print(f"遗漏 {str(omitted):8} | 恢复首批 {trace[0][0]} | "
              f"首批更新前损失 {trace[0][2]:.6f} | 终点权重偏差 {delta:.6f}")
        if omitted is None:
            for reference, observed in zip(truth[10:], trace):
                for a, b in zip(reference, observed):
                    np.testing.assert_array_equal(a, b)
            assert delta == 0
        else:
            assert delta > 1e-5
            if omitted == "velocity":
                assert truth[10][2] == trace[0][2]
                assert not np.array_equal(truth[10][3], trace[0][3])
            if omitted == "rng":
                assert not np.array_equal(truth[10][1], trace[0][1])
            if omitted == "cursor":
                assert trace[0][0][0] == 0


if __name__ == "__main__":
    main()
