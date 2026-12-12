"""一维玩具仿真：动作块执行长度对突发偏移的影响，仅依赖 NumPy。"""
import numpy as np


def simulate(execute, horizon=4):
    if not 1 <= execute <= horizon:
        raise ValueError("执行步数必须在 1 到预测步长之间")
    x = 0.0
    goal = 1.0
    calls = 0
    history = []
    actions = []
    for t in range(8):
        # 第 3 步开始前受到扰动，只有重新观测才会察觉。
        if t == 2:
            x += 0.4
        if not actions:
            observation = x
            plan = []
            for _ in range(horizon):
                action = float(np.clip(goal - observation, -0.25, 0.25))
                plan.append(action)
                observation += action
            actions = plan[:execute]
            calls += 1
        x += actions.pop(0)
        history.append(x)
    return np.array(history), calls


def main():
    frequent, high = simulate(1)
    sparse, low = simulate(4)
    # 第 3 步重新读取状态的策略会提前停止。
    np.testing.assert_allclose(frequent[:2], sparse[:2])
    np.testing.assert_allclose(frequent.max(), 1)
    np.testing.assert_allclose(sparse.max(), 1.4)
    assert high == 8 and low == 2
    np.testing.assert_allclose(frequent[-1], 1)
    np.testing.assert_allclose(sparse[-1], 1)
    print(f"逐步重规划共 {high} 次，轨迹", frequent)
    print(f"每 4 步重规划共 {low} 次，轨迹", sparse)


if __name__ == "__main__":
    main()
