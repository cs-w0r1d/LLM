"""验证 LoRA 初始梯度、合并等价性与低秩拟合。"""
import numpy as np


def main():
    rng = np.random.default_rng(42)
    n, din, dout, rank = 128, 16, 12, 2
    x = rng.normal(size=(n, din))
    w = rng.normal(size=(dout, din))
    original = w.copy()
    # 构造秩至多为 2 的目标偏移
    target_delta = rng.normal(size=(dout, rank)) @ rng.normal(size=(rank, din)) / din
    target = x @ (w + target_delta).T
    a = rng.normal(scale=0.2, size=(rank, din))
    b = np.zeros((dout, rank))
    scale = 4 / rank

    def loss_and_grad():
        residual = x @ w.T + scale * (x @ a.T) @ b.T - target
        # 对样本取均值，对输出维求和，平方误差前有 1/2
        g = residual.T @ x / n
        return (residual**2).sum() / (2 * n), scale * b.T @ g, scale * g @ a.T

    start, da, db = loss_and_grad()
    assert np.all(da == 0) and np.linalg.norm(db) > 0
    eps = 1e-6
    b[0, 0] = eps
    plus = loss_and_grad()[0]
    b[0, 0] = -eps
    minus = loss_and_grad()[0]
    b[0, 0] = 0
    assert np.isclose((plus - minus) / (2 * eps), db[0, 0])
    for _ in range(500):
        loss, da, db = loss_and_grad()
        a -= 0.1 * da
        b -= 0.1 * db
    end = loss_and_grad()[0]
    merged = w + scale * b @ a
    assert np.allclose(x @ merged.T, x @ w.T + scale * (x @ a.T) @ b.T)
    assert np.array_equal(w, original) and end < start * 1e-4
    print(f"可训练参数 {a.size+b.size}，原矩阵 {w.size}，损失 {start:.6g} → {end:.6g}")


if __name__ == "__main__":
    main()
