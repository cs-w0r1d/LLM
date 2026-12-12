"""对照双向 CLIP 梯度、只算行方向和错误拆分负例的结果。"""
import numpy as np


def forward(scores):
    z = scores - scores.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p.diagonal().mean(), (np.exp(log_p) - np.eye(len(scores))) / len(scores)


def symmetric(scores):
    row, dr = forward(scores)
    col, dc = forward(scores.T)
    return (row + col) / 2, (dr + dc.T) / 2


def main():
    scores = np.array([[4., 1.], [5., 6.]])
    loss, grad = symmetric(scores)
    approx = np.empty_like(scores)
    for i, j in np.ndindex(scores.shape):
        d = np.zeros_like(scores)
        d[i, j] = 1e-5
        approx[i, j] = (symmetric(scores + d)[0] - symmetric(scores - d)[0]) / 2e-5
    np.testing.assert_allclose(grad, approx, atol=1e-9)
    np.testing.assert_allclose(grad.sum(), 0., atol=1e-12)
    assert np.all(scores.argmax(1) == np.arange(2))
    assert np.count_nonzero(scores.argmax(0) == np.arange(2)) == 1
    print(f"行损失 {forward(scores)[0]:.6f}，列损失 {forward(scores.T)[0]:.6f}")
    print(f"双向损失 {loss:.6f}，梯度\n{grad.round(6)}")

    # 两个设备各有两个样本，分块边界外存在高分负例。
    full = np.block([[scores, np.eye(2)*6], [np.eye(2)*6, scores]])
    full_loss, _ = symmetric(full)
    local_loss = np.mean([symmetric(full[i:i+2, i:i+2])[0] for i in [0, 2]])
    assert full_loss > local_loss
    np.testing.assert_allclose(loss, local_loss)
    print(f"全批次 {full_loss:.6f}，两小批独立平均 {local_loss:.6f}")

    # 将每个分数加相同常数不改变损失，但改变某一整行会影响列竞争。
    np.testing.assert_allclose(symmetric(scores + 1000)[0], loss)
    shifted = scores + np.array([[2.], [0.]])
    np.testing.assert_allclose(forward(shifted)[0], forward(scores)[0])
    assert symmetric(shifted)[0] < loss


if __name__ == "__main__":
    main()
