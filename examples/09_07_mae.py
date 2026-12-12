"""MAE 掩码消融。对同一批平滑信号比较空间恢复、错位和损失归约。"""
import numpy as np


def compare():
    rng = np.random.default_rng(73)
    batch, side = 128, 8
    count = side ** 2
    ij = np.indices((side, side)).reshape(2, count).T
    dist2 = ((ij[:, None] - ij[None, :]) ** 2).sum(-1)
    # 一块用一个标量代表。固定低频图像与乱序，嵌套选择可见位置。
    waves = np.sin((ij @ rng.normal(size=(2, batch))) * 0.5).T
    perm = rng.random((batch, count)).argsort(axis=1)
    undo = perm.argsort(axis=1)
    row = np.arange(batch)[:, None]
    assert np.all(perm[row, undo] == np.arange(count))
    print("mask   visible   MSE(masked)   MSE(all)   MSE(wrong-position)")
    rows = []
    for ratio in (.25, .5, .75, .875):
        keep = int(count * (1 - ratio))
        slots = perm[:, :keep]
        hidden = undo >= keep
        assert np.all(hidden.sum(axis=1) == count - keep)
        visible = waves[row, slots]

        def restore(values):
            # 解码器用核回归插值。没有访问隐藏块的目标值。
            weights = np.exp(-dist2[slots, :] / 2)
            interp = (values[:, :, None] * weights).sum(1) / weights.sum(1)
            return np.where(hidden, interp, waves)

        pred = restore(visible)
        wrong = restore(np.roll(visible, shift=1, axis=1))
        err = (pred - waves) ** 2
        masked = err[hidden].mean()
        diluted = err.mean()
        shifted = ((wrong - waves) ** 2)[hidden].mean()
        np.testing.assert_allclose(diluted, ratio * masked)
        assert shifted > masked
        print(f"{ratio:5.3f} {keep:6d} {masked:13.5f} {diluted:11.5f} {shifted:17.5f}")
        rows.append(masked)
    assert np.all(np.diff(rows) > 0)  # 仅限本组固定合成样本


if __name__ == "__main__":
    compare()
