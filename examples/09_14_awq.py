"""AWQ 风格的缩放搜索。比较同分布输入与发生偏移的输入。"""
import numpy as np

rng = np.random.default_rng(336)
weight = rng.normal(size=(16, 8))
weight[:2] *= .15
scale = np.ones(16)
scale[:2] = 20
calibration = rng.normal(size=(512, 16)) * scale
test = rng.normal(size=(1024, 16)) * scale
shifted = rng.normal(size=(1024, 16)) * np.roll(scale, 2)
other_group = rng.normal(size=(1024, 16)) * scale[::-1]


def quantize(w):
    # 每 8 个输入通道一组，各输出列分开定标，取对称整数 -7 到 7。
    groups = w.reshape(2, 8, -1)
    step = np.maximum(np.abs(groups).max(1, keepdims=True), 1e-12) / 7
    return (np.round(groups / step).clip(-7, 7) * step).reshape(w.shape)


def error(x, alpha):
    # 只允许查看校准样本来决定缩放向量。
    s = np.mean(abs(calibration), axis=0)**alpha
    transformed = weight * s[:, None]
    np.testing.assert_allclose((x/s) @ transformed, x @ weight, atol=1e-11)
    return np.mean(((x/s) @ quantize(transformed) - x @ weight)**2)


grid = np.arange(20)/20
best = min(grid, key=lambda a: error(calibration, a))
print(f"alpha={best:.2f}")
for name, x in [('calibration', calibration), ('test', test), ('shifted', shifted), ('other group', other_group)]:
    print(f"{name}: MSE {error(x, 0):.4f} -> {error(x, best):.4f}")
assert error(test, best) < error(test, 0)
assert error(shifted, best) > error(shifted, 0)
