"""用分块平均和残差量化，观察粗到细的重建与尺度掩码。"""
import numpy as np

y, x = np.indices((16, 16))
image = (x + 2*y) / 45 + .05 * (-1.)**(x+y)
recon = np.zeros_like(image)
errors = []
for size in (1, 2, 4, 8, 16):
    block = 16 // size
    residual = (image - recon).reshape(size, block, size, block).mean((1, 3))
    # 教学用有限标量码本，真实 VAR 使用学习得到的向量码本。
    codes = np.round(residual * 32).clip(-32, 32) / 32
    recon += codes.repeat(block, 0).repeat(block, 1)
    errors.append(np.mean((image-recon)**2))
    print(f"{size:2d} x {size:2d}: MSE {errors[-1]:.6f}")

sizes = np.array([1, 2, 3, 4, 5, 6, 8, 10, 13, 16])
level = np.repeat(np.arange(len(sizes)), sizes**2)
visible = level[:, None] >= level[None, :]
print(f"levels={len(sizes)}, total sites={len(level)}, visible pairs={visible.sum()}")
assert visible[1, 4] and not visible[1, 5] and visible[5, 1]
assert len(level) == 680 and np.all(np.diff(errors) < 0)
# 将两张细纹相反的图像降为 8x8，粗表示发生碰撞。
other = (x + 2*y) / 45 - .05 * (-1.)**(x+y)
assert not np.allclose(other, image)
np.testing.assert_allclose((image-other).reshape(8, 2, 8, 2).mean((1, 3)), 0, atol=1e-12)
