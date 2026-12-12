"""估算矩阵乘法的屋顶线转折点，区分梯度下溢和小更新被舍入。"""

import numpy as np


def roofline(m, width=4096, peak=300e12, bandwidth=2e12):
    """每个 BF16 元素占两字节，权重只读一次，返回微秒下界。"""
    flops = 2 * m * width**2
    traffic = 2 * (width**2 + 2 * m * width)
    return flops / traffic, 1e6 * flops / peak, 1e6 * traffic / bandwidth


def main():
    m = np.arange(1, 513, dtype=np.float64)
    intensity, arithmetic, memory = roofline(m)
    crossing = np.flatnonzero(arithmetic >= memory)[0]
    assert m[crossing] == 162 and intensity[crossing - 1] < 150 <= intensity[crossing]
    for size in (1, 128, 161, 162, 512):
        rate, comp, io = roofline(size)
        print(f"M={size:3d} | 强度 {rate:7.3f} | 计算 {comp:7.3f} 微秒 | "
              f"搬运 {io:7.3f} 微秒 | 下界 {max(comp, io):7.3f} 微秒")

    # 模拟只在传递梯度时用 FP16，再还原为 FP32。
    grad = np.float32(1e-8)
    direct = np.float16(grad)
    factor = np.float32(2**14)
    restored = np.float32(np.float16(grad * factor)) / factor
    assert direct == 0 and abs(restored - grad) / grad < 0.001
    print(f"直接转半精度 {float(direct):.2e}，先放大再还原 {restored:.4e}")

    # 同样的更新，比较每步舍入与最后一步舍入。
    step = np.float32(1e-4)
    low, master = np.float16(1), np.float32(1)
    for _ in range(100):
        low = np.float16(np.float32(low) - step)
        master -= step
    assert low == 1 and abs(float(master) - 0.99) < 2e-6
    assert np.float16(master) != low
    print(f"直接更新 {float(low):.6f}，主权重 {master:.6f}，前向副本 {float(np.float16(master)):.6f}")


if __name__ == "__main__":
    main()
