"""演示文档框回映射与视频预算。参数来自简化算例，无需模型权重。"""
import numpy as np


def iou(a, b):
    def area(x):
        return np.prod(np.maximum(x[2:] - x[:2], 0))
    intersection = area(np.r_[np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])])
    union = area(a) + area(b) - intersection
    return intersection / union if union > 0 else 0.0


def visual_tokens(h, w, frames, patch=14, merge=2, temporal=2):
    unit = patch * merge
    if h % unit or w % unit:
        raise ValueError("请先按照空间步幅调整尺寸")
    # 模拟尾帧复制以补齐时间块，未计入特殊标记。
    return (h // unit) * (w // unit) * ((frames + temporal - 1) // temporal)


def main():
    # 坐标均指连续像素边界，原图宽 1200，高 800。等比缩放再居中补边。
    source = np.array([300, 200, 600, 400], dtype=float)
    scale = 0.7
    pad = np.array([0, 140, 0, 140])
    model_box = source * scale + pad
    recovered = (model_box - pad) / scale
    wrong = model_box / scale
    np.testing.assert_allclose(model_box, [210, 280, 420, 420])
    np.testing.assert_allclose(source, recovered)
    assert iou(source, recovered) == 1 and iou(source, wrong) == 0
    print("正确回映射 IoU", iou(source, recovered), "忽略填充 IoU", iou(source, wrong))
    assert visual_tokens(560, 840, 1) == 600
    assert visual_tokens(560, 840, 24) == 7200
    assert visual_tokens(280, 420, 24) == 1800
    print("24 帧预算", visual_tokens(560, 840, 24), "高宽减半后", visual_tokens(280, 420, 24))
    # 一个仅出现 0.2 秒的动作，均匀 2 fps 采样会因起始相位产生不同结果。
    def hits(offset):
        times = np.arange(24) / 2 + offset
        return int(np.count_nonzero((times >= 1.1) & (times < 1.3)))
    assert hits(0) == 0 and hits(.2) == 1
    print("2 fps，原采样命中", hits(0), "起始偏移 0.2 秒后命中", hits(.2))


if __name__ == "__main__":
    main()
