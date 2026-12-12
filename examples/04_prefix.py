"""视觉前缀实验。检查标签移位、跨样本可见性以及冻结读出层后的投影器梯度。"""
import numpy as np


def pack(first_image):
    # 每段由一个问题、两个视觉位置、一个回答和一个结束符组成。
    values = np.array([0., first_image, first_image, 0., 0.,
                       0., -1., -1., 0., 0.])
    group = np.repeat([0, 1], 5)
    labels = np.array([-100, -100, -100, 0, 2, -100, -100, -100, 1, 2])
    return values, group, labels


def readout(first_image, gain, isolate=True, blind=False):
    v, group, labels = pack(first_image)
    visible = np.tri(len(v), dtype=bool)
    if isolate:
        visible &= group[:, None] == group[None, :]
    if blind:
        visible[:, v != 0] = False  # 这里只屏蔽两个样本里的非零视觉值
    # 所有有效分数都相等的因果注意力。固定三分类读出，不训练读出矩阵。
    attention = visible / visible.sum(axis=1, keepdims=True)
    feature = attention @ v
    pooled = gain * feature
    logits = np.column_stack([pooled, -pooled, np.zeros_like(pooled)])
    return logits, labels, feature


def first_token_loss(gain, blind=False):
    logits, _, feature = readout(1.0, gain, blind=blind)
    z = logits[2]  # 最后一个视觉向量，用来预测位置 3 的答案
    p = np.exp(z - z.max())
    p /= p.sum()
    gradient = (p[0] - p[1] - 1) * feature[2]
    return -np.log(p[0]), gradient


def main():
    logits, labels, _ = readout(1.0, 1.5)
    valid = np.flatnonzero(labels[1:] != -100)
    np.testing.assert_array_equal(valid, [2, 3, 7, 8])
    np.testing.assert_array_equal(labels[1:][valid], [0, 2, 1, 2])
    print("预测位置", valid, "对应标签", labels[1:][valid])
    for isolate in [True, False]:
        a = readout(1., 1.5, isolate)[0]
        b = readout(-1., 1.5, isolate)[0]
        drift = abs(a[7, 0] - b[7, 0])
        np.testing.assert_allclose(drift, 0.0 if isolate else .75)
        print(f"样本隔离={isolate}，替换第一图后，第二个答案的首类分数变化 {drift:.3f}")
    np.testing.assert_allclose(logits[2], [1., -1., 0.])
    for blind in (False, True):
        loss, grad = first_token_loss(1.5, blind)
        eps = 1e-5
        estimate = (first_token_loss(1.5 + eps, blind)[0]
                    - first_token_loss(1.5 - eps, blind)[0]) / (2 * eps)
        np.testing.assert_allclose(estimate, grad, atol=1e-9)
        assert (abs(grad) < 1e-12) == blind
        print(f"屏蔽图像={blind}，第一答案首词损失 {loss:.6f}，投影增益梯度 {grad:.6f}")


if __name__ == "__main__":
    main()
