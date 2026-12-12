"""后置门控与注意力权重，隔离一次前向传播中的两个不同作用。"""
import numpy as np

# 序列中有两种任务，第一种应当传递第 2 个值，第二种应当忽略该头。
# 刻意固定 QK 产生的分数，使两种任务共享同一份注意力。
scores = np.log([1.0, 9.0])
a = np.exp(scores - scores.max())
a /= a.sum()
sign = np.array([1., -1.])
values = np.array([[0., 0.], [1., 2.]])
readout = np.stack([a @ values] * 2)
target = np.array([[.9, 1.8], [0., 0.]])
before = np.mean((readout - target)**2)

# 只训练一个标量。第一个查询使用 +w，第二个使用 -w。
w = 0.
for _ in range(300):
    gate = 1 / (1 + np.exp(-w * sign[:, None]))
    error = readout * gate - target
    grad = 2 * (error * readout * gate * (1 - gate) * sign[:, None]).mean()
    w -= grad
gate = 1 / (1 + np.exp(-w * sign[:, None]))
after = np.mean((readout * gate - target)**2)
print(f"attention={a}, gates={gate.ravel()}, MSE={before:.6f} -> {after:.6f}")
np.testing.assert_allclose(a, [.1, .9])
assert after < before / 100
# 反例：即便注意力全压到首词，事后乘门也没有改变该分布。
sink = np.array([.999, .001])
assert sink[0] == .999 and np.linalg.norm((sink @ values) * gate[1]) < .001
