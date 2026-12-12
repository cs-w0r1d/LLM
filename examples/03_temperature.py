"""蒸馏温度与教师尾部概率。检查温度补偿梯度和合并尾部类别的 KL 下界。"""
import numpy as np


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def kl(p, q):
    assert np.all(p > 0) and np.all(q > 0)
    assert np.isclose(p.sum(), 1) and np.isclose(q.sum(), 1)
    return np.dot(p, np.log(p) - np.log(q))


def main():
    teacher = np.log([.6, .3, .08, .02])
    student = np.log([.5, .2, .03, .27])
    for temp in (1, 2, 4, 8, 64):
        p = softmax(teacher / temp)
        q = softmax(student / temp)
        grad = (q - p) / temp
        h = 1e-5
        numeric = np.array([(kl(p, softmax((student+h*e)/temp)) -
                             kl(p, softmax((student-h*e)/temp))) / (2*h)
                            for e in np.eye(4)])
        assert np.allclose(grad, numeric, atol=1e-9) and np.isclose(grad.sum(), 0)
        print(f"T={temp:2d} KL={kl(p,q):.6f} 梯度范数={np.linalg.norm(grad):.6f}"
              f" 补偿后={np.linalg.norm(grad)*temp**2:.6f}")
    p, q = softmax(teacher), softmax(student)

    def pool_tail(a):
        return np.r_[a[:2], a[2:].sum()]

    full = kl(p, q)
    pooled = kl(pool_tail(p), pool_tail(q))
    conditional = kl(p[2:]/p[2:].sum(), q[2:]/q[2:].sum())
    assert np.isclose(full, pooled + p[2:].sum()*conditional)
    assert 0 < pooled < full
    other = np.array([.5, .2, .24, .06])
    assert np.isclose(kl(p, other), pooled)
    top_only = kl(p[:2]/p[:2].sum(), q[:2]/q[:2].sum())
    print(f"完整 KL={full:.6f} 合并尾部={pooled:.6f} 差额={full-pooled:.6f}")
    print(f"只在前两项重归一化={top_only:.6f} 尾部内部比例匹配时 KL={kl(p,other):.6f}")


if __name__ == "__main__":
    main()
