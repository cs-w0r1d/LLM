"""SFT 的分母会改变更新方向吗？用一个共享 logit 模拟两卡、两次梯度累积。"""
import numpy as np


def nll_and_grad(logit, rows):
    """-100 表示忽略，其他位置是二分类标签。返回总损失、总梯度与有效数。"""
    labels = np.asarray(rows)
    y = labels[labels != -100]
    assert np.isin(y, [0, 1]).all()
    p = np.exp(-np.logaddexp(0, -logit))
    return np.array([(np.logaddexp(0, logit) - y * logit).sum(),
                     (p - y).sum(), y.size])


def compare(z, shards):
    parts = np.stack([nll_and_grad(z, s) for s in shards])
    count = parts[:, 2].sum()
    if count == 0:
        raise ValueError("全局没有有效目标，跳过本步")
    full = nll_and_grad(z, np.asarray(shards).ravel())[:2] / count
    # 模拟按卡平均的梯度通信，先在每卡用全局分母并乘卡数
    ddp = (len(parts) * parts[:, :2] / count).mean(axis=0)
    assert np.allclose(full, ddp)
    # 两个微批分别只求和，最后再统一归约
    accum = sum(nll_and_grad(z, batch) for s in shards for batch in s)
    assert np.allclose(full, accum[:2] / accum[2])
    return full, parts


def main():
    shards = np.array([[[1, -100], [-100, -100]],
                       [[0, 0], [0, -100]]])
    z, h = -np.log(2), 1e-5
    full, parts = compare(z, shards)
    local = (parts[:, :2] / parts[:, 2:]).mean(axis=0)
    numerical = (compare(z+h, shards)[0][0] - compare(z-h, shards)[0][0]) / (2*h)
    assert np.isclose(numerical, full[1]) and np.isclose(full[1], 1/12)
    assert np.isclose(local[1], -1/6) and local[1] < 0 < full[1]
    empty_card = shards.copy()
    empty_card[0] = -100
    assert np.isclose(compare(z, empty_card)[0][1], 1/3)
    print("各卡有效数", parts[:, 2].astype(int))
    print(f"全局逐 token 平均 NLL={full[0]:.6f} 梯度={full[1]:+.6f}")
    print(f"等权平均两卡 NLL={local[0]:.6f} 梯度={local[1]:+.6f}")
    print(f"全局有限差分梯度={numerical:+.6f}")


if __name__ == "__main__":
    main()
