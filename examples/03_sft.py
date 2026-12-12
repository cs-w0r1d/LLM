"""验证 SFT 标签右移、回答边界与 token 平均损失。"""
import numpy as np


def assistant_ce(ids, kinds, logits):
    """logits[t] 预测 ids[t+1]，kinds 标记目标 token 的角色。"""
    if not (len(ids) == len(kinds) == len(logits)):
        raise ValueError("三个序列必须等长")
    keep = np.array([k in {"answer", "end"} for k in kinds[1:]])
    if not keep.any():
        raise ValueError("没有有效回答")
    target = np.asarray(ids[1:])[keep]
    scores = np.asarray(logits[:-1])[keep]
    nll = np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(target)), target]
    return np.where(keep, ids[1:], -100), nll.mean()


def main():
    # 0 为 PAD，8 为助手起始，9 为助手结束。这里约定助手起始由应用提供。
    ids = [1, 3, 8, 5, 9, 1, 4, 8, 7, 9, 0]
    kinds = ["user", "user", "header", "answer", "end"] * 2 + ["pad"]
    logits = np.zeros((len(ids), 10))
    labels, baseline = assistant_ce(ids, kinds, logits)
    assert labels.tolist() == [-100, -100, 5, 9, -100, -100, -100, 7, 9, -100]
    assert np.isclose(baseline, np.log(10))
    # 任意改变预测用户输入的行，直接损失不变。
    logits[0, 1] = 100
    assert baseline == assistant_ce(ids, kinds, logits)[1]
    rows = np.flatnonzero(labels != -100)
    logits[rows, labels[rows]] = 5
    _, better = assistant_ce(ids, kinds, logits)
    assert np.isclose(better, np.log1p(9 * np.exp(-5)))
    print("目标位置对应的标签", labels.tolist())
    print(f"均匀分布 NLL {baseline:.4f}，提高正确 logit 后 {better:.4f}")


if __name__ == "__main__":
    main()
