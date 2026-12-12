"""手写单头 Transformer 的前向、反向与 Adam，在留出序列上测试自回归复制。"""
from itertools import product
import numpy as np

rng = np.random.default_rng(336)
D, T, V = 24, 6, 5  # 4 个内容符号，4 是分隔符

def weight(n, m):
    return rng.normal(size=(n, m)) / np.sqrt(n)

w = dict(emb=weight(V, D), pos=weight(T, D), qkv=weight(D, 3*D),
         out=weight(D, D), up=weight(D, 2*D), down=weight(2*D, D), lm=weight(D, V))


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def forward(ids, target=None, *, diagonal=False):
    b, t = ids.shape
    x = w['emb'][ids] + w['pos'][:t]
    q, k, v = np.split(x @ w['qkv'], 3, axis=-1)
    mask = np.eye(t, dtype=bool) if diagonal else np.tri(t, dtype=bool)
    a = softmax(np.where(mask, q @ k.transpose(0, 2, 1) / np.sqrt(D), -np.inf))
    context = a @ v
    h = x + context @ w['out']
    u = np.tanh(h @ w['up'])
    y = h + u @ w['down']
    z = y @ w['lm']
    if target is None:
        return z
    # 位置 3 的分隔符预测位置 4 的第一个复制符号。
    logits = z[:, 3:]
    labels = np.eye(V)[target]
    logp = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    loss = -(logp * labels).sum() / target.size
    dz = np.zeros_like(z)
    dz[:, 3:] = (np.exp(logp) - labels) / target.size

    g = {}
    def linear_backward(name, inputs, upstream):
        g[name] = np.einsum('bti,btj->ij', inputs, upstream)
        return upstream @ w[name].T

    dy = linear_backward('lm', y, dz)
    du = linear_backward('down', u, dy)
    dh = dy + linear_backward('up', h, du * (1-u*u))
    dc = linear_backward('out', context, dh)
    da = dc @ v.transpose(0, 2, 1)
    dv = a.transpose(0, 2, 1) @ dc
    ds = a * (da - (da * a).sum(-1, keepdims=True)) / np.sqrt(D)
    dq, dk = ds @ k, ds.transpose(0, 2, 1) @ q
    dx = dh + linear_backward('qkv', x, np.concatenate([dq, dk, dv], axis=-1))
    g['pos'] = dx.sum(0)
    g['emb'] = np.zeros_like(w['emb'])
    np.add.at(g['emb'], ids, dx)
    return loss, g


def prefix(tokens):
    return np.column_stack([tokens, np.full(len(tokens), 4)])


def step(tokens, *, diagonal=False):
    return forward(np.column_stack([prefix(tokens), tokens[:, :-1]]), tokens, diagonal=diagonal)


def generate(tokens, *, diagonal=False):
    ids = prefix(tokens)
    for _ in range(3):
        nxt = forward(ids, diagonal=diagonal)[:, -1].argmax(-1)
        ids = np.column_stack([ids, nxt])
    return ids[:, -3:]


def fit(train, *, diagonal=False, no_position=False, verbose=False):
    if no_position:
        w["pos"].fill(0)
    m, v = {}, {}
    for i in range(1, 151):
        loss, g = step(train, diagonal=diagonal)
        if no_position:
            g["pos"].fill(0)
        if verbose and i in (1, 10, 30, 80, 150):
            print(f"before step {i:3d}  train NLL={loss:.5f}")
        for key in w:
            m[key] = .9*m.get(key, 0) + .1*g[key]
            v[key] = .999*v.get(key, 0) + .001*g[key]**2
            w[key] -= .01*(m[key]/(1-.9**i))/(np.sqrt(v[key]/(1-.999**i))+1e-8)
    return step(train, diagonal=diagonal)[0]


def audit(test, diagonal=False):
    ids = np.column_stack([prefix(test), test[:, :-1]])
    logits = forward(ids, diagonal=diagonal)
    # 逐一改变未来符号，核对各个更早位置的全部 logits。
    for j in range(1, T):
        changed = ids.copy()
        changed[:, j] = (changed[:, j] + 1) % V
        other = forward(changed, diagonal=diagonal)
        np.testing.assert_allclose(other[:, :j], logits[:, :j], atol=1e-10, rtol=0)
    teacher = logits[:, 3:].argmax(-1)
    generated = generate(test, diagonal=diagonal)
    # 贪心生成第一次出错前，两种模式看到的前缀相同。
    teacher_ok = teacher == test
    free_ok = generated == test
    np.testing.assert_array_equal(teacher_ok.all(1), free_ok.all(1))
    print("teacher", teacher_ok.sum(axis=0), "free", free_ok.sum(axis=0),
          "exact", free_ok.all(1).sum(), "/", len(test))
    return int(free_ok.all(1).sum())


def main():
    cases = rng.permutation(list(product(range(4), repeat=3)))
    train, test = cases[:48], cases[48:]
    initial, grad = step(train)
    # 全部参数做一次联合方向导数检查。
    direction = {key: rng.normal(size=p.shape) for key, p in w.items()}
    original = {key: p.copy() for key, p in w.items()}
    def shifted(h):
        for key in w:
            w[key] = original[key] + h*direction[key]
        return step(train)[0]
    eps = 1e-6
    numerical = (shifted(eps) - shifted(-eps)) / (2*eps)
    w.update(original)
    analytic = sum((grad[k]*d).sum() for k, d in direction.items())
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-8)
    print(f"directional derivative error={abs(analytic-numerical):.3g}")
    print("parameters", sum(a.size for a in w.values()))
    for mode in ("baseline", "no_position", "diagonal"):
        w.update({key: p.copy() for key, p in original.items()})
        diag = mode == "diagonal"
        loss = fit(train, diagonal=diag, no_position=mode == "no_position",
                   verbose=mode == "baseline")
        print(mode, f"train NLL={loss:.6f}", end="  ")
        exact = audit(test, diagonal=diag)
        if mode == "baseline":
            assert loss < initial * .1 and exact >= 12
        if mode == "no_position":
            np.testing.assert_array_equal(w["pos"], 0)
            # 仅一层，分隔符处对内容符号的任意排列不敏感。
            np.testing.assert_allclose(forward(prefix(test))[:, -1],
                                       forward(prefix(test[:, ::-1]))[:, -1], atol=1e-10)
        if diag:
            # 分隔符只能读自身，第一步对所有前缀的预测相同。
            first = forward(prefix(test), diagonal=True)[:, -1]
            np.testing.assert_allclose(first, np.broadcast_to(first[0], first.shape))


if __name__ == '__main__':
    main()
