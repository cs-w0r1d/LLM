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


def forward(ids, target=None):
    b, t = ids.shape
    x = w['emb'][ids] + w['pos'][:t]
    q, k, v = np.split(x @ w['qkv'], 3, axis=-1)
    mask = np.tri(t, dtype=bool)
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


def step(tokens):
    return forward(np.column_stack([prefix(tokens), tokens[:, :-1]]), tokens)


def generate(tokens):
    ids = prefix(tokens)
    for _ in range(3):
        nxt = forward(ids)[:, -1].argmax(-1)
        ids = np.column_stack([ids, nxt])
    return ids[:, -3:]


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
    m, v = {}, {}
    for i in range(1, 151):
        loss, g = step(train)
        if i in (1, 10, 30, 80, 150):
            print(f"before step {i:3d}  train NLL={loss:.5f}")
        for key in w:
            m[key] = .9*m.get(key, 0) + .1*g[key]
            v[key] = .999*v.get(key, 0) + .001*g[key]**2
            w[key] -= .01*(m[key]/(1-.9**i))/(np.sqrt(v[key]/(1-.999**i))+1e-8)
    predicted = generate(test)
    exact = np.all(predicted == test, axis=1).sum()
    print(f"held-out exact match={exact}/{len(test)}")
    print("input", test[0], "generated", predicted[0])
    assert loss < initial * .1 and exact >= 12


if __name__ == '__main__':
    main()
