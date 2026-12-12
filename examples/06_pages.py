"""用整数 token 模拟 KV 页的共享、引用计数和写时复制。"""

from collections import Counter
from math import ceil


class Pool:
    def __init__(self, size):
        self.size = size
        self.data = {}
        self.refs = Counter()
        self.serial = 0

    def allocate(self, values=()):
        self.serial += 1
        self.refs[self.serial] = 1
        self.data[self.serial] = list(values)
        return self.serial

    def append(self, table, token):
        if not table or len(self.data[table[-1]]) == self.size:
            table.append(self.allocate())
        elif self.refs[table[-1]] > 1:
            previous = table[-1]
            table[-1] = self.allocate(self.data[previous])
            self.refs[previous] -= 1
        self.data[table[-1]].append(token)

    def fork(self, table):
        self.refs.update(table)
        return list(table)

    def release(self, table):
        for page in table:
            self.refs[page] -= 1
            if self.refs[page] == 0:
                del self.refs[page], self.data[page]
        table.clear()

    def read(self, table):
        return [token for page in table for token in self.data[page]]


def main():
    lengths = [17, 31, 33]
    for size in (16, 8):
        slots = sum(ceil(n / size) * size for n in lengths)
        print("块长", size, "分配位置", slots, "尾部碎片", slots - sum(lengths))
        assert slots - sum(lengths) == {16: 31, 8: 15}[size]

        pool = Pool(size)
        original = []
        for token in range(17):
            pool.append(original, token)
        branch = pool.fork(original)
        assert all(pool.refs[p] == 2 for p in original)
        pool.append(branch, 99)
        assert branch[:-1] == original[:-1] and branch[-1] != original[-1]
        assert pool.read(original) == list(range(17))
        assert pool.read(branch) == list(range(17)) + [99]
        print("写时复制后", original, branch, "页引用", dict(pool.refs))
        pool.release(branch)
        assert all(pool.refs[p] == 1 for p in original)
        pool.release(original)
        assert not pool.refs and not pool.data


if __name__ == "__main__":
    main()
