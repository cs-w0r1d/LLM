"""管理分叉请求的共享 KV 页。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 06-pages --reference
"""


class Pool:
    """用整数 token 代替 KV 向量。table 是请求自己的物理页编号列表，初值 []。

    self.data 记录各在用页的内容，self.refs 记录引用数。不同请求可以共享页。
    只通过本类方法维护表。size 是每页槽数，capacity 是最大在用页数。
    """
    def __init__(self, size, capacity):
        if min(size, capacity) < 1:
            raise ValueError("页大小和池容量都必须为正")
        self.size, self.capacity = size, capacity
        self.data, self.refs = {}, {}

    def allocate(self, contents=()):
        """申请当前编号最小的空闲页，可带已有内容的副本。池满抛 MemoryError。"""
        for page in range(self.capacity):
            if page not in self.data:
                self.data[page] = list(contents)
                self.refs[page] = 1
                return page
        raise MemoryError("没有空闲物理页")

    def read(self, table):
        return [item for page in table for item in self.data[page]]

    def fork(self, table):
        """返回共享所有已有页的新表，不提前复制 KV。"""
        for page in table:
            self.refs[page] += 1
        return table.copy()

    def append(self, table, token):
        """把 token 写到本请求尾部。失败时表、内容、引用数保持不变。"""
        if not table or len(self.data[table[-1]]) == self.size:
            table.append(self.allocate())
        elif self.refs[table[-1]] > 1:
            old = table[-1]
            # 如果这一步失败，其他状态仍与调用前一致。
            new = self.allocate(self.data[old])
            self.refs[old] -= 1
            table[-1] = new
        self.data[table[-1]].append(token)

    def release(self, table):
        """释放本请求，清空表。引用数归零的页须立即回收。"""
        for page in table:
            self.refs[page] -= 1
            if self.refs[page] == 0:
                del self.data[page]
                del self.refs[page]
        table.clear()
