"""管理分叉请求的共享 KV 页。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 06-pages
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
        # TODO 约 3 行。让两份请求拥有独立的逻辑页表。
        raise NotImplementedError("请实现 fork")

    def append(self, table, token):
        """把 token 写到本请求尾部。失败时表、内容、引用数保持不变。"""
        # TODO 约 10 行。满页后开新页，独占半页可直接续写。
        # 共享的半页需要写时复制。使用 allocate，处理好池满的顺序。
        raise NotImplementedError("请实现 append")

    def release(self, table):
        """释放本请求，清空表。引用数归零的页须立即回收。"""
        # TODO 约 6 行。最后一个引用释放后同时删除页内容和计数。
        raise NotImplementedError("请实现 release")
