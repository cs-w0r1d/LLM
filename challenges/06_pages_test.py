"""管理分叉请求的共享 KV 页的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
from copy import deepcopy
from unittest import TestCase


def case_growth(s):
    """按需分配尾页，在页边界之后才能申请下一页"""
    pool, table = s.Pool(2, 2), []
    pool.append(table, 1)
    pool.append(table, 2)
    assert len(table) == 1, "独占尾页应填满再扩容"
    pool.append(table, 3)
    assert len(table) == 2 and pool.read(table) == [1, 2, 3]
    assert pool.refs == {table[0]: 1, table[1]: 1}


def case_fork(s):
    """分支只在写共享尾页时复制，完整页继续共用"""
    pool, a = s.Pool(2, 3), []
    for token in (7, 8, 9):
        pool.append(a, token)
    b = pool.fork(a)
    assert a == b and a is not b and len(pool.data) == 2
    assert pool.refs == {a[0]: 2, a[1]: 2}
    pool.append(b, 10)
    assert a[0] == b[0] and a[1] != b[1]
    assert pool.read(a) == [7, 8, 9] and pool.read(b) == [7, 8, 9, 10]
    assert pool.refs == {a[0]: 2, a[1]: 1, b[1]: 1}


def case_full_page(s):
    """完整共享页不需要写时复制，后续 token 写入新页"""
    pool, a = s.Pool(1, 2), []
    pool.append(a, 2)
    b = pool.fork(a)
    pool.append(b, 3)
    assert b[:1] == a and pool.read(b) == [2, 3] and pool.refs[a[0]] == 2


def case_atomic(s):
    """池满时申请副本失败，原数据和两条请求都保持可读"""
    pool, a = s.Pool(2, 1), []
    pool.append(a, 5)
    b = pool.fork(a)
    snapshot = deepcopy((a, b, pool.refs, pool.data))
    with TestCase().assertRaises(MemoryError):
        pool.append(b, 6)
    assert snapshot == (a, b, pool.refs, pool.data)
    pool.release(b)
    pool.append(a, 7)
    assert pool.read(a) == [5, 7]


def case_recycle(s):
    """分支逐一归还引用，空表释放安全，物理页可复用"""
    pool, a = s.Pool(2, 1), []
    pool.append(a, 8)
    b, c = pool.fork(a), pool.fork(a)
    for table in (a, c):
        pool.release(table)
        assert table == []
    assert pool.read(b) == [8] and pool.refs == {b[0]: 1}
    pool.release(b)
    pool.release(b)
    assert not pool.data and not pool.refs
    pool.append(a, 9)
    assert pool.read(a) == [9]
