"""用临时 SQLite 数据库模拟笔记写入已提交但回执丢失，测试恢复和幂等性。"""
import sqlite3
import tempfile
from pathlib import Path


def append(path, key, payload, drop_reply=False):
    # 服务端把键、正文和效果放在同一事务，唯一索引处理重复请求。
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("INSERT INTO notes(op, body) VALUES (?, ?) ON CONFLICT(op) DO NOTHING",
                       (key, payload))
            row, stored = db.execute("SELECT rowid, body FROM notes WHERE op=?", (key,)).fetchone()
            if stored != payload:
                raise ValueError("同一意图键对应的内容发生了变化")
    finally:
        db.close()
    if drop_reply:
        raise TimeoutError("写入已提交，回执丢失")
    return row


def trial(path, reuse):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE notes(op TEXT PRIMARY KEY, body TEXT NOT NULL)")
    db.close()
    # 约定调用方在第一次请求前保存了业务键与正文。这里只模拟服务端恢复。
    key, body = "review-17:v1", "论文甲表 2，验证集 75/100"
    try:
        append(path, key, body, drop_reply=True)
    except TimeoutError:
        receipt = append(path, key if reuse else "retry-2", body)
    try:
        append(path, key, "改成另一张表")
    except ValueError:
        pass
    else:
        raise AssertionError("错误覆盖了旧操作")
    db = sqlite3.connect(path)
    assert db.execute("SELECT rowid, body FROM notes WHERE op=?", (key,)).fetchone() == (1, body)
    count = db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
    db.close()
    print("复用业务键", reuse, "行数", count, "回执", receipt)
    assert count == receipt == (1 if reuse else 2)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        for reuse in (True, False):
            trial(Path(directory) / f"{reuse}.sqlite", reuse)
