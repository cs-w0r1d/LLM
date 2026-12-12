"""按期限反推卡数，从请求长度列表算出整页预留、峰值与超额录取。"""
from math import ceil, isclose

GIB = 2**30
N, D = 7_000_000_000, 140_000_000_000
PEAK, DAYS = 312e12, 60
PER_TOKEN = 2 * 32 * 8 * 128 * 2


def training(mfu, availability, cards):
    """mfu 按有效训练时间统计，availability 扣掉计划停机与评估。"""
    if not (0 < mfu <= 1 and 0 < availability <= 1 and cards >= 1):
        raise ValueError("检查利用率、可用时间比例和设备数")
    device_days = 6 * N * D / (PEAK * mfu * availability * 86400)
    return device_days / cards, ceil(device_days / DAYS)


def cache(lengths, page, growth=0):
    """无共享、无滑窗，每条请求独立分配，growth 为每条允许追加的 token。"""
    if not lengths or page < 1 or min(lengths) < 0 or growth < 0:
        raise ValueError("请求或页大小不合法")
    slots = [((n + growth + page - 1) // page) * page for n in lengths]
    return sum(slots) * PER_TOKEN


def main():
    for mfu in (.30, .40, .50):
        days, minimum = training(mfu, .9, 8)
        print(f"MFU={mfu:.0%}  八卡需 {days:.2f} 天  60 天至少 {minimum} 卡")
        assert training(mfu, .9, minimum)[0] <= DAYS < training(mfu, .9, minimum - 1)[0]
    assert isclose(training(.4, 1, 8)[0], 68.16, abs_tol=.01)
    # 24 GiB 单卡的假想部署，另预留 3 GiB 给工作区与安全余量。
    available = 24 * GIB - 2 * N - 3 * GIB
    lengths = [1025, 4097, 8191, 16001]
    now = cache(lengths, 256)
    promised = cache(lengths, 256, growth=2048)
    tight = cache(lengths, 16, growth=2048)
    print(f"KV 可用 {available/GIB:.4f} GiB")
    print(f"一组当前 {now/GIB:.4f} GiB，预留后 {promised/GIB:.4f} GiB，小页 {tight/GIB:.4f} GiB")
    assert now == 29952 * PER_TOKEN and promised - now == 8192 * PER_TOKEN
    assert tight < promised
    assert 2 * now <= available < 2 * promised
    assert cache([256, 256], 256) == 512 * PER_TOKEN
    assert cache([257, 255], 256) == 768 * PER_TOKEN


if __name__ == "__main__":
    main()
