"""按 FlashMLA V4.1 的顺序打包 FP4 额外缓存，核算每行和整页的字节数。"""

import numpy as np


def fp4_row():
    # 输入是已经量化的 E2M1 编码。每组都出现 16 种编码，先放 2、11。
    group = [2, 11] + [i for i in range(16) if i not in (2, 11)]
    codes = np.tile(np.array(group, dtype=np.uint8), 32)
    packed = codes[::2] | (codes[1::2] << 4)
    # 只选两个能精确表示的 E4M3 比例，2 与 0.5，尾数均为零。
    scales = np.tile(np.array([0x40, 0x30], dtype=np.uint8), 16)
    row = np.concatenate((packed, scales))
    assert row.nbytes == 288 and row[0] == 0xB2

    data = row[:256]
    restored = np.column_stack((data & 15, data >> 4)).ravel()
    np.testing.assert_array_equal(restored, codes)
    magnitudes = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    values = magnitudes[restored & 7] * np.where(restored & 8, -1, 1)
    # 本例的比例都是正规数且尾数为零，指数偏置为 7。
    scale = np.exp2((row[256:] >> 3).astype(int) - 7)
    output = values.reshape(32, 16) * scale[:, None]
    np.testing.assert_array_equal(output[:2, :2], [[2., -3.], [.5, -.75]])
    print(f"首字节 0x{row[0]:02X}，前两组各自的前两维", output[:2, :2])
    return row.nbytes


def extra_bytes(rows, row_bytes, page=64):
    slots = ((rows + page - 1) // page) * page
    return slots * row_bytes, (slots - rows) * row_bytes


if __name__ == "__main__":
    fp8 = 512 + 512 // 32
    fp4 = fp4_row()
    assert fp8 == 528 and fp4 == 512 // 2 + 512 // 16
    main = 128 * fp8
    for count, expected_kib in [(64, 84), (65, 102), (128, 102)]:
        allocated, waste = extra_bytes(count, fp4)
        assert allocated - waste == count * fp4
        assert main + allocated == expected_kib * 1024
        print(f"额外缓存 {count} 行，页尾空置 {waste} 字节，合计 {expected_kib} KiB")
    before = main + extra_bytes(65, fp8)[0]
    after = main + extra_bytes(65, fp4)[0]
    assert before == 132 * 1024 and before - after == 30 * 1024
    print(f"保持主缓存 FP8，65 行额外缓存换 FP4，整页分配量减少 {1 - after / before:.1%}")
