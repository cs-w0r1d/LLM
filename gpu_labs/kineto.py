"""从 fsdp2.py --cpu 的单个 Kineto JSON 提取一段时间线，只输出相对时间。"""
import argparse
import json
import math
from pathlib import Path


def select(trace, step):
    info = trace["distributedInfo"]
    if info["backend"] != "gloo" or info["world_size"] != 2:
        raise ValueError("需要 fsdp2.py --cpu 的双进程 Gloo 记录")
    names = ("forward_local", "backward_local", "sgd_step",
             "FSDP::pre_forward (1)", "FSDP::all_gather (1)")
    rows = [e for e in trace["traceEvents"] if e.get("ph") == "X"
            and e.get("cat") == "user_annotation" and e["name"] in names]
    rows.sort(key=lambda e: e["ts"])
    starts = [e for e in rows if e["name"] == names[0]]
    if not 1 <= step <= len(starts):
        raise ValueError(f"采样步应在 1 至 {len(starts)} 之间")
    first = starts[step - 1]
    stop = starts[step]["ts"] if step < len(starts) else math.inf
    # Chrome Trace 的 ts、dur 均以微秒为单位。仅取同一线程，避免混入后台通信。
    spans = {}
    for event in rows:
        if ((event["pid"], event["tid"]) != (first["pid"], first["tid"])
                or not first["ts"] <= event["ts"] < stop):
            continue
        name = event["name"]
        # 反向预取还会触发同名 all_gather，此图只展开前向。
        if name in names[3:] and event["ts"] >= first["ts"] + first["dur"]:
            continue
        start = (event["ts"] - first["ts"]) / 1000
        end = start + event["dur"] / 1000
        if name in spans or not 0 <= start < end < math.inf:
            raise ValueError("检测到重复标注或无效时间")
        spans[name] = start, end
    f, b, s, pre, gather = [spans[n] for n in names]
    if not (0 <= pre[0] <= gather[0] < gather[1] <= pre[1] <= f[1] <= b[0] < b[1] <= s[0]):
        raise ValueError("本步的阶段顺序或嵌套关系与示例不符")
    return int(info["rank"]), (f, b, s), (f, pre, gather)


def render(trace, step):
    rank, phases, zoom = select(trace, step)
    ink, gray = "#132c42", "#466078"
    teal, blue, orange = "#08776d", "#4057a6", "#ba4b15"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="590" viewBox="0 0 1120 590">',
           '<title>FSDP2 前向时间线，三层嵌套区间</title>',
           '<rect width="1120" height="590" rx="18" fill="#f7fafc"/>',
           '<g font-family="Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif">']

    def text(x, y, value, size=21, color=ink, weight=500, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def bar(x, y, width, height, color, radius=4):
        out.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" '
                   f'rx="{radius}" fill="{color}"/>')

    def duration(span):
        return f"{span[1] - span[0]:.2f} ms"

    text(44, 48, "前向用了多久？先看最外层", 33, ink, 700)
    text(1076, 46, f"Kineto  ·  CPU 实测  ·  Gloo  ·  rank {rank}  ·  采样第 {step} 步",
         20, gray, 500, "end")
    scale = 1032 / phases[-1][1]
    for i, ((start, end), label, color) in enumerate(zip(
            phases, ("前向", "反向", "SGD 更新"), (teal, blue, orange))):
        x = 44 + 364 * i
        bar(x, 84, 18, 18, color)
        text(x+30, 102, f"{label}   {duration((start, end))}", 22, ink, 600)
        bar(44 + start * scale, 122, (end - start) * scale, 27, color, 2)

    text(44, 209, "放大前向区间", 25, teal, 700)
    text(1076, 208, "同一主线程  ·  距前向开始的时间（ms）", 19, gray, 500, "end")
    length = zoom[0][1]
    scale = 620 / length
    for i in range(6):
        x = 302 + 124 * i
        text(x, 252, f"{length * i / 5:.2f}", 18, gray, 500, "middle")
        bar(x, 263, 1.5, 214, "#cedae4", 0)
    labels = (("整个前向", "forward_local"), ("第 1 号块的前向准备", "FSDP::pre_forward (1)"),
              ("收集参数分片", "FSDP::all_gather (1)"))
    for i, ((start, end), (title, name), color) in enumerate(zip(zoom, labels, (teal, blue, orange))):
        y = 297 + 76 * i
        text(44, y-2, title, 21, ink, 700)
        text(44, y+23, name, 17, gray)
        bar(302 + start * scale, y-14, (end - start) * scale, 32, color)
        text(1076, y+10, duration((start, end)), 23, color, 700, "end")
    bar(44, 507, 1032, 59, "#def1ec", 10)
    text(560, 545, f"收集分片的 {duration(zoom[2])} 已包含在准备阶段的 {duration(zoom[1])} 内，"
         f"两者都计入前向的 {duration(zoom[0])}。", 21, "#145247", 600, "middle")
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--step", type=int, default=4, help="采样步，从 1 开始")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        svg = render(json.loads(args.trace.read_text(encoding="utf-8")), args.step)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(svg)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
