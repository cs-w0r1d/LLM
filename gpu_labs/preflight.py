"""检查选修环境及实际 GPU。默认只读，退出码 2 表示当前环境不能按示例直接运行。"""
import argparse
import json
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path


def pins(name):
    for line in Path(__file__).with_name(name).read_text(encoding="utf-8").splitlines():
        if line.startswith("-r "):
            yield from pins(line[3:])
        elif "==" in line:
            yield line.split("==", 1)


def check(track):
    report = dict(platform=platform.platform(), python=platform.python_version(),
                  tools={exe: shutil.which(exe) for exe in ("nvidia-smi", "nsys", "ncu")})
    failures, versions = [], {}
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        failures.append("示例以 Python 3.11 或 3.12 为准")
    profile = "kernels" if track == "fsdp2" else track
    for package, version in pins("requirements-" + profile + ".txt"):
        try:
            versions[package] = metadata.version(package)
            if versions[package].split("+")[0] != version:
                failures.append(f"{package} 预期 {version}")
        except metadata.PackageNotFoundError:
            failures.append(f"缺少 {package}")
    report["installed"] = versions
    try:
        import torch
        report.update(torch=torch.__version__, cuda=torch.version.cuda)
        count = 2 if track == "fsdp2" else 1
        if torch.cuda.device_count() < count:
            failures.append(f"需要至少 {count} 张可见 CUDA GPU")
        else:
            for i in range(count):
                props = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                report[f"cuda:{i}"] = dict(name=props.name, capability=[props.major, props.minor],
                                           free_gib=round(free/2**30, 2), total_gib=round(total/2**30, 2))
                if props.major < 8:
                    failures.append("本路线按 SM80 及以上编写")
            if track == "fsdp2" and not torch.distributed.is_nccl_available():
                failures.append("PyTorch 未提供 NCCL 后端")
    except (ImportError, RuntimeError, OSError) as err:
        failures.append(str(err))
    report["problems"] = failures
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track", choices=["kernels", "fsdp2", "hf", "serve", "v1"])
    report = check(p.parse_args().track)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(2 if report["problems"] else 0)
