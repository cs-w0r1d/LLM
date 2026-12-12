"""用同一套单元测试检查学习者实现或参考实现，直接从源码加载。"""
import argparse
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import traceback
import unittest

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))


def score(item, reference):
    stem = item["id"].replace("-", "_")
    source = ROOT / f"{stem}_{'reference' if reference else 'starter'}.py"
    print(f"\n{item['id']}  {item['title']}  ·  {source.name}")
    # 每个 case 封装一个独立的可执行约定，不导入另一份实现作为答案。
    try:
        cases = [fn for name, fn in runpy.run_path(str(ROOT / f"{stem}_test.py")).items()
                 if name.startswith("case_") and callable(fn)]
        if not cases:
            raise ValueError("没有找到 case_ 开头的测试")
        solution = SimpleNamespace(**runpy.run_path(str(source)))
    except (Exception, SystemExit):
        traceback.print_exc()
        return 0, None

    passed = 0
    pending = set()
    for case in cases:
        result = unittest.TestResult()
        unittest.FunctionTestCase(lambda fn=case: fn(solution)).run(result)
        if result.skipped:
            print(f"  未运行 · {case.__doc__}")
            continue
        if result.wasSuccessful():
            passed += 1
            continue
        report = (result.failures + result.errors)[0][1]
        last = report.strip().splitlines()[-1]
        if last.startswith("NotImplementedError:"):
            pending.add(last.split(":", 1)[1].strip())
        else:
            print(f"  未通过 · {case.__doc__}\n{report.rstrip()}")
    if pending:
        print("  待完成 · " + "，".join(sorted(pending)))
    if passed < len(cases):
        print(f"  提示命令  python3 challenges/check.py {item['id']} --hint")
    print(f"  通过 {passed}/{len(cases)} 项")
    return passed, len(cases)


def main():
    parser = argparse.ArgumentParser(description="LLM Atlas 算法填空自测")
    parser.add_argument("id", nargs="?", choices=[item["id"] for item in CATALOG],
                        help="指定单题，省略则检查全部题目")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="列出题号与对应讲义")
    mode.add_argument("--hint", action="store_true", help="查看解题提示，不运行代码")
    mode.add_argument("--reference", action="store_true", help="只检查参考实现")
    args = parser.parse_args()
    items = [item for item in CATALOG if args.id in (None, item["id"])]
    if args.list or args.hint:
        for item in items:
            print(f"{item['id']:14} {item['title']}  ·  {item['lesson']}")
            if args.hint:
                print("  " + item["hint"])
        return 0
    if not __debug__:
        parser.error("单元测试依赖 assert，请去掉 -O 和 PYTHONOPTIMIZE")
    results = [score(item, args.reference) for item in items]
    solved = sum(total is not None and passed == total for passed, total in results)
    label = "参考实现" if args.reference else "学习者实现"
    print(f"\n{label}  完成 {solved}/{len(items)} 题")
    return int(solved != len(items))


if __name__ == "__main__":
    sys.exit(main())
