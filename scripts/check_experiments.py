"""浏览器选测。在 npm run build 后运行，需要和图解手册导出相同的 Playwright 与 Chromium。"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from runpy import run_path
from shutil import which
from threading import Thread

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parents[1] / "dist"


def check(page, base):
    def open_lesson(name):
        page.goto(base + name + ".html")
        page.locator('[data-limit="1"]').click()
        assert page.locator('.calc .plot').is_visible(), name
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name

    def set_control(index, value):
        page.locator('.calc input[type="range"], .calc select').nth(index).evaluate(
            "(el, v) => { el.value = v; el.dispatchEvent(new Event('input', {bubbles: true})) }", value)

    def bars():
        return list(map(float, page.locator('.bar-value b').all_text_contents()))

    open_lesson("06-10-vllm-scheduler")
    simulate = run_path(str(SITE / 'examples/06_vllm_scheduler.py'))['simulate']
    for budget in range(1, 9):
        set_control(0, budget)
        rows = simulate(budget=budget)
        first = next(i for i, (_, out, _) in enumerate(rows, 1) if 'B1' in out)
        assert bars() == [len(rows), first, max(row[2] for row in rows)], budget
        expected = [[str(i), ' '.join(f'{k}×{n}' for k, n in plan.items()),
                     ' '.join(out) or '—', str(used)] for i, (plan, out, used) in enumerate(rows, 1)]
        actual = page.locator('.plot tbody tr').evaluate_all(
            '(rows) => rows.map(row => Array.from(row.cells, c => c.textContent))')
        assert actual == expected, budget

    open_lesson("09-17-mhc")
    assert bars() == [6, 2]
    set_control(0, .5)
    assert bars() == [4, 4]
    set_control(0, 0)
    assert bars() == [0, 8]
    set_control(1, 0)
    assert bars() == [8, 0]

    open_lesson("09-18-compression")
    for count in range(1, 13):
        set_control(0, count)
        for k in (1, 2, 3):
            set_control(1, k)
            labels = page.locator('.bar-value span').all_text_contents()
            actual = [i for i, name in enumerate(labels, 1) if "选中" in name]
            # 教学分数严格递增，因而取最后 k 个已完成项。
            n = count // 4
            assert actual == list(range(max(1, n-k+1), n+1)), (count, k, actual)

    open_lesson("09-19-dflash")
    checks = page.locator('.matches input')
    assert bars() == [2, 1, 2]
    checks.nth(1).check()
    assert bars() == [3, 3, 4]
    checks.first.uncheck()
    set_control(0, 8)
    assert bars() == [6, 0, 1]
    set_control(0, 2)
    assert page.locator('.matches label:visible').count() == 1
    assert bars() == [0, 0, 1]

    open_lesson("09-20-parl")
    assert bars() == [7, 17, 12]
    for plan, (critical, work, elapsed) in enumerate([(11, 16, 11), (7, 17, 12), (9, 16, 9), (6, 18, 10)]):
        set_control(0, plan)
        for slots, expected in [(1, work), (2, elapsed), (4, critical)]:
            set_control(1, slots)
            assert bars() == [critical, work, expected], (plan, slots)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用 Python 断言")
    handler = partial(SimpleHTTPRequestHandler, directory=SITE)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=which("chromium"))
        for width in (390, 1344):
            page = browser.new_page(viewport={"width": width, "height": 850})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            check(page, f"http://127.0.0.1:{server.server_port}/")
            assert not errors, errors
            page.close()
            print(f"通过 06.10、09.17–09.20 互动检查，视口宽度 {width}px")
        browser.close()
        server.shutdown()
