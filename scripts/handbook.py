"""Export the optional illustrated handbook after npm run build. Requires Playwright + Chromium."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from threading import Thread

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
STYLE = """
@page{size:A4;margin:0}
html,body{background:white;-webkit-print-color-adjust:exact;print-color-adjust:exact}
header,footer.wrap,.visual-intro,.topics,.viewer,.more a[download]{display:none!important}
main.wrap,.picture-grid{width:100%;display:block;margin:0}
.picture-card{border:none;padding:17mm 16mm 13mm;width:210mm;height:296mm;position:relative;
  border-radius:0;break-after:page;break-inside:avoid}
.picture-card:last-child{break-after:auto}
.picture-card .kicker{font-size:13pt}
.picture-card h2{margin:3mm 0 5mm;font-size:21pt;letter-spacing:0}
.picture-card .enlarge img{width:178mm;height:133.5mm;background:white}
.picture-card p{font-size:14pt;line-height:1.7;margin:5mm 0 4mm}
.ponder{font-size:13pt;line-height:1.6;padding:3.5mm 5mm}
.solution{font-size:12pt}
.solution summary,.solution div{display:inline;line-height:1.6}
.solution summary{margin-right:3mm}
.more{position:absolute;left:16mm;right:16mm;bottom:13mm;border-top:1px solid #c5d7ec;
  padding-top:4mm;font-size:12pt;color:#265ace}
.more:before{content:"LLM Atlas  /  大模型图解";color:#304364;font-weight:700}
"""


def main():
    handler = partial(SimpleHTTPRequestHandler, directory=ROOT / 'dist')
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=which('chromium'))
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}/figures.html")
        page.emulate_media(media="print")
        page.add_style_tag(content=STYLE)
        page.evaluate("""async () => {
            document.title = 'LLM Atlas · 大模型图解'
            for(const card of document.querySelectorAll('.picture-card')){
                card.querySelector('.solution').open=true
                const lesson = card.querySelector('.lesson')
                lesson.href = 'https://cs-w0r1d.github.io/LLM/' + lesson.getAttribute('href')
                card.querySelector('.enlarge').removeAttribute('href')
            }
            await Promise.all([...document.querySelectorAll('.picture-card img')].map(async img=>{
                img.loading='eager'
                await img.decode()
                // Compress raster artwork for the PDF only, keeping diagrams as SVG.
                if(img.src.endsWith('.png')){
                    const surface = document.createElement('canvas')
                    surface.width = img.naturalWidth
                    surface.height = img.naturalHeight
                    const ctx = surface.getContext('2d')
                    ctx.fillStyle = 'white'
                    ctx.fillRect(0,0,surface.width,surface.height)
                    ctx.drawImage(img,0,0)
                    img.src = surface.toDataURL('image/jpeg',0.95)
                    await img.decode()
                }
            }))
            await document.fonts.ready
        }""")
        assert page.locator('.picture-card').count() > 0
        assert page.evaluate("""[...document.querySelectorAll('.picture-card')].every(card=>
            card.querySelector('.ponder').getBoundingClientRect().bottom <
            card.querySelector('.more').getBoundingClientRect().top)""")
        page.pdf(path=ROOT/'web/LLM-Atlas.pdf', prefer_css_page_size=True,
                 print_background=True, outline=True, tagged=True)
        browser.close()
        server.shutdown()


if __name__ == '__main__':
    main()
