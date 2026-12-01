"""Screenshot the Fig 1 workflow HTML at print resolution and convert to
PLOS-compliant TIFF (600 dpi, LZW, RGB) + PDF + PNG preview."""
import asyncio
import os
from playwright.async_api import async_playwright
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
HTML = os.path.join(HERE, "fig1_workflow.html")
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEST = os.path.join(ROOT, "figures", "plos")
PREV = os.path.join(ROOT, "figures", "previews")
os.makedirs(DEST, exist_ok=True)

# 1275 css px wide = 4.25 in @ 300 dpi; scale 2 -> 2550 px = 600 dpi
SCALE = 2
CSS_W = 1275


async def main():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page(
            viewport={"width": CSS_W, "height": 1200},
            device_scale_factor=SCALE)
        await page.goto("file://" + HTML)
        await page.wait_for_timeout(400)
        h = await page.evaluate(
            "document.body.scrollHeight")
        await page.set_viewport_size({"width": CSS_W, "height": h})
        await page.wait_for_timeout(200)
        png = os.path.join(PREV, "Fig1_raw.png")
        await page.screenshot(path=png, full_page=True)
        await browser.close()
        return h


h = asyncio.run(main())
im = Image.open(os.path.join(PREV, "Fig1_raw.png")).convert("RGB")
W, H = im.size
dpi = 600
print(f"raw {W}x{H}px  ->  {W/dpi:.2f} x {H/dpi:.2f} in at 600 dpi")
assert abs(W - 2550) < 4, W

# PLOS: width classes 2.63 / 3.50 / 4.25 in; height <= 7.5 in
height_in = H / dpi
assert height_in <= 7.5, f"too tall: {height_in:.2f} in"

tif = os.path.join(DEST, "Fig1.tiff")
im.save(tif, compression="tiff_lzw", dpi=(dpi, dpi))
im.save(os.path.join(DEST, "Fig1.pdf"), resolution=dpi)
im.save(os.path.join(PREV, "Fig1.png"))
kb = os.path.getsize(tif) / 1024
print(f"[ok] Fig1: 4.25 x {height_in:.2f} in  TIFF {kb/1024:.1f} MB")
