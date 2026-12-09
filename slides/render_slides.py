import asyncio
import os
from playwright.async_api import async_playwright

async def render():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=2)
        
        file_path = os.path.abspath("slides/slides.html")
        await page.goto(f"file://{file_path}", wait_until="networkidle")
        
        # Wait for katex rendering
        await page.wait_for_timeout(2000)
        
        # Screenshot slide 1
        slide1 = page.locator("#slide-1")
        await slide1.screenshot(path="slides/slide_1.png")
        print("Rendered slides/slide_1.png")
        
        # Screenshot slide 2
        slide2 = page.locator("#slide-2")
        await slide2.screenshot(path="slides/slide_2.png")
        print("Rendered slides/slide_2.png")
        
        await browser.close()

if __name__ == "__main__":
    asyncio.run(render())
