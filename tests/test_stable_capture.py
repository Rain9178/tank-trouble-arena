import sys
import unittest
import struct
import io
from PIL import Image
from pathlib import Path
sys.path[:0]=[str(Path('tools/browser_runtime').resolve()),str(Path('tools/official_ai').resolve())]
from playwright.sync_api import sync_playwright
from capture import capture_canvas, install_control_key_guard

class StableCaptureTests(unittest.TestCase):
    def test_capture_preserves_viewport_and_keyboard_does_not_scroll(self):
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True,chromium_sandbox=True,ignore_default_args=['--unsafely-disable-devtools-self-xss-warnings','--enable-unsafe-swiftshader'])
            try:
                page=browser.new_page(viewport={'width':800,'height':600})
                page.set_content('<body style="margin:0;height:3000px"><div style="height:900px"></div><canvas width="160" height="120" style="width:80px;height:60px"></canvas><script>let c=document.querySelector("canvas");c.getContext("2d").fillRect(0,0,80,60);window.received=0;document.addEventListener("keydown",()=>window.received++);</script></body>')
                before=page.evaluate('[scrollX,scrollY,innerWidth,innerHeight]')
                for _ in range(10):
                    data=capture_canvas(page.locator('canvas'))
                    self.assertTrue(data.startswith(bytes.fromhex('89504e470d0a1a0a')))
                    self.assertEqual(struct.unpack('>II',data[16:24]),(80,60))
                self.assertEqual(page.evaluate('[scrollX,scrollY,innerWidth,innerHeight]'),before)
                install_control_key_guard(page)
                page.keyboard.press('ArrowDown')
                page.keyboard.press('Space')
                page.wait_for_timeout(150)
                self.assertEqual(page.evaluate('scrollY'),0)
                self.assertEqual(page.evaluate('received'),2)
                page.evaluate("""() => {
                    const holder=document.createElement('div'); holder.id='playerPanel';
                    const overlay=document.createElement('canvas'); overlay.width=20; overlay.height=20;
                    overlay.style='position:absolute;left:20px;top:920px';
                    const ctx=overlay.getContext('2d'); ctx.fillStyle='red'; ctx.fillRect(0,0,20,20);
                    holder.append(overlay); document.body.append(holder);
                }""")
                composed=Image.open(io.BytesIO(capture_canvas(page.locator('canvas').first)))
                self.assertEqual(composed.getpixel((25,25))[:3],(255,0,0))
            finally:
                browser.close()
