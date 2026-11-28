from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/browser_runtime'))
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    context=p.chromium.launch_persistent_context(str(ROOT/'experiments/official-ai-browser'),executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=False,viewport={'width':1280,'height':800},no_viewport=False)
    page=context.pages[0]
    page.goto('https://tanktrouble.com/game',wait_until='domcontentloaded',timeout=60000)
    canvas=page.locator('#game canvas')
    canvas.wait_for(timeout=60000)
    time.sleep(8)
    print(canvas.bounding_box(),flush=True)
    canvas.screenshot(path=str(ROOT/'reports/official-ai-desktop-2026-11-21/menu-probe.png'))
    time.sleep(30)

