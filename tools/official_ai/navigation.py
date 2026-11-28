"""Verified visual menu route shared by local test tools; never joins online games."""
import time
from .capture import capture_canvas
from .vision import decode, blue_buttons
from .deadlines import RunBudget


def one_player_button(image):
    buttons=blue_buttons(image)
    for a in buttons:
        row=[b for b in buttons if abs(b[1]-a[1])<6]
        if len(row)==3 and max(b[0] for b in row)-min(b[0] for b in row)>image.shape[1]*.3:
            return min(row,key=lambda b:b[0])
    return None


def enter_local(page, output=None,stop=None,deadline=None,budget=None):
    budget=budget or RunBudget(deadline,stop);budget.check()
    page.goto('https://tanktrouble.com/game', wait_until='domcontentloaded', timeout=budget.timeout_ms(90000))
    canvas = page.locator('#game canvas'); canvas.wait_for(timeout=budget.timeout_ms(90000))
    notice=page.get_by_role('button',name='Got it!')
    if notice.count():notice.click(timeout=budget.timeout_ms(3000))
    menu_end = time.monotonic() + 90
    while time.monotonic() < menu_end:
        budget.check()
        raw = capture_canvas(canvas,budget.timeout_ms(5000)); buttons = blue_buttons(decode(raw))
        first=one_player_button(decode(raw))
        if first is not None: break
        budget.pause(page,500)
    else: raise RuntimeError('official menu timeout')
    if output: (output/'menu.png').write_bytes(raw)
    box = canvas.bounding_box()
    def click(a):
        budget.check();page.mouse.click(box['x']+a[0]+a[2]/2, box['y']+a[1]+a[3]/2)
    click(first)
    prompt = page.get_by_text('Select your controls', exact=False)
    selected=False;controls_end=time.monotonic()+40
    while time.monotonic()<controls_end:
        budget.check()
        if prompt.count() and prompt.is_visible():
            if not selected:
                page.locator('.controls .option').filter(has=page.locator('img[src*="/arrowKeys-"]')).click(timeout=budget.timeout_ms(10000))
                selected=True
            budget.pause(page,150);continue
        raw=capture_canvas(canvas,budget.timeout_ms(5000));buttons=blue_buttons(decode(raw))
        choices=[a for a in buttons if .5*box['height']<a[1]<.76*box['height'] and
                 .3<(a[0]+a[2]/2)/box['width']<.7 and a[2]>.25*box['width']]
        if choices:break
        budget.pause(page,150)
    else:raise RuntimeError('Local game controls did not finish loading')
    if output: (output/'lobby.png').write_bytes(raw)
    click(max(choices,key=lambda a:a[1])); budget.pause(page,1500)
    return canvas
