import sys
import unittest
import tempfile
import json
from contextlib import ExitStack,nullcontext
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path('tools/browser_runtime').resolve()))


class ManualControlTests(unittest.TestCase):
    def test_board_button_does_not_flash_from_ai_space_or_enroll_manual_menu_keys(self):
        from playwright.sync_api import sync_playwright
        from tools.official_ai.manual import install_manual_observer,observe_manual
        from tools.official_ai.leaderboard_overlay import install_board
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
            try:
                page=browser.new_page();page.set_content('<body>fixture<input id="name"></body>');install_board(page,[]);install_manual_observer(page)
                button=page.locator('#tta-leaderboard button');panel=page.locator('#tta-leaderboard>div');button.click();self.assertTrue(panel.is_visible())
                page.keyboard.press('Space');self.assertTrue(panel.is_visible())
                observe_manual(page)
                page.locator('#name').focus();page.keyboard.press('ArrowUp');_,info=observe_manual(page)
                self.assertEqual(info['events'],[]);self.assertEqual(info['key_state'],[])
            finally:browser.close()

    def test_manual_launcher_records_first_live_frame_without_any_ai_dispatch(self):
        sys.path.insert(0,str(Path('tools/official_ai').resolve()))
        from tools.official_ai import launcher as app
        from test_neural_data import snapshot
        from src.arena import Action
        class Clock:
            value=10
            def __call__(self):self.value+=.02;return self.value
        synthetic=[]
        class Page:
            url='https://tanktrouble.com/game'
            keyboard=SimpleNamespace(up=synthetic.append)
            def evaluate(self,*args,**kwargs):return [0,0,1280,800]
            def wait_for_timeout(self,*args):pass
            def is_closed(self):return False
            def screenshot(self,*args,**kwargs):pass
        page=Page();context=SimpleNamespace(pages=[page],close=lambda:None)
        browser=SimpleNamespace(launch_persistent_context=lambda *a,**k:context)
        reader=SimpleNamespace(read=lambda:dict(snapshot(),now=1,scores=[]),close=lambda:None)
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory);(root/'experiments').mkdir()
            stack.enter_context(patch.object(app,'ROOT',root));stack.enter_context(patch.object(app,'freeze_sources',return_value={}))
            stack.enter_context(patch.object(app,'sync_playwright',return_value=nullcontext(SimpleNamespace(chromium=browser))))
            stack.enter_context(patch.object(app,'enter_local',return_value=object()));stack.enter_context(patch.object(app,'capture_canvas',return_value=b'png'))
            stack.enter_context(patch.object(app,'install_control_key_guard',return_value=None));stack.enter_context(patch.object(app,'LocalReader',return_value=reader))
            stack.enter_context(patch.object(app,'ReflexController',side_effect=AssertionError('manual AI worker')))
            stack.enter_context(patch.object(app,'dispatch',side_effect=AssertionError('manual synthetic input')))
            stack.enter_context(patch.object(app.time,'monotonic',side_effect=Clock()))
            stack.enter_context(patch('tools.official_ai.manual.install_manual_observer',return_value=None))
            stack.enter_context(patch('tools.official_ai.manual.observe_manual',return_value=(Action(1,0,True),dict(origin='human-key-observation',key_state=['ArrowUp','Space'],events=[{'type':'down','key':'ArrowUp'}]))))
            runner=app.Runner(.2,'human');runner.work()
            self.assertTrue((runner.output/'summary.json').exists(),' '.join(list(runner.messages.queue)))
            summary=json.loads((runner.output/'summary.json').read_text())
            self.assertEqual(summary['policy'],'human');self.assertGreater(summary['manual_input_events'],0)
            rows=[json.loads(line) for line in (runner.output/'observations.jsonl').read_text().splitlines()]
            self.assertTrue(rows);self.assertTrue(all('effective_action' not in r['input'] for r in rows))
            self.assertFalse(any('manual synthetic keyup' in message for message in runner.messages.queue))
            self.assertEqual(synthetic,[],'manual mode must observe without releasing human keys')

    def test_observing_manual_keys_does_not_release_or_synthesize_them(self):
        from playwright.sync_api import sync_playwright
        from tools.official_ai.manual import install_manual_observer,observe_manual
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
            try:
                page=browser.new_page();page.set_content('<body>local control fixture</body>');install_manual_observer(page)
                page.keyboard.down('ArrowUp');page.keyboard.down('Space')
                first,info=observe_manual(page);second,again=observe_manual(page)
                self.assertEqual(first.move,1);self.assertTrue(first.fire);self.assertEqual(second,first)
                self.assertEqual(info['origin'],'human-key-observation');self.assertNotIn('effective_action',info)
                self.assertEqual(len(info['events']),2);self.assertEqual(again['events'],[])
                page.keyboard.up('ArrowUp');page.keyboard.up('Space');final,_=observe_manual(page)
                self.assertEqual(final.move,0);self.assertFalse(final.fire)
            finally:browser.close()


if __name__=='__main__':unittest.main()
