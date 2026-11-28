import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path('tools/browser_runtime').resolve()),str(Path('tools/official_ai').resolve()),str(Path.cwd())]
from vision import Vision,decode,blue_buttons
from policy import ScreenPolicy
from tools.official_ai.navigation import one_player_button
class DesktopAITests(unittest.TestCase):
    @unittest.skipUnless(Path('reports/strong-ai-2026-11-21/20261121-205152/menu.png').is_file(),'optional local official screenshot is not distributed')
    def test_loading_menu_without_one_player_is_not_clicked_as_two_players(self):
        im=decode(Path('reports/strong-ai-2026-11-21/20261121-205152/menu.png').read_bytes())
        self.assertIsNone(one_player_button(im))

    @unittest.skipUnless(Path('reports/official-ai-desktop-2026-11-21/20261121-191323/menu.png').is_file(),'optional local official screenshot is not distributed')
    def test_menu_is_not_a_battle_observation(self):
        path=Path('reports/official-ai-desktop-2026-11-21/20261121-191323/menu.png')
        im=decode(path.read_bytes())
        self.assertGreaterEqual(len(blue_buttons(im)),3)
        self.assertIsNone(Vision().observe(im,1))
    @unittest.skipUnless(Path('reports/official-ai-desktop-2026-11-21/20261121-191323/first-observation.png').is_file() and Path('tools/official_ai/laika-label.png').is_file(),'optional official frame and visual calibration are not distributed')
    def test_actual_first_frame_tracks_correct_tanks(self):
        path=Path('reports/official-ai-desktop-2026-11-21/20261121-191323/first-observation.png')
        frame=Vision().observe(decode(path.read_bytes()),1)
        self.assertIsNotNone(frame)
        self.assertLess(abs(frame.me.x+frame.bounds[0]-218),10)
        self.assertLess(abs(frame.me.y+frame.bounds[1]-297),10)
        self.assertLess(abs(frame.enemy.x+frame.bounds[0]-137),12)
        self.assertTrue(all((c-a)>40 or (d-b)>40 for a,b,c,d in frame.walls))
        action=ScreenPolicy().decide(frame)
        self.assertIn(action.move,(-1,0,1))
    def test_blank_frame_releases_observation(self):
        import numpy as np
        self.assertIsNone(Vision().observe(np.zeros((510,680,3),dtype=np.uint8),1))
if __name__=='__main__': unittest.main()

