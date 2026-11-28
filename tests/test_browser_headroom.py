from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools.resource_budget import ResourceBudget


class BrowserHeadroomTests(unittest.TestCase):
    def test_runtime_floor_does_not_imply_enough_memory_to_start_browser(self):
        from tools.resource_budget import BROWSER_START_FREE_GIB
        query=lambda:dict(total_bytes=16*2**30,free_bytes=int(3.35*2**30))
        self.assertTrue(ResourceBudget(3,query)());self.assertFalse(ResourceBudget(BROWSER_START_FREE_GIB,query)())

    def test_insufficient_startup_headroom_has_no_browser_or_artifact_effects(self):
        from tools.official_ai import evaluate_strong as app
        with tempfile.TemporaryDirectory() as directory,patch('tools.fighting_idle.FightingIdle',return_value=lambda:True),patch.object(app,'sync_playwright',side_effect=AssertionError('browser started')):
            with self.assertRaises(RuntimeError) as caught:app.run(report_root=Path(directory),startup_check=lambda:False)
            self.assertEqual(getattr(caught.exception,'stage',None),'prelaunch_headroom')
            self.assertFalse(caught.exception.browser_started)
            self.assertEqual(list(Path(directory).iterdir()),[])


if __name__=='__main__':unittest.main()
