import json, subprocess, sys, tempfile, unittest
from pathlib import Path
class CliTests(unittest.TestCase):
    def test_match_and_verify_from_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'game.json'
            p=subprocess.run([sys.executable,'-B','-m','src.cli','match','--map','open','--ticks','30','--out',str(path)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertTrue(path.exists())
            p=subprocess.run([sys.executable,'-B','-m','src.cli','verify',str(path)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn('verified',p.stdout)
