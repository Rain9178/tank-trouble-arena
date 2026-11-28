import os
import subprocess
import threading
import time
import unittest


class ResourceMonitorTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows process filter')
    def test_native_fighting_entry_points_are_seen_without_a_project_path(self):
        from tools.fighting_idle import FIGHTING_PROCESS_FILTER

        script = r'''
        @( @(
            @{Name='python.exe'; CommandLine='python -u -m arena.nov06_training run kfm-next'; Id=1},
            @{Name='pythonw.exe'; CommandLine='pythonw -m "arena.nov06_training" "assess"'; Id=2},
            @{Name='python.exe'; CommandLine='python -m arena.round4_commands continue'; Id=3},
            @{Name='python.exe'; CommandLine='python -m arena.nov05_trial watch-hidden kfm'; Id=4},
            @{Name='python.exe'; CommandLine='python -m arena.nov06_training status kfm-next'; Id=5},
            @{Name='python.exe'; CommandLine='python -m arena.round4_commands status'; Id=6},
            @{Name='python.exe'; CommandLine='python tools/evaluate_neural_sim.py'; Id=7},
            @{Name='ikemen_go.exe'; CommandLine=''; Id=8},
            @{Name='node.exe'; CommandLine='node D:\Project\AI-Fighting-Arena\worker.js'; Id=9}
        ) | Where-Object { ''' + FIGHTING_PROCESS_FILTER + ''' } | ForEach-Object { $_.Id } ) -join ','
        '''
        result = subprocess.run(['powershell.exe', '-NoProfile', '-Command', script],
                                check=True, text=True, capture_output=True, timeout=8)
        self.assertEqual(result.stdout.strip(), '1,2,3,4,8,9')

    def test_slow_resource_query_does_not_block_controls_and_busy_result_stops(self):
        from tools.fighting_idle import AsyncFightingIdle
        entered=threading.Event();release=threading.Event()
        def query():entered.set();release.wait(2);return False
        monitor=AsyncFightingIdle(query,initial=True,interval=0)
        try:
            before=time.monotonic();self.assertTrue(monitor());self.assertTrue(entered.wait(.2))
            self.assertTrue(monitor());self.assertFalse(release.is_set());self.assertLess(time.monotonic()-before,.2)
            release.set()
            for _ in range(100):
                if monitor.pending.done():break
                time.sleep(.001)
            self.assertFalse(monitor())
        finally:release.set();monitor.close()

    def test_overdue_resource_query_fails_closed(self):
        from tools.fighting_idle import AsyncFightingIdle
        release=threading.Event();clock=[0.]
        monitor=AsyncFightingIdle(lambda:release.wait(2),initial=True,interval=0,timeout=1,clock=lambda:clock[0])
        try:
            self.assertTrue(monitor());clock[0]=2;self.assertFalse(monitor())
        finally:release.set();monitor.close()

if __name__=='__main__':unittest.main()
