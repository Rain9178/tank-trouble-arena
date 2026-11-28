from concurrent.futures import ThreadPoolExecutor
import json
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
from test_neural_data import snapshot


class BoardImportTests(unittest.TestCase):
    def run_folder(self,directory,simulated=False):
        base=Path(directory)/'run';base.mkdir();rows=[]
        for now,rid,state,score,alive in [(0,'r1','counting down',0,True),(1,'r1','in round',0,True),(8,'r1','in round',0,False),(11,'r1','between rounds',0,False),(12,'r2','counting down',1,False),(15,'r2','in round',1,True)]:
            s=snapshot();s.update(now=now,round_id=rid,state=state,scores=[dict(playerId='a',type=1,value=score),dict(playerId='b',type=1,value=0)])
            if simulated:s['origin']='approximate-simulator'
            if not alive:s['tanks']=s['tanks'][:1]
            rows.append(dict(t=now,snapshot=s,action=dict(move=0,turn=0,fire=False),search={}))
        (base/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (base/'summary.json').write_text(json.dumps(dict(variant='neural',opponent='Laika',controller={'model_sha256':'1'*64})))
        return base

    def test_imports_only_real_settlements_and_reimport_cannot_farm_points(self):
        from src.leaderboard import LocalLeaderboard
        from tools.leaderboard import import_run
        with tempfile.TemporaryDirectory() as directory:
            base=self.run_folder(directory);board=LocalLeaderboard(Path(directory)/'board.sqlite')
            first=import_run(board,base,'Maker',profile_id='fixture-maker');before=board.rankings();second=import_run(board,base,'Maker',profile_id='fixture-maker')
            self.assertEqual(first['imported'],1);self.assertEqual(second['imported'],0)
            self.assertEqual(board.rankings(),before);self.assertEqual({r['kind'] for r in before},{'ai','builtin'})
            self.assertEqual(sorted(r['games'] for r in before),[1,1])

    def test_approximate_training_game_cannot_enter_the_official_local_board(self):
        from src.leaderboard import LocalLeaderboard
        from tools.leaderboard import import_run
        with tempfile.TemporaryDirectory() as directory:
            base=self.run_folder(directory,simulated=True);board=LocalLeaderboard(Path(directory)/'board.sqlite')
            with self.assertRaisesRegex(ValueError,'official'):import_run(board,base,'Maker')
            self.assertEqual(board.rankings(),[])

    def test_conflicting_profile_cannot_leave_an_unplayed_entry(self):
        from src.leaderboard import LocalLeaderboard
        from tools.leaderboard import import_run

        with tempfile.TemporaryDirectory() as directory:
            run = self.run_folder(directory)
            board = LocalLeaderboard(Path(directory) / 'board.sqlite')
            import_run(board, run, 'Player', profile_id='first')
            before = board.rankings()
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                import_run(board, run, 'Different profile', profile_id='second')
            self.assertEqual(board.rankings(), before)

    def test_concurrent_imports_only_award_one_settlement(self):
        from src.leaderboard import LocalLeaderboard
        from tools.leaderboard import import_run

        with tempfile.TemporaryDirectory() as directory:
            run = self.run_folder(directory)
            board = LocalLeaderboard(Path(directory) / 'board.sqlite')
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(import_run, board, run, 'Player', profile_id='owner') for _ in range(2)]
                counts = [job.result(timeout=4)['imported'] for job in jobs]
            self.assertEqual(sorted(counts), [0, 1])
            self.assertEqual([row['games'] for row in board.rankings()], [1, 1])

    def test_human_and_external_ai_import_into_the_same_standings(self):
        from src.leaderboard import LocalLeaderboard
        from tools.leaderboard import import_run

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board = LocalLeaderboard(root / 'board.sqlite')
            for variant in ('human', 'external'):
                folder = root / variant
                folder.mkdir()
                run = self.run_folder(folder)
                summary = run / 'summary.json'
                summary.write_text(json.dumps(dict(variant=variant, session_id=variant, opponent='Laika')))
                recording = run / 'observations.jsonl'
                rows = [json.loads(line) for line in recording.read_text().splitlines()]
                if variant == 'human':
                    rows[1]['input'] = dict(origin='human-key-observation', key_state=['ArrowUp'])
                else:
                    rows[1]['search']['external'] = dict(status='ok', applied=True, seq=1, round_id='r1')
                    rows[1]['input'] = dict(effective_action=dict(move=1, turn=0, fire=False))
                recording.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                self.assertEqual(import_run(board, run, 'Shared nickname', profile_id='profile')['imported'], 1)
            rows = board.rankings()
            self.assertEqual({row['kind']: row['games'] for row in rows}, dict(human=1, ai=1, builtin=2))
            self.assertEqual(sum(row['rating'] for row in rows), 3000.)

    def test_crossing_policy_source_is_part_of_its_ai_version(self):
        from src.leaderboard import LocalLeaderboard
        from tools.leaderboard import import_run

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = self.run_folder(root)
            summary = run / 'summary.json'
            summary.write_text(json.dumps(dict(variant='neural', opponent='Laika',
                                               controller=dict(crossing_pressure=True))))
            ids = []
            for revision in ('first', 'second'):
                manifest = run / 'source_manifest.json'
                manifest.write_text(json.dumps({'tools/official_ai/crossing_pressure.py': revision}))
                board = LocalLeaderboard(root / f'{revision}.sqlite')
                ids.append(import_run(board, run, 'Model', profile_id='owner')['model_id'])
            self.assertNotEqual(*ids)


if __name__=='__main__':unittest.main()
