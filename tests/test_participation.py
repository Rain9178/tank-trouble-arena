import json
import tempfile
import unittest
from pathlib import Path
import test_board_import as fixtures


class ParticipationTests(unittest.TestCase):
    def test_stale_external_dispatch_cannot_count_as_applied_control(self):
        from tools.leaderboard import import_run
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=fixtures.BoardImportTests().run_folder(root)
            summary=json.loads((run/'summary.json').read_text());summary['variant']='external'
            (run/'summary.json').write_text(json.dumps(summary))
            rows=[json.loads(line) for line in (run/'observations.jsonl').read_text().splitlines()]
            rows[1]['search']={'external':{'status':'ok','applied':True,'seq':1,'round_id':'r1'}}
            rows[1]['input']={'effective_action':{'move':0,'turn':0,'fire':False},'suppression':'stale'}
            (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,'participation'):import_run(LocalLeaderboard(root/'board.sqlite'),run,'AI',profile_id='maker')

    def test_manual_input_in_one_round_does_not_credit_other_rounds(self):
        from tools.leaderboard import import_run
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=fixtures.BoardImportTests().run_folder(root)
            summary=json.loads((run/'summary.json').read_text());summary.update(policy='human',variant='human',manual_input_events=999)
            (run/'summary.json').write_text(json.dumps(summary))
            rows=[json.loads(line) for line in (run/'observations.jsonl').read_text().splitlines()]
            rows[1]['input']={'origin':'human-key-observation','key_state':['ArrowUp'],'events':[]}
            for now,state in ((22,'in round'),(25,'between rounds'),(28,'counting down')):
                row=json.loads(json.dumps(rows[-1]));row['t']=now;row['snapshot'].update(now=now,state=state)
                if state=='counting down':row['snapshot']['scores'][1]['value']=1;row['snapshot']['round_id']='r3'
                else:row['snapshot']['tanks']=row['snapshot']['tanks'][:1]
                rows.append(row)
            (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            board=LocalLeaderboard(root/'board.sqlite');result=import_run(board,run,'Player',profile_id='person')
            self.assertEqual(result['imported'],1)

    def test_reference_agent_source_is_versioned_but_unused_rule_source_is_not(self):
        from tools.leaderboard import import_run
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=fixtures.BoardImportTests().run_folder(root)
            summary=json.loads((run/'summary.json').read_text());summary['variant']='external'
            (run/'summary.json').write_text(json.dumps(summary))
            (run/'local-agent-config.json').write_text(json.dumps({'command':['python','tools/agents/numpy_agent.py']}))
            rows=[json.loads(line) for line in (run/'observations.jsonl').read_text().splitlines()]
            rows[1]['search']={'external':{'status':'ok','applied':True,'seq':1,'round_id':'r1'}}
            rows[1]['input']={'effective_action':{'move':1,'turn':0,'fire':False},'stale':False}
            (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            versions=[]
            for index,(agent,rule) in enumerate((('a','r1'),('a','r2'),('b','r2'))):
                (run/'source_manifest.json').write_text(json.dumps({'tools/agents/numpy_agent.py':agent,'src/strong/planner.py':rule}))
                result=import_run(LocalLeaderboard(root/f'{index}.sqlite'),run,'Maker',profile_id='person')
                versions.append(result['model_id'])
            self.assertEqual(versions[0],versions[1]);self.assertNotEqual(versions[1],versions[2])

    def test_display_name_does_not_define_participant_identity(self):
        from tools.leaderboard import import_run
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            one=fixtures.BoardImportTests().run_folder(a);two=fixtures.BoardImportTests().run_folder(b)
            board=LocalLeaderboard(root/'board.sqlite')
            first=import_run(board,one,'同名',profile_id='person-a')
            # A different session, same display name and code, belongs to another maker.
            data=json.loads((two/'summary.json').read_text());data['session_id']='another-session'
            (two/'summary.json').write_text(json.dumps(data))
            other=import_run(board,two,'同名',profile_id='person-b')
            self.assertNotEqual(first['participant_id'],other['participant_id'])
            renamed=import_run(board,one,'新昵称',profile_id='person-a')
            self.assertEqual(first['participant_id'],renamed['participant_id'])
            row=next(r for r in board.rankings() if r['id']==first['participant_id'])
            self.assertEqual(row['nickname'],'新昵称');self.assertEqual(row['games'],1)

    def test_manual_blur_does_not_count_but_actual_in_round_control_does(self):
        from tools.leaderboard import import_run
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=fixtures.BoardImportTests().run_folder(root)
            summary=json.loads((run/'summary.json').read_text());summary.update(policy='human',variant='human',manual_input_events=1)
            (run/'summary.json').write_text(json.dumps(summary))
            rows=[json.loads(line) for line in (run/'observations.jsonl').read_text().splitlines()]
            for row in rows:row['input']={'origin':'human-key-observation','events':[{'type':'blur','key':None}],'key_state':[]}
            (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            board=LocalLeaderboard(root/'board.sqlite')
            with self.assertRaisesRegex(ValueError,'participation'):import_run(board,run,'Player',profile_id='person')
            rows[1]['input']['events']=[{'type':'down','key':'ArrowUp'}]
            (run/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            self.assertEqual(import_run(board,run,'Player',profile_id='person')['imported'],1)

    def test_external_without_any_applied_request_and_mixed_control_are_unranked(self):
        from tools.leaderboard import import_run
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=fixtures.BoardImportTests().run_folder(root);board=LocalLeaderboard(root/'board.sqlite')
            summary=json.loads((run/'summary.json').read_text());summary['variant']='external'
            (run/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError,'participation'):import_run(board,run,'AI')
            summary.update(variant='neural',ranking_eligible=False)
            (run/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError,'mixed'):import_run(board,run,'AI')


if __name__=='__main__':unittest.main()
