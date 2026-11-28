from pathlib import Path
import tempfile
import threading
import unittest
import json
from urllib.request import urlopen,Request
from urllib.error import HTTPError


class LiveBoardTests(unittest.TestCase):
    def get(self,server,path='/api/standings'):
        with urlopen(f'http://127.0.0.1:{server.server_port}'+path,timeout=2) as response:return response.read()

    def serve(self,path):
        from tools.leaderboard_server import make_server
        server=make_server(path,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(lambda:(server.shutdown(),thread.join(2),server.server_close()))
        return server

    def test_humans_and_ai_share_one_read_only_response_without_private_replay_paths(self):
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'board.sqlite';board=LocalLeaderboard(path)
            human=board.register('<img onerror=alert(1)>','human');ai=board.register('Agent','ai','weights-v1')
            board.record('round-1',human,ai,1,replay='C:/private/replay.html');before=path.read_bytes()
            server=self.serve(path);data=json.loads(self.get(server));rows=data['standings']
            self.assertEqual({row['kind'] for row in rows},{'human','ai'});self.assertEqual(rows[0]['nickname'],'<img onerror=alert(1)>')
            self.assertGreater(rows[0]['rating'],rows[1]['rating']);self.assertTrue(all(row['provisional'] for row in rows))
            self.assertNotIn('private',json.dumps(data));self.assertEqual(path.read_bytes(),before)
            self.assertTrue(all('id' not in row and 'model_id' not in row for row in rows))
            page=self.get(server,'/').decode();self.assertIn('textContent',page);self.assertNotIn('<img onerror',page)

    def test_arbitrary_legacy_model_version_is_projected_to_a_short_digest(self):
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'board.sqlite';board=LocalLeaderboard(path)
            board.register('Agent','ai','C:/private/model-weights.npz')
            data=json.loads(self.get(self.serve(path)));text=json.dumps(data)
            self.assertNotIn('private',text);self.assertEqual(len(data['standings'][0]['version']),12)

    def test_missing_database_remains_missing_and_shows_empty_board(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'missing.sqlite';server=self.serve(path)
            self.assertEqual(json.loads(self.get(server))['standings'],[]);self.assertFalse(path.exists())

    def test_limit_is_bounded_and_no_result_submission_endpoint_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            server=self.serve(Path(directory)/'missing.sqlite')
            for route in ('/api/standings?limit=101','/api/standings?limit=no','/private-file'):
                with self.assertRaises(HTTPError) as error:self.get(server,route)
                error.exception.close()
            request=Request(f'http://127.0.0.1:{server.server_port}/api/matches',data=b'{}',method='POST')
            with self.assertRaises(HTTPError) as error:urlopen(request,timeout=2)
            self.assertEqual(error.exception.code,405)
            error.exception.close()


if __name__=='__main__':unittest.main()
