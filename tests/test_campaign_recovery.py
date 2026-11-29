import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import run_league_campaign as campaign
from tools import train_numpy_league as trainer


class CampaignRecoveryTests(unittest.TestCase):
    def test_skipped_marker_does_not_stop_an_active_predecessor(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = Path(directory) / 'previous.json'
            previous.write_text(json.dumps({'status': 'running', 'jobs': {
                'marker': {'status': 'skipped_dependency'}, 'trial': {'status': 'pending'},
            }}), encoding='utf8')
            stop = previous.with_name('new.stop')
            with patch.object(campaign, 'in_project', side_effect=Path), \
                    patch.object(campaign.time, 'time', return_value=1), \
                    patch.object(campaign.time, 'sleep', side_effect=lambda _: stop.touch()):
                self.assertFalse(campaign.await_handoff(previous, 'marker', stop, 20, 15))
            self.assertFalse(previous.with_suffix('.stop').exists())

    def test_only_completed_marker_can_hand_off(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = Path(directory) / 'previous.json'
            with patch.object(campaign, 'in_project', side_effect=Path):
                for status, expected in [('skipped_dependency', False), ('complete', True)]:
                    previous.write_text(json.dumps({'status': 'queue_finished', 'jobs': {
                        'marker': {'status': status},
                    }}), encoding='utf8')
                    self.assertEqual(campaign.await_handoff(previous, 'marker', previous.with_name('new.stop'),
                                                           float('inf'), float('inf')), expected)

    def test_memory_pause_reuses_the_live_worker_when_headroom_returns(self):
        gate = lambda: True
        with patch.object(trainer.time, 'sleep') as sleep:
            memory = Mock(side_effect=[False, False, True])
            self.assertTrue(trainer.wait_for_training_budget(gate, memory, lambda: False,
                                                            float('inf'), pause_seconds=90))
            self.assertEqual(sleep.call_count, 2)

    def test_resource_retry_preserves_partial_weights_and_ignores_other_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'trial.json'
            weights = output.with_suffix('.npz')
            weights.write_bytes(b'checkpoint')
            output.write_text('{}', encoding='utf8')
            job = {'kind': 'train-numpy', 'retry_training': 1, 'artifact': 'trial.json', 'limit': float('inf')}
            with patch.object(campaign, 'ROOT', root):
                unrelated = {'status': 'failed', 'returncode': 1, 'evidence': None}
                campaign.queue_training_retry(job, unrelated)
                self.assertTrue(weights.exists())
                row = {'status': 'partial', 'returncode': 0, 'evidence': {'summary': {'status': 'resource_busy'}}}
                campaign.queue_training_retry(job, row)
            self.assertEqual(row['status'], 'pending')
            self.assertFalse(weights.exists())
            self.assertEqual((root / 'trial-partial-01.npz').read_bytes(), b'checkpoint')
