import tempfile
import unittest
from pathlib import Path
import zipfile
import json
from tests.test_bundle_distribution import fixture_models,final_fixture


class SourceBundleTests(unittest.TestCase):
    def test_overnight_summary_projects_scores_without_copying_private_sessions(self):
        from tools.prepare_source_bundle import project_campaign_results

        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            path=root/'jobs.json'
            row=dict(status='complete',kind='official',id='short-test',evidence=dict(
                path='C:/private/results.json',summary=dict(wins=5,losses=2,draws=1,own_id='private-token',
                                                           timing=dict(median_win_combat_seconds=12.)),
                elapsed=240.,stop_reason='fixed_window_complete'))
            path.write_text(json.dumps({'jobs': {'short-test': row}}))
            data=project_campaign_results(root,[path])
            self.assertEqual(data['official_local'][0]['wins'],5)
            self.assertEqual(data['official_local'][0]['median_win_combat_seconds'],12.)
            self.assertNotIn('private',json.dumps(data))

    def test_optional_checkpoint_is_portable_without_altering_desktop_defaults(self):
        import numpy as np
        from src.neural.features import SCHEMA
        from src.neural.joint import ARCHITECTURE
        from src.neural.maze_route import LAYERS
        from tools.prepare_source_bundle import create
        from tools.stream_records import file_identity

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'project'
            fixture_models(root)
            route = root / 'experiments/route.npz'
            route.parent.mkdir()
            route_weights = {}
            for layer, (output, inputs) in LAYERS.items():
                route_weights[f'{layer}.weight'] = np.zeros((output, inputs), dtype=np.float32)
                route_weights[f'{layer}.bias'] = np.zeros(output, dtype=np.float32)
            np.savez(route, **route_weights)
            checkpoint = route.with_name('candidate.npz')
            metadata = dict(schema=SCHEMA, architecture=ARCHITECTURE, feature_mode='direct-opponent',
                            action_mode='joint-greedy', route_model_sha256=file_identity(route)['sha256'])
            arrays = {'metadata': np.array(json.dumps(metadata))}
            for index, output, inputs in ((0, 192, 96), (2, 192, 192), (4, 18, 192)):
                arrays[f'{index}.weight'] = np.zeros((output, inputs), dtype=np.float32)
                arrays[f'{index}.bias'] = np.zeros(output, dtype=np.float32)
            np.savez(checkpoint, **arrays)
            package = Path(directory) / 'draft.zip'
            create(root, package, experimental_models=[('pure', checkpoint)], maze_route=route)
            with zipfile.ZipFile(package) as archive:
                candidate = json.loads(archive.read('EXPERIMENT_MODELS.json'))['models'][0]
                config = json.loads(archive.read(candidate['controller_config']))
                self.assertIn(config['pure_model'], archive.namelist())
                self.assertEqual(archive.read(config['maze_route_model']), route.read_bytes())
                default = json.loads(archive.read('configs/neural-ai.json'))
                self.assertEqual(default['default_variant'], 'strong')
                self.assertNotEqual(default['pure_model'], config['pure_model'])

    def test_packaged_report_is_sanitized_and_matches_launcher_report_location(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';final_fixture(root)
            destination=Path(directory)/'draft.zip';create(root,destination)
            with zipfile.ZipFile(destination) as archive:
                page=archive.read('reports/optimization-2026-11-22/index.html').decode('utf8')
                self.assertIn('8',page);self.assertNotIn('private-token',page);self.assertNotIn('C:/private',page)
                data=json.loads(archive.read('RESULTS.json'));self.assertFalse(data['pure_acceptance_supported'])
                self.assertNotIn('sessions',data['validation'][0])

    def test_agent_example_is_generated_and_private_configs_are_not_copied(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';(root/'configs').mkdir(parents=True)
            fixture_models(root)
            (root/'configs/local-agent.json').write_text('{"command":["C:/private/model.exe"],"secret":"private-token"}')
            (root/'configs/my-private-agent.json').write_text('{"secret":"private-token"}')
            path=Path(directory)/'draft.zip';create(root,path)
            with zipfile.ZipFile(path) as archive:
                self.assertNotIn('configs/my-private-agent.json',archive.namelist())
                example=archive.read('configs/local-agent.json').decode('utf8')
                self.assertNotIn('private',example);self.assertIn('numpy_agent.py',example)

    def test_private_runtime_and_records_are_excluded_and_manifest_matches_archive(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';root.mkdir()
            fixture_models(root)
            for name in ('src/owned.py','tools/official_ai/state_bridge.js','models/neural/weights.npz','experiments/local-profile.json','experiments/leaderboard.sqlite','tools/browser_runtime/private.py','tools/official_ai/laika-label.png','vendor/copied.js','reports/raw/observations.jsonl','tools/evaluate_league_neural.py','tools/generate_headless_teacher.py','interop/league-training.md'):
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture')
            destination=Path(directory)/'draft.zip';report=create(root,destination)
            with zipfile.ZipFile(destination) as archive:
                names=set(archive.namelist());manifest=json.loads(archive.read('MANIFEST.json'))
                self.assertTrue({'src/owned.py','tools/official_ai/state_bridge.js','models/neural/weights.npz'}<=names)
                self.assertTrue({'README.md','tools/evaluate_league_neural.py','tools/generate_headless_teacher.py','interop/league-training.md'}<=names)
                self.assertFalse(any('private' in p or p.endswith('.sqlite') or p.startswith(('experiments/','vendor/')) or (p.startswith('reports/') and p!='reports/optimization-2026-11-22/index.html') or p.endswith('.png') for p in names))
                import hashlib
                for name,identity in manifest['files'].items():self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),identity['sha256'])
            self.assertEqual(report['files'],len(names))
            with self.assertRaises(FileExistsError):create(root,destination)


if __name__=='__main__':unittest.main()
