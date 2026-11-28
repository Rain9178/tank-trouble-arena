import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


def fixture_models(root):
    for name in ('ppo-v3.npz','pure-bc-v1.npz'):
        path=root/'models/neural'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(name.encode())


def final_fixture(root):
    fixture_models(root);base=root/'reports/optimization-2026-11-22';base.mkdir(parents=True,exist_ok=True)
    model=root/'experiments/selected.npz';model.parent.mkdir();model.write_bytes(b'selected-main')
    auxiliary=root/'experiments/selected-fire.npz';auxiliary.write_bytes(b'selected-auxiliary')
    config=root/'configs/experiments/selected.json';config.parent.mkdir(parents=True)
    config.write_text(json.dumps(dict(model='experiments/selected.npz',fire_model='experiments/selected-fire.npz',learned_fire=True,horizon=.55,blend=.25,margin=.5)))
    case=dict(id='final-1-neural',variant='neural',model='experiments/selected.npz',controller_config='configs/experiments/selected.json',candidate_id='candidate',identity_verified=True,status='complete',role='validation',elapsed=900.,results=dict(wins=8,losses=2,draws=0))
    plan=dict(role='validation',selected=dict(candidate_id='candidate'),cases=[case]);text=json.dumps(plan)
    effective=dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),auxiliary_fire_sha256=hashlib.sha256(auxiliary.read_bytes()).hexdigest(),forecast_horizon=.55,shot_forecast_horizon=.55,movement_blend=.25,movement_margin=.5,fire_options={})
    selection=dict(case_descriptions={case['id']:dict(effective=effective,runtime={},config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())})
    (base/'final-binding.json').write_text(json.dumps(dict(plan_text=text,plan_sha256=hashlib.sha256(text.encode()).hexdigest(),selection_text=json.dumps(selection),case_identities={case['id']:'candidate'})))
    (base/'final-v1.json').write_text(json.dumps(dict(status='complete',selected=plan['selected'],cases=[case],postprocessing_finished_at='sealed')))
    report=base/'final-v1-report/VALIDATION.json';report.parent.mkdir()
    from tools.official_ai.report_league import summarize
    result=summarize(base/'final-v1.json');result['private']='private-token';result['validation'][0]['sessions']=[dict(path='private-token')]
    report.write_text(json.dumps(result))
    return base


class BundleDistributionTests(unittest.TestCase):
    def test_selected_main_and_auxiliary_weights_have_portable_config_references(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';final_fixture(root);path=Path(directory)/'review.zip';create(root,path)
            with zipfile.ZipFile(path) as archive:
                config=json.loads(archive.read('configs/neural-ai.json'))
                for key in ('model','pure_model','fire_model'):
                    self.assertIn(config[key],archive.namelist());self.assertNotIn('experiments/',config[key])
                self.assertEqual(archive.read(config['model']),b'selected-main');self.assertEqual(archive.read(config['fire_model']),b'selected-auxiliary')
                result=json.loads(archive.read('RESULTS.json'))['validation'][0]
                self.assertEqual(result['candidate_id'],'candidate');self.assertEqual(result['controller_config'],'selected.json')

    def test_completed_development_report_cannot_become_a_completed_final_result(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';fixture_models(root);base=root/'reports/optimization-2026-11-22';base.mkdir(parents=True)
            (base/'VALIDATION.json').write_text(json.dumps(dict(status='complete',validation=[])))
            path=Path(directory)/'review.zip';create(root,path)
            with zipfile.ZipFile(path) as archive:
                result=json.loads(archive.read('RESULTS.json'))
                self.assertEqual(result['status'],'pending');self.assertIsNone(result['hybrid_acceptance_supported'])
                self.assertIn('结果待定',archive.read('reports/optimization-2026-11-22/index.html').decode('utf8'))

    def test_known_configs_and_internal_documents_do_not_leak_private_fields(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';fixture_models(root);(root/'configs').mkdir()
            (root/'configs/neural-ai.json').write_text(json.dumps(dict(model='models/neural/ppo-v3.npz',pure_model='models/neural/pure-bc-v1.npz',external_config='C:/private/agent.json',status='private-token')))
            (root/'configs/strong-ai.json').write_text(json.dumps(dict(weights=dict(progress=2.),training_report='C:/private/result.json')))
            (root/'interop').mkdir();(root/'interop/training-desk-v1.md').write_text('C:/private/other-project')
            (root/'tools/official_ai').mkdir(parents=True);(root/'tools/official_ai/private-log.txt').write_text('private-token')
            path=Path(directory)/'review.zip';create(root,path)
            with zipfile.ZipFile(path) as archive:
                self.assertNotIn('interop/training-desk-v1.md',archive.namelist());self.assertNotIn('tools/official_ai/private-log.txt',archive.namelist())
                for name in ('configs/neural-ai.json','configs/strong-ai.json'):
                    text=archive.read(name).decode();self.assertNotIn('private',text);self.assertNotIn('C:/',text)

    def test_changed_selected_model_stops_packaging(self):
        from tools.prepare_source_bundle import create
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';final_fixture(root);(root/'experiments/selected.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):create(root,Path(directory)/'review.zip')

    def test_final_results_reject_mislabeled_candidates_and_keep_running_protocol_pending(self):
        from tools.prepare_source_bundle import create
        from tools.bundle_distribution import final_results
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=final_fixture(root);journal=base/'final-v1.json'
            state=json.loads(journal.read_text());state['status']='running';journal.write_text(json.dumps(state))
            self.assertEqual(final_results(root)['status'],'pending')
            state['status']='complete';journal.write_text(json.dumps(state))
            path=base/'final-v1-report/VALIDATION.json';report=json.loads(path.read_text());report['validation'][0]['variant']='pure';path.write_text(json.dumps(report))
            destination=Path(directory)/'review.zip'
            with self.assertRaises(ValueError):create(root,destination)
            self.assertFalse(destination.exists())

    def test_derived_report_cannot_invent_wins_or_acceptance(self):
        from tools.bundle_distribution import final_results
        for field in ('wins','acceptance'):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory)/'project';base=final_fixture(root);path=base/'final-v1-report/VALIDATION.json';data=json.loads(path.read_text())
                if field=='wins':data['validation'][0]['wins']=1000
                else:data['hybrid_acceptance_supported']=True
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):final_results(root)

    def test_registered_supplement_keeps_public_results_pending(self):
        from tools.bundle_distribution import final_results
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=final_fixture(root);(base/'supplement-v1.json').write_text('{"status":"running"}')
            result=final_results(root);self.assertEqual(result['status'],'pending');self.assertIsNone(result['hybrid_acceptance_supported'])

    def test_existing_portable_aliases_do_not_create_duplicate_zip_members(self):
        from tools.prepare_source_bundle import create
        from tools.bundle_distribution import distribution
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';final_fixture(root);assets,_=distribution(root)
            for source,name in assets:
                target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            path=Path(directory)/'review.zip';create(root,path)
            with zipfile.ZipFile(path) as archive:self.assertEqual(len(archive.namelist()),len(set(archive.namelist())))


if __name__=='__main__':unittest.main()
