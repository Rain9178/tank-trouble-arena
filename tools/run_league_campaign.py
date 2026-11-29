"""Run a dated local training queue serially and checkpoint every stage."""
import argparse
from contextlib import ExitStack,contextmanager,nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.fighting_idle import FightingIdle
from tools.official_ai.league import free_slot, write_journal
from tools.resource_budget import BROWSER_START_FREE_GIB,ResourceBudget,evaluation_memory_floor,league_memory_floor
from tools.stream_records import file_identity

SCRIPTS = {
    'train': 'tools/train_league_neural.py',
    'train-numpy':'tools/train_numpy_league.py',
    'evaluate': 'tools/evaluate_league_neural.py',
    'compare': 'tools/compare_league_candidates.py',
    'official': 'tools/official_ai/evaluate_strong.py',
    'bundle': 'tools/prepare_source_bundle.py',
    'dataset': 'tools/neural_dataset.py',
    'report': 'tools/report_league_campaign.py',
    'threat-fit': 'tools/train_shell_threat.py',
    'team': 'tools/evaluate_team_drill.py',
    'coach-fit': 'tools/train_coach_numpy.py',
    'coach-data':'tools/collect_official_coaches.py',
    'forecast-bench': 'tools/benchmark_forecast_world.py',
    'native-bench':'tools/benchmark_native_arena.py',
}
TIMED = {'train','train-numpy','evaluate','official','threat-fit','team','coach-fit','forecast-bench','coach-data','native-bench'}
HEAVY = TIMED | {'dataset'}
SELF_LOCKED={'team','forecast-bench','native-bench'}
FIGHTING_LOCK_FILES=(
    'logs/jobs.lock','logs/arena.lock',
    'round4_src/logs/jobs.lock','round4_src/logs/arena.lock',
    'reports/heavy-2026-11-05/native.lock',
)


def timestamp(value):
    date = datetime.fromisoformat(value)
    if date.utcoffset() is None:
        raise ValueError('Campaign timestamps require a timezone offset.')
    return date.timestamp()


def now_text(seconds=None):
    return datetime.fromtimestamp(time.time() if seconds is None else seconds).astimezone().isoformat()


def in_project(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Campaign artifact leaves the project.')
    return path


def normalize(plan):
    cutoff = timestamp(plan['cutoff'])
    jobs = []
    names = set()
    artifacts = set()
    for row in plan['jobs']:
        job = dict(row)
        name = job['id']
        if not name or not all(ch.isascii() and (ch.isalnum() or ch in '-_') for ch in name):
            raise ValueError('Invalid job name.')
        artifact = in_project(job['artifact'])
        if (name in names or artifact in artifacts or job['kind'] not in SCRIPTS
                or any(dependency not in names for dependency in [*job.get('needs', ()), *job.get('after', ())])
                or not set(job.get('allow_partial_needs', ())) <= set(job.get('needs', ()))
                or job['wall_seconds'] < 1):
            raise ValueError('Invalid or repeated campaign stage.')
        retries=job.get('retry_evaluation',0)
        if type(retries) is not int or not 0<=retries<=8 or (retries and job['kind']!='evaluate'):
            raise ValueError('Only headless evaluation supports bounded resumable retries.')
        retries=job.get('retry_training',0)
        if type(retries) is not int or not 0<=retries<=8 or (retries and job['kind']!='train-numpy'):
            raise ValueError('Only NumPy PPO supports bounded training retries.')
        job['release'] = timestamp(job['not_before']) if 'not_before' in job else 0
        job['limit'] = min(cutoff, timestamp(job['finish_by'])) if 'finish_by' in job else cutoff
        if job['limit'] <= job['release'] or not all(isinstance(x, str) for x in job['args']):
            raise ValueError('Invalid campaign stage window or arguments.')
        jobs.append(job)
        names.add(name)
        artifacts.add(artifact)
    return cutoff, jobs


def dependency_state(key, row, job):
    if row['status'] == 'partial' and key in job.get('allow_partial_needs', ()):
        evidence = row.get('evidence') or {}
        if evidence.get('summary', {}).get('smoke_evidence', {}).get('passed'):
            return 'complete'
    return row['status']


@contextmanager
def file_range(path, *, create=False):
    import msvcrt
    with Path(path).open('a+b' if create else 'r+b') as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        yield


@contextmanager
def workload_locks(shared_lock,fighting_root,child_holds_shared):
    with ExitStack() as locks:
        if shared_lock and not child_holds_shared:
            locks.enter_context(file_range(shared_lock))
        if fighting_root:
            for relative in FIGHTING_LOCK_FILES:
                locks.enter_context(file_range(fighting_root/relative))
        yield


def arguments(job):
    result = []
    prefix = '@selected:'
    layout_prefix = '@selected-layouts:'
    guard_prefix='@selected-guard:'
    config_prefix='@selected-config:'
    optional_layout_prefix='@if-layouts:'
    dataset_prefix = '@dataset:'
    curriculum_prefix = '@selected-curriculum:'
    for value in job['args']:
        if value.startswith(curriculum_prefix):
            selection = json.loads(in_project(value[len(curriculum_prefix):]).read_text(encoding='utf8'))
            checkpoint = in_project(selection['selected_actor'])
            training = json.loads(checkpoint.with_suffix('.json').read_text(encoding='utf8'))
            if training['model']['sha256'] != selection['selected_identity']['sha256']:
                raise ValueError('Selected curriculum metadata does not match its weight.')
            value=training['curriculum']
            if value not in ('fixed','league','hard'):
                raise ValueError('Unknown selected curriculum.')
        if value.startswith(optional_layout_prefix):
            layouts=in_project(value[len(optional_layout_prefix):])
            if layouts.is_file():
                result.extend(('--training-layouts',layouts.relative_to(ROOT).as_posix()))
            continue
        if value.startswith(config_prefix):
            report_name,plain,guarded=value[len(config_prefix):].split('|',2)
            report=json.loads(in_project(report_name).read_text(encoding='utf8'))
            if report.get('selected_close_shot'):
                raise ValueError('Specify an explicit official close-shot controller configuration.')
            chosen=guarded if report.get('selected_guard') else plain
            result.append(in_project(chosen).relative_to(ROOT).as_posix())
            continue
        if value.startswith(guard_prefix):
            report_path=in_project(value[len(guard_prefix):])
            if report_path.is_file():
                report=json.loads(report_path.read_text(encoding='utf8'))
                checkpoint=in_project(report['selected_actor'])
                if file_identity(checkpoint)['sha256']!=report['selected_identity']['sha256']:
                    raise ValueError('Selected model bytes changed.')
                if report.get('selected_guard'):
                    result.append('--actor-neural-guard')
                if report.get('selected_close_shot'):
                    result.append('--actor-close-shot')
            continue
        if value.startswith(dataset_prefix):
            user_data, fallback = value[len(dataset_prefix):].split('|', 1)
            dataset = in_project(user_data)
            manifest = dataset.with_suffix('.json')
            if dataset.is_file() and manifest.is_file():
                if read_dataset_hash(manifest) != file_identity(dataset)['sha256']:
                    raise ValueError('Training dataset bytes changed.')
            else:
                dataset = in_project(fallback)
            value = dataset.relative_to(ROOT).as_posix()
        if value.startswith((prefix, layout_prefix)):
            is_layout = value.startswith(layout_prefix)
            selected_from, _, fallback = value[len(layout_prefix if is_layout else prefix):].partition('|')
            report_path = in_project(selected_from)
            if not report_path.is_file() and fallback:
                selected = in_project(fallback)
            else:
                report = json.loads(report_path.read_text(encoding='utf8'))
                selected = in_project(report['selected_actor'])
                if file_identity(selected)['sha256'] != report['selected_identity']['sha256']:
                    raise ValueError('Selected model bytes changed.')
            if is_layout:
                selected = selected.with_suffix('.layouts.json')
                if not selected.is_file():
                    continue
                result.append('--training-layouts')
            value = selected.relative_to(ROOT).as_posix()
        result.append(value)
    return result


def read_dataset_hash(manifest):
    return json.loads(manifest.read_text(encoding='utf8'))['dataset_sha256']


def collect_evidence(job):
    path = in_project(job['artifact'])
    if job['kind'] == 'official':
        summaries = list(path.glob('*/summary.json'))
        if len(summaries) != 1:
            return 'missing', None
        path = summaries[0]
    if not path.is_file():
        return 'missing', None
    evidence = dict(path=path.relative_to(ROOT).as_posix(), **file_identity(path))
    if job['kind'] in ('bundle', 'report', 'dataset'):
        return 'complete', evidence
    data = json.loads(path.read_text(encoding='utf8'))
    if job['kind']=='threat-fit':
        evidence['summary']={key:data[key] for key in ('epochs','selected_epoch','validation','model')}
        return ('complete' if data['epochs']>0 else 'partial'), evidence
    if job['kind']=='team':
        verified=all(game['replay_verified'] for game in data['games'])
        evidence['summary']={key:data[key] for key in ('format','outcomes','elapsed_wall_seconds')}
        return ('complete' if data['games'] and verified else 'partial'),evidence
    if job['kind']=='coach-fit':
        evidence['summary']={key:data[key] for key in ('updates','coach_rows','model','train_accuracy_before','train_accuracy_after')}
        return ('complete' if data['updates']==data['requested_updates'] else 'partial'),evidence
    if job['kind']=='coach-data':
        evidence['summary']={key:data[key] for key in ('rows','fire_rows','teacher_sha256','dataset')}
        return ('complete' if data['complete'] and data['rows']>=24 else 'partial'),evidence
    if job['kind']=='forecast-bench':
        bench=data['median_seconds']
        speedup=bench['reference']['planner']/bench['broad_phase']['planner']
        evidence['summary']=dict(planner_speedup=speedup,forecast_speedup=data['speedup'],
                                 exact_sha256=data['exact_sha256'])
        return ('complete' if data['exact_sha256'] and speedup>=1.05 else 'partial'),evidence
    if job['kind']=='native-bench':
        evidence['summary']={key:data[key] for key in ('arena_steps_per_second','speedup','exact_rollout_sha256','rounds','hits')}
        return ('complete' if data['exact_rollout_sha256'] and data['shared_and_tank_locks_held'] else 'partial'),evidence
    if job['kind'] in ('train','train-numpy'):
        keys = ('status', 'updates', 'steps', 'episodes', 'wins', 'losses', 'draws', 'censored', 'smoke_evidence', 'model')
        evidence['summary'] = {key: data[key] for key in keys}
        if not data['smoke_evidence']['passed']:
            return 'partial', evidence
        for requirement, field in (('required_updates','updates'),('required_trained_steps','trained_steps'),
                                   ('required_gradient_updates','gradient_updates')):
            if requirement in job and data.get(field) != job[requirement]:
                return 'partial', evidence
        return ('partial' if data['status'] == 'resource_busy' else 'complete'), evidence
    if job['kind'] == 'evaluate':
        evidence['summary'] = {name: case['summary'] for name, case in data['matchups'].items()}
        return ('complete' if all(case['complete'] for case in data['matchups'].values()) else 'partial'), evidence
    if job['kind'] == 'official':
        evidence['summary'] = {key: value for key, value in data['results'].items() if key != 'rounds'}
        evidence['stop_reason'] = data['stop_reason']
        evidence['elapsed'] = data['elapsed']
        return ('complete' if data['stop_reason'] == 'fixed_window_complete' else 'partial'), evidence
    evidence['selected_actor'] = data['selected_actor']
    return 'complete', evidence


def execute(job, row, stop, log_dir, shared_lock=None):
    args = arguments(job)
    attempt=len(row.get('attempts',()))
    if job['kind']=='evaluate':
        if row.get('resume_from'):
            if '--resume-from' in args:
                args[args.index('--resume-from')+1]=row['resume_from']
            else:
                args+=['--resume-from',row['resume_from']]
        if attempt and '--replay-dir' in args:
            index=args.index('--replay-dir')
            if in_project(args[index+1]).is_dir():
                del args[index:index+2]
    if job['kind'] in TIMED:
        stage_end = min(job['limit'], time.time() + job['wall_seconds'])
        args += ['--deadline', now_text(stage_end), '--stop-file', str(stop)]
    command = [sys.executable, '-B', SCRIPTS[job['kind']], *args]
    suffix=f'.attempt-{attempt+1}' if attempt else ''
    log=log_dir/f'{job["id"]}{suffix}.log'
    row['log'] = log.relative_to(ROOT).as_posix()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    if shared_lock:
        env['TTA_LEAGUE_SHARED_LOCK']=str(shared_lock)
    with log.open('xb') as handle:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW, check=False)
    state, evidence = collect_evidence(job)
    row.update(status=state if result.returncode == 0 else 'failed', returncode=result.returncode, evidence=evidence)


def queue_evaluation_retry(job,row):
    attempts=row.get('attempts',[])
    if (job['kind']!='evaluate' or len(attempts)>=job.get('retry_evaluation',0)
            or (row['status']!='partial' and row.get('returncode')!=75)):
        return
    attempt={field:row.get(field) for field in ('status','started','ended','returncode','log','evidence')}
    if row.get('evidence'):
        source=in_project(job['artifact'])
        snapshot=source.with_name(f'{source.stem}.partial-{len(attempts)+1:02d}{source.suffix}')
        source.rename(snapshot)
        row['resume_from']=snapshot.relative_to(ROOT).as_posix()
        attempt['evidence']={**attempt['evidence'],'path':row['resume_from']}
    attempts.append(attempt)
    row.update(status='pending',attempts=attempts,retry_at=time.time()+45,
               returncode=None,evidence=None)


def queue_training_retry(job, row):
    """Archive a resource-interrupted attempt before repeating its original budget."""
    attempts=row.get('attempts',[])
    evidence=row.get('evidence') or {}
    if (job['kind']!='train-numpy' or len(attempts)>=job.get('retry_training',0)
            or (row.get('returncode')!=75 and evidence.get('summary',{}).get('status')!='resource_busy')
            or time.time()+job.get('minimum_seconds',15)+60>=job['limit']):
        return
    attempt={field:row.get(field) for field in ('status','started','ended','returncode','log','evidence')}
    source=in_project(job['artifact']).with_suffix('')
    archive=source.parent/f'{source.name}-partial-{len(attempts)+1:02d}'
    for suffix in ('','.npz','.layouts.json','.json'):
        path=source.with_name(source.name+suffix)
        if path.exists():
            path.rename(archive.with_name(archive.name+suffix))
    if evidence:
        attempt['evidence']={**evidence,'path':archive.with_name(archive.name+'.json').relative_to(ROOT).as_posix()}
    attempts.append(attempt)
    row.update(status='pending',attempts=attempts,retry_at=time.time()+60,returncode=None,evidence=None)


def run(plan_path,journal,shared_lock=None,paired_fighting_root=None):
    plan_path, journal = in_project(plan_path), in_project(journal)
    if journal.exists():
        raise FileExistsError('Choose a new campaign journal.')
    plan = json.loads(plan_path.read_text(encoding='utf8'))
    cutoff, jobs = normalize(plan)
    if time.time() >= cutoff:
        raise ValueError('The campaign cutoff has passed.')
    stop, log_dir = journal.with_suffix('.stop'), journal.with_suffix('') / 'logs'
    journal.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=False)
    gate = FightingIdle()
    cpu_gate = FightingIdle(memory_check=ResourceBudget(league_memory_floor()))
    evaluation_gate=FightingIdle(memory_check=ResourceBudget(evaluation_memory_floor()))
    gates={kind:evaluation_gate for kind in ('evaluate','coach-fit','coach-data','train-numpy','native-bench')}
    gates['official']=gate
    ppo_start=os.environ.get('TTA_LEAGUE_PPO_START_GIB')
    if ppo_start is not None:
        ppo_floor=float(ppo_start)
        if not league_memory_floor()<=ppo_floor<=4:
            raise ValueError('PPO startup headroom must include the active memory floor and stay within 4 GiB.')
        gates['train']=FightingIdle(memory_check=ResourceBudget(ppo_floor))
    browser_budget = ResourceBudget(BROWSER_START_FREE_GIB)
    rows = {job['id']: dict(id=job['id'], kind=job['kind'], status='pending') for job in jobs}
    ledger = dict(status='running',started=now_text(),cutoff=now_text(cutoff),plan=file_identity(plan_path),jobs=rows,
                  interlocks=dict(shared=str(shared_lock) if shared_lock else None,
                                  fighting_entry_locks=list(FIGHTING_LOCK_FILES) if paired_fighting_root else []))
    write_journal(journal, ledger)
    try:
        while time.time() < cutoff and not stop.exists():
            pending = False
            advanced = False
            for job in jobs:
                now = time.time()
                if stop.exists() or now >= cutoff:
                    break
                row = rows[job['id']]
                if row['status'] != 'pending':
                    continue
                pending = True
                deps = [dependency_state(key, rows[key], job) for key in job.get('needs', ())]
                after = [rows[key]['status'] for key in job.get('after', ())]
                if any(state not in ('complete', 'pending') for state in deps):
                    row.update(status='skipped_dependency', ended=now_text())
                elif now + job.get('minimum_seconds', 15) >= job['limit']:
                    row.update(status='skipped_window', ended=now_text())
                elif now<max(job['release'],row.get('retry_at',0)) or 'pending' in deps or 'pending' in after:
                    continue
                elif (job.get('only_if_new_actor') and not json.loads(
                        in_project(job['only_if_new_actor']).read_text(encoding='utf8'))['selected_candidate']):
                    row.update(status='skipped_no_gain',ended=now_text())
                else:
                    heavy = job['kind'] in HEAVY
                    own_gate=gates.get(job['kind'],cpu_gate)
                    if heavy and (not own_gate() or not free_slot()):
                        ledger['deferred'] = dict(stage=job['id'], gate=own_gate.evidence, observed_at=now_text())
                        continue
                    if job['kind'] == 'official' and not browser_budget():
                        ledger['deferred'] = dict(stage=job['id'], memory=browser_budget.evidence, observed_at=now_text())
                        continue
                    try:
                        lock=workload_locks(shared_lock,paired_fighting_root,job['kind'] in SELF_LOCKED) if heavy else nullcontext()
                        with lock:
                            ledger.pop('deferred', None)
                            row.update(status='running', started=now_text())
                            write_journal(journal, ledger)
                            execute(job, row, stop, log_dir, shared_lock)
                    except (OSError, ValueError, KeyError) as error:
                        if row['status'] == 'pending' and isinstance(error, OSError):
                            ledger['deferred'] = dict(stage=job['id'],reason='existing workload lock unavailable',
                                                      lock_error=str(error),observed_at=now_text())
                            continue
                        row.update(status='failed', error=f'{type(error).__name__}: {error}')
                    row['ended'] = now_text()
                    if not stop.exists():
                        queue_evaluation_retry(job,row)
                        queue_training_retry(job,row)
                advanced = True
                write_journal(journal, ledger)
                break
            if not pending:
                break
            if not advanced:
                write_journal(journal, ledger)
                time.sleep(min(20, max(0, cutoff - time.time())))
        final = 'stopped' if stop.exists() else 'cutoff' if time.time() >= cutoff else 'queue_finished'
        ledger.update(status=final, ended=now_text())
    finally:
        write_journal(journal, ledger)
    return ledger


def await_handoff(previous, marker, stop, cutoff, deadline):
    """Wait without holding the training slot, then obtain a completed handoff."""
    previous = in_project(previous)
    previous_stop = previous.with_suffix('.stop')
    until=min(cutoff,deadline)
    while not stop.exists() and not previous_stop.exists() and time.time()<until:
        if previous.is_file():
            ledger=json.loads(previous.read_text(encoding='utf8'))
            if ledger['status']!='running':
                return (ledger['status'] in ('queue_finished','cutoff')
                        and ledger['jobs'][marker]['status']=='complete')
        time.sleep(min(15,max(0,until-time.time())))
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--shared-lock', type=Path, default=os.environ.get('TTA_LEAGUE_SHARED_LOCK'))
    parser.add_argument('--paired-fighting-root',type=Path,default=os.environ.get('TTA_LEAGUE_FIGHTING_ROOT'))
    parser.add_argument('--follows', type=Path)
    parser.add_argument('--marker')
    args = parser.parse_args()
    status = in_project(args.journal)
    status.parent.mkdir(parents=True, exist_ok=True)
    with file_range(status.with_suffix('.lock'), create=True):
        if args.follows:
            if not args.marker:
                parser.error('A previous terminal stage is required for a handoff.')
            plan = json.loads(in_project(args.plan).read_text(encoding='utf8'))
            cutoff,_ = normalize(plan)
            if not await_handoff(args.follows, args.marker, status.with_suffix('.stop'), cutoff, cutoff-35*60):
                print(json.dumps(dict(status='handoff_not_dispatched', ended=now_text())), flush=True)
                return
        result=run(args.plan,args.journal,args.shared_lock,args.paired_fighting_root)
    print(json.dumps(dict(status=result['status'], ended=result['ended'])), flush=True)


if __name__ == '__main__':
    main()
