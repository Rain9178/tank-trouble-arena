"""Small protocol ownership and frozen-plan checks for local experiments."""
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import os
import re
import time
from .league import verify_models
from .candidate_identity import current


def validate_cases(cases):
    ids=[case['id'] for case in cases]
    if len(ids)!=len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name) for name in ids):raise ValueError('case IDs must be unique simple filenames')
    if any(type(case.get('seconds')) not in (int,float) or not 0<case['seconds']<float('inf') for case in cases):raise ValueError('invalid fixed windows')


@contextmanager
def claim(journal,log_paths):
    journal=Path(journal)
    if journal.exists() or any(Path(path).exists() for path in log_paths):raise FileExistsError('protocol journal or case log already exists')
    marker=journal.with_suffix('.claim')
    # Persistent dedupe marker: a crash is inspected, never automatically replayed.
    with marker.open('x',encoding='utf8') as stream:
        stream.write(json.dumps(dict(pid=os.getpid(),created=datetime.now(timezone.utc).isoformat())));stream.flush();os.fsync(stream.fileno())
        yield


def completion(planned,granted,actual,reason):
    return 'complete' if reason=='fixed_window_complete' and granted>=planned and actual+.05>=planned else 'partial'


def verify_binding(plan_path,binding,now=None,resolver=current):
    raw=Path(plan_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=binding.get('plan_sha256'):raise ValueError('final plan bytes differ from frozen selection')
    plan=json.loads(raw);validate_cases(plan['cases'])
    if plan.get('role')!='validation' or plan.get('not_before')!=binding.get('not_before') or plan.get('deadline')!=binding.get('deadline'):raise ValueError('final roles or time window differ')
    now=time.time() if now is None else now
    if now<datetime.fromisoformat(binding['not_before']).timestamp():raise TimeoutError('final protocol has not reached19:30HKT')
    if now>=datetime.fromisoformat(binding['deadline']).timestamp()-90:raise TimeoutError('final protocol budget expired')
    verify_models(binding['hashes'])
    for case in plan['cases']:
        if case.get('role','validation')!='validation':raise ValueError('non-validation case in final plan')
        actual=resolver(case['variant'],case.get('model'),case.get('controller_config'))['candidate_id']
        if binding['case_identities'].get(case['id'])!=actual:raise ValueError('resolved final candidate differs from selection')


def materialize_binding(bundle_path,plan_path,selection_path):
    """Recover exact derived files from one committed bundle, never reselect."""
    bundle=json.loads(Path(bundle_path).read_text(encoding='utf8'))
    for path,key in ((Path(plan_path),'plan_text'),(Path(selection_path),'selection_text')):
        raw=bundle[key].encode('utf8')
        if path.exists():
            if path.read_bytes()!=raw:raise ValueError('existing final export differs from committed bundle')
            continue
        temporary=path.with_suffix(path.suffix+'.part')
        with temporary.open('wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    return bundle
