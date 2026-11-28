"""One random local profile identity; display names do not identify people."""
from pathlib import Path
import json
import uuid


def local_profile(path,nickname=None,new=False):
    path=Path(path);data={}
    if path.exists() and not new:
        data=json.loads(path.read_text(encoding='utf8'))
    if not isinstance(data,dict):raise ValueError('invalid local profile')
    if not isinstance(data.get('profile_id'),str) or not data['profile_id']:
        data['profile_id']=uuid.uuid4().hex
    data.setdefault('nickname','')
    if nickname is not None:data['nickname']=nickname
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(data,ensure_ascii=False,indent=2)
    if not path.exists() or path.read_text(encoding='utf8')!=raw:
        temporary=path.with_suffix('.json.part');temporary.write_text(raw,encoding='utf8');temporary.replace(path)
    return data


CONTROL_KEYS=frozenset(('ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'))


def human_controlled_round(row):
    state=row.get('snapshot') or {};sent=row.get('input') or {}
    if state.get('state')!='in round' or sent.get('origin')!='human-key-observation':return None
    if not any(t.get('id')==state.get('own_id') for t in state.get('tanks',[])):return None
    control=bool(CONTROL_KEYS.intersection(sent.get('key_state',[]))) or any(e.get('type') in ('down','up') and e.get('key') in CONTROL_KEYS for e in sent.get('events',[]))
    return state.get('round_id') if control else None
