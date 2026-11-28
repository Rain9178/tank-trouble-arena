"""Import completed local official rounds into one casual player/AI Elo board."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.leaderboard import LocalLeaderboard
from tools.official_ai.results import RoundLedger
from tools.official_ai.observation import VERSION
from tools.stream_records import iter_records,file_identity


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def import_run(board,run,nickname,observed_analysis=None,profile_id=None):
    run=Path(run);summary=json.loads((run/'summary.json').read_text(encoding='utf8'));ledger=RoundLedger();observed=0
    if summary.get('opponent')!='Laika':raise ValueError('official local Laika route must be declared by the recorder')
    if summary.get('ranking_eligible') is False:raise ValueError('mixed control session cannot be ranked as one AI')
    variant=summary.get('variant',summary.get('policy','unknown'));kind='human' if variant=='human' else 'ai'
    observation=run/'observations.jsonl';controlled=set();identity=file_identity(observation)
    if observed_analysis is not None and variant not in ('human','external'):
        if identity['sha256']!=observed_analysis.get('source',{}).get('sha256') or not observed_analysis.get('official_local_source'):raise ValueError('official analysis identity mismatch')
        results=observed_analysis['results'];observed=observed_analysis.get('rows',0)
    else:
        for row in iter_records(observation):
            state=row.get('snapshot')
            if not state:continue
            if state.get('origin')=='approximate-simulator':raise ValueError('not an official observation')
            if state.get('state') not in ('in round','between rounds','counting down'):continue
            if state.get('version')!=VERSION or state.get('mode')!='client local':raise ValueError('unsupported official observation')
            ledger.feed(state);observed+=1
            if variant=='human':
                from tools.official_ai.participation import human_controlled_round
                rid=human_controlled_round(row)
                if rid:controlled.add(rid)
            elif variant=='external':
                request=(row.get('search') or {}).get('external') or {}
                sent=row.get('input') or {}
                if state.get('state')=='in round' and request.get('status')=='ok' and request.get('applied') and type(request.get('seq')) is int and request.get('round_id')==state.get('round_id') and sent.get('effective_action') is not None and sent.get('suppression')!='stale' and not sent.get('stale'):
                    controlled.add(state['round_id'])
        results=ledger.report()
    if not observed or not results['own_id'] or not results['opponent_id']:raise ValueError('no identifiable official match')
    settled=[r for r in results['rounds'] if r.get('result') in ('win','loss','draw') and (variant not in ('human','external') or r['id'] in controlled)]
    if not settled:raise ValueError('no settled rounds with valid participation evidence')
    if file_identity(observation)!=identity:raise ValueError('official observations changed during import')
    manifest=run/'source_manifest.json';sources=json.loads(manifest.read_text()) if manifest.exists() else {}
    controller={key:value for key,value in (summary.get('controller') or {}).items() if key!='agent_config_path'}
    shared={'src/arena.py'}
    if variant in ('strong','neural','contact'):shared.update(('src/botgeom.py','configs/strong-ai.json'))
    if variant in ('neural','pure'):shared.update(('src/neural/features.py','src/neural/network.py'))
    if variant=='pure':shared.update(('src/neural/loading.py','src/neural/joint.py'))
    policies={'strong':['strong_policy.py'],'neural':['strong_policy.py','neural_policy.py','neural_tactics.py'],'pure':['pure_policy.py'],'contact':['strong_policy.py','contact_policy.py','contact_gate.py'],'external':['external_policy.py','agent_protocol.py']}
    shared.update('tools/official_ai/'+name for name in ['reflex.py','controls.py','observation.py','state_bridge.js']+policies.get(variant,[]))
    if variant=='neural' and controller.get('fire_options',{}).get('proposal_gate')=='native':shared.add('tools/official_ai/native_pressure.py')
    if variant in ('strong','neural','contact'):shared.add('tools/official_ai/physics_bridge.js')
    if variant=='external':
        config=run/'local-agent-config.json'
        if config.exists() and any('tools/agents/numpy_agent.py' in str(value).replace('\\','/') for value in json.loads(config.read_text(encoding='utf8')).get('command',[])):
            shared.update(('tools/agents/numpy_agent.py','tools/official_ai/pure_policy.py','src/neural/features.py','src/neural/network.py','src/neural/loading.py','src/neural/joint.py'))
    if ((variant=='neural' and (controller.get('crossing_pressure') or controller.get('waypoint_pressure')
                             or controller.get('hull_trap_escape')))
            or (variant=='pure' and controller.get('route_model_sha256'))
            or (variant=='contact' and controller.get('contact_pose_search'))):
        from tools.official_ai.candidate_identity import runtime_names
        shared.update(runtime_names(variant,controller,(key.replace('\\','/') for key in sources)))
    runtime={key:value for key,value in sources.items() if key.replace('\\','/') in shared or (variant in ('strong','neural','contact') and key.replace('\\','/').startswith('src/strong/'))}
    version=digest(dict(variant=variant,controller=controller,runtime=runtime,config=(summary.get('controller_config') or {}).get('sha256'))) if kind=='ai' else None
    # A random persistent local profile identifies the maker/player, not the nickname.
    if profile_id is None:profile_id=(summary.get('participation') or {}).get('profile_id')
    if profile_id is None:
        from tools.official_ai.participation import local_profile
        profile_id=local_profile(ROOT/'experiments/local-profile.json')['profile_id']
    if not isinstance(profile_id,str) or not 0<len(profile_id)<=128:raise ValueError('invalid local profile identity')
    own=digest(dict(profile_id=profile_id,kind=kind,version=version));foe=digest(dict(builtin='Laika',version=VERSION))
    replay=run/'replay.html';replay=str((replay if replay.exists() else run/'summary.json').resolve())
    rounds=[]
    session=summary.get('session_id') or identity['sha256']
    for result in settled:
        key=digest(dict(version=VERSION,session=session,players=sorted((results['own_id'],results['opponent_id'])),round=result['id']))
        score={'win':1,'loss':0,'draw':.5}[result['result']]
        rounds.append((key,score))
    participant=dict(nickname=nickname,kind=kind,model_id=version,participant_id=own)
    opponent=dict(nickname='Laika',kind='builtin',model_id=VERSION,participant_id=foe)
    imported=board.record_session(participant,opponent,rounds,replay)
    return dict(imported=imported,participant_id=own,model_id=version,source=identity,scope='local observed records; not globally certified')


def export_html(board,destination):
    labels={'human':'真人','ai':'自制 AI','builtin':'官方 AI'};rows=[]
    for index,row in enumerate(board.rankings(),1):
        status='未参赛' if not row['games'] else '暂定' if row['provisional'] else '已累计20局'
        replay=Path(row['latest_replay']) if row.get('latest_replay') else None
        link=f'<a href="{html.escape(replay.as_uri(),quote=True)}">最近回放</a>' if replay and replay.is_absolute() and replay.is_file() else '—'
        rows.append('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in (index,row['nickname'],labels[row['kind']],f'{row["rating"]:.1f}',row['wins'],row['losses'],row['draws'],row['games'],status,(row['model_id'] or '手动参赛')[:12]))+f'<td>{link}</td></tr>')
    body=''.join(rows) or '<tr><td colspan="11">尚无已导入的参赛者。先完成一场对战，再导入记录。</td></tr>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>坦克 AI · 本机同榜</title><style>body{background:#101c29;color:#edf4fb;font:16px/1.6 system-ui,"Microsoft YaHei UI";margin:0}main{max-width:1180px;margin:auto;padding:36px 24px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:#1b2c3e}th,td{padding:12px;text-align:left;border-bottom:1px solid #34506b;white-space:nowrap}p{color:#bbccdc}h1{margin-bottom:6px}</style><main><h1>本机积分榜</h1><p>真人与 AI 在同一张榜 · 休闲 Elo · 前20局为暂定分</p><div class="scroll"><table><thead><tr><th>名次</th><th>昵称</th><th>类型</th><th>Elo</th><th>胜</th><th>负</th><th>平</th><th>局数</th><th>状态</th><th>版本</th></tr></thead><tbody>ROWS</tbody></table></div><p>初始1000分，K=32；仅已结算胜负平计分，重复记录不重复加分。这里展示本机导入记录，尚未连接全球裁判服务。通过昵称识别只是本机便利功能，不代表认证账号。</p></main></html>'''
    page=page.replace('<th>版本</th>','<th>版本</th><th>回放</th>').replace('p{color:#bbccdc}','p{color:#bbccdc}a{color:#a9d9ff}')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(page.replace('ROWS',body),encoding='utf8');return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--database',type=Path,default=ROOT/'experiments/leaderboard.sqlite')
    commands=parser.add_subparsers(dest='command',required=True)
    add=commands.add_parser('import-run');add.add_argument('run',type=Path);add.add_argument('--nickname',required=True);add.add_argument('--profile-id')
    view=commands.add_parser('export');view.add_argument('--out',type=Path,default=ROOT/'reports/optimization-2026-11-22/leaderboard.html')
    args=parser.parse_args();board=LocalLeaderboard(args.database)
    print(json.dumps(import_run(board,args.run,args.nickname,profile_id=args.profile_id),ensure_ascii=False) if args.command=='import-run' else str(export_html(board,args.out)))
