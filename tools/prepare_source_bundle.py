"""Allowlisted local source review archive; never uploads or initializes Git."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.stream_records import file_identity
from tools.bundle_distribution import distribution,final_results,local_path,number


START='''# 坦克AI 本地源码审阅稿

这是独立实验工具，不是坦克动荡官方产品。官网游戏从 https://tanktrouble.com/game 在线加载；包内仅含本工程代码和模型。所有强度以实测报告为准，不能把模拟训练分数当作Laika战绩。本轮纯神经和贴身候选尚未验收，默认保留规则版。

本机验证环境：Windows、Chrome、Python3.14；NumPy2.5.5、Playwright1.65.2、OpenCV headless5.1.0.95、greenlet3.5.6。启动器提供Edge回退，尚未单独验收；批量官网评估器当前使用Chrome。先创建本项目虚拟环境，再按 tools/official_ai/requirements-lock.txt 安装依赖；完成后双击 Start AI.cmd。准备包尚未在干净新电脑上完成安装验收。

启动器可选择规则、神经混合、纯神经、贴身、本地自制AI和玩家手动模式。昵称留空不计榜；保存昵称下次重开生效，“新玩家”建立独立本机身份。真人和AI版本同榜。此榜仅本机记录，不是全球认证成绩。

自制模型无需上传，通过JSONL本地接口运行，说明见 interop/local-agent-v1.md。积分机制见 interop/local-leaderboard-v1.md。所有本地代理以当前用户权限运行，不提供执行隔离。

无窗口对练、PPO 短跑、固定地图换边复评见 [训练说明](interop/league-training.md)。包内可生成本地合成教师数据。

如果包内附有 EXPERIMENT_MODELS.json，里面列出可单独加载的实验模型与配置。默认桌面入口继续使用规则版。加载实验配置示例见 [训练说明](interop/league-training.md)。

如果包内附有 RECENT_EXPERIMENTS.json，可查看最近的独立地图对照和官网 Local 短测。文件只保留局数和时间统计。

官网图片、游戏资源、浏览器程序、用户资料、原始录像和数据库不在包内。旧vision模式需要另行在本地标定图片；默认结构化路线不需要该图片。推理不需要PyTorch；训练脚本使用本机已有PyTorch（2.14.0.dev20260704+cu126），开发版未在其他电脑做安装验收。不要把许可证未定的本地审阅稿当作已经完成的开源发行。
'''
ENTRY='''@echo off
cd /d "%~dp0"
if exist ".venv\\Scripts\\pythonw.exe" (
  start "" ".venv\\Scripts\\pythonw.exe" -B "tools\\official_ai\\launcher.py"
  exit /b
)
py -3.14 -B "tools\\official_ai\\launcher.py"
if errorlevel1 pause
'''.replace('errorlevel1','errorlevel 1')


def review_results(root):
    result=final_results(root)
    cells=[];labels={'neural':'神经混合','pure':'纯神经','strong':'规则基线','contact':'贴身实验'}
    for row in result['validation']:
        time_text=lambda key:'-' if row['timing'][key] is None else f'{row["timing"][key]:.2f}'
        tempo=row['tempo']['wins_per_window_minute'];tempo='-' if tempo is None else f'{tempo:.2f}'
        values=[labels.get(row['variant'],row['variant']),row['controller_config'] or '默认',row['wins'],row['losses'],row['draws'],time_text('median_win_combat_seconds'),time_text('mean_win_combat_seconds'),tempo]
        cells.append('<tr>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in values)+'</tr>')
    text=lambda accepted:'结果待定' if accepted is None else '达到本轮样本门槛' if accepted else '尚未达到本轮门槛'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>坦克AI · 审阅包成绩</title><style>body{max-width:900px;margin:40px auto;padding:0 20px;font:17px/1.8 system-ui}td,th{padding:8px 14px;border-bottom:1px solid #aaa}table{border-collapse:collapse}</style><h1>本轮固定版本对照汇总</h1>'
    state='最终结果待定' if result['status']=='pending' else '独立对照已完成' if result['status']=='complete' else '独立对照部分完成'
    page+=f'<p>{state}。混合版：{text(result["hybrid_acceptance_supported"])}；纯神经版：{text(result["pure_acceptance_supported"])}。</p>'
    page+='<div style="overflow:auto"><table><tr><th>版本</th><th>配置</th><th>胜</th><th>负</th><th>平</th><th>取胜中位秒</th><th>取胜平均秒</th><th>每分钟胜局</th></tr>'+''.join(cells)+'</table></div><p>各版本分别对战官网本地Laika，开发试测没有混入。只对当前版本与样本负责；没有验证社区加强版。没有结果时表示尚未完成独立对照。未知、开场半局与未完成尾局不计入胜率。</p><p>这是本地源码审阅包。原始录像、官网图片与私人资料未附，不是全球认证成绩。取胜时间仅统计有完整时间的已结算胜局，未完成的僵持不进入均值；每分钟胜局则使用包含倒计时和未完成僵持的整个对战窗口。不把对手自伤认作我方命中。完整本机报告留在原工程。</p></html>'
    return {'RESULTS.json':json.dumps(result,ensure_ascii=False,indent=2),'reports/optimization-2026-11-22/index.html':page}


def selected_files(root):
    root=Path(root).resolve();paths=[]
    for folder,suffixes in (('src',{'.py'}),('tools/official_ai',{'.py','.js'}),('tools/agents',{'.py'}),('models/neural',{'.npz','.md'}),('tests',{'.py'})):
        base=root/folder
        if base.exists():paths.extend(p for p in base.rglob('*') if p.is_file() and p.suffix in suffixes)
    paths.extend(root/'interop'/name for name in ('local-agent-v1.md','local-leaderboard-v1.md','source-bundle.md','league-training.md') if (root/'interop'/name).is_file())
    dependency=root/'tools/official_ai/requirements-lock.txt'
    if dependency.is_file():paths.append(dependency)
    names=('train_strong.py','train_neural.py','train_league_neural.py','distill_neural.py','distill_objectives.py','neural_dataset.py','evaluate_neural_sim.py','evaluate_league_neural.py','compare_league_candidates.py','generate_headless_teacher.py','fighting_idle.py','resource_budget.py','stream_records.py','leaderboard.py','leaderboard_server.py','prepare_source_bundle.py','bundle_distribution.py','combine_validation.py')
    paths.extend(root/'tools'/name for name in names if (root/'tools'/name).is_file())
    fixture=root/'tests/fixtures/strong-navigation-wait.json'
    if fixture.is_file():paths.append(fixture)
    for p in sorted(set(paths)):
        if '__pycache__' in p.parts or p.is_symlink():continue
        if not p.resolve().is_relative_to(root):raise ValueError('source path escapes the selected project')
        yield p


def trial_assets(root, rows, maze_route, defaults):
    from src.neural.joint import ARCHITECTURE
    from src.neural.league_inputs import required_route
    from src.neural.loading import load_actor
    from src.neural.maze_route import MazeRouteNetwork

    route_path=local_path(root,maze_route) if maze_route else None
    route_identity=file_identity(route_path) if route_path else None
    assets=[];generated={};models=[]
    for role,value in rows:
        path=local_path(root,value)
        if role not in ('neural','pure') or path.suffix!='.npz':raise ValueError('invalid experimental model')
        identity=file_identity(path);meta=load_actor(path).metadata
        route=required_route(meta,route_identity)
        mode=meta['feature_mode']
        if mode!=('navigation' if role=='neural' else 'direct-opponent'):
            raise ValueError('experimental model is incompatible with its controller')
        if route and (role!='pure' or meta.get('architecture')!=ARCHITECTURE):
            raise ValueError('learned maze requires the joint-action pure controller')
        stem=f'experimental-{role}-{identity["sha256"][:12]}'
        model=f'models/neural/{stem}.npz';config=f'configs/experiments/{stem}.json'
        override={'pure_model':model} if role=='pure' else dict(defaults,model=model)
        if route:
            MazeRouteNetwork(route_path)
            name=f'models/neural/experimental-route-{route[:12]}.npz'
            assets.append((route_path,name))
            override['maze_route_model']=name
        generated[config]=json.dumps(override,indent=2)
        assets.append((path,model))
        models.append(dict(variant=role,model=model,controller_config=config,model_identity=identity,
                           route_model_sha256=route,feature_mode=mode,action_mode=meta.get('action_mode')))
    if models:
        generated['EXPERIMENT_MODELS.json']=json.dumps(dict(models=models,scope='Optional experiments; no new official strength claim.'),indent=2)
    return assets,generated


def project_campaign_results(root,journals):
    official=[];heldout=[]
    for value in journals:
        path=local_path(root,value)
        if not path.is_file():continue
        data=json.loads(path.read_text(encoding='utf8'))
        for job in data['jobs'].values():
            key=job['id']
            if job['status']!='complete' or not all(c.isascii() and (c.isalnum() or c in '-_') for c in key):
                continue
            evidence=job.get('evidence') or {}
            summary=evidence.get('summary') or {}
            if job['kind']=='official' and evidence.get('stop_reason')=='fixed_window_complete':
                duration=number(evidence['elapsed'])
                score={name:number(summary[name]) for name in ('wins','losses','draws')}
                median=number(summary.get('timing',{}).get('median_win_combat_seconds'),allow_none=True)
                official.append(dict(case=key,**score,elapsed_seconds=duration,median_win_combat_seconds=median,
                                     wins_per_window_minute=60*score['wins']/duration if duration>0 else None))
            elif job['kind']=='evaluate' and 'heldout' in key:
                rows=[]
                for idx,scores in enumerate(summary.values(),1):
                    score={name:number(scores[name]) for name in ('wins','losses','draws','censored')}
                    rows.append(dict(opponent_slot=idx,**score,
                                     wins_per_sim_minute=number(scores.get('wins_per_sim_minute'),allow_none=True)))
                heldout.append(dict(case=key,matchups=rows))
    return dict(official_local=official,headless_heldout=heldout,
                context={'headless_heldout':'Paired approximate standard-shell maps.',
                         'official_local':'Short official local sessions with independent random maps.',
                         'public_confirmation':'Neither cohort is a ranked competition or a stable-strength claim.'})


def create(root,destination,*,experimental_models=(),maze_route=None,campaign_results=()):
    root=Path(root).resolve();destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True);temporary=destination.with_suffix(destination.suffix+'.part')
    if temporary.exists():raise FileExistsError(temporary)
    assets,configs=distribution(root)
    if experimental_models:
        extra_models,extra_configs=trial_assets(root,experimental_models,maze_route,json.loads(configs['configs/neural-ai.json']))
        assets.extend(extra_models);configs.update(extra_configs)
    if campaign_results:
        configs['RECENT_EXPERIMENTS.json']=json.dumps(project_campaign_results(root,campaign_results),indent=2)
    entries={}
    for path,name in [*((path,path.relative_to(root).as_posix()) for path in selected_files(root)),*assets]:
        if name in entries:
            if file_identity(entries[name])!=file_identity(path):raise ValueError('conflicting archive member identity')
        else:entries[name]=path
    manifest={};count=0
    try:
        with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for name,path in entries.items():
                identity=file_identity(path);archive.write(path,name)
                if file_identity(path)['sha256']!=identity['sha256']:raise ValueError(f'source changed during packaging: {name}')
                manifest[name]=dict(sha256=identity['sha256'],bytes=identity['bytes']);count+=1
            for name,value in {'README.md':START,'START_HERE.md':START,'Start AI.cmd':ENTRY,**configs,'LICENSE_STATUS.md':'Local review draft. No public license chosen or granted by this file. Confirm the project owner license before publication.\n',
                               '.gitignore':'__pycache__/\n.venv/\nexperiments/\nreports/*\n!reports/optimization-2026-11-22/\nreports/optimization-2026-11-22/*\n!reports/optimization-2026-11-22/index.html\ntools/browser_runtime/\ntools/playwright-media/\n*.sqlite\n*.part\n',**review_results(root)}.items():
                raw=value.encode('utf8');archive.writestr(name,raw);manifest[name]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw));count+=1
            archive.writestr('MANIFEST.json',json.dumps(dict(scope='local review only; not published',files=manifest),indent=2));count+=1
        with zipfile.ZipFile(temporary) as archive:
            for name,expected in manifest.items():
                digest=hashlib.sha256()
                with archive.open(name) as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
                if digest.hexdigest()!=expected['sha256']:raise ValueError('archive integrity mismatch')
        temporary.replace(destination)
    except Exception:
        # Leave an interrupted .part for inspection; never publish a partial archive.
        raise
    return dict(archive=file_identity(destination),files=count,scope='local review only, no Git or publication')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--include-model',nargs=2,action='append',default=[],metavar=('VARIANT','CHECKPOINT'))
    parser.add_argument('--maze-route',type=Path)
    parser.add_argument('--campaign-results',type=Path,action='append',default=[])
    args=parser.parse_args()
    print(json.dumps(create(ROOT,args.out,experimental_models=args.include_model,maze_route=args.maze_route,
                            campaign_results=args.campaign_results),indent=2))
