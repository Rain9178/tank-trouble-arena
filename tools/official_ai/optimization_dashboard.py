"""Generate the current four-variant local review page without publishing it."""
from pathlib import Path
import argparse
import html
import json
import os
from statistics import median as sample_median
from tools.bundle_distribution import verify_combination

ROOT=Path(__file__).resolve().parents[2]


def build(base):
    base=Path(base);development=[]
    paths=[*sorted(base.glob('development-v*.json')),*sorted(base.glob('post-core-v*.json')),*sorted(base.glob('adaptive-development-v*.json')),*sorted(base.glob('confirmation-development-v*.json')),*sorted(base.glob('active-student-pilot-v*.json'))]
    paths.extend(sorted(base.glob('current-pure-baseline-v*.json')))
    for path in paths:development.extend(json.loads(path.read_text(encoding='utf8')).get('cases',[]))
    development.sort(key=lambda case:case.get('started',''))
    final=base/'final-combined.json' if (base/'final-combined.json').exists() else base/'final-v1.json'
    data=json.loads(final.read_text(encoding='utf8')) if final.exists() else {'status':'development','cases':development}
    if final.stem=='final-combined':verify_combination(ROOT if base==ROOT/'reports/optimization-2026-11-22' else base.parents[1],data)
    lines=['# 开发试测总表','','这些场次用于选择候选，不计入之后的独立最终验证。全部已开始的开发组保留，失败或部分结果也显示。','',
           '| 场次 | 版本 | 胜/负/平 | 中位取胜秒 | 平均取胜秒 | 实际射击帧 | 网络额外射击帧 | 状态 |','|---|---|---|---:|---:|---:|---:|---|']
    for case in development:
        result=case.get('results',{});timing=result.get('timing',{});activity=case.get('analysis',{})
        value=lambda key: '-' if timing.get(key) is None else f'{timing[key]:.2f}'
        lines.append(f'| {case["id"]} | {case["variant"]} | {result.get("wins","-")}/{result.get("losses","-")}/{result.get("draws","-")} | {value("median_win_combat_seconds")} | {value("mean_win_combat_seconds")} | {activity.get("actual_fire_frames","-")} | {activity.get("network_pressure_shots","-")} | {case["status"]} |')
    (base/'DEVELOPMENT_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    labels={'neural':('神经网络混合版','网络建议＋物理预测'),'pure':('纯神经网络版','网络独立决定动作'),'strong':('规则混合版','保留的规则基线'),'contact':('错位贴身版','卡位确认后才开炮')}
    def relative(path):return html.escape(os.path.relpath(path,base).replace('\\','/'))
    cards=[]
    for variant,(name,note) in labels.items():
        cases=[c for c in data.get('cases',[]) if c.get('variant')==variant and c.get('status') in ('complete','partial') and c.get('identity_verified') is not False and c.get('results')]
        if final.exists():
            cases=[c for c in cases if c.get('role')=='validation']
            selected=(data.get('selected') or {}).get('candidate_id')
            if variant=='neural' and selected:cases=[c for c in cases if c.get('candidate_id')==selected]
        case=cases[-1] if cases else None
        if case:
            r=case['results'];stage='最终验证' if case.get('role')=='validation' else '开发试测 · 最近一组'
            if final.exists():
                r={key:sum(c['results'].get(key,0) for c in cases) for key in ('wins','losses','draws')}
                times=[row['combat_seconds'] for c in cases for row in c['results'].get('rounds',[]) if row.get('result')=='win' and isinstance(row.get('combat_seconds'),(int,float)) and row['combat_seconds']>=0]
                r['timing']=dict(median_win_combat_seconds=sample_median(times) if times else None,mean_win_combat_seconds=sum(times)/len(times) if times else None)
                stage=f'独立最终验证累计 · {len(cases)} 组'
            score=f'{r["wins"]} 胜　{r["losses"]} 负　{r["draws"]} 平'
            median=r.get('timing',{}).get('median_win_combat_seconds');timing=f'取胜时间中位数 {median:.1f} 秒' if median is not None else '取胜时间样本不足'
            mean=r.get('timing',{}).get('mean_win_combat_seconds')
            if mean is not None:timing+=f' · 平均 {mean:.1f} 秒'
            path=ROOT/Path(case['path']);shot=next((path/n for n in ('combat.png','final.png','recovered-last.png','latest.png') if (path/n).exists()),None)
            picture=f'<img alt="官网保存画面" src="{relative(shot)}">' if shot else ''
            replay=path/'replay.html';link=f'<a href="{relative(replay)}">观测回放</a>' if replay.exists() else ''
            detail=f'<p>{html.escape(stage)} · {html.escape(case["id"])}</p><strong>{score}</strong><p>{timing}</p>{picture}<nav>{link}<a href="{relative(path/"summary.json")}">本场记录</a></nav>'
        else:detail='<p>等待官网实测</p><strong class="pending">尚无本轮成绩</strong><p>训练成绩不会计入官网胜率。</p>'
        cards.append(f'<section><h2>{name}</h2><p>{note}</p>{detail}</section>')
    training=base/'corrected-training-journal.json';stages=[]
    if training.exists():
        for job in json.loads(training.read_text(encoding='utf8')).get('jobs',[]):
            result=job.get('result',{});steps=result.get('steps') if result else None
            stages.append(f'<li>{html.escape(job["name"])}：{html.escape(job["status"])}'+(f' · {steps:,} 步' if steps is not None else '')+'</li>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>坦克AI · 本轮进展</title><style>*{box-sizing:border-box}body{margin:0;background:#101c29;color:#edf4fb;font:16px/1.6 "Microsoft YaHei UI",system-ui}main{max-width:1180px;margin:auto;padding:36px 28px}h1{margin:0;font-size:32px}h2{font-size:22px;margin:0}p,li{color:#b8ccdc}strong{font-size:27px}.pending{font-size:23px;color:#a9bdcd}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin:26px 0}section{background:#1b2c3e;border:1px solid #334b61;border-radius:16px;padding:22px}img{width:100%;border-radius:8px;margin:12px 0}nav{display:flex;flex-wrap:wrap;gap:12px}a{color:#b9e4ff;text-decoration:none;background:#2d4b64;padding:8px 13px;border-radius:7px}.badge{display:inline-block;background:#29475e;padding:6px 14px;border-radius:20px;margin:14px 0}.foot{font-size:14px}@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:24px 16px}}</style><main><h1>坦克 AI · 本轮进展</h1><span class="badge">训练与对照进行中 · 强度尚未验收</span><p>本轮截止：2026年11月22日 22:00（香港时间）。开发试测与最终验证分开记录；各版本分别对战官网Laika。</p><div class="grid">CARDS</div><h2>校准后的训练阶段</h2><ul>STAGES</ul><p class="foot">模拟环境的训练步数不代表击败Laika。取胜时间从开局观测到首次淘汰，不含倒计时和结算等待；不把对手自伤归为我方命中。</p><nav><a href="PROGRESS.md">进展说明</a><a href="CORE_REVIEW.md">校准与复审</a><a href="leaderboard.html">本机同榜原型</a><a href="../neural-ai-2026-11-21/index.html">前轮报告</a></nav><p class="foot">原桌面快捷方式保留；默认仍是规则版。新候选通过实测前不会自动提升为默认。截图来自保存的官网画布，HTML回放为采样观测重绘。</p></main></html>'''
    page=page.replace('<a href="PROGRESS.md">','<a href="DEVELOPMENT_RESULTS.md">全部开发试测</a><a href="PROGRESS.md">')
    if final.exists():
        page=page.replace('<a href="DEVELOPMENT_RESULTS.md">','<a href="LIVE_RESULTS.md">独立验证结果</a><a href="DEVELOPMENT_RESULTS.md">')
        badge='独立对照进行中 · 强度尚未验收' if data.get('status')=='running' else '独立对照已结束 · 查看验收结果'
        supplement=base/'supplement-v1.json'
        if final.stem!='final-combined' and ((base/'supplement-binding.json').exists() or supplement.exists()):
            extra=json.loads(supplement.read_text(encoding='utf8')) if supplement.exists() else {}
            if extra.get('status')=='running' or not extra.get('postprocessing_finished_at'):badge='原组部分完成 · 补充对照进行中'
        page=page.replace('训练与对照进行中 · 强度尚未验收',badge)
        if final.stem=='final-combined':
            page=page.replace('href="LIVE_RESULTS.md"','href="final-combined-report/LIVE_RESULTS.md"')
            page=page.replace('<div class="grid">','<p>原固定对照因内存中断而部分完成。以下合并相同冻结AI的原组与补充组；原始中断状态和每组记录全部保留，不视为整个原排程完整完成。</p><div class="grid">')
            page=page.replace('<a href="final-combined-report/LIVE_RESULTS.md">','<a href="RESOURCE_RECOVERY.md">内存中断与补充</a><a href="final-combined-report/LIVE_RESULTS.md">')
    path=base/'index.html';temporary=base/'index.html.part';temporary.write_text(page.replace('CARDS',''.join(cards)).replace('STAGES',''.join(stages)),encoding='utf8');temporary.replace(path);return path


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('base',type=Path);args=parser.parse_args();print(build(args.base))
