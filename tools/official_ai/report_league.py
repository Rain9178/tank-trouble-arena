"""Report frozen official cohorts without mixing development into validation."""
from pathlib import Path
import argparse
import json
import math
from statistics import median


def wilson(wins,n):
    if not n:return [0.,1.]
    z=1.95996398454;p=wins/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,c-r),min(1,c+r)]


def strength_flags(candidate,rule):
    gap=interval=None
    if candidate and rule and candidate['known_rounds'] and rule['known_rounds']:
        gap=candidate['score']-rule['score']
        radius=1.96*math.sqrt(candidate['score_variance']/candidate['known_rounds']+rule['score_variance']/rule['known_rounds'])
        interval=[gap-radius,gap+radius]
    advantage=bool(candidate and candidate['known_rounds']>=40 and candidate['decisive_rounds']>=20 and candidate['decisive_wilson_95'][0]>.5)
    parity=bool(candidate and rule and min(candidate['known_rounds'],rule['known_rounds'])>=40 and gap>=0 and interval[0]>-.10)
    return advantage,parity,gap,interval


def summarize(journal):
    data=json.loads(Path(journal).read_text(encoding='utf8'));groups={};development=[]
    for case in data['cases']:
        if case.get('role')=='development':development.append(case);continue
        if case.get('role')!='validation' or case.get('identity_verified') is False or case.get('status') not in ('complete','partial') or 'results' not in case:continue
        key=(case['variant'],case.get('candidate_id')) if case.get('candidate_id') else (case['variant'],case.get('model'),case.get('controller_config'))
        r=groups.setdefault(key,dict(variant=case['variant'],model=case.get('model'),controller_config=case.get('controller_config'),candidate_id=case.get('candidate_id'),sessions=[],wins=0,losses=0,draws=0,unknown=0,opening_partial=0,unfinished=0,_rounds=[],_seconds=0.,_missing_windows=0))
        r['sessions'].append(dict(id=case['id'],path=case.get('path'),status=case['status']))
        for k in ('wins','losses','draws','unknown','opening_partial','unfinished'):r[k]+=case['results'].get(k,0)
        r['_rounds'].extend(case['results'].get('rounds',[]))
        seconds=case.get('actual_seconds',case.get('elapsed'))
        if type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0:r['_seconds']+=seconds
        else:r['_missing_windows']+=1
    for r in groups.values():
        n=r['wins']+r['losses']+r['draws'];r['known_rounds']=n;r['win_fraction']=r['wins']/n if n else None
        mean=(r['wins']+.5*r['draws'])/n if n else 0
        variance=(r['wins']*(1-mean)**2+r['draws']*(.5-mean)**2+r['losses']*mean**2)/max(1,n-1)
        decisive=r['wins']+r['losses']
        r.update(score=mean,score_variance=variance,win_wilson_95=wilson(r['wins'],n),decisive_rounds=decisive,
                 decisive_win_fraction=r['wins']/decisive if decisive else None,decisive_wilson_95=wilson(r['wins'],decisive))
        rounds=[q for q in r.pop('_rounds') if q.get('result') in ('win','loss','draw')]
        measured=[q for q in rounds if type(q.get('combat_seconds')) in (int,float) and math.isfinite(q['combat_seconds']) and q['combat_seconds']>=0]
        times=[q['combat_seconds'] for q in measured if q['result']=='win']
        r['timing']=dict(measured_rounds=len(measured),measured_wins=len(times),median_win_combat_seconds=median(times) if times else None,
                         mean_win_combat_seconds=sum(times)/len(times) if times else None,long_combat_fraction=sum(q['combat_seconds']>30 for q in measured)/len(measured) if measured else None)
        r['special_presence']={name:{field:sum(q['result']==result and q.get('special_present') is flag for q in rounds) for field,result in (('wins','win'),('losses','loss'),('draws','draw'))} for name,flag in (('present',True),('absent',False))}
        r['special_presence']['unclassified_known_rounds']=n-sum(sum(counts.values()) for counts in r['special_presence'].values())
        seconds=r.pop('_seconds');missing=r.pop('_missing_windows');minutes=seconds/60 if not missing and seconds>0 else None
        r['tempo']=dict(window_seconds=seconds if minutes else None,wins_per_window_minute=r['wins']/minutes if minutes else None,
                        known_rounds_per_window_minute=n/minutes if minutes else None,definition='Observed evaluation window includes countdown and settlement waits; unfinished stalls consume window time; descriptive only, never selection or acceptance criterion.')
    selected=data.get('selected') or {}
    neural=next((row for row in groups.values() if row['variant']=='neural' and (row['candidate_id']==selected['candidate_id'] if selected.get('candidate_id') else (row['model'],row['controller_config'])==(selected.get('model'),selected.get('controller_config')))),None)
    rule=next((row for row in groups.values() if row['variant']=='strong' and row['model'] is None and row['controller_config'] is None),None)
    advantage,parity,gap,gap_ci=strength_flags(neural,rule)
    pure_rows=[row for row in groups.values() if row['variant']=='pure'];pure=pure_rows[0] if len(pure_rows)==1 else None
    pure_advantage,pure_parity,pure_gap,pure_ci=strength_flags(pure,rule)
    hybrid_ok=advantage and parity and data.get('status')=='complete';pure_ok=pure_advantage and pure_parity and data.get('status')=='complete'
    case_rows=[dict(id=case['id'],variant=case['variant'],status=case['status'],identity_verified=case.get('identity_verified'),elapsed=case.get('actual_seconds',case.get('elapsed')),results={key:case.get('results',{}).get(key) for key in ('wins','losses','draws','unfinished')},activity=case.get('analysis',{})) for case in data['cases'] if case.get('role')=='validation']
    return dict(status=data.get('status'),selected=data.get('selected'),selected_validation=neural,development=development,validation=list(groups.values()),validation_cases=case_rows,
                laika_advantage_supported=advantage,rule_parity_supported=parity,rule_score_gap=gap,rule_gap_95=gap_ci,
                hybrid_acceptance_supported=hybrid_ok,pure_acceptance_supported=pure_ok,all_neural_routes_supported=hybrid_ok and pure_ok,
                pure_validation=pure,pure_laika_advantage_supported=pure_advantage,pure_rule_parity_supported=pure_parity,pure_rule_score_gap=pure_gap,pure_rule_gap_95=pure_ci,
                acceptance_scope='overall and legacy advantage/parity fields describe the selected hybrid only; pure route reported separately; no community-upgrade claim',
                overall='SAMPLE_SUPPORTED' if advantage and parity and data.get('status')=='complete' else 'IN_PROGRESS' if data.get('status')=='running' else 'PARTIAL',
                methods=dict(laika='Wilson 95% lower bound of wins/(wins+losses) > 0.5; >=40 known rounds and >=20 decisive rounds; draws always reported separately, never relabeled wins; criterion fixed before independent validation',
                             parity='round score win1/draw0.5/loss0; observed neural score >= rule score and normal-approximation gap lower bound > -0.10, >=40 each; independent rounds assumed; session clustering not modeled; shared-Laika comparison, not a direct head-to-head win rate'),
                excluded='development cohorts, unknown settlements, opening partial and unfinished rounds do not enter validation win denominators')


def write_report(journal):
    journal=Path(journal);report=summarize(journal)
    destination=journal.parent/(journal.stem+'-report');destination.mkdir(parents=True,exist_ok=True)
    serialized=json.dumps(report,ensure_ascii=False,indent=2)
    (destination/'VALIDATION.json').write_text(serialized,encoding='utf8')
    lines=['# 官网分组实测','',f'当前状态：{report["overall"]}。候选选择与最终验证分开。','',
           '| 验证版本 | 模型 | 胜 | 负 | 平 | 有效完成局 | 平均得分 | 取胜中位秒 | 取胜平均秒 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['validation']:
        model=(Path(r['model']).stem if r['model'] else '规则')+(' / '+Path(r['controller_config']).stem if r['controller_config'] else '')
        timing=r['timing'];seconds=lambda key:'-' if timing[key] is None else f'{timing[key]:.2f}'
        lines.append(f'| {r["variant"]} | {model} | {r["wins"]} | {r["losses"]} | {r["draws"]} | {r["known_rounds"]} | {r["score"]:.1%} | {seconds("median_win_combat_seconds")} | {seconds("mean_win_combat_seconds")} |')
    lines+=['','| 验证版本 | 出现道具：胜/负/平 | 未观察到道具：胜/负/平 | 无法分类局数 |','|---|---|---|---:|']
    for r in report['validation']:
        special=r['special_presence'];score=lambda key:'/'.join(str(special[key][field]) for field in ('wins','losses','draws'))
        lines.append(f'| {r["variant"]} | {score("present")} | {score("absent")} | {special["unclassified_known_rounds"]} |')
    lines+=['','| 验证版本 | 未知结算 | 开场半局 | 未完成尾局 |','|---|---:|---:|---:|']
    for r in report['validation']:lines.append(f'| {r["variant"]} | {r["unknown"]} | {r["opening_partial"]} | {r["unfinished"]} |')
    lines+=['','| 验证版本 | 对战窗口分钟 | 每分钟胜局 | 每分钟有效结算 |','|---|---:|---:|---:|']
    for r in report['validation']:
        t=r['tempo'];value=lambda key:'-' if t[key] is None else f'{t[key]:.2f}'
        minutes='-' if t['window_seconds'] is None else f'{t["window_seconds"]/60:.2f}'
        lines.append(f'| {r["variant"]} | {minutes} | {value("wins_per_window_minute")} | {value("known_rounds_per_window_minute")} |')
    lines+=['','| 固定场次 | 胜/负/平 | 静止观测比例 | 有效开火帧 | 状态 |','|---|---|---:|---:|---|']
    for c in report['validation_cases']:
        score='/'.join('-' if c['results'][key] is None else str(c['results'][key]) for key in ('wins','losses','draws'))
        stationary=c['activity'].get('stationary_fraction');stationary='-' if stationary is None else f'{stationary:.1%}'
        lines.append(f'| {c["id"]} | {score} | {stationary} | {c["activity"].get("actual_fire_frames","-")} | {c["status"]} |')
    lines+=['','胜计1分、平计半分、负计0分。未知、开场半局与未完成局单列，原始记录保留。','',
            '取胜时间从观察到开局至首次淘汰，不含倒计时与结算等待；仅汇总有完整时间的已结算胜局，未完成的长僵持不进入该时间均值。对手自伤不归为我方命中。道具分类表示该回合曾观察到特殊武器、升级或不支持对象，不等于双方一定使用了道具。','',
            '每分钟胜局使用整个固定对战窗口作分母，包含倒计时、结算等待及未完成僵持；只是本轮描述统计，不用于重新选择模型或修改验收门槛。静止比例按观测帧计算，并非精确连续时长。不同组地图不相同，不能据此单独归因网络或某项规则。','',
            f'神经混合版：Laika 优势门槛 {report["laika_advantage_supported"]}；与规则版接近的门槛 {report["rule_parity_supported"]}；完整验收 {report["hybrid_acceptance_supported"]}。',
            f'纯神经版：Laika 优势门槛 {report["pure_laika_advantage_supported"]}；与规则版接近的门槛 {report["pure_rule_parity_supported"]}；完整验收 {report["pure_acceptance_supported"]}。混合版通过不代表纯神经版通过。统计仅支持当前固定条件和样本，未测试社区加强版。',
            '', '## 候选选择阶段（不混入验证）','','| 场次 | 模型 | 胜 | 负 | 平 | 状态 |','|---|---|---:|---:|---:|---|']
    for c in report['development']:
        r=c.get('results',{});lines.append(f'| {c["id"]} | {Path(c["model"]).stem if c.get("model") else "规则"} | {r.get("wins",0)} | {r.get("losses",0)} | {r.get("draws",0)} | {c["status"]} |')
    lines+=['',f'完整计算方法、排除项和逐局结算在 VALIDATION.json、{journal.name} 与各会话目录中。']
    content='\n'.join(lines)+'\n';(destination/'LIVE_RESULTS.md').write_text(content,encoding='utf8')
    if journal.stem=='final-v1':
        (journal.parent/'VALIDATION.json').write_text(serialized,encoding='utf8');(journal.parent/'LIVE_RESULTS.md').write_text(content,encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('journal',type=Path);a=p.parse_args();r=write_report(a.journal)
    print(json.dumps({k:v for k,v in r.items() if k not in ('development','validation','methods')},ensure_ascii=False))
