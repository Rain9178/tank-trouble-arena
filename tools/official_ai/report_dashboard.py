"""Local review page for the three variants; never publishes anything."""
from pathlib import Path
import argparse
import html
import json
import os
from tools.official_ai.report_league import summarize


def build(journal):
    journal=Path(journal);base=journal.parent;data=json.loads(journal.read_text(encoding='utf8'));report=summarize(journal)
    names={'neural':'神经混合版','strong':'规则版','contact':'贴身搞怪版'}
    state='验证进行中' if report['status']=='running' else '混合版样本达到验收门槛；其他路线单独验收' if report['overall']=='SAMPLE_SUPPORTED' else '验证已停止，强度未完成验收'
    cards=[]
    for variant in ('neural','strong','contact'):
        r=next((r for r in report['validation'] if r['variant']==variant),None)
        cases=[c for c in data['cases'] if c.get('variant')==variant and c.get('role')=='validation' and c.get('status') in ('complete','partial') and c.get('path')]
        latest=Path(cases[-1]['path']) if cases else None
        def link(file,label):
            if latest and (latest/file).exists():return f'<a href="{html.escape(os.path.relpath(latest/file,base).replace(chr(92),chr(47)))}">{label}</a>'
            return ''
        image=''
        screenshot=next((f for f in ('final.png','recovered-last.png') if latest and (latest/f).exists()),None)
        if screenshot:image=f'<img alt="{names[variant]}官网实机截图" src="{html.escape(os.path.relpath(latest/screenshot,base).replace(chr(92),chr(47)))}">'
        pending='<strong class="pending">等待完整对照</strong><p>当前对局将在结束后计入。</p>' if report['status']=='running' else '<strong class="pending">未完成实测</strong><p>已接入入口，尚无本轮官网验证成绩。</p>'
        score=f'<strong>{r["wins"]}<small>胜</small> {r["losses"]}<small>负</small> {r["draws"]}<small>平</small></strong><p>{r["known_rounds"]} 局有效结算 · 平均得分 {r["score"]:.1%}</p>' if r else pending
        replay=link('replay.html','完整观测回放') or link('recovered-replay.html','中断前采样回放')
        shot=link(screenshot,'实机截图') if screenshot else ''
        cards.append(f'<section><h2>{names[variant]}</h2>{score}{image}<nav>{replay}{shot}</nav></section>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>坦克 AI · 验收报告</title>
<style>*{box-sizing:border-box}body{margin:0;background:#101c29;color:#edf4fb;font:16px/1.6 "Microsoft YaHei UI",system-ui,sans-serif}main{max-width:1180px;margin:auto;padding:42px 28px}h1{font-size:32px;margin:0 0 12px}h2{font-size:21px;margin:0 0 18px}.status{display:inline-block;background:#253d53;color:#a9dcff;padding:7px 14px;border-radius:99px}.intro{max-width:800px;color:#bdcddd}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px;margin:28px 0}section{background:#1b2c3e;border:1px solid #30465c;border-radius:16px;padding:22px}strong{display:block;font-size:34px;letter-spacing:1px}small{font-size:14px;color:#b9cbdb;margin-right:10px}section p{color:#b9cbdb;font-size:14px}img{width:100%;border-radius:8px;background:white;display:block;margin:20px 0}a{color:#b9e4ff;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:10px}nav a,.files a{background:#2e4c65;padding:8px 12px;border-radius:8px;font-size:14px}.files{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}.note{color:#adbfce;font-size:14px}.pending{font-size:23px;color:#a7bbcc}@media(max-width:900px){.grid{grid-template-columns:1fr}main{padding:26px 18px}}</style>
<main><h1>坦克 AI · 验收报告</h1><span class="status">STATUS</span><p class="intro">同一入口内选择神经混合版、规则版和贴身搞怪版。这里展示固定权重后的官网 Laika 对战，候选选择与训练成绩另行保留。</p><div class="grid">CARDS</div>
<p class="note">胜计 1 分、平计半分、负计 0 分。未知结算、开场半局与未完成局不计入胜率。以上是各版本分别对战 Laika 的对照，尚不是三方同场或双方直接赛。</p>
<div class="files"><a href="FINAL_HANDOFF.md">最终交付说明</a><a href="LIVE_RESULTS.md">全部分组结果</a><a href="VALIDATION.json">逐局统计与方法</a><a href="TRAINING_INDEX.json">训练与权重索引</a></div>
<p class="note">HTML 回放按实际观测重绘，可以拖动和变速；不是官网裁判重新执行。实机截图来自官网画布。重新双击桌面原快捷方式即可打开当前版本。</p></main></html>'''
    page=page.replace('STATUS',html.escape(state)).replace('CARDS',''.join(cards))
    (base/'index.html').write_text(page,encoding='utf8');return base/'index.html'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('journal',type=Path);a=p.parse_args();print(build(a.journal))
