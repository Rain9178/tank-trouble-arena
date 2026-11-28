"""Self-contained replay of observed states, not an official deterministic replay."""
from pathlib import Path
import argparse
import json
import sys
from itertools import chain
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.stream_records import iter_records


def export(source,destination,sample_interval=.2,budget=None):
    if budget:budget.check()
    records=(r for r in iter_records(source) if r.get('snapshot'))
    first=next(records,None)
    if first is None:raise ValueError('no observed states')
    template='''<!doctype html><meta charset="utf-8"><title>坦克 AI · 官网观测回放</title>
<style>body{margin:0;background:#12202d;color:#e8f3fb;font:16px system-ui;padding:24px}main{max-width:1000px;margin:auto}h1{font-size:24px}canvas{background:#faf9f3;width:100%;border-radius:12px}button{padding:10px 20px;border:0;border-radius:8px;cursor:pointer}input{width:65%}p{color:#c5d5e3}#info{font-variant-numeric:tabular-nums}</style>
<main><h1>坦克 AI · 官网观测回放</h1><p>蓝色：我方　灰色：Laika。由实际读取的状态绘制；有采样间隔，不是官方可重新裁决的回放。</p>
<canvas id="view" width="1000" height="640"></canvas><p><button id="play">播放</button> <input id="seek" type="range" min="0" step="1"> <select id="speed"><option value="1">1 倍</option><option value=".5">0.5 倍</option><option value="2">2 倍</option></select></p><p id="info"></p></main>
<script>const rows=DATA;
let walls;
for(const {snapshot} of rows){
    if(snapshot.walls===0) snapshot.walls=walls;
    else walls=snapshot.walls;
}
const ownId=rows.find(r=>r.snapshot.own_id)?.snapshot.own_id;
let index=0,playing=false,last=0,clock=0,animation=0;
const c=document.getElementById('view'),x=c.getContext('2d'),seek=document.getElementById('seek'),button=document.getElementById('play');
seek.max=rows.length-1;
function draw(){let r=rows[index],s=r.snapshot; x.fillStyle='#faf9f3';x.fillRect(0,0,c.width,c.height);let points=s.walls.flat(),maxx=Math.max(40,...points.map(p=>p[0])),maxy=Math.max(30,...points.map(p=>p[1]));let k=Math.min(930/maxx,540/maxy),ox=(1000-maxx*k)/2,oy=35; x.save();x.translate(ox,oy);x.scale(k,k);x.fillStyle='#6b7379';for(let p of s.walls){x.beginPath();p.forEach((v,i)=>i?x.lineTo(...v):x.moveTo(...v));x.closePath();x.fill();}for(let t of s.tanks){x.save();x.translate(t.x,t.y);x.rotate(t.angle);x.fillStyle=t.id===s.own_id?'#007fa3':'#41474e';for(let p of (t.shapes||[[[-1.5,-2],[1.5,-2],[1.5,2],[-1.5,2]],[[-.35,-2.7],[.35,-2.7],[.35,-1.3],[-.35,-1.3]]])){x.beginPath();p.forEach((v,i)=>i?x.lineTo(...v):x.moveTo(...v));x.closePath();x.fill();}x.restore();}x.fillStyle='#111';for(let b of s.projectiles){x.beginPath();x.arc(b.x,b.y,Math.max(.15,b.radius),0,Math.PI*2);x.fill();}x.restore();let scores=s.scores.filter(q=>q.type===1).map(q=>(q.playerId===s.own_id?'我方':'Laika')+' '+q.value).join('　');x.font='20px system-ui';x.fillStyle='#12202d';x.fillText(scores,35,610);document.getElementById('info').textContent=r.t.toFixed(1)+' 秒 · '+s.state+' · '+(r.search?.mode||'换局')+' · 前后 '+r.action.move+' / 转向 '+r.action.turn+' / 开火 '+Number(r.action.fire);seek.value=index;}
button.onclick=()=>{
    playing=!playing;
    button.textContent=playing?'暂停':'播放';
    clock=rows[index].t;
    last=0;
    if(playing) animation=requestAnimationFrame(frame);
    else cancelAnimationFrame(animation);
};
seek.oninput=()=>{index=Number(seek.value);clock=rows[index].t;draw()};
function frame(now){
    if(!playing) return;
    if(last) clock+=(now-last)/1000*Number(document.getElementById('speed').value);
    last=now;
    const previous=index;
    while(index<rows.length-1&&rows[index+1].t<=clock) index++;
    if(index!==previous) draw();
    if(index===rows.length-1){
        playing=false;
        button.textContent='播放';
    }else{
        animation=requestAnimationFrame(frame);
    }
}
draw();</script>'''
    template=template.replace('t.id===s.own_id','t.id===ownId').replace('q.playerId===s.own_id','q.playerId===ownId')
    if first.get('origin')=='approximate-simulator' or first['snapshot'].get('origin')=='approximate-simulator':
        template=template.replace('官网观测回放','近似训练环境回放').replace('灰色：Laika','灰色：训练对手').replace("'Laika'","'训练对手'")
        template=template.replace('由实际读取的状态绘制；有采样间隔，不是官方可重新裁决的回放。','近似训练环境的结构化状态；不是官网实战或 Laika 成绩。')
    elif first['snapshot'].get('origin')=='offline-standard-shell-team-drill-v1':
        template=template.replace('官网观测回放','多人威胁演练回放').replace('蓝色：我方　灰色：Laika','蓝色：单人方　灰色：多人方')
        template=template.replace('由实际读取的状态绘制；有采样间隔，不是官方可重新裁决的回放。','从本地演练的动作记录逐帧复演。')
    prefix,suffix=template.split('DATA',1);destination=Path(destination);temporary=destination.with_suffix(destination.suffix+'.part');count=0
    with temporary.open('w',encoding='utf8') as target:
        target.write(prefix+'[')
        last_time=float('-inf');last_key=None;pending=None;previous_walls=None
        def write(row):
            nonlocal count,previous_walls
            snapshot=row['snapshot']
            walls=snapshot.get('walls')
            if isinstance(walls,list) and walls==previous_walls:
                snapshot=dict(snapshot,walls=0)
            previous_walls=walls
            display=dict(t=row['t'],snapshot=snapshot,action=row['action'],search=dict(mode=row.get('search',{}).get('mode','')))
            if count:target.write(',')
            target.write(json.dumps(display,separators=(',',':')).replace('<','\\u003c'));count+=1
        for row_index,row in enumerate(chain((first,),records)):
            if budget and row_index%128==0:budget.check()
            key=(row['snapshot'].get('round_id'),row['snapshot'].get('state'))
            if row['t']-last_time+1e-9>=sample_interval or key!=last_key:
                write(row);last_time=row['t'];last_key=key;pending=None
            else:pending=row
        if pending is not None:write(pending)
        target.write(']'+suffix)
    temporary.replace(destination)
    return count


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();print(export(a.source,a.destination))
