"""Opt-in loopback viewer. Scores still come only from the existing recorder."""
from pathlib import Path
from contextlib import closing
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlsplit,parse_qs
import argparse
import json
import hashlib
import re
import sqlite3
import time

ROOT=Path(__file__).resolve().parents[1]
PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>坦克AI · 本机同榜</title>
<style>*{box-sizing:border-box}body{background:#101c29;color:#edf4fb;font:16px/1.7 system-ui;margin:0}main{max-width:1150px;margin:auto;padding:30px 20px}p{color:#b8ccdc}.table{overflow:auto;border:1px solid #334b61;border-radius:12px}table{width:100%;border-collapse:collapse;background:#1b2c3e}th,td{text-align:left;padding:12px;border-bottom:1px solid #334b61}th{white-space:nowrap}td:nth-child(2){overflow-wrap:anywhere;min-width:100px}small{color:#9fb6c9}</style>
<main><h1>玩家与 AI · 本机同榜</h1><p id="status" role="status">正在读取本机成绩…</p><div class="table"><table><thead><tr><th>名次</th><th>昵称</th><th>类型</th><th>Elo</th><th>胜/负/平</th><th>局数</th><th>版本</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></div><p>每5秒更新。报名、改昵称和选择AI，继续使用原启动器。本页显示本机观测记录，尚不是全球认证排行榜。</p></main>
<script>
const kinds={human:'玩家',ai:'AI',builtin:'内置对手'};
async function update(){try{
 const response=await fetch('/api/standings',{cache:'no-store',signal:AbortSignal.timeout(2000)});if(!response.ok)throw Error('unavailable');
 const data=await response.json(),fragment=document.createDocumentFragment();
 data.standings.forEach((row,index)=>{const tr=document.createElement('tr');
  const values=[index+1,row.nickname,kinds[row.kind]||row.kind,Number(row.rating).toFixed(1),`${row.wins}/${row.losses}/${row.draws}`,row.games,row.version||'-',row.provisional?'暂定':'已满20局'];
  values.forEach(value=>{const td=document.createElement('td');td.textContent=String(value);tr.append(td)});fragment.append(tr)});
 document.getElementById('rows').replaceChildren(fragment);document.getElementById('status').textContent=data.standings.length?`本机记录 · 显示前 ${data.standings.length} 位`:'还没有已计分的本机参赛记录。';
 }catch(error){document.getElementById('status').textContent='暂时无法读取成绩，稍后自动重试。'}
}
update();setInterval(update,5000);
</script></html>'''


def read_standings(database,limit=100):
    path=Path(database)
    if not path.exists():return []
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=.5)) as connection:
        connection.row_factory=sqlite3.Row
        rows=[dict(row) for row in connection.execute('SELECT nickname,kind,model_id,rating,games,wins,losses,draws FROM participants ORDER BY rating DESC,games DESC,id LIMIT ?',(limit,))]
    for row in rows:
        value=row.pop('model_id');row['provisional']=row['games']<20
        row['version']=(value[:12].lower() if re.fullmatch('[0-9a-fA-F]{64}',value) else hashlib.sha256(value.encode('utf8')).hexdigest()[:12]) if value else None
    return rows


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup();self.connection.settimeout(2)

    def log_message(self,*args):pass

    def reply(self,status,value,content_type='application/json; charset=utf-8'):
        raw=value.encode('utf8') if isinstance(value,str) else json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf8')
        self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(raw)

    def do_GET(self):
        route=urlsplit(self.path)
        if route.path=='/' and not route.query:return self.reply(200,PAGE,'text/html; charset=utf-8')
        if route.path!='/api/standings':return self.reply(404,dict(error='not_found'))
        try:
            query=parse_qs(route.query,keep_blank_values=True)
            if set(query)-{'limit'} or len(query.get('limit',[]))>1:raise ValueError('invalid query')
            limit=int(query.get('limit',['100'])[0])
            if not 1<=limit<=100:raise ValueError('limit must be1–100')
        except ValueError:return self.reply(400,dict(error='invalid_limit_or_query'))
        try:
            rows=read_standings(self.server.database,limit)
            return self.reply(200,dict(schema='tta-standings-v1',scope='local-observed-unverified',standings=rows))
        except (sqlite3.Error,OSError,ValueError,TypeError):return self.reply(503,dict(error='standings_temporarily_unavailable'))

    def do_POST(self):self.reply(405,dict(error='read_only_viewer'))
    do_PUT=do_PATCH=do_DELETE=do_POST


def make_server(database,port=8893):
    server=HTTPServer(('127.0.0.1',port),Handler);server.database=Path(database)
    return server


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--database',type=Path,default=ROOT/'experiments/leaderboard.sqlite');parser.add_argument('--port',type=int,default=8893);parser.add_argument('--seconds',type=int,default=0)
    args=parser.parse_args()
    if args.seconds<0 or not 0<=args.port<=65535:parser.error('invalid port or duration')
    with make_server(args.database,args.port) as server:
        print(f'http://127.0.0.1:{server.server_port}/',flush=True)
        try:
            if not args.seconds:server.serve_forever()
            else:
                end=time.monotonic()+args.seconds;server.timeout=.25
                while time.monotonic()<end:server.handle_request()
        except KeyboardInterrupt:pass


if __name__=='__main__':main()
