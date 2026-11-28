"""One-click visible official local Laika experiment, pixel sensing and keyboard control."""
from pathlib import Path
import sys
import os
ROOT=Path(__file__).resolve().parents[2]
os.environ["PLAYWRIGHT_BROWSERS_PATH"]=str(ROOT/"tools/playwright-media")
sys.path[:0]=[str(ROOT/'tools/browser_runtime'),str(ROOT)]
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import msvcrt
import queue
import threading
import time
import uuid
import tkinter as tk
from tkinter import ttk
from playwright.sync_api import sync_playwright
from vision import Vision,decode,blue_buttons
from policy import ScreenPolicy
from capture import capture_canvas, install_control_key_guard
from tools.official_ai.strong_policy import StrongPolicy
from tools.official_ai.observation import LocalReader,validate_snapshot
from tools.official_ai.controls import keys_for,dispatch,release_turns
from tools.official_ai.navigation import enter_local
from tools.official_ai.oracle import decide_with_oracle
from tools.official_ai.results import RoundLedger
from tools.official_ai.artifacts import freeze_sources
from tools.official_ai.reflex import ReflexController
from src.arena import Action
from tools.official_ai.variants import settings,LABELS,variant_model

CHROME=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
EDGE=Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')

class Runner:
    def __init__(self,seconds,policy='strong',model_path=None,neural_blend=.75,agent_config=None,nickname=None,profile_id=None):
        self.stop=threading.Event()
        self.pause=threading.Event()
        self.messages=queue.Queue()
        self.seconds=seconds
        self.policy=policy
        self.model_path=model_path;self.neural_blend=neural_blend;self.agent_config=agent_config;self.nickname=nickname
        self.participation=dict(profile_id=profile_id or uuid.uuid4().hex,nickname=nickname)
        self.session_id=uuid.uuid4().hex
        self.output=ROOT/'reports'/datetime.now().strftime('official-ai-desktop-%Y-%m-%d')/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.output.mkdir(parents=True,exist_ok=True)
        freeze_sources(self.output,model_paths=[model_path] if model_path else ())
        self.lock=None

    def status(self,message):
        self.messages.put(message)
        with (self.output/'events.txt').open('a',encoding='utf8') as f:
            f.write(f'{datetime.now().isoformat()} {message}\n')

    def release(self,page):
        if self.policy=='human':return
        for key in ('ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'):
            try: page.keyboard.up(key)
            except Exception: pass

    def work(self):
        context=None
        page=None
        reflex=None
        try:
            self.lock=(ROOT/'experiments'/'official-ai-desktop.lock').open('a+b')
            self.lock.seek(0)
            try:msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                self.status('后台训练或另一场对战正在占用；结束后可点击“重开所选版本”。')
                return
            manual=self.policy=='human'
            self.status('正在打开官网，首次载入可能需要一分钟…')
            options=dict(settings(),agent_config=self.agent_config) if self.policy=='external' and self.agent_config else None
            reflex=ReflexController(variant=self.policy,model_path=self.model_path,neural_blend=self.neural_blend,neural_options=options) if self.policy not in ('vision','human') else None
            if getattr(reflex,'external',None):(self.output/'local-agent-config.json').write_bytes(reflex.external.config_bytes)
            with sync_playwright() as playwright:
                browser=CHROME if CHROME.exists() else EDGE
                context=playwright.chromium.launch_persistent_context(
                    str(ROOT/'experiments'/'official-ai-browser'),executable_path=str(browser),
                    headless=False,chromium_sandbox=True,ignore_default_args=["--unsafely-disable-devtools-self-xss-warnings", "--enable-unsafe-swiftshader"],viewport={'width':1280,'height':800},
                    )
                page=context.pages[0]
                canvas=enter_local(page,self.output,self.stop.is_set)
                raw=capture_canvas(canvas)
                (self.output/'entered-local.png').write_bytes(capture_canvas(canvas))
                self.status('已选择官网本地模式，正在识别我方坦克和 Laika…')
                install_control_key_guard(page)
                if not manual:
                    page.expose_function('pauseTankAgent',self.pause.set)
                    page.evaluate("document.addEventListener('pointerdown',e=>{if(!e.target.closest?.('#tta-leaderboard'))window.pauseTankAgent()},true)")
                else:
                    from tools.official_ai.manual import install_manual_observer,observe_manual
                    install_manual_observer(page)
                try:
                    from src.leaderboard import LocalLeaderboard
                    from tools.official_ai.leaderboard_overlay import install_board
                    install_board(page,LocalLeaderboard(ROOT/'experiments/leaderboard.sqlite').rankings())
                except Exception as exc:self.status('本机榜单暂不可用：'+str(exc))
                vision=Vision() if self.policy=='vision' else None
                policy=ScreenPolicy() if self.policy=='vision' else None
                reader=LocalReader(page) if self.policy!='vision' else None
                ledger=RoundLedger()
                held=set()
                started=time.monotonic()
                frames=0
                valid=0
                manual_events=0
                manual_rounds=set();mixed_control=False
                last_saved=0
                view_samples=[]
                paused_announced=False
                log_name='observations.jsonl' if reader else 'actions.jsonl'
                with (self.output/log_name).open('a',encoding='utf8',buffering=1) as log:
                    while not self.stop.is_set() and (not self.seconds or time.monotonic()-started<self.seconds):
                        if page.is_closed(): break
                        if page.url.split('#')[0] != 'https://tanktrouble.com/game':
                            self.release(page)
                            raise RuntimeError('网页已离开游戏页面，控制已停止。')
                        if self.pause.is_set() and not manual:
                            mixed_control=True
                            if not paused_announced:
                                self.status('AI 已暂停，官方对局仍会继续。')
                                paused_announced=True
                            self.release(page); held.clear()
                            page.wait_for_timeout(100)
                            continue
                        paused_announced=False
                        if reader and not manual:release_turns(page,held)
                        tick=time.monotonic()
                        snapshot=reader.read() if reader else None
                        if reader:ledger.feed(snapshot)
                        if not reader or valid==0 or time.monotonic()-last_saved>2:
                            raw=capture_canvas(canvas)
                        frame=(snapshot if validate_snapshot(snapshot,allow_special=True) else None) if reader else vision.observe(decode(raw),tick)
                        frames+=1
                        if frame is not None and valid == 0:
                            (self.output/'first-observation.png').write_bytes(raw)
                        if frame is None:
                            desired=set()
                            if reflex:reflex.step(reader,snapshot,held)
                            metadata=reflex.last if reflex else {'suspended':True,'reason':'awaiting verified local state','pipeline':'human' if manual else 'vision'}
                            if frames%20==0: self.status('等待新一局／画面识别… 按键已松开')
                        else:
                            valid+=1
                            action=reflex.step(reader,frame,held) if reflex else Action() if manual else policy.decide(frame)
                            metadata=reflex.last if reflex else {'pipeline':'human','variant':'human','turn_seconds':0} if manual else {}
                            if metadata.get('external',{}).get('status') in ('timeout','invalid_response'):
                                self.status('本地自制AI未按时返回有效动作，已停止输入并保存记录。');self.stop.set()
                            own=next((t for t in frame['tanks'] if t['id']==frame['own_id']),{}) if reader else {}
                            desired=keys_for(action,held,own.get('weapon',-1)) if reader else set()
                            if not reader:
                                if action.move:desired.add('ArrowUp' if action.move>0 else 'ArrowDown')
                                if action.turn:desired.add('ArrowRight' if action.turn>0 else 'ArrowLeft')
                                if action.fire:desired.add('Space')
                                log.write(json.dumps({'t':tick-started,'frame':asdict(frame),'action':asdict(action)})+'\n')
                            if valid%15==1:
                                if reader:
                                    result=ledger.report()
                                    self.status(f'对战中 · 我方 {result["wins"]} 胜 / Laika {result["losses"]} 胜 / {result["draws"]} 平 · 已结算 {result["completed"]} 局')
                                else:self.status(f'旧视觉版对战中 · 已操作 {valid} 次')
                        # A delayed observation must never continue holding an old action.
                        if not reader and time.monotonic()-tick>.5: desired=set()
                        if reader:
                            if manual:
                                from tools.official_ai.participation import CONTROL_KEYS,human_controlled_round
                                action,sent=observe_manual(page)
                                manual_events+=sum(e.get('type') in ('down','up') and e.get('key') in CONTROL_KEYS for e in sent['events'])
                                rid=human_controlled_round(dict(snapshot=snapshot,input=sent))
                                if rid:manual_rounds.add(rid)
                            elif frame is None:action=Action()
                            own=next((t for t in (snapshot or {}).get('tanks',[]) if t['id']==snapshot['own_id']),{})
                            if not manual:held,sent=dispatch(page,held,action,own.get('weapon',-1),metadata.get('turn_seconds',.1),tick)
                            log.write(json.dumps({'t':tick-started,'snapshot':snapshot,'action':asdict(action) if manual else sent['effective_action'],'input':sent,'search':metadata})+'\n')
                        else:
                            for key in held-desired:page.keyboard.up(key)
                            for key in desired-held:page.keyboard.down(key)
                            held=desired
                        if time.monotonic()-last_saved>2:
                            (self.output/'latest.png').write_bytes(raw)
                            if reader and snapshot and snapshot.get('state')=='in round' and len(snapshot.get('tanks',[]))==2:(self.output/'combat.png').write_bytes(raw)
                            view_samples.append(page.evaluate('[scrollX,scrollY,innerWidth,innerHeight]'))
                            last_saved=time.monotonic()
                        page.wait_for_timeout(max(1,int(((.05 if reader else .10)-(time.monotonic()-tick))*1000)))
                self.release(page)
                (self.output/'final.png').write_bytes(capture_canvas(canvas))
                (self.output/'summary.json').write_text(json.dumps({'session_id':self.session_id,'participation':self.participation,'ranking_eligible':not mixed_control,'policy':self.policy,'opponent':'Laika','game_origin':'official-local','frames':frames,'decisions':valid,'manual_input_events':manual_events,'manual_control_rounds':sorted(manual_rounds),'elapsed':time.monotonic()-started,'capture':'canvas-pixels','view_samples':view_samples,'results':ledger.report(),'controller':reflex.provenance() if reflex else None}),encoding='utf8')
                if reader:
                    from tools.official_ai.replay_export import export
                    export(self.output/'observations.jsonl',self.output/'replay.html')
                if reader:reader.close()
                context.close()
                context=None
                if reader and self.nickname and ledger.report()['completed'] and not mixed_control and (not manual or manual_rounds):
                    try:
                        from src.leaderboard import LocalLeaderboard
                        from tools.leaderboard import import_run,export_html
                        board=LocalLeaderboard(ROOT/'experiments/leaderboard.sqlite');import_run(board,self.output,self.nickname,profile_id=self.participation['profile_id'])
                        export_html(board,ROOT/'reports/optimization-2026-11-22/leaderboard.html')
                    except Exception as exc:self.status('对战记录已保存，榜单未更新：'+str(exc))
                if reader:
                    result=ledger.report()
                    self.status(f'已结束 · 我方 {result["wins"]} 胜 / Laika {result["losses"]} 胜 / {result["draws"]} 平 · 回放已保存')
                else:self.status('已停止。截图和操作记录已保存。')
        except Exception as exc:
            if page is not None:
                try: page.screenshot(path=str(self.output/'failure.png'))
                except Exception: pass
            self.status(f'启动／对战停止 · {type(exc).__name__}: {exc}')
        finally:
            if page is not None:self.release(page)
            if reflex:reflex.close()
            if context is not None:
                try: context.close()
                except Exception: pass
            if self.lock:
                self.lock.close()
            self.stop.set()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=int,default=900)
    parser.add_argument('--policy',choices=tuple(LABELS),default=None)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--neural-blend',type=float)
    parser.add_argument('--agent-config',type=Path)
    parser.add_argument('--nickname')
    args=parser.parse_args()
    config=settings();selected=args.policy or config['default_variant']
    model=args.model or config['model'];blend=config['blend'] if args.neural_blend is None else args.neural_blend
    from tools.official_ai.participation import local_profile
    profile=ROOT/'experiments/local-profile.json';profile_data=local_profile(profile)
    nickname=args.nickname if args.nickname is not None else profile_data['nickname']
    runner=Runner(args.seconds,selected,variant_model(config,selected,args.model),blend,args.agent_config,nickname or None,profile_data['profile_id'])
    root=tk.Tk()
    root.title('坦克 AI · 官网 Laika 对战')
    screen_height=getattr(root,'winfo_screenheight',lambda:1080)()
    root.geometry(f'640x360+12+{max(10,min(550,screen_height-400))}')
    root.attributes('-topmost',True)
    label=ttk.Label(root,text='正在启动…',wraplength=510,font=('Microsoft YaHei UI',11))
    label.pack(padx=20,pady=16,anchor='w')
    duration=(f'{args.seconds//60} 分钟自动停止' if args.seconds>=60 and args.seconds%60==0 else f'{args.seconds} 秒自动停止') if args.seconds else '手动停止'
    def description(mode):
        note='由你使用方向键与空格操作；关闭控制窗结束记录。' if mode=='human' else '点击游戏画面会暂停 AI；关闭控制窗会停止并关闭浏览器。'
        return f'官网 Local game · {LABELS[mode]} · {duration}\n{note}'
    details=ttk.Label(root,text=description(selected),font=('Microsoft YaHei UI',10))
    details.pack(padx=20,anchor='w')
    choices=ttk.Frame(root);choices.pack(pady=12)
    choice=tk.StringVar(value=LABELS[selected])
    picker=ttk.Combobox(choices,textvariable=choice,values=list(LABELS.values()),state='readonly',width=22)
    picker.pack(side='left',padx=8)
    pending=[False]
    def restart():
        pending[0]=True;runner.stop.set();label.config(text='正在结束当前对局，随后打开所选版本…')
    ttk.Button(choices,text='重开所选版本',command=restart).pack(side='left',padx=8)
    nick=tk.StringVar(value=nickname)
    names=ttk.Frame(root);names.pack(pady=4)
    ttk.Label(names,text='参赛昵称（留空不计榜）').pack(side='left',padx=6)
    ttk.Entry(names,textvariable=nick,width=18).pack(side='left',padx=6)
    def save_nickname():
        from src.leaderboard import LocalLeaderboard
        try:name=LocalLeaderboard.nickname(nick.get()) if nick.get().strip() else ''
        except ValueError:label.config(text='昵称请使用1–40个可显示字符。');return
        profile_data.update(local_profile(profile,nickname=name))
        label.config(text='昵称已保存，下次重开对局生效；当前对局身份已固定。')
    ttk.Button(names,text='使用此昵称',command=save_nickname).pack(side='left',padx=6)
    def new_player():
        profile_data.update(local_profile(profile,nickname='',new=True));nick.set('')
        label.config(text='已建立新的本机玩家身份，请填写昵称并重开；当前对局身份不变。')
    ttk.Button(names,text='新玩家',command=new_player).pack(side='left',padx=6)
    controls=ttk.Frame(root); controls.pack(pady=18)
    def pause():
        if runner.pause.is_set(): runner.pause.clear(); pause_button.config(text='暂停 AI')
        else: runner.pause.set(); pause_button.config(text='继续 AI'); label.config(text='AI 已暂停，官方对局仍会继续。')
    pause_button=ttk.Button(controls,text='暂停 AI',command=pause)
    pause_button.pack(side='left',padx=8)
    ttk.Button(controls,text='停止',command=lambda:runner.stop.set()).pack(side='left',padx=8)
    def records():os.startfile(str(runner.output))
    def report():
        path=ROOT/config['report']
        target=next((candidate for candidate in (path,path.parent,ROOT/'START_HERE.md',ROOT/'README.md') if candidate.exists()),None)
        if target:os.startfile(str(target))
        else:label.config(text='尚无实测报告；完成对局后可查看本场记录。')
    ttk.Button(controls,text='本场记录',command=records).pack(side='left',padx=8)
    ttk.Button(controls,text='验收报告',command=report).pack(side='left',padx=8)
    def board():
        path=ROOT/'reports/optimization-2026-11-22/leaderboard.html'
        if not path.exists():
            from src.leaderboard import LocalLeaderboard
            from tools.leaderboard import export_html
            export_html(LocalLeaderboard(ROOT/'experiments/leaderboard.sqlite'),path)
        os.startfile(str(path))
    ttk.Button(controls,text='同榜',command=board).pack(side='left',padx=8)
    closing=[False]
    def close(): closing[0]=True; runner.stop.set(); label.config(text='正在松开按键并关闭本程序浏览器…')
    root.protocol('WM_DELETE_WINDOW',close)
    def refresh():
        nonlocal runner,thread
        while not runner.messages.empty(): label.config(text=runner.messages.get_nowait())
        active_manual=getattr(runner,'policy',selected)=='human'
        pause_button.config(text='手动参赛中' if active_manual else '继续 AI' if runner.pause.is_set() else '暂停 AI',state='disabled' if active_manual else 'normal')
        if closing[0] and not thread.is_alive(): root.destroy(); return
        if pending[0] and not closing[0] and not thread.is_alive():
            pending[0]=False;mode=next(k for k,v in LABELS.items() if v==choice.get())
            runner=Runner(args.seconds,mode,variant_model(config,mode,args.model),blend,args.agent_config,profile_data['nickname'] or None,profile_data['profile_id'])
            details.config(text=description(mode))
            thread=threading.Thread(target=runner.work,daemon=True);thread.start()
        root.after(150,refresh)
    thread=threading.Thread(target=runner.work,daemon=True)
    thread.start(); refresh(); root.mainloop()

if __name__=='__main__': main()

