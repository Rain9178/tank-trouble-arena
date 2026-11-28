"""Observe only game-control keys; never send or release a player's inputs."""
from src.arena import Action


def install_manual_observer(page):
    page.evaluate('''() => {
      if(window.__ttaManual)return;
      const state=window.__ttaManual={keys:new Set(),events:[]};
      const allowed=new Set(['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space']);
      const blocked=e=>e.target.closest?.('input,textarea,select,[contenteditable],#tta-leaderboard');
      const record=(type,key)=>{state.events.push({type,key,t:performance.now()/1000});if(state.events.length>128)state.events.shift()};
      addEventListener('keydown',e=>{if(e.isTrusted&&!blocked(e)&&allowed.has(e.code)&&!state.keys.has(e.code)){state.keys.add(e.code);record('down',e.code)}},true);
      addEventListener('keyup',e=>{if(e.isTrusted&&allowed.has(e.code)){const held=state.keys.delete(e.code);if(!blocked(e)&&held)record('up',e.code)}},true);
      addEventListener('focusin',e=>{if(blocked(e))state.keys.clear()},true);
      addEventListener('blur',()=>{state.keys.clear();record('blur',null)});
    }''')


def observe_manual(page):
    value=page.evaluate('() => ({keys:[...window.__ttaManual.keys],events:window.__ttaManual.events.splice(0)})')
    keys=set(value['keys']);action=Action(int('ArrowUp' in keys)-int('ArrowDown' in keys),int('ArrowRight' in keys)-int('ArrowLeft' in keys),'Space' in keys)
    return action,dict(origin='human-key-observation',key_state=sorted(keys),events=value['events'])
