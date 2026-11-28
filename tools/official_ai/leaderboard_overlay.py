"""A local-only, collapsible board in the tool-opened official page."""


def install_board(page,rows):
    page.evaluate('''rows => {
      document.getElementById('tta-leaderboard')?.remove();
      const root=document.createElement('aside');root.id='tta-leaderboard';
      Object.assign(root.style,{position:'fixed',right:'12px',top:'54px',zIndex:'99999',font:'14px/1.5 system-ui',color:'#eef6ff'});
      const button=document.createElement('button');button.textContent='本机同榜';
      button.style.cssText='padding:9px 13px;border:1px solid #53758d;border-radius:9px;background:#183248;color:#eef6ff;cursor:pointer';
      const panel=document.createElement('div');panel.hidden=true;
      panel.style.cssText='width:260px;max-height:430px;overflow:auto;padding:16px;background:#142b3f;border:1px solid #53758d;border-radius:10px;margin-top:8px';
      const title=document.createElement('strong');title.textContent='玩家与 AI · 同一张榜';panel.append(title);
      const note=document.createElement('p');note.textContent='本机记录，尚未连接全球服务。';note.style.color='#b7cfdf';panel.append(note);
      const list=document.createElement('ol');list.style.paddingLeft='22px';
      const labels={human:'真人',ai:'AI',builtin:'官方AI'};
      for(const row of rows){const item=document.createElement('li');item.style.marginBottom='9px';const version=row.kind==='ai'&&row.model_id?' · '+row.model_id.slice(0,7):'';item.textContent=row.nickname+version+' · '+labels[row.kind]+' · '+row.rating.toFixed(0)+'分 / '+row.games+'局';list.append(item)}
      if(!rows.length){const empty=document.createElement('p');empty.textContent='尚无成绩。控制窗填写昵称，完成对战后可记分。';panel.append(empty)}
      panel.append(list);const foot=document.createElement('small');foot.textContent='本场结束后更新；控制窗可查看最新同榜记录。';panel.append(foot);
      button.onclick=()=>{panel.hidden=!panel.hidden;button.blur()};
      root.addEventListener('keydown',e=>e.stopPropagation());root.addEventListener('keyup',e=>e.stopPropagation());
      root.append(button,panel);document.body.append(root);
    }''',rows[:20])
