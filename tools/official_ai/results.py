"""Count official victory awards at settlement, preserving draws and censored tails."""
from copy import deepcopy
import math
from statistics import mean,median


class RoundLedger:
    def __init__(self):
        self.own_id=None;self.opponent_id=None;self.starts={};self.current=None
        self.pending=None;self.completed=[];self.latest_scores={}

    def scores(self,s):return {q['playerId']:q['value'] for q in s.get('scores',[]) if q['type']==1}

    def _finish(self,r):
        r=deepcopy(r);end=r.get('end',self.latest_scores);base=r['start']
        own=end.get(self.own_id,0)-base.get(self.own_id,0)
        foe=end.get(self.opponent_id,0)-base.get(self.opponent_id,0)
        if r['partial']:r['result']='opening_partial'
        elif not r.get('settled'):r['result']='unknown'
        elif own==1 and foe==0:r['result']='win'
        elif foe==1 and own==0:r['result']='loss'
        elif own==foe==0 and r.get('both_dead'):r['result']='draw'
        else:r['result']='unknown'
        start=r.get('observed_start');finish=r.get('observed_end');combat=r.get('combat_end')
        usable=not r['partial'] and r['result'] in ('win','loss','draw') and start is not None
        r['round_seconds']=finish-start if usable and finish is not None and finish>=start else None
        r['combat_seconds']=combat-start if usable and combat is not None and combat>=start else None
        return r

    def feed(self,s):
        if not s:return
        if s.get('own_id'):
            if self.own_id and self.own_id!=s['own_id']:raise ValueError('session player identity changed')
            self.own_id=s['own_id']
        if self.own_id:
            ids=[q['playerId'] for q in s.get('scores',[]) if q['playerId']!=self.own_id]
            if ids:self.opponent_id=ids[0]
        self.latest_scores=self.scores(s)
        rid=s.get('round_id');state=s.get('state');now=s.get('now')
        if not isinstance(now,(int,float)) or not math.isfinite(now):now=None
        if state=='counting down':self.starts.setdefault(rid,self.latest_scores.copy())
        if self.pending:self.pending['end']=self.latest_scores.copy()
        if state=='in round':
            if self.pending:
                self.completed.append(self._finish(self.pending));self.pending=None
            if self.current and self.current['id']!=rid:
                self.current['end']=self.latest_scores.copy();self.completed.append(self._finish(self.current));self.current=None
            if self.current is None:
                self.current=dict(id=rid,start=self.starts.get(rid,self.latest_scores.copy()),partial=rid not in self.starts,both_dead=False,settled=False,
                                  observed_start=now,observed_end=None,combat_end=None,special_present=False)
            self.current['both_dead']|=len(s.get('tanks',[]))==0
            if len(s.get('tanks',[]))<2 and self.current.get('combat_end') is None:self.current['combat_end']=now
            self.current['special_present']|=any(t.get('weapon',-1)!=-1 for t in s.get('tanks',[])) or bool(s.get('upgrades')) or bool(s.get('unsupported'))
        elif state=='between rounds' and self.current:
            self.current.update(end=self.latest_scores.copy(),settled=True,observed_end=now)
            self.pending=self.current;self.current=None

    def report(self):
        rounds=self.completed+([self._finish(self.pending)] if self.pending else [])
        counts={name:sum(r['result']==name for r in rounds) for name in ('win','loss','draw','unknown','opening_partial')}
        valid=counts['win']+counts['loss']+counts['draw']
        measured=[r for r in rounds if r.get('result') in ('win','loss','draw') and r.get('combat_seconds') is not None]
        wins=[r['combat_seconds'] for r in measured if r['result']=='win']
        timing=dict(measured_rounds=len(measured),measured_wins=len(wins),median_win_combat_seconds=median(wins) if wins else None,
                    mean_win_combat_seconds=mean(wins) if wins else None,long_combat_fraction=sum(r['combat_seconds']>30 for r in measured)/len(measured) if measured else None,
                    definition='observed in-round start to first elimination; countdown and settlement delay excluded; self-kills are not attributed as our kills')
        return dict(own_id=self.own_id,opponent_id=self.opponent_id,wins=counts['win'],losses=counts['loss'],draws=counts['draw'],
                    unknown=counts['unknown'],opening_partial=counts['opening_partial'],unfinished=int(self.current is not None),
                    completed=valid,closed=len(rounds),win_fraction=counts['win']/valid if valid else None,rounds=rounds,timing=timing)
