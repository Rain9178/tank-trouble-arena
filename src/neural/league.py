"""Bounded, score-based opponent sampling, independent of the game referee."""
from copy import deepcopy
from collections import Counter, defaultdict, deque
import numpy as np


def training_smoke_ok(evidence):
    return bool(evidence.get('updates',0)>=1 and evidence.get('episodes',0)>=1 and evidence.get('settled_episodes',0)>=1 and
                evidence.get('pool_stats_match') is True and evidence.get('model_loadable') is True)


class ExpertExamples:
    """Retain bounded rule decisions only from games the expert won."""
    def __init__(self,capacity=8192):
        self.capacity=capacity
        self.pending=defaultdict(list)
        self.examples=[]
        self.cursor=0
        self.examples_seen=0

    def __len__(self):
        return len(self.examples)

    def capture(self,lane,observation,action):
        self.pending[lane].append((observation.copy(),int(action)))

    def settle(self,lanes,outcomes,censored):
        for lane,outcome,cut in zip(lanes,outcomes,censored):
            examples=self.pending.pop(lane,())
            if cut or outcome>=0:
                continue
            for example in examples:
                if len(self.examples)<self.capacity:
                    self.examples.append(example)
                else:
                    self.examples[self.cursor]=example
                self.cursor=(self.cursor+1)%self.capacity
                self.examples_seen+=1

    def sample(self,rng,count):
        indices=rng.choice(len(self),size=min(len(self),count),replace=False)
        observations,actions=zip(*(self.examples[i] for i in indices))
        return np.stack(observations),np.asarray(actions,dtype=np.int64)


class WinningCoachExamples:
    """Keep each teacher's successful decisions available to the student."""
    def __init__(self,names,capacity=4096):
        self.groups={name:ExpertExamples(capacity) for name in names}

    def capture(self,lanes,names,observations,actions):
        for lane,name,observation,action in zip(lanes,names,observations,actions,strict=True):
            self.groups[name].capture(lane,observation,action)

    def settle(self,lanes,outcomes,censored):
        for examples in self.groups.values():
            examples.settle(lanes,outcomes,censored)

    def sample(self,rng,count):
        return [(name,examples.sample(rng,count)) for name,examples in self.groups.items() if examples]

    def replay_arrays(self):
        rows=[(name,observation,action) for name,examples in self.groups.items()
              for observation,action in examples.examples]
        names,observations,actions=zip(*rows) if rows else ((),(),())
        return dict(x=np.asarray(observations,dtype=np.float32).reshape(len(rows),96),
                    action=np.asarray(actions,dtype=np.int64),coach=np.asarray(names,dtype=str))

    @property
    def contributions(self):
        return {name:examples.examples_seen for name,examples in self.groups.items()}


class OpponentPool:
    def __init__(self,capacity=8,seed=71,uniform_fraction=.5,*,result_window=0,fixed_sampling=False):
        if type(capacity) is not int or capacity<1 or not 0<uniform_fraction<=1:raise ValueError('invalid pool limits')
        self.capacity=capacity;self.uniform_fraction=uniform_fraction
        self.result_window=result_window
        self.fixed_sampling=fixed_sampling
        self.recent={}
        self.rng=np.random.default_rng(seed);self.members={};self.events=deque(maxlen=512)
        self.totals=dict(wins=0,losses=0,draws=0,censored=0)

    def add(self,name,protected=False,in_use=(),identity=None):
        if not isinstance(name,str) or not name or name in self.members:raise ValueError('opponent name must be unique')
        if len(self.members)>=self.capacity:
            candidate=next((n for n,r in self.members.items() if not r['protected'] and n not in in_use),None)
            if candidate is None:
                self.events.append(dict(event='capacity_skip',name=name));return False
            self.events.append(dict(event='evicted',name=candidate,stats=deepcopy(self.members.pop(candidate))))
            self.recent.pop(candidate,None)
        self.members[name]=dict(protected=bool(protected),identity=deepcopy(identity),selections=0,wins=0,losses=0,draws=0,censored=0)
        if self.result_window:
            self.recent[name]=deque(maxlen=self.result_window)
        self.events.append(dict(event='added',name=name,identity=deepcopy(identity)));return True

    @staticmethod
    def score(row):
        return (1+row['wins']+.5*row['draws'])/(2+row['wins']+row['losses']+row['draws'])

    def sampling_score(self,name):
        if not self.result_window:
            return self.score(self.members[name])
        games=self.recent[name]
        return (1+sum(games))/(2+len(games))

    def probabilities(self):
        if not self.members:raise ValueError('cannot select from an empty pool')
        weights=np.array([(1-self.sampling_score(name))**2 for name in self.members],dtype=float)
        uniform=1. if self.fixed_sampling else self.uniform_fraction
        weights/=weights.sum();weights=(1-uniform)*weights+uniform/len(weights)
        return dict(zip(self.members,weights.tolist()))

    def assign(self,count,*,limits=None,active=(),minimums=None):
        probabilities=self.probabilities();names=list(probabilities)
        if not limits and not minimums:
            result=self.rng.choice(names,size=count,p=list(probabilities.values())).tolist()
        else:
            limits=limits or {}
            minimums=minimums or {}
            if any(name not in self.members or type(limit) is not int or limit<1 for name,limit in limits.items()):
                raise ValueError('invalid opponent lane cap')
            if any(name not in self.members or type(value) is not int or value<1
                   or (name in limits and value>limits[name]) for name,value in minimums.items()):
                raise ValueError('invalid reserved opponent lane count')
            occupancy=Counter(active)
            result=[name for name,minimum in minimums.items() for _ in range(max(0,minimum-occupancy[name]))]
            if len(result)>count:raise ValueError('insufficient free arenas for reserved opponents')
            occupancy.update(result)
            for _ in range(count-len(result)):
                eligible=[name for name in names if name not in limits or occupancy[name]<limits[name]]
                if not eligible:raise ValueError('all opponents are at their lane caps')
                weights=np.asarray([probabilities[name] for name in eligible])
                name=str(self.rng.choice(eligible,p=weights/weights.sum()))
                result.append(name);occupancy[name]+=1
            if minimums:self.rng.shuffle(result)
        for name in result:self.members[name]['selections']+=1
        return result

    def record(self,names,outcomes,censored):
        if not len(names)==len(outcomes)==len(censored):raise ValueError('episode vectors differ')
        if any(name not in self.members for name in names) or any(outcome not in (-1,0,1) for outcome in outcomes):raise ValueError('unknown opponent or invalid outcome')
        for name,outcome,cut in zip(names,outcomes,censored):
            key='censored' if cut else 'wins' if outcome>0 else 'losses' if outcome<0 else 'draws'
            self.members[name][key]+=1
            self.totals[key]+=1
            if self.result_window and not cut:
                self.recent[name].append((outcome+1)/2)

    def report(self):
        result=deepcopy(self.members);probabilities=self.probabilities()
        for name,row in result.items():row.update(score_rate=self.score(row),probability=probabilities[name])
        if self.result_window:
            for name,row in result.items():
                row.update(recent_score=self.sampling_score(name),recent_count=len(self.recent[name]))
        return dict(members=result,totals=dict(self.totals),capacity=self.capacity,uniform_fraction=self.uniform_fraction,events=list(deepcopy(self.events)))
