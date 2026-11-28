"""Fast fresh-state safety loop while a single worker searches tactics.

Only the owner thread uses Playwright. The worker receives plain snapshots and
never presses keys or touches the page. There is no backlog of stale snapshots.
"""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from copy import deepcopy
import math
import time
import os
import multiprocessing
import hashlib
from src.arena import Action
from .observation import validate_snapshot
from .oracle import choose_safe,choose_reflex,fire_candidates,fresh_standard_shot_clear

_process_strategy=None
_process_variant=None


def _warm_process(variant='strong',fire_model=None,learned_fire=False,fire_options=None):
    global _process_strategy,_process_variant
    key=(variant,str(fire_model),bool(learned_fire),tuple(sorted((fire_options or {}).items())))
    if _process_strategy is None or _process_variant!=key:
        from .strong_policy import StrongPolicy
        if variant=='contact':
            from .contact_policy import ContactPolicy
            _process_strategy=ContactPolicy()
        elif variant=='neural' and learned_fire:
            options=dict(fire_options or {});gate=options.pop('proposal_gate','python')
            if gate=='native':
                from .native_pressure import NativePressureTactics
                _process_strategy=NativePressureTactics(fire_model,**options)
            elif gate=='python':
                from .neural_tactics import NeuralTactics
                _process_strategy=NeuralTactics(fire_model,**options)
            else:raise ValueError('unsupported learned fire proposal gate')
        else:_process_strategy=StrongPolicy()
        _process_variant=key
    return os.getpid()


def _packet(strategy,snapshot,stamp):
    action=strategy.decide(snapshot)
    own=next((t for t in snapshot['tanks'] if t['id']==snapshot['own_id']),{})
    steering=strategy.last.get('steering',strategy.last.get('aim',own.get('angle',0)))
    gap=(steering-own.get('angle',0)+math.pi)%(2*math.pi)-math.pi
    return dict(action=action,meta=deepcopy(strategy.last),stamp=stamp,
                round_id=snapshot['round_id'],weapon=own.get('weapon'),fired=False,
                remaining=strategy.last.get('turn_seconds',0),angle=own.get('angle',0),
                aiming_turn=action.turn*gap>0,worker_pid=os.getpid(),own_id=snapshot['own_id'],
                roster=tuple(sorted(t['id'] for t in snapshot['tanks'])),weapons=tuple(sorted((t['id'],t.get('weapon')) for t in snapshot['tanks'])))


def _process_search(snapshot,stamp,variant='strong',fire_model=None,learned_fire=False,fire_options=None):
    _warm_process(variant,fire_model,learned_fire,fire_options)
    return _packet(_process_strategy,snapshot,stamp)


class ReflexController:
    def __init__(self,strategy=None,clock=time.monotonic,variant='strong',model_path=None,neural_blend=.75,neural_options=None):
        self.strategy=strategy;self.clock=clock
        self.variant=variant;self.neural=None;self.pure=None;self.external=None;self.contact_gate=None;self.horizon=.35;self.shot_horizon=.35;options={}
        if variant=='external':
            from .external_policy import ExternalPolicy
            from .variants import settings
            options=settings() if neural_options is None else dict(neural_options)
            self.external=ExternalPolicy(options.get('agent_config') or options.get('external_config') or 'configs/local-agent.json',clock=clock,startup_timeout=options.get('agent_startup_timeout',10))
            self.horizon=0.;self.shot_horizon=0.;self.executor=None;self.pending=None;self.latest=None;self.last={};self.warmup=None
            self.worker_args=('external',None,False);self.expected_fire_sha256=None
            return
        if variant=='pure':
            from .pure_policy import PurePolicy
            from .variants import settings
            self.pure=PurePolicy(model_path or settings().get('pure_model',settings()['model']))
            self.horizon=0.;self.shot_horizon=0.;self.executor=None;self.pending=None;self.latest=None;self.last={};self.warmup=None
            self.worker_args=('pure',None,False);self.expected_fire_sha256=None
            return
        if variant=='contact':
            from .contact_gate import ContactFireGate
            self.contact_gate=ContactFireGate(clock=clock)
        if variant=='neural':
            from .neural_policy import NeuralAdvisor
            from .variants import settings
            options=settings() if neural_options is None else dict(neural_options)
            self.neural=NeuralAdvisor(model_path,neural_blend,margin=options.get('margin',1.))
            self.horizon=max(.15,min(.6,float(options.get('horizon',.55))))
            self.shot_horizon=max(.15,min(.6,float(options.get('shot_horizon',self.horizon))))
        fire_model=options.get('fire_model') or (self.neural.path if self.neural else None)
        self.worker_args=(variant,str(fire_model) if fire_model else None,bool(options.get('learned_fire',False)),dict(options.get('fire_options',{})))
        self.expected_fire_sha256=None
        if self.worker_args[2]:
            from pathlib import Path
            self.expected_fire_sha256=hashlib.sha256(Path(fire_model).read_bytes()).hexdigest()
        self.executor=(ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) if strategy is None
                       else ThreadPoolExecutor(max_workers=1,thread_name_prefix='tank-test-tactics'))
        self.pending=None;self.latest=None;self.last={}
        self.warmup=self.executor.submit(_warm_process,*self.worker_args) if strategy is None else None

    def _search(self,snapshot,stamp):
        return _packet(self.strategy,snapshot,stamp)

    def step(self,reader,snapshot,held=()):
        if self.external:
            result=self.external.step(reader,snapshot,held);self.last=self.external.last;return result
        if self.pure:
            result=self.pure.step(reader,snapshot,held);self.last=self.pure.last;return result
        contact_ready=self.contact_gate.check(snapshot) if self.contact_gate else True
        now=self.clock()
        if self.pending is not None and self.pending.done():
            packet=self.pending.result();self.pending=None
            if self.expected_fire_sha256 and packet['meta'].get('network_fire',{}).get('model_sha256')!=self.expected_fire_sha256:
                raise ValueError('loaded tactical fire model identity differs from frozen controller')
            if snapshot and packet['round_id']==snapshot.get('round_id'):self.latest=packet
        valid=validate_snapshot(snapshot,allow_special=True)
        if self.latest and (not snapshot or self.latest['round_id']!=snapshot.get('round_id')):self.latest=None
        if valid and self.pending is None:
            self.pending=(self.executor.submit(_process_search,deepcopy(snapshot),now,*self.worker_args) if self.strategy is None else self.executor.submit(self._search,deepcopy(snapshot),now))
        if not valid:
            self.last={'suspended':True,'reason':'unverified current state','pipeline':'reflex'}
            return Action()
        own=next(t for t in snapshot['tanks'] if t['id']==snapshot['own_id'])
        packet=self.latest
        fresh=packet is not None and now-packet['stamp']<1.5 and packet.get('own_id')==snapshot['own_id']
        attack_fresh=fresh and now-packet['stamp']<.5
        meta=deepcopy(packet['meta']) if fresh else {'mode':'awaiting-tactics'}
        action=packet['action'] if fresh else Action()
        fire=action.fire and packet['weapon']==own.get('weapon') and (own.get('weapon')==5 or not packet['fired']) if attack_fresh else False
        roster=tuple(sorted(t['id'] for t in snapshot['tanks']))
        weapons=tuple(sorted((t['id'],t.get('weapon')) for t in snapshot['tanks']))
        if len(roster)!=2 or not fresh or packet.get('roster')!=roster or packet.get('weapons')!=weapons:fire=False
        if fresh and abs((own['angle']-packet.get('angle',own['angle'])+math.pi)%(2*math.pi)-math.pi)>.12:fire=False
        if snapshot.get('upgrades') or own.get('locked') or (own.get('weapon')==-1 and snapshot.get('unsupported')):fire=False
        if own.get('weapon')!=-1 and own.get('weapon')!=5 and 'Space' in held:fire=False
        if own.get('weapon')==-1 and ('Space' in held or not fresh_standard_shot_clear(snapshot)):fire=False
        if own.get('weapon')==-1 and not validate_snapshot(snapshot):fire=False
        if own.get('weapon')==-1 and sum(p['owner']==own['id'] for p in snapshot['projectiles'])>=5:fire=False
        if not contact_ready:fire=False
        turn=action.turn if fresh and packet['remaining']>.001 else 0
        if turn and packet.get('aiming_turn'):
            target=meta.get('steering',meta.get('aim',own['angle']))
            if turn*((target-own['angle']+math.pi)%(2*math.pi)-math.pi)<=0:
                turn=0;packet['remaining']=0
        intended=Action(action.move,turn,fire)
        pulse=lambda seconds:0. if seconds<=0 else max(.012,min(.03,seconds))
        duration=pulse(packet['remaining']) if turn else 0
        forecast=None
        if validate_snapshot(snapshot):
            steering=meta.get('steering',meta.get('aim',own['angle']))
            def turn_time(t):
                if not t:return 0.
                gap=(steering-own['angle']+math.pi)%(2*math.pi)-math.pi
                return max(.012,min(.12,abs(gap)/5)) if t*gap>0 else .12
            choices=[dict(move=m,turn=t,turn_seconds=pulse(packet['remaining'] if fresh and (m,t)==(intended.move,intended.turn) and t else turn_time(t))) for m in (0,1,-1) for t in (0,-1,1)]
            forecast=reader.forecast(snapshot['own_id'],choices,meta.get('goal'),horizon=self.horizon,enemy_fire=fire_candidates(snapshot),own_fire=False)
            corrected=(choose_reflex(intended,forecast,steering if meta.get('goal') else None,round_id=snapshot['round_id'],weights=meta.get('weights'))
                       if fresh else choose_safe(intended,forecast,round_id=snapshot['round_id']))
            if self.neural and fresh:
                corrected=self.neural.choose(intended,forecast,snapshot,meta)
                meta['neural']=dict(self.neural.last)
            duration=next(x['turn_seconds'] for x in choices if (x['move'],x['turn'])==(corrected.move,corrected.turn))
            shot_forecast=None
            if corrected.fire:
                shot_forecast=reader.forecast(snapshot['own_id'],[dict(move=corrected.move,turn=corrected.turn,turn_seconds=duration)],
                    meta.get('goal'),horizon=self.shot_horizon,enemy_fire=fire_candidates(snapshot),own_fire=True)
                if (not shot_forecast or shot_forecast.get('test_only') or not shot_forecast.get('live_unchanged') or
                    shot_forecast.get('round_id')!=snapshot['round_id'] or not shot_forecast.get('own_shot_tested') or
                    len(shot_forecast.get('predictions',[]))!=1 or
                    any((p['move'],p['turn'])!=(corrected.move,corrected.turn) for p in shot_forecast.get('predictions',[])) or
                    any(p['dead'] for p in shot_forecast.get('predictions',[]))):
                    corrected=Action(corrected.move,corrected.turn,False)
            if corrected!=intended:
                intended=corrected
            meta['shot_oracle']=shot_forecast
        if self.contact_gate and intended.fire:
            current=reader.read() if hasattr(reader,'read') else None
            current_ok=bool(current and current.get('round_id')==snapshot['round_id'] and current.get('own_id')==snapshot['own_id'] and
                            tuple(sorted((t['id'],t.get('weapon')) for t in current.get('tanks',[])))==weapons and not current.get('upgrades'))
            if not self.contact_gate.check(current if current_ok else None):intended=Action(intended.move,intended.turn,False)
            meta['contact_dispatch_pose']=dict(round_id=current.get('round_id'),tanks=current.get('tanks'),checked_at=self.clock()) if current_ok else None
        if fresh:
            if fire:packet['fired']=True
            if intended.turn==action.turn:packet['remaining']=max(0,packet['remaining']-duration)
        meta.update(pipeline='reflex',strategy_age_ms=(now-packet['stamp'])*1000 if packet else None,
                    turn_seconds=duration,suspended=False,physics_oracle=forecast,
                    oracle_veto=intended!=Action(action.move,turn,fire),variant=self.variant,forecast_horizon=self.horizon,
                    shot_forecast_horizon=self.shot_horizon,controller_version=('neural-v3-native-pressure' if self.worker_args[3].get('proposal_gate')=='native' else 'neural-v2-safe-pressure') if self.neural else 'contact-v4-sustain-pinned-only' if self.variant=='contact' else 'strong-v1')
        if self.contact_gate:meta['contact_fire']=dict(self.contact_gate.last)
        self.last=meta
        return intended

    def close(self):
        if self.external:self.external.close()
        if self.executor:self.executor.shutdown(wait=True,cancel_futures=True)

    def provenance(self):
        if self.external:return self.external.provenance()
        pure=self.pure is not None
        model=self.pure if pure else self.neural
        result=dict(variant=self.variant,pipeline='direct-network' if pure else 'reflex',physics_shield=not pure,
                    physics_scope='none' if pure else 'same-engine forecast in verified standard-shell states',
                    model_sha256=model.sha256 if model else None,forecast_horizon=self.horizon,shot_forecast_horizon=self.shot_horizon if not pure else None,
                    feature_mode='direct-opponent' if pure else model.model.metadata.get('feature_mode','navigation') if model else None,
                    movement_blend=self.neural.blend if self.neural else None,movement_margin=self.neural.margin if self.neural else None,
                    fire_options=self.worker_args[3] if len(self.worker_args)>3 else {},
                    auxiliary_fire_sha256=self.expected_fire_sha256)
        if pure and getattr(model,'route_sha256',None):
            result.update(feature_mode='learned-maze',route_model_sha256=model.route_sha256)
            if getattr(model.model,'threat',None) is not None:
                result['threat_predictor']=True
            if getattr(model,'neural_guard',False):
                result.update(physics_shield=True,neural_guard=True,
                              physics_scope='rare same-engine movement confirmation')
            if getattr(model,'close_shot',False):
                result.update(physics_shield=True,close_shot=True,
                              physics_scope='same-engine confirmation for rare cannon or movement changes')
        return result
