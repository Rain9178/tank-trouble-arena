import threading
import time
import os
import unittest
from src.arena import Action
from tools.official_ai.reflex import ReflexController


def snapshot(r='r'):
    return dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',round_id=r,now=1,
                unsupported=[],walls=[],projectiles=[],tanks=[dict(id='a',x=10,y=25,angle=0,weapon=-1),dict(id='b',x=10,y=10,angle=0,weapon=-1)])


def packet(action=Action(fire=True)):
    return dict(action=action,meta={},stamp=time.monotonic(),round_id='r',weapon=-1,fired=False,remaining=0,angle=0,
                own_id='a',roster=('a','b'),weapons=(('a',-1),('b',-1)))


class Reader:
    def __init__(self):self.calls=[]
    def forecast(self,own_id,actions,goal=None,horizon=.35,enemy_fire=None,own_fire=False):
        self.calls.append(dict(actions=actions,own_fire=own_fire))
        return dict(round_id=self.round_id,live_unchanged=True,own_shot_tested=bool(own_fire),predictions=[dict(move=a['move'],turn=a['turn'],dead=False,progress=0) for a in actions])
    round_id='r'


class ReflexTests(unittest.TestCase):
    def test_a_shot_verdict_for_another_action_cannot_authorize_firing(self):
        class Slow:
            last={}
            def decide(self,s):return Action()
        class WrongShot(Reader):
            def forecast(self,*args,**kwargs):
                r=super().forecast(*args,**kwargs)
                if kwargs.get('own_fire'):r['predictions'][0]['move']=-1
                return r
        c=ReflexController(Slow())
        try:
            c.latest=packet(Action(1,0,True))
            self.assertFalse(c.step(WrongShot(),snapshot()).fire)
        finally:c.close()

    def test_postkill_and_opponent_weapon_change_cancel_cached_attack(self):
        class Slow:
            last={}
            def decide(self,s):return Action()
        for change in ('roster','weapon'):
            c=ReflexController(Slow())
            try:
                c.latest=packet();s=snapshot()
                if change=='roster':s['tanks'].pop()
                else:s['tanks'][1]['weapon']=3
                self.assertFalse(c.step(Reader(),s).fire)
            finally:c.close()

    def test_forecasts_match_executed_fire_flag_and_short_turn_pulse(self):
        class Slow:
            last={}
            def decide(self,s):return Action()
        c=ReflexController(Slow());reader=Reader()
        try:
            c.latest=packet(Action(1,0,True));a=c.step(reader,snapshot())
            self.assertFalse(reader.calls[0]['own_fire'])
            self.assertTrue(reader.calls[-1]['own_fire'])
            self.assertTrue(a.fire)
            self.assertTrue(all(x['turn_seconds']<=.03 for call in reader.calls for x in call['actions']))
        finally:c.close()

    def test_fresh_muzzle_wall_overlap_cancels_cached_shot(self):
        class Slow:
            last={}
            def decide(self,s):return Action()
        c=ReflexController(Slow())
        try:
            c.latest=packet()
            s=snapshot();s['walls']=[[[0,21.5],[20,21.5],[20,22.3],[0,22.3]]]
            self.assertFalse(c.step(Reader(),s).fire)
        finally:c.close()

    def test_default_search_worker_is_a_separate_process(self):
        c=ReflexController()
        try:
            c.step(Reader(),snapshot())
            packet=c.pending.result(timeout=10)
            self.assertNotEqual(packet['worker_pid'],os.getpid())
        finally:c.close()

    def test_cached_fire_is_rejected_after_heading_or_upgrade_changes(self):
        release=threading.Event()
        class Slow:
            last={}
            def decide(self,s):release.wait(2);self.last={};return Action()
        for changed in ('heading','upgrade'):
            c=ReflexController(Slow())
            try:
                c.latest=packet()
                s=snapshot()
                if changed=='heading':s['tanks'][0]['angle']=.5
                else:s['upgrades']=[{'type':2}]
                self.assertFalse(c.step(Reader(),s).fire)
            finally:release.set();c.close()

    def test_slow_tactics_do_not_block_fresh_reflex_observations(self):
        entered=threading.Event();release=threading.Event()
        class Slow:
            last={}
            def decide(self,s):
                entered.set();release.wait(2);self.last={'turn_seconds':.12,'steering':0};return Action(1,1,True)
        c=ReflexController(Slow())
        try:
            c.step(Reader(),snapshot());self.assertTrue(entered.wait(.2))
            a=c.step(Reader(),snapshot())
            self.assertFalse(release.is_set())
            self.assertEqual(a,Action())
        finally:release.set();c.close()

    def test_a_round_change_never_reuses_an_old_fire_command(self):
        class Fast:
            last={}
            def decide(self,s):self.last={'turn_seconds':0,'steering':0};return Action(1,0,True)
        c=ReflexController(Fast());reader=Reader()
        try:
            c.step(reader,snapshot())
            for _ in range(100):
                if c.pending.done():break
                time.sleep(.001)
            a=c.step(reader,snapshot());self.assertTrue(a.fire)
            reader.round_id='new';a=c.step(reader,snapshot('new'))
            self.assertFalse(a.fire)
        finally:c.close()

if __name__=='__main__':unittest.main()
