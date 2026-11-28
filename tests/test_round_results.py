import unittest
from tools.official_ai.results import RoundLedger


def snap(r,state,own,op,alive=('a','b')):
    return dict(round_id=r,state=state,own_id='a' if state=='in round' else None,
                tanks=[dict(id=i) for i in alive],names=[dict(id='a',name='ours'),dict(id='b',name='Laika')],
                scores=[dict(playerId='a',type=1,value=own),dict(playerId='b',type=1,value=op)])


class RoundResultsTests(unittest.TestCase):
    def test_delayed_award_and_cached_identity(self):
        ledger=RoundLedger()
        for s in [snap('r1','counting down',0,0),snap('r1','in round',0,0),
                  snap('r1','between rounds',0,0,('a',)),snap('r2','counting down',1,0,()),
                  snap('r2','in round',1,0)]:ledger.feed(s)
        result=ledger.report()
        self.assertEqual((result['wins'],result['losses'],result['unfinished']),(1,0,1))
        self.assertEqual(result['own_id'],'a')

    def test_double_death_draw_is_in_denominator_and_tail_is_unfinished(self):
        ledger=RoundLedger()
        for s in [snap('r1','counting down',0,0),snap('r1','in round',0,0),
                  snap('r1','in round',0,0,()),snap('r1','between rounds',0,0,()),
                  snap('r2','counting down',0,0,()),snap('r2','in round',0,0)]:ledger.feed(s)
        result=ledger.report()
        self.assertEqual(result['draws'],1);self.assertEqual(result['completed'],1)
        self.assertEqual(result['unfinished'],1);self.assertEqual(result['win_fraction'],0)

    def test_unseen_start_and_missing_settlement_are_not_scored_as_complete_wins(self):
        ledger=RoundLedger();ledger.feed(snap('r1','in round',0,0));ledger.feed(snap('r2','in round',1,0))
        self.assertEqual(ledger.report()['opening_partial'],1)

    def test_partial_and_unknown_rounds_do_not_dilute_valid_win_fraction(self):
        ledger=RoundLedger();ledger.own_id='a';ledger.opponent_id='b'
        ledger.completed=[dict(id='p',result='opening_partial'),dict(id='u',result='unknown'),dict(id='w',result='win')]
        r=ledger.report();self.assertEqual(r['completed'],1);self.assertEqual(r['closed'],3);self.assertEqual(r['win_fraction'],1.)

    def test_timing_measures_combat_and_settlement_without_countdown_or_award_delay(self):
        ledger=RoundLedger()
        frames=[(0,snap('r1','counting down',0,0)),(1,snap('r1','in round',0,0)),
                (8,snap('r1','in round',0,0,('a',))),(11,snap('r1','between rounds',0,0,('a',))),
                (12,snap('r2','counting down',1,0)),(15,snap('r2','in round',1,0))]
        for now,state in frames:state['now']=now;ledger.feed(state)
        result=ledger.report();first=result['rounds'][0]
        self.assertEqual(first['combat_seconds'],7);self.assertEqual(first['round_seconds'],10)
        self.assertEqual(result['timing']['measured_wins'],1);self.assertEqual(result['timing']['median_win_combat_seconds'],7)

    def test_partial_opening_never_becomes_a_measured_full_round(self):
        ledger=RoundLedger()
        first=snap('r1','in round',0,0);first['now']=100;ledger.feed(first)
        end=snap('r1','between rounds',1,0,('a',));end['now']=101;ledger.feed(end)
        result=ledger.report();self.assertIsNone(result['rounds'][0]['combat_seconds']);self.assertEqual(result['timing']['measured_wins'],0)

if __name__=='__main__':unittest.main()
