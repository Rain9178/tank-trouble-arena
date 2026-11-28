import unittest


def case(name,model,config,wins,losses,time,role='development'):
    return dict(id=name,variant='neural',model=model,controller_config=config,role=role,status='complete',results=dict(wins=wins,losses=losses,draws=0,rounds=[dict(result='win',combat_seconds=time)]*wins))


class CandidateSelectionTests(unittest.TestCase):
    def test_tiny_lucky_group_and_final_validation_cannot_select_the_candidate(self):
        from tools.official_ai.selection import select
        rows=[case('tiny','tiny',None,1,0,1),case('qualified','stable',None,13,7,12),case('future','future',None,100,0,2,role='validation')]
        self.assertEqual(select(rows)['selected']['model'],'stable')

    def test_controller_configs_are_not_pooled_and_speed_only_breaks_near_scores(self):
        from tools.official_ai.selection import select,candidates
        rows=[case('a','same','a.json',6,4,5),case('b','same','b.json',7,3,5),case('c','best','c.json',26,14,15),case('d','fast','d.json',25,15,9)]
        report=select(rows);self.assertEqual(report['selected']['model'],'fast')
        same=[row for row in candidates(rows) if row['model']=='same'];self.assertEqual(len(same),2);self.assertTrue(all(not row['eligible'] for row in same))


if __name__=='__main__':unittest.main()
