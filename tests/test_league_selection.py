import unittest


def report(outcomes):
    games = [
        dict(map_seed=12, spawn_seed=34, side=side, layout_sha256='same-map',
             start={'positions': [1, 2]}, outcome=outcome, seconds=15)
        for side, outcome in enumerate(outcomes)
    ]
    return dict(scenario_seed=5, intended_pairs=1, max_sim_seconds=40, environment='sim-v2',
                rules={'tactical_decision_period': 6}, actor={'sha256': str(outcomes)}, actor_spec=str(outcomes),
                matchups={'tactical-rule': {'opponent': {'kind': 'tactical-rule'}, 'games': games, 'complete': True}})


class LeagueSelectionTests(unittest.TestCase):
    def test_missing_legacy_fusion_flag_means_raw_actor_mode(self):
        from tools.compare_league_candidates import compare

        baseline = report(('loss', 'loss'))
        candidate = report(('win', 'win'))
        candidate['rules']['actor_fusion'] = False
        self.assertEqual(compare(baseline, [candidate])['selected_actor'], candidate['actor_spec'])
        candidate['rules']['actor_fusion'] = True
        self.assertFalse(compare(baseline, [candidate])['alternatives'][0]['eligible'])

    def test_censoring_cannot_create_an_improvement_over_settled_results(self):
        from tools.compare_league_candidates import compare
        baseline = report(('win', 'loss'))
        advances = report(('win', 'draw'))
        avoids = report(('win', 'censored'))
        result = compare(baseline, [avoids, advances])
        self.assertEqual(result['selected_actor'], advances['actor_spec'])
        self.assertFalse(result['alternatives'][0]['eligible'])
        self.assertEqual(result['alternatives'][1]['paired_change']['mean_points'], .25)
        self.assertEqual(result['alternatives'][1]['paired_change']['paired_starts'], 1)

    def test_different_spawn_is_ineligible_even_with_a_higher_win_rate(self):
        from tools.compare_league_candidates import compare
        baseline = report(('loss', 'loss'))
        candidate = report(('win', 'win'))
        candidate['matchups']['tactical-rule']['games'][0]['spawn_seed'] = 99
        result = compare(baseline, [candidate])
        self.assertEqual(result['selected_actor'], baseline['actor_spec'])
        self.assertFalse(result['alternatives'][0]['eligible'])


if __name__ == '__main__':
    unittest.main()
