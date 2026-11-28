"""Select a development checkpoint from the same complete swapped matchups."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_league_neural import summarize
from tools.official_ai.league import write_journal
from tools.stream_records import file_identity

RULES = ('environment', 'scenario_seed', 'intended_pairs', 'max_sim_seconds')
SCENARIO = ('map_seed', 'spawn_seed', 'side', 'layout_sha256', 'start')
POINTS = {'win': 1, 'draw': .5, 'loss': 0, 'censored': 0}


def measurements(evidence):
    rows = {}
    for name, case in evidence['matchups'].items():
        games = case['games']
        intended = evidence['intended_pairs'] * 2
        if not case['complete'] or len(games) != intended:
            raise ValueError('incomplete matchup')
        fingerprints = [(game['map_seed'], game['spawn_seed'], game['side']) for game in games]
        if len(set(fingerprints)) != intended or any(game['outcome'] not in POINTS for game in games):
            raise ValueError('invalid or duplicate game')
        starts=defaultdict(list)
        for game in games:
            starts[game['map_seed'],game['spawn_seed']].append(game)
        for pair in starts.values():
            if (len(pair)!=2 or {game['side'] for game in pair}!={0,1}
                    or any(pair[0][key]!=pair[1][key] for key in ('layout_sha256','start'))):
                raise ValueError('matchup does not reuse each layout and start in both seats')
        scores = summarize(games)
        scores['points_per_game'] = sum(POINTS[game['outcome']] for game in games) / intended
        rows[name] = scores
    if not rows:
        raise ValueError('no matchups')
    return rows


def rank(rows):
    return (sum(row['points_per_game'] for row in rows.values()) / len(rows),
            sum(row['wins_per_sim_minute'] or 0 for row in rows.values()) / len(rows))


def protocol(evidence):
    rules={'actor_fusion':False,**evidence['rules']}
    rules.pop('unconstrained_width',None)
    return {**{key: evidence[key] for key in RULES}, 'rules': rules,
            'maze_profile':evidence.get('maze_profile'),'kernel':evidence.get('kernel','numpy')}


def paired_change(baseline, candidate):
    by_start = defaultdict(list)
    for name, updated in candidate['matchups'].items():
        original = baseline['matchups'][name]
        for before, after in zip(original['games'], updated['games']):
            key = (before['map_seed'], before['spawn_seed'])
            by_start[key].append(POINTS[after['outcome']] - POINTS[before['outcome']])
    differences = np.asarray([np.mean(rows) for rows in by_start.values()])
    rng = np.random.default_rng(9137)
    draws = differences[rng.integers(0, len(differences), size=(3000, len(differences)))].mean(axis=1)
    return dict(paired_starts=len(differences), mean_points=float(differences.mean()),
                resampled_interval_95=np.quantile(draws, [.025, .975]).tolist())


def compare(baseline, alternatives):
    control = measurements(baseline)
    control_protocol = protocol(baseline)
    incumbent, best = baseline, rank(control)
    candidates = []
    for candidate in alternatives:
        details = dict(actor=candidate['actor'], actor_spec=candidate['actor_spec'], eligible=False)
        candidates.append(details)
        try:
            result = measurements(candidate)
            if set(result) != set(control) or protocol(candidate) != control_protocol:
                raise ValueError('different evaluation protocol')
            left,right=(row['rules'].get('unconstrained_width') for row in (baseline,candidate))
            if left is not None and right is not None and left!=right:
                raise ValueError('different pairing width')
            for opponent, case in candidate['matchups'].items():
                reference = baseline['matchups'][opponent]
                if case['opponent'] != reference['opponent']:
                    raise ValueError('opponent identity drift')
                sites = lambda games: [[g[key] for key in SCENARIO] for g in games]
                if sites(case['games']) != sites(reference['games']):
                    raise ValueError('map or spawn mismatch')
            points, tempo = rank(result)
            details.update(summary=result, points_per_game=points, wins_per_sim_minute=tempo,
                           paired_change=paired_change(baseline, candidate))
            if candidate['actor'].get('neural_guard') or candidate['actor'].get('close_shot'):
                decisions=sum(row.get('neural_decisions',0) for row in result.values())
                overrides=sum(row.get('rule_overrides',0) for row in result.values())
                retained=1-overrides/decisions if decisions else None
                details['neural_retained']=retained
                if retained is None or retained<.9:
                    raise ValueError('neural retention below 90 percent or unmeasured')
            if sum(row['censored'] for row in result.values()) > sum(row['censored'] for row in control.values()):
                raise ValueError('more censored games than the baseline')
        except (KeyError, TypeError, ValueError) as error:
            details['reason'] = str(error)
            continue
        details['eligible'] = True
        if (points, tempo) > best:
            incumbent, best = candidate, (points, tempo)
    return dict(selected_actor=incumbent['actor_spec'], selected_identity=incumbent['actor'],
                selected_guard=bool(incumbent['actor'].get('neural_guard')),
                selected_close_shot=bool(incumbent['actor'].get('close_shot')),
                selected_candidate=incumbent is not baseline, baseline=control, alternatives=candidates,
                scenario_seed=baseline['scenario_seed'], ranking=['points per intended game', 'wins per simulated minute'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    baseline = json.loads(args.baseline.read_text(encoding='utf8'))
    candidates = [json.loads(path.read_text(encoding='utf8')) for path in args.candidate if path.is_file()]
    result = compare(baseline, candidates)
    result['baseline_evidence'] = file_identity(args.baseline)
    result['available_candidate_evidence'] = [file_identity(path) for path in args.candidate if path.is_file()]
    checkpoint = Path(result['selected_actor'])
    if file_identity(checkpoint)['sha256'] != result['selected_identity']['sha256']:
        raise ValueError('Chosen actor bytes have changed.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_journal(args.out, result)
    print(json.dumps({key: result[key] for key in ('selected_actor', 'selected_candidate', 'scenario_seed')}))


if __name__ == '__main__':
    main()
