"""Write a serial fixed-budget PPO experiment followed by a scaled training run."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import PurePosixPath

from tools.run_league_campaign import in_project, normalize


def make_plan(args):
    directory = PurePosixPath(args.output_dir)
    jobs = []
    training_end = datetime.fromisoformat(args.deadline)
    development_end = (training_end - timedelta(hours=4)).isoformat()
    scale_end = (training_end - timedelta(minutes=55)).isoformat()

    def path(name, suffix='json'):
        return str(directory / f'{name}.{suffix}')

    def train(name, mode, initial, updates, seconds, finish_by, needs=(), strict=False):
        row = dict(id=name, kind='train-numpy', artifact=path(name), wall_seconds=seconds + 30,
                   finish_by=finish_by, minimum_seconds=(seconds // 3 if strict else 180), needs=list(needs), args=[
                       '--initial', initial, '--maze-route', args.route, '--layout-profile', args.profile,
                       '--opponent-hybrid', args.v5, '--out', path(name, 'npz'), '--curriculum', mode,
                       '--seconds', str(seconds), '--updates', str(updates), '--layouts', '24',
                       '--batch', '8', '--hybrid-lanes', '2', '--external-lanes', '2',
                       '--seed', str(args.seed if strict else args.seed + 1 + (name == 'scaled-long')),
                       '--learning-rate', '0.000055',
                       '--anchor', '0.26'])
        if strict:
            row.update(required_updates=updates,required_trained_steps=updates*96*8,
                       required_gradient_updates=updates*9)
        row['retry_training']=3
        jobs.append(row)

    def evaluate(name, actor, seed, pairs, finish_by, needs=(), replay=False, layouts=()):
        options = ['--actor', actor, '--opponent', f'hybrid-v5:{args.v5}',
                   '--opponent', 'killfield-hybrid', '--opponent', 'killfield-planner',
                   '--maze-route', args.route, '--layout-profile', args.profile, '--physics-profile', 'observed-v2',
                   '--kernel', 'native', '--seed', str(seed), '--pairs', str(pairs), '--width', '2', '--out', path(name)]
        for layout in layouts:
            if layout.startswith('@if-layouts:'):
                options.append(layout)
            else:
                options.extend(['--training-layouts', layout])
        if replay:
            options.extend(['--replay-dir', str(directory / 'scaled-replay')])
        jobs.append(dict(id=name, kind='evaluate', artifact=path(name), wall_seconds=2100,
                         minimum_seconds=90, finish_by=finish_by, needs=list(needs), retry_evaluation=2, args=options))

    def compare(name, baseline, alternatives, needs):
        options = ['--baseline', path(baseline), '--out', path(name)]
        for candidate in alternatives:
            options.extend(['--candidate', path(candidate)])
        jobs.append(dict(id=name, kind='compare', artifact=path(name), wall_seconds=60,
                         needs=list(needs), args=options))

    modes = ('fixed', 'league', 'hard')
    for mode in modes:
        train(mode, mode, args.initial, args.matched_updates, 4500, development_end, strict=True)
    for mode in modes:
        evaluate(f'dev-{mode}', path(mode, 'npz'), args.seed + 6000, 16, development_end,
                 needs=(mode,), layouts=(path(mode, 'layouts.json'),))
    compare('dev-selection', 'dev-fixed', ('dev-league', 'dev-hard'),
            ('dev-fixed', 'dev-league', 'dev-hard'))

    selection = path('dev-selection')
    train('scaled', f'@selected-curriculum:{selection}', f'@selected:{selection}',
          args.scale_updates, 5400, scale_end, needs=('dev-selection',))
    train('scaled-long', f'@selected-curriculum:{selection}', path('scaled', 'npz'),
          args.scale_updates, 5400, scale_end, needs=('scaled',))
    holdout_exclusions = (args.initial_layouts, f"@if-layouts:{path('fixed', 'layouts.json')}",
                          f"@if-layouts:{path('scaled', 'layouts.json')}",
                          f"@if-layouts:{path('scaled-long', 'layouts.json')}")
    after_scale = ['scaled', 'scaled-long']
    evaluate('test-initial', args.initial, args.seed + 12000, 24, args.deadline, layouts=holdout_exclusions)
    jobs[-1]['after'] = after_scale
    evaluate('test-selected', f'@selected:{selection}', args.seed + 12000, 24, args.deadline,
             needs=('dev-selection',), layouts=holdout_exclusions)
    jobs[-1]['after'] = after_scale
    for name in ('scaled', 'scaled-long'):
        evaluate(f'test-{name}', path(name, 'npz'), args.seed + 12000, 24, args.deadline,
                 needs=(name,), replay=name=='scaled-long', layouts=holdout_exclusions)
        jobs[-1]['after'] = after_scale
    compare('held-out-assessment', 'test-initial', ('test-selected', 'test-scaled', 'test-scaled-long'),
            ('test-initial', 'test-selected'))
    return dict(cutoff=args.deadline, jobs=jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('initial', 'initial-layouts', 'route', 'profile', 'v5', 'output-dir', 'plan', 'deadline'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--seed', type=int, default=940271)
    parser.add_argument('--matched-updates', type=int, default=200)
    parser.add_argument('--scale-updates', type=int, default=1100)
    args = parser.parse_args()
    plan = make_plan(args)
    normalize(plan)
    out = in_project(args.plan)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf8') as file:
        json.dump(plan, file, indent=2)


if __name__ == '__main__':
    main()
