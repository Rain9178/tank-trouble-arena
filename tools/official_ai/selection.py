"""Predetermined development-only selection, keeping controller configs separate."""
from statistics import median


def candidates(cases,variant='neural',min_known=20,min_wins=5):
    groups={}
    for case in cases:
        if case.get('role')!='development' or case.get('status')!='complete' or case.get('variant')!=variant or case.get('selection_excluded'):continue
        identity=case.get('candidate_id');key=('identity',identity) if identity else ('legacy',case.get('model'),case.get('controller_config'))
        row=groups.setdefault(key,dict(variant=variant,model=case.get('model'),controller_config=case.get('controller_config'),candidate_id=identity,wins=0,losses=0,draws=0,cases=[],win_times=[]))
        result=case.get('results',{})
        for field in ('wins','losses','draws'):row[field]+=result.get(field,0)
        row['cases'].append(case['id'])
        row['win_times'].extend(r['combat_seconds'] for r in result.get('rounds',[]) if r.get('result')=='win' and isinstance(r.get('combat_seconds'),(int,float)) and r['combat_seconds']>=0)
    output=[]
    for row in groups.values():
        known=row['wins']+row['losses']+row['draws'];row.update(known_rounds=known,score=(row['wins']+.5*row['draws'])/known if known else 0,
            median_win_combat_seconds=median(row['win_times']) if row['win_times'] else None,eligible=known>=min_known and row['wins']>=min_wins)
        row.pop('win_times');output.append(row)
    return output


def select(cases,variant='neural',min_known=20,min_wins=5):
    rows=candidates(cases,variant,min_known,min_wins);eligible=[row for row in rows if row['eligible']]
    if not eligible:raise ValueError(f'no eligible {variant} candidate')
    best=max(row['score'] for row in eligible);near=[row for row in eligible if row['score']>=best-.03-1e-12]
    chosen=min(near,key=lambda row:(row['median_win_combat_seconds'] if row['median_win_combat_seconds'] is not None else float('inf'),-row['score'],-row['known_rounds'],str(row['model']),str(row['controller_config'])))
    return dict(selected=chosen,candidates=rows,criterion='development complete cohorts only; min known and wins; mean score, then median speed within0.03 of best; model+config identity')
