"""Bind an experiment's controller options without changing desktop defaults."""
from pathlib import Path
import hashlib
import json
from .variants import ROOT,settings,variant_model


def resolve_trial(variant,model=None,config_path=None):
    options=settings();evidence=None
    if config_path is not None:
        raw=Path(config_path).read_bytes();override=json.loads(raw)
        if not isinstance(override,dict):raise ValueError('controller configuration must be an object')
        options.update(override)
        if 'horizon' in override and 'shot_horizon' not in override:options['shot_horizon']=override['horizon']
        if variant=='external':options['agent_config']=Path(config_path).resolve()
        for key in ('model','pure_model','fire_model'):
            if key in options:options[key]=ROOT/Path(options[key])
        evidence=dict(path=str(Path(config_path).resolve()),sha256=hashlib.sha256(raw).hexdigest(),raw_text=raw.decode('utf8'))
    escape=options.get('trap_escape',False)
    if type(escape) is not bool or (escape and variant!='neural'):
        raise ValueError('trap_escape must be boolean and is only supported for neural trials')
    hull_escape=options.get('hull_trap_escape',False)
    if type(hull_escape) is not bool or (hull_escape and (variant!='neural' or escape)):
        raise ValueError('hull_trap_escape requires a neural trial without legacy trap_escape')
    approach=options.get('contact_approach',False)
    if type(approach) is not bool or (approach and variant!='contact'):
        raise ValueError('contact_approach must be boolean and is only supported for contact trials')
    pose_search=options.get('contact_pose_search',False)
    if type(pose_search) is not bool or (pose_search and variant!='contact'):
        raise ValueError('contact_pose_search must be boolean and is only supported for contact trials')
    pressure=options.get('waypoint_pressure',False)
    if type(pressure) is not bool or (pressure and variant!='neural'):
        raise ValueError('waypoint_pressure must be boolean and is only supported for neural trials')
    crossing=options.get('crossing_pressure',False)
    if type(crossing) is not bool or (crossing and (variant!='neural' or pressure)):
        raise ValueError('crossing_pressure requires a neural trial without waypoint_pressure')
    if 'maze_route_model' in options:
        path=options['maze_route_model']
        if variant!='pure' or not isinstance(path,str) or not path:
            raise ValueError('maze_route_model requires a path and a pure trial')
        route=(ROOT/path).resolve()
        if not route.is_relative_to(ROOT) or not route.is_file():
            raise ValueError('maze route model must be an existing project file')
        options['maze_route_model']=route
    guard=options.get('neural_guard',False)
    if type(guard) is not bool or (guard and not options.get('maze_route_model')):
        raise ValueError('neural_guard requires a pure trial with a maze route model')
    shot=options.get('close_shot',False)
    if type(shot) is not bool or (shot and not options.get('maze_route_model')):
        raise ValueError('close_shot requires a pure trial with a maze route model')
    selected=variant_model(options,variant,model);selected=ROOT/selected
    return selected,options,evidence
