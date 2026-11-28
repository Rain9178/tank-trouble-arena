"""One launch surface, immutable model files and explicit candidate labels."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
LABELS={'strong':'规则混合版','neural':'神经网络混合版','pure':'纯神经网络版','contact':'错位贴身版','external':'本地自制AI','human':'玩家手动参赛','vision':'旧视觉版'}


def settings():
    p=ROOT/'configs/neural-ai.json'
    config=json.loads(p.read_text(encoding='utf8')) if p.exists() else {}
    return dict(default_variant=config.get('default_variant','strong'),model=ROOT/config.get('model','models/neural/bc-v1.npz'),pure_model=ROOT/config.get('pure_model',config.get('model','models/neural/bc-v1.npz')),blend=config.get('blend',.75),
                horizon=config.get('horizon',.55),shot_horizon=config.get('shot_horizon',config.get('horizon',.55)),margin=config.get('margin',1.),learned_fire=config.get('learned_fire',False),
                fire_model=ROOT/config.get('fire_model','models/neural/ppo-v3.npz'),fire_options=config.get('fire_options',{}),external_config=ROOT/config.get('external_config','configs/local-agent.json'),
                report=config.get('report','reports/neural-ai-2026-11-21/index.html'))


def variant_model(config,variant,override=None):
    return Path(override or (config.get('pure_model',config['model']) if variant=='pure' else config['model']))
