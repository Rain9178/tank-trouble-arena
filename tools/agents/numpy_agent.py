"""Reference local agent: weights stay on this computer; JSONL only on stdout."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.official_ai.pure_policy import PurePolicy
from tools.official_ai.agent_protocol import PROTOCOL,MAX_REQUEST,MAX_REPLY,encode_message
from src.neural.league_inputs import required_route
from dataclasses import asdict


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--maze-route',type=Path);args=parser.parse_args()
    actor=PurePolicy(args.model)
    if args.maze_route:
        from tools.official_ai.pure_maze import PureMazePolicy
        actor=PureMazePolicy(actor,args.maze_route)
    else:
        required_route(actor.model.metadata,None)
    while line:=sys.stdin.buffer.readline(MAX_REQUEST+1):
        if len(line)>MAX_REQUEST or not line.endswith(b'\n'):raise ValueError('request byte limit or partial record')
        request=json.loads(line)
        if request.get('protocol')!=PROTOCOL:raise ValueError('protocol mismatch')
        if request.get('type')=='hello':reply=dict(protocol=PROTOCOL,type='hello',name='NumPy pure actor',version='1',model_sha256=actor.sha256)
        elif request.get('type')=='observation':
            reply=dict(protocol=PROTOCOL,type='action',seq=request['seq'],round_id=request['round_id'],action=asdict(actor.step(None,request['snapshot'])))
        else:raise ValueError('unknown request type')
        sys.stdout.buffer.write(encode_message(reply,MAX_REPLY-1)+b'\n');sys.stdout.buffer.flush()


if __name__=='__main__':main()
