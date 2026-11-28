"""Bounded potential shaping and faster-win rewards; outcomes stay separate."""
import numpy as np


def navigation_potential(env,side=0):
    own=env.positions[:,side];enemy=env.positions[:,1-side];distance=np.linalg.norm(enemy-own,axis=-1)
    for lid,(cols,rows,table) in enumerate(env.navigation):
        ids=np.flatnonzero(env.layout_ids==lid)
        origin=np.floor(own[ids]/10).astype(int);target=np.floor(enemy[ids]/10).astype(int)
        oi=np.clip(origin[:,1],0,rows-1)*cols+np.clip(origin[:,0],0,cols-1)
        ti=np.clip(target[:,1],0,rows-1)*cols+np.clip(target[:,0],0,cols-1)
        hops=env.navigation_costs[lid][oi,ti]
        next_point=table[oi,ti];enemy_center=np.floor(enemy[ids]/10)*10+5
        routed=np.linalg.norm(next_point-own[ids],axis=-1)+np.maximum(0,hops-1)*10+np.linalg.norm(enemy[ids]-enemy_center,axis=-1)
        distance[ids]=np.where(hops>0,routed,distance[ids])
    aim=np.arctan2(enemy[:,0]-own[:,0],-(enemy[:,1]-own[:,1]))-env.angles[:,side]
    gap=np.abs((aim+np.pi)%(2*np.pi)-np.pi)/np.pi
    potential=-.25*np.clip(distance/160,0,1)-.05*gap
    return np.where(env.alive[:,side]&env.alive[:,1-side],potential,0).astype('float32')


def active_reward(previous_potential,next_potential,base_reward,done,time,max_seconds,gamma=.995):
    before=np.clip(previous_potential,-.3,0);after=np.where(done,0,np.clip(next_potential,-.3,0))
    speed_bonus=1+.5*(1-np.clip(np.asarray(time)/max_seconds,0,1))
    return (np.asarray(base_reward)*speed_bonus+gamma*after-before).astype('float32')


def decisive_reward(previous_potential, next_potential, outcome, done, censored,
                    time, max_seconds, hits, gamma=.995):
    """Reward early wins and real hits without rewarding delayed losses."""
    outcome, done, censored = map(np.asarray, (outcome, done, censored))
    speed = 1 + .5 * (1 - np.clip(np.asarray(time) / max_seconds, 0, 1))
    terminal = np.where(outcome > 0, speed, np.where(outcome < 0, -1., -.05))
    terminal = np.where(censored, -.14, terminal)
    before = np.clip(previous_potential, -.3, 0)
    after = np.where(done, 0, np.clip(next_potential, -.3, 0))
    reward = (np.where(done, terminal, 0) + gamma * after - before - .0002).astype(np.float32)
    for hit in hits:
        if hit['victim'] == 0:
            reward[hit['arena']] -= .16
        elif hit['shooter'] == 0:
            reward[hit['arena']] += .16
    return reward
