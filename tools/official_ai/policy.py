"""Use the local forward-model planner with screen-calibrated coarse units."""
from src.arena import Game,MapSpec,Rules,Bullet
from src.tactical import TacticalController

class ScreenPolicy:
    def __init__(self):
        self.controller=TacticalController(horizon=8)

    def decide(self,frame):
        rules=Rules(timeout=300, tank_radius=8, bullet_radius=2, speed=3.0,
                    turn=.13,bullet_speed=5,bullet_life=100,bounce_limit=20,cooldown=1)
        level=MapSpec('official screen estimate',frame.width,frame.height,
                      tuple(frame.walls),((frame.me.x,frame.me.y,frame.me.angle),
                                          (frame.enemy.x,frame.enemy.y,0)))
        model=Game(level,rules)
        model.bullets=[Bullet(x,y,vx/20,vy/20,1,80,age=10) for x,y,vx,vy in frame.bullets]
        return self.controller.decide(model,0)
