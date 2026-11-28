"""Read present local geometry, never opponent policy or future simulation state."""
import math
from pathlib import Path

VERSION = 'index-YEK2KFUM.js'


def validate_snapshot(s,allow_special=False):
    if not s or s.get('version') != VERSION or s.get('mode') != 'client local':
        return False
    if s.get('state') != 'in round' or (s.get('unsupported') and not allow_special) or len(s.get('tanks', [])) not in (1,2):
        return False
    if s.get('own_id') not in [t.get('id') for t in s['tanks']]:
        return False
    for t in s['tanks']:
        if (t.get('weapon') != -1 and not allow_special) or not all(math.isfinite(t.get(k, math.nan)) for k in ('x', 'y', 'angle')):
            return False
    for p in s.get('projectiles',[]):
        if not all(math.isfinite(p.get(k,math.nan)) for k in ('x','y','vx','vy','radius')):return False
    return True


class LocalReader:
    """CDP queries existing Phaser instances without installing hooks on live models."""
    def __init__(self, page):
        self.page = page
        self.session = page.context.new_cdp_session(page)
        self.objects = None
        self.source = Path(__file__).with_name('state_bridge.js').read_text(encoding='utf8')
        self.physics = Path(__file__).with_name('physics_bridge.js').read_text(encoding='utf8')
        self.circle_ctor=None
        self.physics_group=f'tank-physics-{id(self):x}'

    def read(self):
        if self.page.url.split('#')[0] != 'https://tanktrouble.com/game':
            return None
        if self.objects is None:
            proto = self.session.send('Runtime.evaluate', {'expression': 'Phaser.Game.prototype'})['result']['objectId']
            self.objects = self.session.send('Runtime.queryObjects', {'prototypeObjectId': proto})['objects']['objectId']
            self.session.send('Runtime.releaseObject', {'objectId': proto})
        result = self.session.send('Runtime.callFunctionOn', dict(objectId=self.objects,
                                  functionDeclaration=self.source, returnByValue=True))
        if result.get('exceptionDetails'):
            detail=result['exceptionDetails']
            raise RuntimeError(detail.get('exception',{}).get('description',detail.get('text','local observation failed')))
        return result['result'].get('value')

    def _circle_constructor(self):
        if self.circle_ctor:return self.circle_ctor
        discovery=self.physics_group+'-discovery'
        try:
            fn=self.session.send('Runtime.callFunctionOn',dict(objectId=self.objects,objectGroup=discovery,
                functionDeclaration="function(){const g=this.find(g=>(typeof g.parent==='string'?g.parent:g.parent?.id)==='game');return g.state.getCurrentState().gameController.getB2DWorld().constructor;}"))['result']['objectId']
            props=self.session.send('Runtime.getProperties',dict(objectId=fn,ownProperties=True))
            scopes=next(p['value']['objectId'] for p in props.get('internalProperties',[]) if p['name']=='[[Scopes]]')
            entries=self.session.send('Runtime.getProperties',dict(objectId=scopes,ownProperties=True))['result']
            for entry in entries:
                value=entry.get('value',{})
                if not entry['name'].isdigit() or 'Global' in value.get('description','') or not value.get('objectId'):continue
                bindings=self.session.send('Runtime.getProperties',dict(objectId=value['objectId'],ownProperties=True))['result']
                # Only the pinned public physics namespace/constructor is read.
                # Other module bindings are neither dereferenced nor logged.
                namespace=next((p['value']['objectId'] for p in bindings if p['name']=='L' and p.get('value',{}).get('objectId')),None)
                circle=next((p['value']['objectId'] for p in bindings if p['name']=='Yh' and p.get('value',{}).get('type')=='function'),None)
                if namespace:
                    result=self.session.send('Runtime.callFunctionOn',dict(objectId=namespace,objectGroup=self.physics_group,
                        functionDeclaration='function(){return this.Collision.Shapes.b2CircleShape;}'))['result']
                elif circle:
                    result=self.session.send('Runtime.callFunctionOn',dict(objectId=circle,objectGroup=self.physics_group,
                        functionDeclaration='function(){return this;}'))['result']
                else:continue
                if result.get('type')=='function':self.circle_ctor=result['objectId'];return self.circle_ctor
            raise RuntimeError('pinned circle physics constructor unavailable')
        finally:
            self.session.send('Runtime.releaseObjectGroup',dict(objectGroup=discovery))

    def forecast(self,own_id,actions,goal=None,horizon=.35,enemy_fire=None,own_fire=False,omit_projectiles=False):
        circle=self._circle_constructor()
        result=self.session.send('Runtime.callFunctionOn',dict(objectId=self.objects,
            functionDeclaration=self.physics,arguments=[{'value':dict(own_id=own_id,actions=actions,goal=goal,horizon=horizon,enemy_fire=enemy_fire or [],own_fire=own_fire,omit_projectiles=omit_projectiles)},{'objectId':circle}],returnByValue=True))
        if result.get('exceptionDetails'):
            raise RuntimeError(result['exceptionDetails'].get('exception',{}).get('description','physics forecast failed'))
        return result['result'].get('value')

    def close(self):
        if self.objects:
            self.session.send('Runtime.releaseObject', {'objectId': self.objects})
            self.objects = None
        self.session.send('Runtime.releaseObjectGroup',dict(objectGroup=self.physics_group))
        self.session.detach()
