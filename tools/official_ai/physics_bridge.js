function (options, CircleCtor) {
    const started=performance.now();
    const game=this.find(g=>(typeof g.parent==='string'?g.parent:g.parent?.id)==='game');
    const gc=game?.state.getCurrentState()?.gameController;
    const version=[...document.scripts].find(s=>/\/index-[^/]+\.js$/.test(s.src))?.src.split('/').pop();
    if (!gc || gc.model.mode!==1 || gc.gameMode?.getMode()!==1 || version!=='index-YEK2KFUM.js') return null;
    const live=gc.getB2DWorld();
    if (!live) return null;
    const tanks=Object.values(gc.getTanks());
    const own=tanks.find(t=>t.getPlayerId()===options.own_id);
    if (!own) return null;
    const allProjectiles=Object.values(gc.getProjectiles());
    const projectiles=options.omit_projectiles?[]:allProjectiles;
    const tankMap=new Map(tanks.map(t=>[t.getB2DBody(),t]));
    const bulletMap=new Map(allProjectiles.map(p=>[p.getB2DBody(),p]));
    if(typeof CircleCtor!=='function')return null;
    const bodies=[];
    for(let b=live.GetBodyList();b;b=b.GetNext()) if(b.GetFixtureList()) bodies.push(b);
    const fingerprint=()=>{
        const state=[];
        for(let b=live.GetBodyList();b;b=b.GetNext()){
            const fixtures=[];
            for(let f=b.GetFixtureList();f;f=f.GetNext()){
                const shape=f.GetShape(),filter=f.GetFilterData();
                fixtures.push([shape.GetType(),shape.GetRadius?.()??shape.m_radius??null,shape.GetVertices?shape.GetVertices().slice(0,shape.GetVertexCount()).map(v=>[v.x,v.y]):null,
                    filter.categoryBits,filter.maskBits,filter.groupIndex,f.IsSensor(),f.GetDensity(),f.GetFriction(),f.GetRestitution()]);
            }
            state.push([b.GetType(),b.GetPosition().x,b.GetPosition().y,b.GetAngle(),b.GetLinearVelocity().x,b.GetLinearVelocity().y,b.GetAngularVelocity(),fixtures]);
        }
        return JSON.stringify([live.GetBodyCount(),live.GetJointCount(),state]);
    };
    const before=fingerprint(), predictions=[];
    const assumptions=(options.enemy_fire||[]).length?[false,true]:[false];
    const requests=options.actions.flatMap(action=>assumptions.map(enemyShot=>({action,enemyShot})));
    for(const request of requests) {
        const action=request.action;
        const zero=own.getB2DBody().GetPosition().Copy();zero.x=zero.y=0;
        const world=new live.constructor(zero,true);
        const dynamic=[], tankCopies=new Map(), bulletCopies=[];
        let mine=null;
        for(const original of bodies) {
            if(options.omit_projectiles&&bulletMap.has(original))continue;
            const def=original.GetDefinition();
            // GetDefinition.position aliases the live vector in this engine.
            // Every mutable vector and shape is copied before creating a body.
            def.position=original.GetPosition().Copy();
            def.linearVelocity=original.GetLinearVelocity().Copy();def.userData=null;
            const copy=world.CreateBody(def),t=tankMap.get(original),p=bulletMap.get(original);
            const tag=t?{kind:'tank',id:t.getPlayerId()}:p?{kind:'bullet',owner:p.getPlayerId(),deadly:p.isDeadlyToOwner(),age:p.getTimeAlive(),speed:Math.hypot(p.getSpeedX(),p.getSpeedY())}:{kind:original.GetType()===0?'wall':'other'};
            copy.SetUserData(tag);
            for(let f=original.GetFixtureList();f;f=f.GetNext()) {
                copy.CreateFixture({shape:f.GetShape().Copy(),density:f.GetDensity(),friction:f.GetFriction(),
                    restitution:f.GetRestitution(),isSensor:f.IsSensor(),filter:f.GetFilterData(),userData:tag});
            }
            if(t) {
                tankCopies.set(t.getPlayerId(),copy);
                if(t===own) mine=copy;
                const v=original.GetLinearVelocity(),a=original.GetAngle();
                dynamic.push({body:copy,speed:v.x*Math.sin(a)-v.y*Math.cos(a),angular:original.GetAngularVelocity(),own:t===own,locked:t.getLocked()});
            }
            if(p)bulletCopies.push(copy);
        }
        function addShot(id){
                const tank=tanks.find(t=>t.getPlayerId()===id),body=tankCopies.get(id);
                if(!tank||!body||tank.getLocked()||gc.getActiveWeapon(id)?.getType()!==-1||projectiles.filter(p=>p.getPlayerId()===id&&p.getType()===-1).length>=5)return false;
                const a=body.GetAngle(),p=body.GetPosition();
                const def=body.GetDefinition();def.position=p.Copy();def.position.x+=Math.sin(a)*2.5;def.position.y-=Math.cos(a)*2.5;
                def.linearVelocity=body.GetLinearVelocity().Copy();def.linearVelocity.x=Math.sin(a)*18;def.linearVelocity.y=-Math.cos(a)*18;
                def.type=2;def.bullet=true;def.fixedRotation=true;def.angle=0;def.angularVelocity=0;def.linearDamping=0;def.angularDamping=0;def.active=true;def.awake=true;
                const tag={kind:'bullet',owner:id,deadly:false,age:0,speed:18,hypothetical:true};def.userData=tag;
                const shot=world.CreateBody(def),filter=body.GetFixtureList().GetFilterData();
                filter.categoryBits=4;filter.maskBits=1|2|32|64;filter.groupIndex=0;
                shot.SetUserData(tag);shot.CreateFixture({shape:new CircleCtor(.25),density:.01,friction:0,restitution:1,isSensor:false,filter,userData:tag});
                bulletCopies.push(shot);return true;
        }
        let assumedEnemyShots=0;
        if(request.enemyShot){
            for(const id of options.enemy_fire||[])if(addShot(id))assumedEnemyShots++;
        }
        const ownShotTested=!!options.own_fire&&addShot(options.own_id);
        const killed=new Set();
        world.SetContactListener({BeginContact(){},EndContact(){},PostSolve(){},PreSolve(c){
            if(!c.IsTouching())return;
            const a=c.GetFixtureA().GetUserData(),b=c.GetFixtureB().GetUserData();
            const p=a.kind==='bullet'?a:b.kind==='bullet'?b:null;
            if(!p)return;
            if(p.spent){c.SetEnabled(false);return;}
            const other=p===a?b:a;
            if(other.kind==='wall')p.deadly=true;
            if(other.kind==='tank'){
                if(p.deadly||p.owner!==other.id){killed.add(other.id);p.spent=true;}
                c.SetEnabled(false);
            }
        }});
        const origin=mine.GetPosition().Copy(),startAngle=mine.GetAngle();
        const dt=1/60,steps=Math.ceil(Math.min(.6,options.horizon||.35)/dt);
        let minimumClearance=10,survivalSeconds=0;
        for(let tick=0;tick<steps;tick++) {
            for(const d of dynamic){
                if(d.retired)continue;
                const a=d.body.GetAngle();
                const speed=d.locked?0:d.own?(action.move>0?15.95:action.move<0?-12.8:0):d.speed;
                const v=d.body.GetLinearVelocity().Copy();v.x=Math.sin(a)*speed;v.y=-Math.cos(a)*speed;
                d.body.SetLinearVelocity(v);
                d.body.SetAngularVelocity(d.locked?0:d.own?(tick*dt<(action.turn_seconds??.12)?action.turn*5:0):d.angular);
            }
            world.Step(dt,10,10);world.ClearForces();
            survivalSeconds=(tick+1)*dt;
            const mp=mine.GetPosition();
            for(const b of bulletCopies){
                const tag=b.GetUserData();if(tag.retired||tag.spent||(!tag.deadly&&tag.owner===options.own_id))continue;
                const p=b.GetPosition(),r=b.GetFixtureList()?.GetShape().GetRadius?.()||.25;
                minimumClearance=Math.min(minimumClearance,Math.max(0,Math.hypot(p.x-mp.x,p.y-mp.y)-2.5-r));
            }
            for(const d of dynamic)if(!d.retired&&killed.has(d.body.GetUserData().id)){d.retired=true;world.DestroyBody(d.body);}
            for(const b of bulletCopies){
                const tag=b.GetUserData();if(tag.retired)continue;tag.age+=dt;
                if(tag.spent||tag.age>=10){tag.retired=true;world.DestroyBody(b);continue;}
                const v=b.GetLinearVelocity().Copy(),speed=Math.hypot(v.x,v.y);
                if(speed>0){v.x*=tag.speed/speed;v.y*=tag.speed/speed;b.SetLinearVelocity(v);}
            }
            if(killed.has(options.own_id))break;
        }
        const end=mine.GetPosition();
        predictions.push({move:action.move,turn:action.turn,turn_seconds:action.turn?(action.turn_seconds??.12):0,dead:killed.has(options.own_id),
            x:end.x,y:end.y,angle:mine.GetAngle(),distance:Math.hypot(end.x-origin.x,end.y-origin.y),
            progress:options.goal?Math.hypot(origin.x-options.goal[0],origin.y-options.goal[1])-Math.hypot(end.x-options.goal[0],end.y-options.goal[1]):Math.hypot(end.x-origin.x,end.y-origin.y),
            killed:[...killed],enemy_fired:request.enemyShot,assumed_enemy_shots:assumedEnemyShots,own_shot_tested:ownShotTested});
        predictions[predictions.length-1].clearance=minimumClearance;
        predictions[predictions.length-1].survival_seconds=survivalSeconds;
        // Clone has no live event listener, game object, or joint references.
    }
    const combined=options.actions.map(a=>{
        const cases=predictions.filter(p=>p.move===a.move&&p.turn===a.turn);
        const worst=cases.reduce((x,y)=>x.progress<y.progress?x:y);
        return {...worst,dead:cases.some(p=>p.dead),clearance:Math.min(...cases.map(p=>p.clearance)),survival_seconds:Math.min(...cases.map(p=>p.survival_seconds)),hypotheses:cases.map(p=>({enemy_fired:p.enemy_fired,dead:p.dead,progress:p.progress})),assumed_enemy_shots:Math.max(...cases.map(p=>p.assumed_enemy_shots)),own_shot_tested:cases.every(p=>p.own_shot_tested)};
    });
    return {version,round_id:gc.getRoundId(),live_unchanged:before===fingerprint(),forecast_scenarios:assumptions.length,
        predictions:combined,test_only:!!options.omit_projectiles,own_shot_tested:!!options.own_fire&&combined.every(p=>p.own_shot_tested),elapsed_ms:performance.now()-started,model:'isolated same Box2D engine; fresh contacts; pinned standard bullet constructor; optional own shot and worst of no enemy fire / one legal standard shot'};
}
