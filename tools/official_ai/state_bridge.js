function () {
    const game = this.find(g => (typeof g.parent === 'string' ? g.parent : g.parent?.id) === 'game');
    if (!game || game.state.current !== 'Game') return null;
    const ui = game.state.getCurrentState(), gc = ui.gameController;
    // BOOT_CAMP (1) is local-only. Online controllers have no local gameMode.
    if (!gc || gc.model.mode !== 1 || gc.gameMode?.getMode() !== 1) return null;
    const script = [...document.scripts].find(s => /\/index-[^/]+\.js$/.test(s.src));
    const version = script?.src.split('/').pop();
    const rc = gc.roundController;
    if (!rc) return null;
    if (gc.model.getState() !== 'in round') {
        return {version,mode:'client local',state:gc.model.getState(),own_id:null,
            round_id:gc.getRoundId(),tanks:[],walls:[],projectiles:[],unsupported:[],
            scores:Object.values(gc.model.scores).map(s=>s.getScoreState().toObject()),now:performance.now()/1000};
    }
    const tanks = gc.getTanks();
    const polygon = (fixture, body, world) => {
        const shape = fixture.GetShape();
        if (!shape.GetVertices) return null;
        return shape.GetVertices().slice(0, shape.GetVertexCount()).map(v => {
            const p = world ? body.GetWorldPoint(v) : v;
            return [p.x, p.y];
        });
    };
    const tankList = Object.values(tanks).map(t => {
        const body = t.getB2DBody(), p = body.GetPosition(), v = body.GetLinearVelocity();
        const weapon = gc.getActiveWeapon(t.getPlayerId());
        const shapes = [];
        for (let f = body.GetFixtureList(); f; f = f.GetNext()) shapes.push(polygon(f, body, false));
        return {id: t.getPlayerId(), x: p.x, y: p.y, angle: body.GetAngle(),
            vx: v.x, vy: v.y, angular: body.GetAngularVelocity(), locked: t.getLocked(),
            weapon: weapon?.getType(), shapes: shapes.filter(Boolean)};
    });
    const projectiles = Object.values(gc.getProjectiles()).map(p => {
        const b = p.getB2DBody(), pos = b.GetPosition(), vel = b.GetLinearVelocity();
        return {id:p.getId(), owner:p.getPlayerId(), type:p.getType(),
            x:pos.x, y:pos.y, vx:vel.x, vy:vel.y, deadly:p.isDeadlyToOwner(),
            age:p.getTimeAlive(), radius:b.GetFixtureList().GetShape().GetRadius()};
    });
    const walls = [];
    for (let b = gc.getB2DWorld().GetBodyList(); b; b = b.GetNext()) {
        if (b.GetType() !== 0) continue;
        for (let f = b.GetFixtureList(); f; f = f.GetNext()) {
            const p = polygon(f, b, true);
            if (p) walls.push(p);
        }
    }
    const panel = this.find(g => (typeof g.parent === 'string' ? g.parent : g.parent?.id) === 'playerPanel')?.state.getCurrentState();
    const ownIds = (panel?.localPlayerIds || []).filter(id => id in gc.model.activePlayers);
    const unsupported = [];
    if (projectiles.some(p => p.type !== -1)) unsupported.push('special projectile');
    if (Object.keys(gc.getTraps()).length) unsupported.push('trap');
    const upgrades = rc.model.getUpgrades ? Object.values(rc.model.getUpgrades()) : [];
    if (upgrades.length) unsupported.push('upgrade');
    return {version, mode:'client local', state:gc.model.getState(),
        own_id:ownIds.length === 1 ? ownIds[0] : null, round_id:gc.getRoundId(),
        tanks:tankList, projectiles, walls, unsupported,
        upgrades:upgrades.map(u=>({owner:u.getPlayerId(),type:u.getType()})),
        scores:Object.values(gc.model.scores).map(s=>s.getScoreState().toObject()),
        names:ui.tankNameGroup.children.filter(n=>n.playerId).map(n=>({id:n.playerId,name:n.tankName?.text})),
        now:performance.now()/1000, roundEnded:ui.roundEnded};
}
