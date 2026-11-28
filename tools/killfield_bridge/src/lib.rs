//! Project FastArena state into the pinned Killfield engine for decisions.
//! Match simulation and scoring stay in FastArena.

use std::{slice, sync::Arc};

use kf_engine::constants as c;
use kf_engine::duel::{apply_duel_action, inflated_boxes};
use kf_engine::duel_obs::{encode, DuelObservation, SeatHistory, BULLET_SLOTS, DODGE_DIM,
                          DODGE_OFFSET, OBS_DIM, OBS_SCHEMA_VERSION};
use kf_engine::game::{norm_rot, Bullet, Game};
use kf_engine::maze::{calc_distances, find_dead_ends, Maze, WallGrid};
use kf_engine::sandbox::OppModel;
use kf_engine::score::{dodge_safety, CANDIDATES, DODGE_HORIZON};
use kf_engine::teacher::KillFieldAgent;

const SCALE: f64 = 50.0;
const TANK_WIDTH: usize = 9;
const BULLET_WIDTH: usize = 7;

pub struct Layout {
    template: Game,
    boxes: Arc<Vec<[f64; 4]>>,
}

pub struct Lane {
    game: Game,
    boxes: Arc<Vec<[f64; 4]>>,
    previous_pose: [[f64; 3]; 2],
    history: SeatHistory,
    seat: usize,
    planner: Option<KillFieldAgent>,
}

#[no_mangle]
pub extern "C" fn tta_kf_schema() -> u32 {
    OBS_SCHEMA_VERSION
}

/// The caller provides w*h pairs of bottom/left flags and wall_count strokes.
#[no_mangle]
pub unsafe extern "C" fn tta_kf_layout(
    w: usize, h: usize, cells: *const u8, wall_count: usize, walls: *const f64,
    half_thickness: f64,
) -> *mut Layout {
    let flags = slice::from_raw_parts(cells, w * h * 2);
    let walls = slice::from_raw_parts(walls, wall_count * 4);
    let maze = Maze { w, h, cells: flags.chunks_exact(2).map(|p| [1, p[0], p[1]]).collect() };
    let reachable: Vec<_> = (0..w).flat_map(|x| (0..h).map(move |y| (x, y))).collect();
    let distances = reachable.iter().map(|&(x, y)| Some(calc_distances(&maze, x, y))).collect();
    let walls: Vec<_> = walls.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect();
    let mut game = Game::new(0, 2);
    game.dead_ends = Arc::new(find_dead_ends(&maze, &reachable, c::MAXDEADENDPENALTY));
    game.reachable_index = Arc::new((0..w * h).collect());
    game.reachable = Arc::new(reachable);
    game.distances_for_maze = Arc::new(distances);
    game.scale = SCALE;
    game.maze = Arc::new(maze);
    game.wall_grid = Arc::new(WallGrid::new(&walls, half_thickness, SCALE));
    game.walls = Arc::new(walls);
    game.wall_half_t = half_thickness;
    for tank in &mut game.tanks {
        tank.forward_speed = c::TANK_FORWARD_SPEED_BASE;
        tank.backup_speed = c::TANK_BACKUP_SPEED_BASE;
        tank.display_scale = c::TANK_DISPLAY_SCALE_FACTOR * SCALE;
    }
    let boxes = Arc::new(inflated_boxes(&game));
    Box::into_raw(Box::new(Layout { template: game, boxes }))
}

#[no_mangle]
pub unsafe extern "C" fn tta_kf_layout_free(layout: *mut Layout) {
    drop(Box::from_raw(layout));
}

#[no_mangle]
pub unsafe extern "C" fn tta_kf_lane(layout: *const Layout, seat: usize, use_planner: bool) -> *mut Lane {
    let layout = &*layout;
    let planner = use_planner.then(|| {
        let mut agent = KillFieldAgent::new(seat, if seat == 0 { 7 } else { 11 });
        agent.ray_count = 512;
        agent.opp_model = OppModel::L1;
        agent
    });
    Box::into_raw(Box::new(Lane {
        game: layout.template.clone(),
        boxes: layout.boxes.clone(),
        previous_pose: [[0.0; 3]; 2],
        history: SeatHistory::default(),
        seat,
        planner,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn tta_kf_lane_free(lane: *mut Lane) {
    drop(Box::from_raw(lane));
}

/// Tank rows contain x/y/rotation, one source frame of displacement, alive,
/// trigger released and last input. Shell rows use source bullet substeps.
#[no_mangle]
pub unsafe extern "C" fn tta_kf_state(
    lane: *mut Lane, frame: i64, end_count: i32, frozen: bool,
    tanks: *const f64, count: usize, bullets: *const f64,
) {
    let lane = &mut *lane;
    let game = &mut lane.game;
    let tanks = slice::from_raw_parts(tanks, 2 * TANK_WIDTH);
    let bullets = slice::from_raw_parts(bullets, count * BULLET_WIDTH);
    game.frame = frame;
    game.round_start_frame = 0;
    game.end_count = end_count;
    game.frozen = frozen;
    game.alive_count = 0;
    for (index, row) in tanks.chunks_exact(TANK_WIDTH).enumerate() {
        apply_duel_action(game, index, row[8] as u16);
        let tank = &mut game.tanks[index];
        (tank.x, tank.y, tank.rotation) = (row[0], row[1], norm_rot(row[2]));
        lane.previous_pose[index] = [row[0] - row[3], row[1] - row[4], norm_rot(row[2] - row[5])];
        tank.alive = row[6] != 0.0;
        tank.trigger_released = row[7] != 0.0;
        tank.bullets_fired = 0;
        game.alive_count += tank.alive as i32;
        game.tank_fields[index] = ((tank.x / SCALE).floor() as i64, (tank.y / SCALE).floor() as i64);
    }
    game.bullets.clear();
    game.bullet_depth = count as u32;
    for (index, row) in bullets.chunks_exact(BULLET_WIDTH).enumerate() {
        let owner = row[5] as usize;
        game.tanks[owner].bullets_fired += 1;
        game.bullets.push(Bullet {
            id: index as u32 + 1, owner, x: row[0], y: row[1], x_speed: row[2], y_speed: row[3],
            lifetime: row[4] as i32, deadly: c::BULLETDEADLY, has_bounced: row[6] != 0.0,
            removed: false, just_created: false, injected: false,
        });
    }
}

/// Return the same lookahead features and mask that Hybrid gets in the browser.
#[no_mangle]
pub unsafe extern "C" fn tta_kf_observation(lane: *const Lane, out: *mut f32) {
    let lane = &*lane;
    let mut obs = DuelObservation::default();
    encode(&lane.game, lane.seat, &lane.previous_pose, &lane.boxes, &lane.history, &mut obs);
    let dodge = dodge_safety(&lane.game, lane.seat, DODGE_HORIZON);
    obs.values[DODGE_OFFSET..DODGE_OFFSET + DODGE_DIM].copy_from_slice(&dodge);
    let out = slice::from_raw_parts_mut(out, OBS_DIM + BULLET_SLOTS);
    out[..OBS_DIM].copy_from_slice(&obs.values);
    for (to, from) in out[OBS_DIM..].iter_mut().zip(obs.bullet_mask) {
        *to = from as u8 as f32;
    }
}

#[no_mangle]
pub unsafe extern "C" fn tta_kf_record(lane: *mut Lane, action: u16) {
    let history = &mut (*lane).history;
    history.record(action);
    history.frames = history.frames.saturating_add(1);
}

#[no_mangle]
pub unsafe extern "C" fn tta_kf_plan(lane: *mut Lane) -> u16 {
    let lane = &mut *lane;
    let action = lane.planner.as_mut().unwrap().act(&lane.game);
    CANDIDATES.iter().position(|&candidate| candidate == action).unwrap() as u16
}
