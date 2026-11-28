use std::ops::{Div, Neg, Sub};
use std::slice::{from_raw_parts, from_raw_parts_mut};

trait Coordinate: Copy + From<f32> + PartialOrd + Sub<Output = Self> + Div<Output = Self> + Neg<Output = Self> {
    const ZERO: Self;
    const ONE: Self;
    const EPSILON: Self;
    const INF: Self;
    fn as_f32(self) -> f32;
}

impl Coordinate for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = 1e-9;
    const INF: Self = f32::INFINITY;
    fn as_f32(self) -> f32 { self }
}

impl Coordinate for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: Self = 1e-9;
    const INF: Self = f64::INFINITY;
    fn as_f32(self) -> f32 { self as f32 }
}

#[inline]
fn segment_entry<T: Coordinate, const F32_OFFSET: bool>(
    origin: &[T], delta: &[T], bounds: &[f32], padding: f32, epsilon: T,
) -> Option<(T, u8)> {
    let mut near = [-T::INF; 2];
    let mut far = [T::INF; 2];
    for axis in 0..2 {
        let mut lo = bounds[axis];
        let mut hi = bounds[axis + 2];
        if padding != 0.0 {
            lo -= padding;
            hi += padding;
        }
        // NumPy applies wall padding in float32 before promoting to the ray precision.
        let position = origin[axis];
        let direction = delta[axis];
        if direction > -epsilon && direction < epsilon {
            if position < T::from(lo) || position > T::from(hi) {
                return None;
            }
        } else {
            // NumPy completes bound-minus-position in its input precision before dividing.
            let offset = |bound: f32| if F32_OFFSET {
                T::from(bound - position.as_f32())
            } else {
                T::from(bound) - position
            };
            let q = offset(lo) / direction;
            let r = offset(hi) / direction;
            near[axis] = if q < r { q } else { r };
            far[axis] = if q > r { q } else { r };
        }
    }

    let axis = u8::from(near[1] > near[0]); // argmax uses the first axis on ties.
    let near = if near[0] > near[1] { near[0] } else { near[1] };
    let far = if far[0] < far[1] { far[0] } else { far[1] };
    let enter = if T::ZERO > near { T::ZERO } else { near };
    let leave = if T::ONE < far { T::ONE } else { far };
    (leave >= enter).then_some((enter, axis))
}

#[allow(clippy::too_many_arguments)]
unsafe fn nearest_wall<T: Coordinate, const F32_OFFSET: bool>(
    origins: *const T,
    origin_count: usize,
    changes: *const T,
    walls: *const f32,
    enabled: *const u8,
    batch: usize,
    query_count: usize,
    wall_count: usize,
    padding: f32,
    epsilon: T,
    fractions: *mut T,
    axes: *mut u8,
) {
    let ray_count = batch * query_count;
    let origins = from_raw_parts(origins, batch * origin_count * 2);
    let changes = from_raw_parts(changes, ray_count * 2);
    let walls = from_raw_parts(walls, batch * wall_count * 4);
    let fractions = from_raw_parts_mut(fractions, ray_count);
    let enabled = (!enabled.is_null()).then(|| from_raw_parts(enabled, ray_count));
    let mut axes = (!axes.is_null()).then(|| from_raw_parts_mut(axes, ray_count));
    let keep_first = axes.is_some();

    for row in 0..batch {
        let first_wall = row * wall_count * 4;
        let row_walls = &walls[first_wall..first_wall + wall_count * 4];
        for query in 0..query_count {
            let index = row * query_count + query;
            let mut best = T::INF;
            let mut axis = 0;
            if enabled.is_none_or(|mask| mask[index] != 0) {
                let origin_query = if origin_count == 1 { 0 } else { query };
                let origin_index = (row * origin_count + origin_query) * 2;
                let origin = &origins[origin_index..origin_index + 2];
                let delta = &changes[index * 2..index * 2 + 2];
                for bounds in row_walls.chunks_exact(4) {
                    if let Some((fraction, hit_axis)) = segment_entry::<T, F32_OFFSET>(origin, delta, bounds, padding, epsilon) {
                        // Projectile argmin keeps the first wall, including at a corner tie.
                        if fraction < best || (!keep_first && fraction == best) {
                            best = fraction;
                            axis = hit_axis;
                        }
                    }
                }
            }
            fractions[index] = best;
            if let Some(axes) = axes.as_deref_mut() {
                axes[index] = axis;
            }
        }
    }
}

macro_rules! export_nearest_wall {
    ($name:ident, $coordinate:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            origins: *const $coordinate,
            origin_count: usize,
            changes: *const $coordinate,
            walls: *const f32,
            enabled: *const u8,
            batch: usize,
            query_count: usize,
            wall_count: usize,
            padding: f32,
            f32_offset: u8,
            f32_delta: u8,
            fractions: *mut $coordinate,
            axes: *mut u8,
        ) {
            let epsilon = if f32_delta != 0 {
                <$coordinate>::from(1e-9_f32)
            } else {
                <$coordinate as Coordinate>::EPSILON
            };
            if f32_offset != 0 {
                nearest_wall::<$coordinate, true>(origins, origin_count, changes, walls, enabled, batch, query_count,
                                                   wall_count, padding, epsilon, fractions, axes);
            } else {
                nearest_wall::<$coordinate, false>(origins, origin_count, changes, walls, enabled, batch, query_count,
                                                    wall_count, padding, epsilon, fractions, axes);
            }
        }
    };
}

export_nearest_wall!(tta_nearest_wall_f32, f32);
export_nearest_wall!(tta_nearest_wall_f64, f64);

#[inline]
fn blocked_by_wall(position: &[f32], cosine: f32, sine: f32, walls: &[f32]) -> bool {
    let abs_cos = cosine.abs();
    let abs_sin = sine.abs();
    for (hx, hy, offset) in [(1.5, 2.0, 0.0), (0.35, 0.7, -2.0)] {
        let center_x = position[0] + -sine * offset;
        let center_y = position[1] + cosine * offset;
        for wall in walls.chunks_exact(4) {
            let dx = (wall[0] + wall[2]) / 2.0 - center_x;
            let dy = (wall[1] + wall[3]) / 2.0 - center_y;
            let wx = (wall[2] - wall[0]) / 2.0;
            let wy = (wall[3] - wall[1]) / 2.0;
            if dx.abs() < wx + abs_cos * hx + abs_sin * hy
                && dy.abs() < wy + abs_sin * hx + abs_cos * hy
                && (dx * cosine + dy * sine).abs() < hx + wx * abs_cos + wy * abs_sin
                && (-dx * sine + dy * cosine).abs() < hy + wx * abs_sin + wy * abs_cos
            {
                return true;
            }
        }
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn tta_blocked_walls(
    poses: *const f32,
    cosine: *const f32,
    sine: *const f32,
    walls: *const f32,
    batch: usize,
    wall_count: usize,
    blocked: *mut u8,
) {
    let poses = from_raw_parts(poses, batch * 4);
    let cosine = from_raw_parts(cosine, batch * 2);
    let sine = from_raw_parts(sine, batch * 2);
    let walls = from_raw_parts(walls, batch * wall_count * 4);
    let blocked = from_raw_parts_mut(blocked, batch * 2);
    for row in 0..batch {
        let start = row * wall_count * 4;
        let row_walls = &walls[start..start + wall_count * 4];
        for tank in row * 2..row * 2 + 2 {
            blocked[tank] = u8::from(blocked_by_wall(&poses[tank * 2..tank * 2 + 2], cosine[tank], sine[tank], row_walls));
        }
    }
}

#[no_mangle]
pub extern "C" fn tta_native_arena_abi() -> u32 {
    2
}
