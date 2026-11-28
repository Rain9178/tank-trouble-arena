"""Swept circle contact with convex walls for the standard-shell simulator."""

import numpy as np


OBSERVED_PROJECTILE_MODE = 'observed-v1'
ROUNDED_CONTACT_MODE = 'observed-v2'
PROJECTILE_MODES = ('legacy', OBSERVED_PROJECTILE_MODE, ROUNDED_CONTACT_MODE)
STANDARD_RADIUS = .25
STANDARD_SPEED = 18.
STANDARD_MUZZLE = 2.5
# Effective face clearance recovered from recorded standard-shell ricochets.
WALL_CONTACT_ALLOWANCE = .005
# Snapshots retain a shell through the update that first takes its age over 10 s.
OBSERVED_LIFETIME = 10. + 1. / 60.


class PolygonSweep:
    """Precompute wall edges so only nearby polygons need a narrow-phase test."""

    def __init__(self, polygons):
        count = max(map(len, polygons))
        self.starts = np.zeros((len(polygons), count, 2))
        self.tangents = np.zeros_like(self.starts)
        self.normals = np.zeros_like(self.starts)
        self.lengths = np.zeros((len(polygons), count))
        self.bounds = np.zeros((len(polygons), 2, 2))
        for i, polygon in enumerate(polygons):
            points = np.asarray(polygon, dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
                raise ValueError('each wall needs at least three finite two-dimensional vertices')
            edges = np.roll(points, -1, axis=0) - points
            lengths = np.linalg.norm(edges, axis=1)
            area = np.sum(points[:, 0]*edges[:, 1] - points[:, 1]*edges[:, 0])
            if np.any(lengths < 1e-9) or abs(area) < 1e-9:
                raise ValueError('wall polygons must have distinct vertices and nonzero area')
            tangent = edges / lengths[:, None]
            normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=1) * np.sign(area)
            if ((points[None, :, :] - points[:, None, :]) * normal[:, None, :]).sum(axis=-1).max() > 1e-8:
                raise ValueError('wall polygons must be convex with vertices in perimeter order')
            n = len(points)
            self.starts[i, :n] = points
            self.tangents[i, :n] = tangent
            self.normals[i, :n] = normal
            self.lengths[i, :n] = lengths
            self.bounds[i] = [points.min(axis=0), points.max(axis=0)]

    def contact(self, origins, delta, radius, *, include_overlaps=False):
        """Return entry fractions and outward normals for a circle sweep."""
        end = origins + delta
        low, high = np.minimum(origins, end) - radius, np.maximum(origins, end) + radius
        rays, walls = np.nonzero(((high[:, None] >= self.bounds[None, :, 0]) &
                                 (low[:, None] <= self.bounds[None, :, 1])).all(axis=-1))
        hit = np.full(len(origins), np.inf)
        normal = np.zeros((len(origins), 2))
        if not len(rays):
            return hit, normal

        offset = origins[rays, None] - self.starts[walls]
        motion = delta[rays, None]
        tangent, face_normal, length = self.tangents[walls], self.normals[walls], self.lengths[walls]
        valid = length > 0
        approach = (motion * face_normal).sum(axis=-1)
        entering = approach < -1e-10
        perpendicular = (offset * face_normal).sum(axis=-1)
        face_t = (radius - perpendicular) / np.where(entering, approach, 1.)
        along_edge = ((offset + motion * face_t[..., None]) * tangent).sum(axis=-1)
        hits_face = (valid & entering & (face_t >= -1e-8) & (face_t <= 1.) &
                     (along_edge >= 0.) & (along_edge <= length))
        face_t = np.where(hits_face, np.maximum(0., face_t), np.inf)

        # A circle touching a polygon vertex reflects along the vertex-to-centre normal.
        motion_sq = (motion * motion).sum(axis=-1)
        projection = (offset * motion).sum(axis=-1)
        discriminant = projection**2 - motion_sq * ((offset * offset).sum(axis=-1) - radius**2)
        vertex_t = (-projection - np.sqrt(np.maximum(0., discriminant))) / np.maximum(motion_sq, 1e-20)
        hits_vertex = valid & (discriminant > 0.) & (vertex_t >= -1e-8) & (vertex_t <= 1.)
        vertex_t = np.where(hits_vertex, np.maximum(0., vertex_t), np.inf)
        vertex_normal = (offset + motion * np.where(hits_vertex, vertex_t, 0.)[..., None]) / radius

        candidates = np.concatenate((face_t, vertex_t), axis=1)
        feature = candidates.argmin(axis=1)
        time = candidates[np.arange(len(rays)), feature]
        if include_overlaps:
            inside = ((perpendicular <= 0.) | ~valid).all(axis=1)
            projection = np.clip((offset * tangent).sum(axis=-1), 0., length)
            gap = offset - projection[..., None] * tangent
            touches = (valid & ((gap * gap).sum(axis=-1) <= radius**2)).any(axis=1)
            time = np.where(inside | touches, 0., time)
        contacts = np.flatnonzero(np.isfinite(time))
        order = contacts[np.lexsort((time[contacts], rays[contacts]))]
        _, first = np.unique(rays[order], return_index=True)
        best = order[first]
        normals = np.concatenate((face_normal, vertex_normal), axis=1)
        hit[rays[best]] = time[best]
        normal[rays[best]] = normals[best, feature[best]]
        return hit, normal
