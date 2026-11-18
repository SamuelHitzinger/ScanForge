"""Research surface association with bounded tangent matching and angular margins."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SurfaceMapTolerance:
    voxel_m: float = .01
    tangent_m: float = .013
    normal_offset_m: float = .004
    normal_angle_deg: float = 25.
    max_layers: int = 4
    max_anchors: int = 30_000
    view_separation_deg: float = 25.
    minimum_baseline_m: float = .01
    maximum_incidence_deg: float = 70.
    minimum_support_per_green_direction: int = 1
    direction_reservoir_slots: int = 0


class UncertainSurfaceMap:
    """Known patches retain separate normals and angular lower-bound evidence."""

    def __init__(self, tolerance=None):
        self.config = tolerance or SurfaceMapTolerance()
        cap = self.config.max_anchors
        slots = max(3, self.config.direction_reservoir_slots)
        self.points = np.empty((cap, 3))
        self.normals = np.empty((cap, 3))
        self.centres = np.zeros((cap, slots, 3))
        self.view_uncertainty = np.zeros((cap, slots))
        self.state = np.zeros(cap, np.uint8)
        self.support = np.zeros((cap, slots), np.uint8)
        self.slots = np.zeros(cap, np.uint8)
        self.layers = defaultdict(list)
        self.count = 0
        self.ambiguous_samples = 0
        self.confidence_pauses = 0

    def keys(self, points):
        return np.floor(points / self.config.voxel_m).astype(int)

    def association(self, P, N):
        c = self.config
        match = np.full(len(P), -1, int)
        ambiguous = np.zeros(len(P), bool)
        if not self.count or not len(P):
            return match, ambiguous
        tree = cKDTree(self.points[:self.count])
        neighbors = min(self.count, 12)
        _, entries = tree.query(P, k=np.arange(1, 1 + neighbors), distance_upper_bound=math.hypot(c.tangent_m, c.normal_offset_m))
        plausible = entries < self.count
        ii = np.minimum(entries, self.count - 1)
        delta = P[:, None] - self.points[ii]
        surface_normal = self.normals[ii]
        cosine = np.einsum("ij,ikj->ik", N, surface_normal)
        signed = np.einsum("ikj,ikj->ik", delta, surface_normal)
        length2 = (delta ** 2).sum(axis=2)
        tangent = np.sqrt(np.maximum(length2 - signed ** 2, 0))
        distinct_cells = np.abs(self.keys(P)[:, None] - self.keys(self.points[ii])).max(axis=2) <= 1
        cosine_min = math.cos(math.radians(c.normal_angle_deg))
        plausible &= distinct_cells & (cosine >= cosine_min) & (np.abs(signed) <= c.normal_offset_m) & (tangent <= c.tangent_m)
        cost = (tangent / c.tangent_m) ** 2 + (signed / c.normal_offset_m) ** 2 + (1 - cosine) / (1 - cosine_min)
        order = np.argsort(np.where(plausible, cost, np.inf), axis=1)
        rows = np.arange(len(P))
        best = order[:, 0]
        usable = plausible[rows, best]
        if neighbors > 1:
            rival = order[:, 1]
            best_layer, rival_layer = ii[rows, best], ii[rows, rival]
            best_normal, rival_normal = self.normals[best_layer], self.normals[rival_layer]
            same_layer = ((best_normal * rival_normal).sum(axis=1) >= math.cos(math.radians(16)))
            layer_delta = self.points[best_layer] - self.points[rival_layer]
            same_layer &= np.abs((layer_delta * best_normal).sum(axis=1)) <= .003
            similar = cost[rows, rival] <= cost[rows, best] + .22
            ambiguous = usable & plausible[rows, rival] & similar & ~same_layer
        accept = usable & ~ambiguous
        match[accept] = ii[rows[accept], best[accept]]
        return match, ambiguous

    def _seed(self, point, normal, key):
        c = self.config
        layers = self.layers[key]
        if layers:
            ids = np.asarray(layers)
            dot = self.normals[ids] @ normal
            signed = ((point - self.points[ids]) * self.normals[ids]).sum(axis=1)
            similar = (dot >= math.cos(math.radians(c.normal_angle_deg))) & (np.abs(signed) <= c.normal_offset_m)
            if similar.any():
                return int(ids[np.flatnonzero(similar)[0]])
        if len(layers) >= c.max_layers or self.count == c.max_anchors:
            return -1
        i = self.count
        self.count += 1
        self.points[i], self.normals[i] = point, normal
        layers.append(i)
        return i

    def _record_reservoir(self, ids, rays, length, camera, uncertainty):
        """Retain actual viewpoints independent of any requested grading margin."""
        slots = self.config.direction_reservoir_slots
        n = len(ids)
        if n == 0:
            return
        old_rays = self.centres[ids] - self.points[ids, None]
        directions = old_rays / np.maximum(np.linalg.norm(old_rays, axis=2, keepdims=True), 1e-10)
        current = rays / length[:, None]
        active = np.arange(slots)[None] < self.slots[ids, None]
        similarities = np.einsum("ij,ikj->ik", current, directions)
        nearest = np.argmax(np.where(active, similarities, -2), axis=1)
        local = np.arange(n)
        near = (self.slots[ids] > 0) & (similarities[local, nearest] >= math.cos(math.radians(12)))
        confirmed = self.support[ids[near], nearest[near]]
        self.support[ids[near], nearest[near]] += confirmed < 250
        room = ~near & (self.slots[ids] < slots)
        position = self.slots[ids].astype(int)
        self.slots[ids[room]] += 1
        full = np.flatnonzero(~near & ~room)
        if len(full):
            options = np.concatenate([directions[full], current[full, None]], axis=1)
            crossing = options @ options.transpose(0, 2, 1)
            diagonal = np.arange(slots + 1)
            crossing[:, diagonal, diagonal] = -2
            pair = crossing.reshape(len(full), -1).argmax(axis=1)
            left, right = pair // (slots + 1), pair % (slots + 1)
            crowding = np.maximum(crossing, 0).sum(axis=2)
            rows = np.arange(len(full))
            removed = np.where(crowding[rows, left] >= crowding[rows, right], left, right)
            position[full] = removed
        admit = ~near & (position < slots)
        self.centres[ids[admit], position[admit]] = camera
        self.view_uncertainty[ids[admit], position[admit]] = uncertainty
        self.support[ids[admit], position[admit]] = 1

        centers = self.centres[ids]
        rays = centers - self.points[ids, None]
        directions = rays / np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-10)
        cosine = directions @ directions.transpose(0, 2, 1)
        span = np.linalg.norm(centers[:, :, None] - centers[:, None, :], axis=3)
        u = self.view_uncertainty[ids]
        required = np.deg2rad(self.config.view_separation_deg + u[:, :, None] + u[:, None, :])
        active = np.arange(slots)[None] < self.slots[ids, None]
        pairs = ((cosine <= np.cos(required)) & (span >= self.config.minimum_baseline_m)
                 & active[:, :, None] & active[:, None, :])
        grade = np.where(pairs.any(axis=(1, 2)), 2, 1)
        eligible = self.support[ids] >= self.config.minimum_support_per_green_direction
        confirmed_edges = pairs & eligible[:, :, None] & eligible[:, None, :]
        # An edge whose endpoints share another qualified neighbor closes
        # a triangle. The physical baseline gate keeps diagonal entries zero.
        triangle = (confirmed_edges & (confirmed_edges @ confirmed_edges)).any(axis=(1, 2))
        grade[triangle] = 3
        self.state[ids] = np.maximum(self.state[ids], grade)

    def add(self, P, N, camera, *, tracking=True, normal_uncertainty_deg=0., view_uncertainty_deg=0.):
        if not tracking or not (0 <= normal_uncertainty_deg < 45.) or not (0 <= view_uncertainty_deg < 45.):
            self.confidence_pauses += 1
            return
        c = self.config
        ids, ambiguous = self.association(P, N)
        self.ambiguous_samples += int(ambiguous.sum())
        missing = np.flatnonzero((ids < 0) & ~ambiguous)
        cells = self.keys(P[missing])
        for k, row in enumerate(missing):
            ids[row] = self._seed(P[row], N[row], tuple(cells[k]))
        ids = np.unique(ids[ids >= 0])
        rays = camera - self.points[ids]
        length = np.linalg.norm(rays, axis=1)
        cosine = np.einsum("ij,ij->i", rays, self.normals[ids]) / np.maximum(length, 1e-10)
        good = (length > 0) & (cosine > math.cos(math.radians(c.maximum_incidence_deg - normal_uncertainty_deg)))
        ids, rays, length = ids[good], rays[good], length[good]
        if self.config.direction_reservoir_slots:
            self._record_reservoir(ids, rays, length, camera, view_uncertainty_deg)
            return
        stage = self.state[ids]
        for slot in range(3):
            retained = stage > slot
            subset = ids[retained]
            old_rays = self.centres[subset, slot] - self.points[subset]
            dot = np.einsum("ij,ij->i", rays[retained], old_rays)
            denominator = length[retained] * np.linalg.norm(old_rays, axis=1)
            confirmed = subset[(dot >= math.cos(math.radians(12)) * denominator) & (denominator > 0)]
            self.support[confirmed, slot] += self.support[confirmed, slot] < 250
        for level in range(3):
            chosen = stage == level
            selected = ids[chosen]
            if level and len(selected):
                previous = self.centres[selected, :level]
                other_rays = previous - self.points[selected, None]
                denominator = length[chosen, None] * np.linalg.norm(other_rays, axis=2)
                dot = np.einsum("ij,ikj->ik", rays[chosen], other_rays)
                angular_lower_bound = c.view_separation_deg + view_uncertainty_deg + self.view_uncertainty[selected, :level]
                safe = ((dot <= np.cos(np.deg2rad(angular_lower_bound)) * denominator)
                        & (np.linalg.norm(camera - previous, axis=2) >= c.minimum_baseline_m)).all(axis=1)
                selected = selected[safe]
            self.centres[selected, level] = camera
            self.view_uncertainty[selected, level] = view_uncertainty_deg
            self.support[selected, level] = 1
            self.state[selected] += 1

    def at(self, P, N):
        ids, ambiguous = self.association(P, N)
        observed = (ids >= 0) & ~ambiguous
        states = np.zeros(len(ids), np.uint8)
        states[observed] = self.state[ids[observed]]
        if not self.config.direction_reservoir_slots:
            observed_green = (states == 3)
            stable_green = (self.support[ids[observed_green]] >= self.config.minimum_support_per_green_direction).all(axis=1)
            states[observed_green] = np.where(stable_green, 3, 2)
        return states
