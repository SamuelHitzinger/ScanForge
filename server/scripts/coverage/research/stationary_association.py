"""Stress-test same-surface association with ground-truth synthetic depth layers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def result(query_layer, matched_layer):
    match = matched_layer >= 0
    correct = match & (query_layer == matched_layer)
    false = match & ~correct
    return dict(correct_share=float(correct.mean()), wrong_layer_share=float(false.mean()),
                wrong_among_matches=float(false.sum()/match.sum()) if match.any() else None,
                withheld_share=float((~match).mean()))


def voxel_match(points, layers, normals, followup, observe_normals, voxel):
    mapping = {}
    for i, key in enumerate(map(tuple, np.floor(points/voxel).astype(int))):
        mapping.setdefault(key, i)
    found = np.array([mapping.get(tuple(key), -1) for key in np.floor(followup/voxel).astype(int)])
    selected = found.clip(min=0)
    offset = followup - points[selected]
    same_normal = (normals[selected] * observe_normals).sum(axis=1) >= .5
    plane_gap = abs((offset * normals[selected]).sum(axis=1))
    return np.where((found >= 0) & same_normal & (plane_gap <= voxel/2), layers[selected], -1)


def tangent_match(points, layers, normals, followup, observe_normals, radius, half_thickness):
    tree = cKDTree(points)
    candidate = tree.query_ball_point(followup, np.hypot(radius, half_thickness))
    matches = np.full(len(followup), -1)
    for i, options in enumerate(candidate):
        idx = np.asarray(options, dtype=int)
        delta = followup[i]-points[idx]
        along = (delta*normals[idx]).sum(axis=1)
        tangent = np.linalg.norm(delta-along[:, None]*normals[idx], axis=1)
        compatible = ((normals[idx]*observe_normals[i]).sum(axis=1) >= .8) & (abs(along) <= half_thickness) & (tangent <= radius)
        distinct = np.unique(layers[idx[compatible]])
        if len(distinct) == 1:
            matches[i] = distinct[0]
        # Withheld if two distinct planes are in range. This is an optimistic
        # diagnostic: real surfaces have to infer that layer separation from data.
    return matches


def experiment(normal_p90_m, tangent_p90_m, trials=8, per_trial=2_000):
    rng = np.random.default_rng(38)
    normal_sigma = normal_p90_m/1.6448536269514722
    tangent_sigma = tangent_p90_m/np.sqrt(2*np.log(10))
    configurations = dict(single=(0, 1), parallel_6mm=(.006, 1), parallel_12mm=(.012, 1),
                          parallel_20mm=(.020, 1), opposite_4mm=(.004, -1))
    output = {}
    grid = np.linspace(-.085, .085, 29)
    x, y = np.meshgrid(grid, grid)
    for name, (gap, second_normal) in configurations.items():
        found, labels = {}, []
        for _ in range(trials):
            origin = rng.uniform(0, .040, 3) + [0, 0, .24]
            base = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)] + origin
            points = np.r_[base, base+[0, 0, gap]] if gap else base
            layers = (np.arange(len(points)) >= len(base)).astype(int)
            normals = np.zeros_like(points)
            normals[:, 2] = np.where(layers == 0, 1, second_normal)
            truth = rng.integers(0, len(points), per_trial)
            followup = points[truth] + rng.normal(size=(len(truth), 3))*[tangent_sigma, tangent_sigma, normal_sigma]
            observed = normals[truth]
            labels.extend(layers[truth])
            comparisons = {f"exact_{int(v*100)}cm_voxel": voxel_match(points, layers, normals, followup, observed, v)
                           for v in (.01, .02, .04)}
            comparisons["tangent_2cm_normal_5mm"] = tangent_match(points, layers, normals, followup, observed, .02, .005)
            comparisons["tangent_4cm_normal_8mm"] = tangent_match(points, layers, normals, followup, observed, .04, .008)
            for policy, match in comparisons.items():
                found.setdefault(policy, []).extend(match)
        output[name] = {policy: result(np.asarray(labels), np.asarray(matches)) for policy, matches in found.items()}
    return dict(status="synthetic_association_stress_not_measured_device_quality", normal_error_p90_m=normal_p90_m,
                tangent_radial_error_p90_m=tangent_p90_m, assumptions="independent Gaussian offsets with selected p90, exact layer normals",
                observations_per_scene=trials*per_trial, scenes=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-p90-m", type=float, required=True)
    parser.add_argument("--tangent-p90-m", type=float, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if any(not np.isfinite(v) or v < 0 for v in (args.normal_p90_m, args.tangent_p90_m)):
        parser.error("p90 errors must be finite and nonnegative")
    report = json.dumps(experiment(args.normal_p90_m, args.tangent_p90_m), indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
