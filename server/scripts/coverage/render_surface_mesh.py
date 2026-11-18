"""Render geometry exported by the production Swift mesh replay, without invented colours."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def render(paths: list[Path], output: Path, labels: list[str] | None = None) -> None:
    if labels is not None and len(labels) != len(paths):
        raise ValueError("Supply one label per mesh")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    vertices = [np.asarray(p["vertices"], dtype=float) for p in payloads]
    if any(v.size == 0 for v in vertices):
        raise ValueError("Cannot render an empty measured mesh")
    all_points = np.concatenate(vertices)
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    centre, radius = (lo+hi)/2, np.max(hi-lo)*0.53
    fig = plt.figure(figsize=(6*len(paths), 7), facecolor="#101720")
    for i, (payload, points) in enumerate(zip(payloads, vertices)):
        ax = fig.add_subplot(1, len(paths), i+1, projection="3d", facecolor="#101720")
        faces = np.asarray(payload["indices"], dtype=int).reshape(-1, 3)
        triangles = points[faces]
        normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        light = np.array([-.3, -.45, -1.]); light /= np.linalg.norm(light)
        shade = 0.35 + 0.65*np.abs(normals@light)
        colors = np.array([.47,.77,.87])[None,:] * shade[:,None]
        surface = Poly3DCollection(triangles, facecolors=colors, edgecolors=(0,0,0,.10), linewidths=.1)
        ax.add_collection3d(surface)
        ax.set(xlim=(centre[0]-radius,centre[0]+radius), ylim=(centre[1]-radius,centre[1]+radius),
               zlim=(centre[2]-radius,centre[2]+radius), box_aspect=(1,1,1))
        ax.view_init(elev=-65, azim=-90, roll=180)
        ax.set_axis_off()
        meta = payload["metadata"]
        label = f'{labels[i]}\n' if labels else ''
        ax.set_title(label + f'{meta["voxel_m"]*1000:.0f} mm cells · {meta["sampling_width"]}-pixel depth width\n'
                     f'{meta["triangles"]:,} measured triangles', color="white", fontsize=14, pad=2)
    durations = {p["metadata"]["duration_s"] for p in payloads}
    duration = f'{next(iter(durations)):g} seconds' if len(durations) == 1 else 'recorded scan'
    fig.suptitle(f"Actual Swift surface fusion · {duration}", color="white", fontsize=15, y=.97)
    fig.text(.5,.06,"PC replay, not a phone screenshot. Neutral shading; focus/motion coverage was not replayed.\n"
             "Measured gaps remain open. Cell spacing does not establish depth accuracy.",
             color="#b6c4d3", ha="center", fontsize=11)
    fig.subplots_adjust(left=0,right=1,top=.80,bottom=.13,wspace=0)
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", nargs="+")
    args = parser.parse_args()
    render(args.meshes, args.output, args.labels)
