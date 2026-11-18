"""Pack higher-resolution original RGB on the same causal depth/mask schedule."""
import argparse
import json
from pathlib import Path
import sys
from contextlib import closing
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scanforge_server.handheld.adapter import CoordinateSpaces, decode_rgb
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.capture_calibration import scaled_K
from scripts.coverage.segmentation.mask_stream import CausalMaskStream, grid_centres


def main(args):
    cv2.setNumThreads(1)
    if (args.output / 'pack.done').exists():
        print('Already complete'); return
    meta = json.loads((args.packed / 'frames.json').read_text())
    raw = np.memmap(args.packed / 'sensor.bin', dtype=np.uint8, mode='r')
    selected = {}; last = -np.inf
    for row in meta['frames']:
        if 'depth_size' in row and row['time'] - last >= .4:
            selected[row['id']] = row; last = row['time']
    spaces = CoordinateSpaces(json.loads((args.job / 'hh/spaces.json').read_text()))
    masks = CausalMaskStream(args.masks)
    size = (1280, 960); grid = grid_centres(size, spaces.data['tracking'])
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []; warnings = []
    with (args.output / 'sensor.bin').open('wb') as handle, closing(decode_rgb(Bundle.load(args.job / 'bundle'), warnings=warnings)) as stream:
        for fid, bgr in stream:
            if fid not in selected: continue
            old = selected.pop(fid)
            xy = spaces.convert(grid, 'tracking', 'native', fid).reshape(size[1], size[0], 2)
            xy[~np.isfinite(xy)] = -10000
            gray = cv2.cvtColor(cv2.remap(bgr, xy.astype(np.float32), None, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
            mask = masks.common_grid(fid, old['time'], spaces, size)
            if mask is None: raise ValueError('Missing exact causal mask')
            row = dict(old, offset=handle.tell())
            gray.tofile(handle); np.asarray(mask, np.uint8).tofile(handle)
            start = old['offset'] + 2*np.prod(meta['size']); count = 4*np.prod(old['depth_size'])
            raw[start:start+count].tofile(handle)
            rows.append(row)
            if len(rows) % 25 == 0: print(len(rows), flush=True)
            if not selected: break
    if selected: raise ValueError('Missing decoded frames')
    output = dict(meta, size=size, frames=rows, K_rgb=scaled_K(np.array(meta['K_rgb']).reshape(3,3), meta['size'], size).ravel().tolist())
    (args.output / 'frames.json').write_text(json.dumps(output))
    (args.output / 'pack.done').write_text(json.dumps(dict(frames=len(rows), warnings=warnings)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['job','packed','masks','output']: p.add_argument(key,type=Path)
    main(p.parse_args())
