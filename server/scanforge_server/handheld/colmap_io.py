"""Lossless COLMAP MVS arrays and fused point/visibility files.

Depth/normal payloads are little-endian float32, channel planes with x fastest.
Visibility indices are zero-based workspace image order, NOT COLMAP image IDs.
The handheld workspace uses legacy TXT models in a controlled image order so
COLMAP and OpenMVS agree on these indices (including COLMAP 4.2 frame support).
"""
from pathlib import Path
import struct

import numpy as np


def read_array(path) -> np.ndarray:
    with open(path, 'rb') as f:
        header = bytearray()
        while header.count(b'&') < 3:
            b = f.read(1)
            if not b or len(header) > 80:
                raise ValueError(f'{path}: invalid COLMAP array header')
            header.extend(b)
        try:
            w, h, c = map(int, header[:-1].split(b'&'))
        except ValueError as e:
            raise ValueError(f'{path}: invalid COLMAP dimensions') from e
        if min(w, h, c) <= 0 or c not in (1, 3):
            raise ValueError(f'{path}: unsupported COLMAP dimensions {w, h, c}')
        data = f.read()
    if len(data) != w * h * c * 4:
        raise ValueError(f'{path}: truncated or oversized COLMAP array')
    a = np.frombuffer(data, dtype='<f4').reshape(c, h, w).transpose(1, 2, 0).copy()
    return a[:, :, 0] if c == 1 else a


def write_array(path, array):
    a = np.asarray(array, dtype='<f4')
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 3) or min(a.shape) <= 0:
        raise ValueError('COLMAP arrays must be HxW or HxWx3')
    h, w, c = a.shape
    with open(path, 'wb') as f:
        f.write(f'{w}&{h}&{c}&'.encode('ascii'))
        f.write(a.transpose(2, 0, 1).tobytes())


def read_vis(path) -> list[np.ndarray]:
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f'{path}: missing visibility count')
    count, = struct.unpack_from('<Q', raw)
    offset, result = 8, []
    if count > (len(raw) - 8) // 4:
        raise ValueError(f'{path}: truncated visibility records')
    for _ in range(count):
        if offset + 4 > len(raw):
            raise ValueError(f'{path}: truncated visibility record')
        n, = struct.unpack_from('<I', raw, offset)
        offset += 4
        if offset + n * 4 > len(raw):
            raise ValueError(f'{path}: truncated visibility indices')
        result.append(np.frombuffer(raw, dtype='<u4', count=n, offset=offset).copy())
        offset += n * 4
    if offset != len(raw):
        raise ValueError(f'{path}: trailing visibility data')
    return result


def write_vis(path, visibility):
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(visibility)))
        for views in visibility:
            v = np.asarray(views)
            if v.ndim != 1 or np.any(v < 0) or np.any(v > 2**32 - 1) or np.any(v != v.astype('<u4')):
                raise ValueError('invalid visibility view indices')
            f.write(struct.pack('<I', len(v)))
            f.write(v.astype('<u4').tobytes())


_PLY_TYPES = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
              'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int8': 'i1',
              'ushort': 'u2', 'uint16': 'u2', 'short': 'i2', 'int16': 'i2',
              'uint': 'u4', 'uint32': 'u4', 'int': 'i4', 'int32': 'i4'}


def read_ply(path) -> np.ndarray:
    """Read scalar vertex properties without reordering points or losing normals/RGB.

    Deliberately rejects meshes/list vertex properties: this is the fused cloud
    format, not a general PLY loader. Geometry meshes use trimesh elsewhere.
    """
    with open(path, 'rb') as f:
        if f.readline().strip() != b'ply':
            raise ValueError(f'{path}: not PLY')
        fmt, count, element, fields = None, None, None, []
        for _ in range(1000):
            line = f.readline().decode('ascii').strip().split()
            if not line:
                raise ValueError(f'{path}: incomplete PLY header')
            if line[0] == 'end_header':
                break
            if line[0] in ('comment', 'obj_info'):
                continue
            if line[0] == 'format':
                fmt = line[1]
            elif line[0] == 'element':
                element = line[1]
                if element == 'vertex':
                    count = int(line[2])
                elif int(line[2]):
                    raise ValueError(f'{path}: expected point cloud, found {element}')
            elif line[0] == 'property' and element == 'vertex':
                if line[1] not in _PLY_TYPES:
                    raise ValueError(f'{path}: unsupported vertex property {line}')
                fields.append((line[2], '<' + _PLY_TYPES[line[1]]))
        else:
            raise ValueError(f'{path}: oversized PLY header')
        if count is None or count < 0 or not {'x', 'y', 'z'} <= {k for k, _ in fields}:
            raise ValueError(f'{path}: missing PLY vertex coordinates')
        dtype = np.dtype(fields)
        if fmt == 'binary_little_endian':
            raw = f.read()
            if len(raw) != count * dtype.itemsize:
                raise ValueError(f'{path}: PLY payload length mismatch')
            return np.frombuffer(raw, dtype=dtype).copy()
        if fmt == 'ascii':
            result = np.empty(count, dtype=dtype)
            for i in range(count):
                values = f.readline().split()
                if len(values) != len(fields):
                    raise ValueError(f'{path}: PLY row length mismatch')
                result[i] = tuple(values)
            if f.read().strip():
                raise ValueError(f'{path}: trailing PLY data')
            return result
        raise ValueError(f'{path}: unsupported PLY format {fmt}')


def write_ply(path, vertices):
    a = np.asarray(vertices)
    if not a.dtype.names or not {'x', 'y', 'z'} <= set(a.dtype.names):
        raise ValueError('PLY vertices need named x,y,z fields')
    types = {'f4': 'float', 'f8': 'double', 'u1': 'uchar', 'i1': 'char',
             'u2': 'ushort', 'i2': 'short', 'u4': 'uint', 'i4': 'int'}
    lines = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(a)}']
    fields = []
    for name in a.dtype.names:
        dt = a.dtype[name]
        key = f'{dt.kind}{dt.itemsize}'
        if key not in types:
            raise ValueError(f'unsupported PLY field {name}: {dt}')
        fields.append((name, '<' + key))
        lines.append(f'property {types[key]} {name}')
    packed = a.astype(np.dtype(fields))
    with open(path, 'wb') as f:
        f.write(('\n'.join(lines) + '\nend_header\n').encode('ascii'))
        f.write(packed.tobytes())


def cloud_xyz(cloud):
    return np.column_stack([cloud[k] for k in ('x', 'y', 'z')])
