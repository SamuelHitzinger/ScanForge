"""Object-only SIFT/COLMAP; fixed camera, support-safe features, immutable poses.

Only ``use.pose`` and reconstruction-usable frames enter the database. A fresh
database is built on every attempt; descriptor row indices are compacted before
ANY matching. Mapper invocations use disjoint temporal lists for rejected events.
"""
from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ...pipeline.tools import ToolError, colmap_cmd, run
from .. import adapter, labels, transitions
from .. import provenance
from ..provenance import atomic_json, sha256
from . import contract

CONFIG = {'version': 'colmap-masked-2', 'erode_px': 2., 'max_num_features': 16384,
          'max_images': 300, 'min_model_size': 3, 'init_min_num_inliers': 100,
          'min_frame_inliers': 15,
          'duplicate_min_matches': 30, 'duplicate_min_fraction': .8,
          'duplicate_median_px': .5, 'duplicate_p90_px': 1.,
          'num_threads': 8, 'gpu_index': '0', 'timeout_s': 1800,
          'transitions': transitions.CONFIG}


def configuration(overrides=None):
    overrides = dict(overrides or {})
    # A published backend.config is reusable by geomcheck. The requested new
    # pass comes from run_poses, never from the previous revision's metadata.
    overrides.pop('pass_number', None)
    if set(overrides) - set(CONFIG):
        raise ValueError(f'Unknown masked COLMAP options: {sorted(set(overrides) - set(CONFIG))}')
    cfg = {**CONFIG, **overrides}
    cfg['transitions'] = transitions.configuration(overrides.get('transitions'))
    if not np.isfinite(cfg['erode_px']) or cfg['erode_px'] < 0:
        raise ValueError('erode_px must be finite and nonnegative')
    for key in ('max_num_features', 'max_images', 'min_model_size', 'init_min_num_inliers', 'min_frame_inliers', 'num_threads', 'duplicate_min_matches'):
        if isinstance(cfg[key], bool) or int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['max_images'] > 300 or cfg['min_model_size'] < 2:
        raise ValueError('Masked COLMAP supports at most 300 images and models of at least 2 images')
    if not np.isfinite(cfg['timeout_s']) or cfg['timeout_s'] <= 0:
        raise ValueError('timeout_s must be positive and finite')
    for key in ('duplicate_min_fraction', 'duplicate_median_px', 'duplicate_p90_px'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if cfg['duplicate_min_fraction'] > 1 or cfg['duplicate_median_px'] > cfg['duplicate_p90_px']:
        raise ValueError('Invalid duplicate-view fraction or displacement bounds')
    return cfg


def colmap_version():
    cmd, env = colmap_cmd('-h')
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=15,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolError(f'COLMAP is unavailable: {exc}') from exc
    for line in (p.stdout + p.stderr).splitlines():
        if 'COLMAP ' in line:
            return line[line.index('COLMAP '):].strip()
    raise ToolError('Could not determine the installed COLMAP version')


def keypoint_scales(keypoints):
    """Bounding-circle scale of COLMAP's [x,y,a11,a12,a21,a22] affine support.

    Largest singular value protects elongated affine regions (sqrt(det) does not).
    Four-column rows contain scale/orientation; two-column rows cannot certify SIFT.
    """
    k = np.asarray(keypoints, dtype=np.float32)
    if k.ndim != 2 or k.shape[1] not in (4, 6):
        raise ValueError('SIFT support filtering requires 4- or 6-column keypoints')
    if not np.isfinite(k).all():
        raise ValueError('Non-finite COLMAP keypoints')
    scales = np.linalg.svd(k[:, 2:].reshape(-1, 2, 2), compute_uv=False)[:, 0] if k.shape[1] == 6 else k[:, 2]
    if (scales <= 0).any():
        raise ValueError('Invalid COLMAP keypoint scale')
    return scales


def filter_keypoint_support(database, label_maps):
    """Rewrite keypoints/descriptors atomically, preserving row correspondence.

    label_maps maps FRAME id to a label array or PNG path. Return frame id ->
    {before, after}. No matches may exist yet, including rejected/empty pair rows.
    """
    stats = {}
    with closing(sqlite3.connect(database)) as db, db:
        for table in ('matches', 'two_view_geometries'):
            if db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:
                raise ValueError('Filter descriptor support before matching')
        for iid, name, rows, cols, blob in db.execute(
                'SELECT i.image_id, i.name, k.rows, k.cols, k.data FROM images i JOIN keypoints k USING(image_id)').fetchall():
            fid = contract.parse_frame_name(name)
            if fid not in label_maps:
                raise ValueError(f'Missing object labels for {name}')
            value = label_maps[fid]
            mask = labels.load(value) if isinstance(value, (str, Path)) else labels.check(value)
            k = np.frombuffer(blob or b'', np.float32).reshape(rows, cols)
            radii = labels.SIFT_SUPPORT_PER_SCALE * keypoint_scales(k)
            xy = k[:, :2] - .5
            keep = labels.support_ok(mask, xy, radii)
            # The image exterior is unavailable descriptor support too. The shared
            # distance transform intentionally considers only labelled pixels.
            border = np.minimum.reduce([xy[:, 0] + .5, xy[:, 1] + .5,
                                        mask.shape[1] - .5 - xy[:, 0], mask.shape[0] - .5 - xy[:, 1]])
            keep &= border > radii
            descriptor = db.execute('SELECT rows, cols, data FROM descriptors WHERE image_id=?', (iid,)).fetchone()
            if descriptor is None or descriptor[0] != rows:
                raise ValueError(f'Keypoint/descriptor row mismatch for {name}')
            d = np.frombuffer(descriptor[2] or b'', np.uint8).reshape(descriptor[0], descriptor[1])
            count = int(keep.sum())
            db.execute('UPDATE keypoints SET rows=?, data=? WHERE image_id=?', (count, k[keep].tobytes(), iid))
            db.execute('UPDATE descriptors SET rows=?, data=? WHERE image_id=?', (count, d[keep].tobytes(), iid))
            stats[fid] = {'before': rows, 'after': count}
    return stats


def _seed_database(database, camera, ids):
    """COLMAP 4.x trivial rigs and stable image ids; one fixed PINHOLE camera."""
    K = np.asarray(camera['K']).reshape(3, 3)
    params = np.array([K[0, 0], K[1, 1], K[0, 2] + .5, K[1, 2] + .5], np.float64)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('INSERT INTO cameras(camera_id, model, width, height, params, prior_focal_length) VALUES(1,1,?,?,?,1)',
                   (camera['width'], camera['height'], params.tobytes()))
        db.execute('INSERT INTO rigs(rig_id, ref_sensor_id, ref_sensor_type) VALUES(1,1,0)')
        for fid in ids:
            iid = fid + 1
            db.execute('INSERT INTO images(image_id,name,camera_id) VALUES(?,?,1)', (iid, contract.frame_name(fid)))
            db.execute('INSERT INTO frames(frame_id,rig_id) VALUES(?,1)', (iid,))
            db.execute('INSERT INTO frame_data(frame_id,data_id,sensor_id,sensor_type) VALUES(?,?,1,0)', (iid, iid))


def mapping_frames(database, groups, *, config=None):
    """Keep one observed representative of a near-identical view for mapping.

    Use only already support-filtered, geometrically matched keypoints. A large
    one-to-one overlap must have subpixel median and <=1px p90 displacement.
    Suppression is direct, never transitive, and never crosses a rejected event.
    This is NOT a pose constraint: deferred frames keep their identity evidence
    and require independent 2D-3D registration later, never a copied pose.
    Textureless or weakly matched views are untouched.
    """
    cfg = configuration(config)
    membership = {fid: n for n, group in enumerate(groups) for fid in group}
    with closing(sqlite3.connect(database)) as db:
        names = dict(db.execute('SELECT image_id, name FROM images'))
        features = {iid: np.frombuffer(blob or b'', np.float32).reshape(rows, cols)[:, :2]
                    for iid, rows, cols, blob in db.execute('SELECT image_id, rows, cols, data FROM keypoints')}
        ids = {iid: contract.parse_frame_name(name) for iid, name in names.items()}
        links = {}
        for pair, rows, cols, blob, model in db.execute(
                'SELECT pair_id, rows, cols, data, config FROM two_view_geometries'):
            if model not in (2, 3, 4, 5, 6) or rows < cfg['duplicate_min_matches'] or cols != 2:
                continue
            i, j = divmod(pair, transitions.PAIR_BASE)
            a, b = ids.get(i), ids.get(j)
            if a not in membership or b not in membership or membership[a] != membership[b]:
                continue
            if blob is None or len(blob) != rows * 8:
                raise ValueError('Malformed COLMAP two-view inlier data')
            matches = np.frombuffer(blob, np.uint32).reshape(-1, 2)
            counts = [len(np.unique(matches[:, axis])) for axis in (0, 1)]
            if min(counts) < cfg['duplicate_min_matches'] or counts != [rows, rows]:
                continue
            if rows < cfg['duplicate_min_fraction'] * min(len(features[i]), len(features[j])):
                continue
            displacement = np.linalg.norm(features[i][matches[:, 0]] - features[j][matches[:, 1]], axis=1)
            if (np.median(displacement) <= cfg['duplicate_median_px'] and
                    np.percentile(displacement, 90) <= cfg['duplicate_p90_px']):
                links.setdefault(a, set()).add(b)
                links.setdefault(b, set()).add(a)
    counts = {ids[i]: len(k) for i, k in features.items()}
    output, duplicate_of = [], {}
    for group in groups:
        kept = set()
        for fid in sorted(group, key=lambda i: (-counts.get(i, 0), i)):
            if fid in duplicate_of:
                continue
            kept.add(fid)
            for other in sorted(links.get(fid, ())):
                if other not in kept and other not in duplicate_of:
                    duplicate_of[other] = fid
        output.append(sorted(kept))
    return output, duplicate_of


def register_duplicates(command, database, model, text_model, group, duplicate_of, cfg):
    """PnP-register deferred views against an existing model, never initialize one.

    Limit the database cache to this model and its directly deferred views. A
    missing representative cannot attach a new fragment; neither another model
    nor a rejected transition group can be reached by this pass. Intrinsics and
    structure stay fixed; COLMAP's normal absolute-pose inlier checks still apply.
    """
    from ...pipeline.colmap_model import read_model
    reconstruction = read_model(text_model)
    registered = {contract.parse_frame_name(im.name) for im in reconstruction.images.values()}
    if not registered <= set(group):
        raise ToolError('Mapper model crosses a rejected transition boundary')
    deferred = {i for i in group if i not in registered and duplicate_of.get(i) in registered}
    if not deferred or not reconstruction.points:
        return text_model
    names = text_model.with_name(text_model.name + '_registration.txt')
    names.write_text('\n'.join(contract.frame_name(i) for i in sorted(registered | deferred)) + '\n', encoding='utf-8')
    output = text_model.with_name(text_model.name + '_registered_bin')
    output.mkdir()
    command('image_registrator', '--database_path', database, '--input_path', model, '--output_path', output,
            '--Mapper.image_list_path', names, '--Mapper.ba_refine_focal_length', 0,
            '--Mapper.ba_refine_principal_point', 0, '--Mapper.ba_refine_extra_params', 0,
            '--Mapper.ba_refine_sensor_from_rig', 0, '--Mapper.structure_less_registration_fallback', 0,
            '--Mapper.num_threads', cfg['num_threads'], '--Mapper.random_seed', 0)
    converted = text_model.with_name(text_model.name + '_registered')
    converted.mkdir()
    command('model_converter', '--input_path', output, '--output_path', converted, '--output_type', 'TXT')
    recovered = read_model(converted)
    if not {contract.parse_frame_name(im.name) for im in recovered.images.values()} <= registered | deferred:
        raise ToolError('Duplicate registration escaped its component image list')
    return converted


def _write_points(path, points):
    with path.open('w', encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\nproperty double x\nproperty double y\nproperty double z\n'
                'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n' % len(points.xyz))
        colors = points.rgb if points.rgb is not None else np.full((len(points.xyz), 3), 180)
        for xyz, rgb in zip(points.xyz, colors):
            f.write(' '.join([*(format(float(x), '.17g') for x in xyz), *(str(int(v)) for v in rgb)]) + '\n')


def reject_unsupported_poses(result, *, min_inliers=15):
    """Structure-less/weak registrations are diagnostics, not usable reconstruction poses."""
    for f in result.frames:
        if f.valid and (result.component(f.component).points == 0 or f.diagnostics.get('inliers', 0) < min_inliers):
            f.valid = False
            f.diagnostics['rejected'] = 'insufficient_triangulated_object_support'
    result.recount()


def run_colmap(job_dir, labels_dir, *, pass_number=1, config=None, report_path=None,
               events_path=None, cancel=None, progress=None, warnings=None):
    """Publish and return a PoseResult; selection is owned by runner.run_poses.

    Corrected labels may be supplied with the original report_path/events_path.
    Every input and tool revision is hashed into the immutable revision manifest.
    """
    from ..masks import reconstruction_usable  # lazy: segmentation can load independently
    job = Path(job_dir).resolve()
    labels_dir = Path(labels_dir).resolve()
    report_path = Path(report_path) if report_path is not None else labels_dir.parent / 'report.json'
    events_path = Path(events_path) if events_path is not None else report_path.parent / 'events.jsonl'
    for path in (labels_dir, report_path, events_path):
        if not path.resolve().is_relative_to(job):
            raise ValueError('Pose inputs must stay inside the job directory')
    cfg = configuration(config)
    if pass_number not in (1, 2):
        raise ValueError('pass_number must be 1 or 2')
    started = time.monotonic()
    version = colmap_version()
    table = adapter.load_frame_table(job)
    camera = {k: v for k, v in adapter.camera(job).items() if k in ('width', 'height', 'K', 'model')}
    contract.PoseResult(contract.backend_block('colmap_masked', version, cfg), 'model', 'similarity', camera).validate()
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report_frames = {f['id']: f for f in report['frames']}
    pose_frames = [f for f in table['frames'] if f.get('use', {}).get('pose')]
    eligible = [f['id'] for f in pose_frames if reconstruction_usable(report_frames.get(f['id']))]
    if len(eligible) > cfg['max_images']:
        raise ToolError(f'Masked COLMAP accepts at most {cfg["max_images"]} pose keyframes')
    if len(eligible) < 2:
        raise ToolError("Couldn't place enough frames of the object: fewer than two reconstruction-usable pose frames.")
    source_paths = [job / 'hh/frames.json', job / 'hh/camera.json', report_path]
    if events_path.exists():
        source_paths.append(events_path)
    masks = {i: labels_dir / f'f_{i:06d}.png' for i in eligible}
    source_paths.extend(masks.values())
    source_paths.extend(adapter.working_image_path(job, i) for i in eligible)
    fingerprint = {p.relative_to(job).as_posix(): sha256(p) for p in source_paths}
    base = job / 'hh/colmap_work'
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='run-', dir=base))
    mask_root = work / 'masks'
    mask_root.mkdir()
    for fid, path in masks.items():
        m = labels.load(path)
        if m.shape != (camera['height'], camera['width']):
            raise ToolError(f'Object mask {path.name} does not match the working camera')
        labels.save_mask(mask_root / (contract.frame_name(fid) + '.png'), labels.pose_mask(m, cfg['erode_px']))
    names = work / 'images.txt'
    names.write_text('\n'.join(contract.frame_name(i) for i in eligible) + '\n', encoding='utf-8')
    database = work / 'database.db'

    def command(*args):
        cmd, env = colmap_cmd(*map(str, args))
        run(cmd, work / 'colmap.log', env=env, cancel=cancel, timeout=cfg['timeout_s'])

    def update(frac, message):
        if progress is not None:
            progress(frac, message)

    update(0., 'Finding features on the object')
    command('database_creator', '--database_path', database)
    _seed_database(database, camera, eligible)
    K = np.array(camera['K']).reshape(3, 3)
    params = ','.join(format(v, '.17g') for v in (K[0, 0], K[1, 1], K[0, 2] + .5, K[1, 2] + .5))
    command('feature_extractor', '--database_path', database, '--image_path', job / 'images',
            '--image_list_path', names, '--ImageReader.mask_path', mask_root,
            '--ImageReader.single_camera', 1, '--ImageReader.existing_camera_id', 1,
            '--ImageReader.camera_model', 'PINHOLE', '--ImageReader.camera_params', params,
            '--FeatureExtraction.use_gpu', 1, '--FeatureExtraction.gpu_index', cfg['gpu_index'],
            '--FeatureExtraction.num_threads', cfg['num_threads'],
            '--FeatureExtraction.max_image_size', max(camera['width'], camera['height']),
            '--SiftExtraction.max_num_features', cfg['max_num_features'])
    stats = filter_keypoint_support(database, masks)
    if set(stats) != set(eligible):
        raise ToolError('COLMAP did not extract every selected object frame; see ' + str(work / 'colmap.log'))
    update(.25, 'Matching object features')
    command('exhaustive_matcher', '--database_path', database, '--FeatureMatching.use_gpu', 1,
            '--FeatureMatching.gpu_index', cfg['gpu_index'], '--FeatureMatching.guided_matching', 1,
            '--FeatureMatching.num_threads', cfg['num_threads'])
    explicit = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line.strip()] if events_path.exists() else []
    events = transitions.detect_events(table, report, explicit, config=cfg['transitions'])
    connections = transitions.read_connections(database)
    decisions = transitions.verify_events(events, table, connections, config=cfg['transitions'])
    groups = transitions.partition_frames(eligible, decisions)
    mapping_groups, duplicate_of = mapping_frames(database, groups, config=cfg)
    models, mapper_failures = [], []
    for group_id, group in enumerate(mapping_groups):
        if len(group) < 2:
            continue
        update(.5 + .4 * group_id / len(groups), 'Placing object frames')
        group_list = work / f'group_{group_id}.txt'
        group_list.write_text('\n'.join(contract.frame_name(i) for i in group) + '\n', encoding='utf-8')
        output = work / f'sparse_{group_id}'
        output.mkdir()
        try:
            command('mapper', '--database_path', database, '--image_path', job / 'images', '--output_path', output,
                    '--Mapper.image_list_path', group_list, '--Mapper.ba_refine_focal_length', 0,
                    '--Mapper.ba_refine_principal_point', 0, '--Mapper.ba_refine_extra_params', 0,
                    '--Mapper.ba_refine_sensor_from_rig', 0, '--Mapper.multiple_models', 1,
                    '--Mapper.structure_less_registration_fallback', 0,
                    '--Mapper.min_model_size', cfg['min_model_size'],
                    '--Mapper.init_min_num_inliers', cfg['init_min_num_inliers'],
                    '--Mapper.num_threads', cfg['num_threads'], '--Mapper.random_seed', 0)
        except ToolError as exc:
            # COLMAP returns failure when a group has no usable initial pair.
            # Preserve this group as abstention; other independently valid groups survive.
            mapper_failures.append({'group': group_id, 'error': str(exc)})
        for model in sorted(output.iterdir()):
            if (model / 'images.bin').exists():
                txt = work / f'model_{len(models)}'
                txt.mkdir()
                command('model_converter', '--input_path', model, '--output_path', txt, '--output_type', 'TXT')
                try:
                    txt = register_duplicates(command, database, model, txt, groups[group_id], duplicate_of, cfg)
                except ToolError as exc:
                    # Keep the original model if independent recovery abstains.
                    mapper_failures.append({'group': group_id, 'stage': 'duplicate_registration', 'error': str(exc)})
                models.append(txt)
    backend_cfg = {**cfg, 'pass_number': pass_number}
    result = contract.from_colmap(models, None, {'name': 'colmap_masked', 'version': version, 'config': backend_cfg},
                                  frame_ids=[f['id'] for f in table['frames']], intrinsics=camera)
    reject_unsupported_poses(result, min_inliers=cfg['min_frame_inliers'])
    for f in result.frames:
        f.diagnostics['keypoints'] = stats.get(f.id, {'before': 0, 'after': 0})
        if f.id in duplicate_of:
            f.diagnostics['duplicate_of'] = duplicate_of[f.id]
            if not f.valid:
                f.diagnostics['excluded'] = 'near_duplicate_view_not_registered'
        if f.id not in eligible:
            f.diagnostics['excluded'] = 'not_pose_keyframe' if f.id not in {r['id'] for r in pose_frames} else 'identity_not_usable'
    transitions.attach_diagnostics(result, decisions, config=cfg['transitions'])
    artifacts = {}
    for c, model in zip(result.components, models):
        points = contract.colmap_points(model)
        # Export the canonical component assignment, including stable image ids.
        # Fully overlapping COLMAP models can lose every frame to the larger one
        # under the contract's canonical assignment. Keep that model for audit,
        # but it is never selectable. The raw copy also preserves unused tracks.
        for source in model.glob('*.txt'):
            artifacts[f'colmap_raw/{c.id}/{source.name}'] = source
        if c.frames:
            exported = contract.to_colmap(result, c.id, work / f'export_{c.id}', points)
        else:
            exported = model
        for path in exported.iterdir():
            if path.is_file():
                artifacts[f'colmap/{c.id}/{path.name}'] = path
        point_path = work / f'points_{c.id}.ply'
        _write_points(point_path, points)
        c.geometry = {'file': f'points/{c.id}.ply', 'units': 'model'}
        artifacts[c.geometry['file']] = point_path
    summary = {'keypoints': stats, 'eligible_frames': eligible, 'registered_frames': sum(f.valid for f in result.frames),
               'verified_connections': connections, 'transitions': decisions, 'groups': groups,
               'mapping_groups': mapping_groups, 'duplicate_of': duplicate_of,
               'registered_duplicates': [f.id for f in result.frames if f.valid and f.id in duplicate_of],
               'mapper_failures': mapper_failures, 'runtime_s': time.monotonic() - started}
    atomic_json(work / 'database_stats.json', summary)
    artifacts['database_stats.json'] = work / 'database_stats.json'
    # Retain actual verified pairs for auditing and future geometry diagnostics.
    artifacts['database.db'] = database
    if (work / 'colmap.log').exists():
        artifacts['colmap.log'] = work / 'colmap.log'
    result.validate()
    if fingerprint != {p.relative_to(job).as_posix(): sha256(p) for p in source_paths}:
        raise ToolError('Pose inputs changed during COLMAP; retry with a stable mask revision')
    path = contract.write_revision(result, job / 'poses', input_fingerprint=fingerprint,
                                   model_revisions={'colmap': version}, code_version=provenance.stage_code_version([__name__]), artifacts=artifacts)
    if not result.components or max(c.frames for c in result.components) < 2:
        raise ToolError("Couldn't place enough frames of the object. Keep textured parts visible across views and grip changes. "
                        f'Diagnostics: {path.parent / "database_stats.json"}')
    missing = len(eligible) - len(duplicate_of) - sum(f.valid for f in result.frames if f.id not in duplicate_of)
    if missing and warnings is not None:
        warnings.append(f'{missing} of {len(eligible)-len(duplicate_of)} distinct object pose keyframes could not be registered.')
    if duplicate_of and warnings is not None:
        recovered = sum(f.valid for f in result.frames if f.id in duplicate_of)
        warnings.append(f'{len(duplicate_of)} near-duplicate views were deferred; {recovered} were independently registered against the reconstructed object.')
    if mapper_failures and warnings is not None:
        warnings.append(f'{len(mapper_failures)} COLMAP mapping group(s) failed; see database_stats.json for tool errors.')
    update(1., 'Object poses ready')
    return result
