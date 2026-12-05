"""EP21 point-map registration, in metres relative to the target tabletop."""
import json

import numpy as np


def similarity(source, target):
    """Return sR, t such that target ~= source @ (sR).T + t."""
    src = source - source.mean(0)
    dst = target - target.mean(0)
    u, singular, vt = np.linalg.svd(src.T @ dst)
    signs = np.ones(3)
    signs[-1] = np.linalg.det(vt.T @ u.T)
    rotation = (vt.T * signs) @ u.T
    scale = (singular @ signs) / np.square(src).sum()
    return rotation * scale, target.mean(0) - scale * rotation @ source.mean(0)


def point_map(work, folder, frame):
    path = work / folder / 'pointmaps' / f'v{frame:03}.json'
    data = json.loads(path.read_text())
    return np.array(data['points']).reshape(*np.shape(data['confs']), 3)


def reconstruction_transforms(work):
    registration = json.loads((work/'registration.json').read_text())
    matrix, offset = np.array(registration['A']), np.array(registration['b'])
    source, target = [], []
    for frame in (60, 75, 88, 95, 105):
        a = point_map(work, 'startsfm', frame)[18:180:8,15:-15:8].reshape(-1,3)
        b = point_map(work, 'sfm', frame)[18:180:8,15:-15:8].reshape(-1,3) @ matrix.T + offset
        valid = np.isfinite(a+b).all(1) & (np.linalg.norm(b, axis=1)<4)
        source.append(a[valid])
        target.append(b[valid])
    source, target = np.concatenate(source), np.concatenate(target)
    start_matrix, start_offset = similarity(source, target)
    for _ in range(5):
        error = np.linalg.norm(source @ start_matrix.T + start_offset - target, axis=1)
        keep = error < np.quantile(error, .64)
        start_matrix, start_offset = similarity(source[keep], target[keep])
    return {'startsfm': (start_matrix, start_offset), 'sfm': (matrix, offset)}
