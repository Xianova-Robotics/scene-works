from pathlib import Path
import json
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from scene_alignment import reconstruction_transforms, point_map

TABLE_ORIGIN = np.array([0., 0., .68])


def room_cameras(work, transforms):
    anchors = []
    for folder, (matrix, offset) in transforms.items():
        data = json.loads((work/folder/'cameras.json').read_text())
        for path, pose in zip(data['filepaths'], data['cams2world']):
            frame = int(Path(path).stem[1:])
            if (folder == 'startsfm') == (frame <= 88):
                pose = np.asarray(pose)
                pos = matrix @ pose[:3,3] + offset + TABLE_ORIGIN
                rot = matrix @ pose[:3,:3] / np.cbrt(np.linalg.det(matrix))
                anchors.append((frame, pos, rot))
    frames, xyz, rots = map(np.array, zip(*sorted(anchors, key=lambda a:a[0])))
    ticks = np.clip(np.arange(0,638,3), frames[0], frames[-1])
    return dict(frames=frames, xyz=xyz, rots=rots,
                positions=PchipInterpolator(frames, xyz)(ticks),
                orient=Slerp(frames, Rotation.from_matrix(rots))(ticks).as_matrix())


if __name__ == '__main__':
    np.savez(WORK/'human/sfm_room.npz', **room_cameras(WORK, reconstruction_transforms(WORK)))
