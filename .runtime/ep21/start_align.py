"""Register the pickup table and first tray on the EP21 tabletop plane."""
import json
from pathlib import Path

import numpy as np

from scene_alignment import point_map, reconstruction_transforms


def update_layout(work):
    matrix, offset = reconstruction_transforms(work)['startsfm']
    cloud = point_map(work, 'startsfm', 0) @ matrix.T + offset
    height, width = cloud.shape[:2]

    def sample(x, y):
        col, row = np.rint((np.array([x,y])-[176,128])*width/352+[width/2,height/2]).astype(int)
        return np.median(cloud[row-2:row+3,col-2:col+3], axis=(0,1))[:2]

    # Preserve the historical overview framing, estimated from visible edges.
    along = sample(76,39) - sample(90,132)
    along /= np.linalg.norm(along)
    across = np.array([along[1], -along[0]])
    overview = sample(77,16) + (.649/2-.039)*across - (1.169/2-.05)*along
    path = work/'layout.json'
    layout = json.loads(path.read_text())
    layout['eye'] = [overview[0]-3., -.55, 3.55]
    layout['aim'] = [overview[0]*.46, -.68, .48]

    # At this step z=0 is the tabletop. roomcams applies the floor offset later.
    cameras = json.loads((work/'startsfm/cameras.json').read_text())
    pose = np.array(cameras['cams2world'][0])
    eye = pose[:3,3] @ matrix.T + offset
    focal = cameras['focals'][0] * 352/512

    def intersect_tabletop(pixels):
        rays = np.c_[(np.array(pixels)-[176,128])/focal, np.ones(len(pixels))]
        rays = rays @ pose[:3,:3].T @ matrix.T
        return (eye + rays*(-eye[2]/rays[:,2])[:,None])[:,:2]

    corners = intersect_tabletop([(68,8),(183,0),(287,199),(102,265)])
    direction = corners[2]-corners[3]+corners[1]-corners[0]
    yaw = np.degrees(np.arctan2(direction[1],direction[0]))
    layout['tables'][0] = ['pickup_table', corners.mean(0).tolist(), float(yaw)]
    layout['trays'][0] = intersect_tabletop([(176,152)])[0].tolist()
    path.write_text(json.dumps(layout))


if __name__ == '__main__':
    update_layout(Path(__file__).resolve().parent)
