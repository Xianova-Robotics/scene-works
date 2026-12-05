"""SMPL-X local joint limits (degrees) and extrinsic xyz rotation convention for EP21."""
import torch

JOINT_BOUNDS = {
    1:([-83,-22,-31],[50,22,31]),2:([-83,-22,-31],[50,22,31]),
    3:([-5,-6,-5],[17,6,5]),6:([-5,-6,-5],[17,6,5]),9:([-5,-8,-6],[17,8,6]),
    4:([0,-4,-4],[115,4,4]),5:([0,-4,-4],[115,4,4]),
    7:([-40,-11,-10],[37,11,10]),8:([-40,-11,-10],[37,11,10]),
    10:([-18,-4,-4],[23,4,4]),11:([-18,-4,-4],[23,4,4]),
    12:([-12,-18,-9],[27,18,9]),15:([-12,-23,-10],[32,23,10]),
    13:([-12,-12,-15],[12,12,12]),14:([-12,-12,-12],[12,12,15]),
    16:([-80,-95,-88],[90,45,40]),17:([-80,-45,-40],[90,95,88]),
    18:([-80,-135,-12],[80,0,12]),19:([-80,0,-12],[80,135,12]),
    20:([-78,-65,-65],[78,65,65]),21:([-78,-65,-65],[78,65,65]),
}


def rotation_matrix(angles):
    # Intrinsic Z-Y-X composition lets the forearm twist about its own long axis.
    x,y,z=angles.unbind(-1);cx=x.cos();sx=x.sin();cy=y.cos();sy=y.sin();cz=z.cos();sz=z.sin()
    return torch.stack([cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,
                        sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,
                        -sy,cy*sx,cy*cx],-1).reshape(*angles.shape[:-1],3,3)
