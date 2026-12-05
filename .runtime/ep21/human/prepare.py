"""Create the three overlapping EgoMo3R input windows for the EP21 clip."""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VIDEO = ROOT/'raw-data/Open-HumanWAM-50K/clips/02-ep21-tray-to-another-table.mp4'
WINDOWS = (0, 67, 133)
WINDOW_LENGTH = 80


def prepare(output_dir, video_path=VIDEO):
    size = (256, 256)
    affine = np.float32([[256/352, 0, 0], [0, 256/352, (256-256*256/352)/2]])
    mask = cv2.warpAffine(np.full((256,352), 255, np.uint8), affine, size)
    for start in WINDOWS:
        for name in ('ch2_undistorted', 'ch2_undistorted_masks'):
            (output_dir/f'ep21_{start:03d}'/name).mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(video_path))
    try:
        for frame in range(638):
            ok, image = video.read()
            if not ok or image.shape[:2] != (256,352):
                raise ValueError(f'Invalid EP21 image at frame {frame}')
            if frame % 3:
                continue
            sample = frame//3
            crop = cv2.warpAffine(image, affine, size)
            for start in WINDOWS:
                if start <= sample < start+WINDOW_LENGTH:
                    window = output_dir/f'ep21_{start:03d}'
                    for folder,image in [('ch2_undistorted',crop), ('ch2_undistorted_masks',mask)]:
                        path = window/folder/f'{sample:04d}.png'
                        if not cv2.imwrite(str(path), image):
                            raise OSError(f'Could not write {path}')
        if video.read()[0]:
            raise ValueError('EP21 clip has more than 638 frames')
    finally:
        video.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'.runtime/EgoMo3R/assets/ring')
    parser.add_argument('--video', type=Path, default=VIDEO)
    args = parser.parse_args()
    prepare(args.output_dir, args.video)
