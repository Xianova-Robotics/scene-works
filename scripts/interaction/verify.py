"""Load the delivered replay, advance it, and decode the complete rendered timeline."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def stream(path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames,duration,width,height,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.check_output(command))["streams"][0]


def main(video, base, preview):
    sys.path.insert(0, str(base))
    from replay import Episode

    ep = Episode(base)
    src, rendered = stream(video), stream(preview)
    count = len(ep.vertices)
    if (
        count != int(rendered["nb_read_frames"])
        or abs(count / ep.rate - float(src["duration"])) > 1 / ep.rate
    ):
        raise ValueError(
            f"Inconsistent duration or frame count: {src}, {rendered}, {count}"
        )
    if abs(float(rendered["duration"]) - count / ep.rate) > 0.001:
        raise ValueError("The rendered video has an incorrect frame rate")
    if not np.isfinite(ep.vertices).all():
        raise ValueError("Non-finite human mesh")
    positions = []
    objects = []
    for frame in np.linspace(0, count - 1, 17):
        ep.set_time(frame / ep.rate)
        positions.append(ep.data.body("episode_person").xpos.copy())
        objects.append(ep.data.qpos.copy())
        if not np.isfinite(ep.data.xpos).all():
            raise ValueError("Non-finite MuJoCo state")
    if (
        np.max(np.ptp(positions, axis=0)) < 0.01
        or np.max(np.ptp(objects, axis=0)) < 0.01
    ):
        raise ValueError("Expected both human and interaction object to move")
    report = {
        "input": src,
        "playback": rendered,
        "motion_frames": count,
        "motion_fps": ep.rate,
        "joints": ep.model.njnt,
        "root_extent_m": np.ptp(positions, axis=0).tolist(),
    }
    if (base / "smplh_room.npz").is_file():
        travel = np.ptp(ep.chair_xy, axis=0)
        rolls = np.ptp(ep.wheel_angles[:, 1::2], axis=0) / (2 * np.pi)
        if ep.model.njnt != 12 or np.max(travel) < 0.01 or np.min(rolls) < 0.1:
            raise ValueError(
                "Expected the articulated office chair with five moving casters"
            )
        report.update(
            chair_extent_m=travel.tolist(), estimated_wheel_turns=rolls.tolist()
        )
    if (base / "ep21_scene_hands.mp4").is_file():
        hands = stream(base / "ep21_scene_hands.mp4")
        if hands != rendered:
            raise ValueError(
                "Hand preview and full-body preview differ in video metadata"
            )
        report["hands_preview"] = hands
    (base / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
