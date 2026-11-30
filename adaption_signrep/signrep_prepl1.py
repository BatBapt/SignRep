#!/usr/bin/env python3
"""Re-encode the L1 videos for SignRep training: 256x256 (plain resize, no crop, as
SignRep's preprocessing), 25 fps, a keyframe every 16 frames so random 16-frame clips
are cheap to read. Frames are sampled with the same iterator as signrep_pose_l1.py,
so frame i of the output matches frame i of the pose npz (checked with --pose-dir).

Videos are split over SLURM array tasks: task k processes videos[k::num_tasks].
"""

import argparse
import os
from pathlib import Path

import av
import cv2
import numpy as np

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")


def iter_sampled_frames(path, fps):
    """Yield RGB uint8 frames (H, W, 3) at the requested sampling rate."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base)
        next_t = 0.0
        step = 1.0 / fps
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            t = frame.pts * time_base
            if t + 1e-6 < next_t:
                continue
            yield frame.to_ndarray(format="rgb24")
            next_t += step
            while t + 1e-6 >= next_t:
                next_t += step


def reencode(src, dst, args):
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    n = 0
    with av.open(str(tmp), "w") as out:
        st = out.add_stream("libx264", rate=int(args.fps))
        st.width = st.height = args.size
        st.pix_fmt = "yuv420p"
        st.options = {"crf": str(args.crf), "preset": "veryfast", "g": "16",
                      "keyint_min": "16", "sc_threshold": "0", "bf": "0"}
        for frame in iter_sampled_frames(src, args.fps):
            img = cv2.resize(frame, (args.size, args.size), interpolation=cv2.INTER_AREA)
            for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(pkt)
            n += 1
        for pkt in st.encode():
            out.mux(pkt)
    os.replace(tmp, dst)
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pose-dir", default=None, help="check frame counts against the pose npz")
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--num-tasks", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(f for f in Path(args.video_dir).iterdir() if f.suffix.lower() in VIDEO_EXTS)
    if args.limit:
        videos = videos[:args.limit]
    videos = videos[args.task_id::args.num_tasks]
    print(f"[main] task {args.task_id}/{args.num_tasks}: {len(videos)} videos")

    for k, src in enumerate(videos, 1):
        dst = out_dir / f"{src.stem}.mp4"
        if dst.exists() and not args.overwrite:
            print(f"[{k}/{len(videos)}] skip {src.stem}")
            continue
        n = reencode(src, dst, args)
        msg = f"[{k}/{len(videos)}] {src.stem}: {n} frames"
        if args.pose_dir:
            pose = Path(args.pose_dir) / f"{src.stem}.npz"
            if pose.exists():
                n_pose = int(np.load(pose)["n_frames"])
                msg += f" | pose {n_pose} " + ("OK" if n_pose == n else "MISMATCH")
        print(msg, flush=True)


if __name__ == "__main__":
    main()