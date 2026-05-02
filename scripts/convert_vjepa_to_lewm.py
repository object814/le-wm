"""
Convert a VJEPA-format Metaworld dataset (produced by
``scripts/generate_vjepa_dataset.py``) into a monolithic HDF5 file consumable
by LeWorldModel's ``stable_worldmodel.data.HDF5Dataset``.

Input layout (one directory per episode, MP4s for each camera):
    <input_dir>/
        episodes.csv
        episode_00000/
            metadata.json
            trajectory.h5
            recordings/MP4/<cam>.mp4
        ...

Output layout (single flat file, concatenated across episodes):
    <output_file>
        ep_len            (N,)            int64     per-episode length
        ep_offset         (N,)            int64     cumulative start offsets
        pixels_<camera>   (ΣT, H, W, 3)   uint8     RGB frames per camera
                                                    (one dataset per --cameras entry)
        action            (ΣT, 4)         float32   raw Metaworld actions
        proprio           (ΣT, 7)         float32   ee_pos(3) + ee_vel(3) + gripper(1)

Usage (multi-camera):
    python scripts/convert_vjepa_to_lewm.py \
        --input-dir  datasets/metaworld_pickplace \
        --output-file $STABLEWM_HOME/metaworld_pickplace.h5 \
        --cameras topview front gripperPOV \
        --image-size 224
"""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, required=True,
                   help="Directory produced by scripts/generate_vjepa_dataset.py.")
    p.add_argument("--output-file", type=Path, required=True,
                   help="Destination .h5 file. Must live under $STABLEWM_HOME to be "
                        "resolvable by LeWM's hydra config.")
    p.add_argument("--cameras", nargs="+", default=["topview"],
                   help="Camera names matching keys in metadata.json. Each is "
                        "stored as a separate dataset 'pixels_<camera>'.")
    p.add_argument("--image-size", type=int, default=224,
                   help="Output image size. Frames are resized only if they do not match.")
    return p.parse_args()


def discover_episode_dirs(input_dir: Path) -> list[Path]:
    csv_path = input_dir / "episodes.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            paths = [Path(line.strip()) for line in f if line.strip()]
        paths = [p for p in paths if (p / "trajectory.h5").exists()]
        if paths:
            return paths
    return sorted(
        d for d in input_dir.glob("episode_*")
        if d.is_dir() and (d / "trajectory.h5").exists()
    )


def load_mp4_frames(path: Path, size: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != size or rgb.shape[1] != size:
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return np.stack(frames, axis=0).astype(np.uint8)


def load_episode(ep_dir: Path, cameras: list[str], size: int) -> dict[str, np.ndarray]:
    with h5py.File(ep_dir / "trajectory.h5", "r") as f:
        cartesian = f["observation/robot_state/cartesian_position"][:]
        gripper = f["observation/robot_state/gripper_position"][:]
        action = f["action_raw"][:].astype(np.float32)

    with open(ep_dir / "metadata.json") as f:
        metadata = json.load(f)
    missing = [cam for cam in cameras if cam not in metadata]
    if missing:
        raise KeyError(
            f"Cameras {missing} not in {ep_dir / 'metadata.json'}. "
            f"Available: {list(metadata)}"
        )

    T = action.shape[0]
    out: dict[str, np.ndarray] = {
        "action": action,
        "proprio": np.concatenate(
            [cartesian[:T], gripper[:T, None]], axis=1
        ).astype(np.float32),
    }
    for cam in cameras:
        pixels = load_mp4_frames(ep_dir / metadata[cam], size)[:T]
        out[f"pixels_{cam}"] = pixels
    return out


def main():
    args = parse_args()
    ep_dirs = discover_episode_dirs(args.input_dir)
    if not ep_dirs:
        raise RuntimeError(f"No episodes found under {args.input_dir}")
    print(f"Found {len(ep_dirs)} episodes under {args.input_dir}")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    ep_lens: list[int] = []
    ep_offsets: list[int] = []
    total = 0

    cameras = args.cameras
    pixel_keys = [f"pixels_{cam}" for cam in cameras]

    with h5py.File(args.output_file, "w") as hf:
        dsets: dict[str, h5py.Dataset] = {}
        for ep_dir in tqdm(ep_dirs, desc="Converting"):
            ep = load_episode(ep_dir, cameras, args.image_size)
            T = ep[pixel_keys[0]].shape[0]
            if T == 0:
                continue

            if not dsets:
                for k, v in ep.items():
                    dsets[k] = hf.create_dataset(
                        k,
                        shape=(0,) + v.shape[1:],
                        maxshape=(None,) + v.shape[1:],
                        dtype=v.dtype,
                        chunks=True,
                    )

            ep_offsets.append(total)
            ep_lens.append(T)
            for k, v in ep.items():
                dsets[k].resize(total + T, axis=0)
                dsets[k][total:total + T] = v
            total += T

        hf.create_dataset("ep_len", data=np.array(ep_lens, dtype=np.int64))
        hf.create_dataset("ep_offset", data=np.array(ep_offsets, dtype=np.int64))

    print(
        f"\nWrote {len(ep_lens)} episodes, {total} total steps -> {args.output_file}"
    )
    print(
        f"For LeWM config: set `name: {args.output_file.stem}` and "
        f"export STABLEWM_HOME={args.output_file.parent}"
    )


if __name__ == "__main__":
    main()
