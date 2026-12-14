"""Verify a standalone Dinosaur LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np

from scripts import recording_source

from .reader import CAMERAS, STATE_ACTION_DIM, feature_names
from .video import verify_video_file


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _finite_tree(value) -> bool:
    if isinstance(value, dict):
        return all(_finite_tree(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_tree(child) for child in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.isfinite(value)
    return True


def _video_path(dataset, episode_index: int, camera: str) -> Path:
    key = f"observation.images.{camera}"
    return Path(dataset.root) / dataset.meta.get_video_file_path(episode_index, key)


def _load_dataset(root: Path, info: dict):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import decode_video_frames

    supports_size = {"width", "height"} <= inspect.signature(decode_video_frames).parameters.keys()

    class _DinosaurDataset(LeRobotDataset):
        def _query_videos(self, query_timestamps, ep_idx):
            if not supports_size:
                return super()._query_videos(query_timestamps, ep_idx)
            images = {}
            for key, timestamps in query_timestamps.items():
                h, w = self.meta.features[key]["shape"][:2]
                images[key] = decode_video_frames(
                    video_path=self.root / self.meta.get_video_file_path(ep_idx, key),
                    timestamps=timestamps, tolerance_s=self.tolerance_s,
                    width=w, height=h, backend=self.video_backend,
                ).squeeze(0)
            return images

    repo_id = info.get("repo_id") or f"local/{root.name}"
    return _DinosaurDataset(repo_id=repo_id, root=root)


def _spot_check(dataset, episode_rows: list[dict], audit_rows: list[dict]) -> list[int]:
    count = len(episode_rows)
    selected = {0, count // 2, count - 1} if count else set()
    positions = {int(row["episode_index"]): i for i, row in enumerate(episode_rows)}
    seen_sources = set()
    for row in audit_rows:
        source = row.get("source")
        if source not in seen_sources and "episode_index" in row:
            seen_sources.add(source)
            if int(row["episode_index"]) in positions:
                selected.add(positions[int(row["episode_index"])])
    lengths = [int(row.get("length", row.get("total_frames", 0))) for row in episode_rows]
    starts = np.cumsum([0] + lengths[:-1]).tolist()
    checked = []
    for episode_pos in sorted(selected):
        row = episode_rows[episode_pos]
        frame_index = starts[episode_pos]
        sample = dataset[frame_index]
        for key in ("action", "observation.state"):
            value = np.asarray(sample[key], dtype=np.float32)
            if value.shape != (STATE_ACTION_DIM,) or not np.isfinite(value).all():
                raise ValueError(f"LeRobot loading returned invalid {key} at frame {frame_index}")
        for camera in CAMERAS.values():
            key = f"observation.images.{camera}"
            h, w = dataset.meta.features[key]["shape"][:2]
            image = sample[key]
            if not (image.shape == (3, h, w) and image.std() > 0):
                raise ValueError(f"LeRobot loading returned invalid {key} at frame {frame_index}")
        checked.append(int(row["episode_index"]))
    return checked


def verify_dataset(dataset_dir: str | Path) -> dict:
    import pyarrow.parquet as pq

    root = Path(dataset_dir).expanduser().resolve()
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v2.1":
        raise ValueError("meta/info.json codebase_version must be v2.1")
    for column in ("action", "observation.state"):
        feature = info["features"][column]
        if feature["shape"] != [STATE_ACTION_DIM] or feature["names"] != feature_names():
            raise ValueError(f"info.json {column} must have the TA2 76D feature names and shape")
    episode_rows = _jsonl(meta / "episodes.jsonl")
    stats_rows = _jsonl(meta / "episodes_stats.jsonl")
    total_episodes = int(info["total_episodes"])
    total_frames = int(info["total_frames"])
    if len(episode_rows) != total_episodes or len(stats_rows) != total_episodes:
        raise ValueError("episode metadata row counts do not match info.json")
    if int(info.get("total_videos", 0)) != 3 * total_episodes:
        raise ValueError("info.json total_videos must equal three videos per episode")
    if any(root.rglob("*.tmp")):
        raise ValueError("dataset contains leftover .tmp files")
    for row in stats_rows:
        if not _finite_tree(row):
            raise ValueError("episodes_stats.jsonl contains non-finite values")
    for index, (episode, stats) in enumerate(zip(episode_rows, stats_rows)):
        if int(episode["episode_index"]) != index or int(stats.get("episode_index", -1)) != index:
            raise ValueError("episodes and episodes_stats indices are inconsistent")
        required = {
            "source_recording", "source_mcap", "source_mcap_sha256", "robot_id",
            "source_start_ns", "source_end_ns", "calibration", "calibration_sha256",
        }
        if not required <= episode.keys():
            raise ValueError(f"episode {index} lacks provenance keys: {sorted(required - episode.keys())}")
        start_ns, end_ns = episode["source_start_ns"], episode["source_end_ns"]
        if type(start_ns) is not int or type(end_ns) is not int or start_ns > end_ns:
            raise ValueError(f"episode {index} has invalid source_start_ns/source_end_ns")
        sources, hashes = episode["source_mcap"], episode["source_mcap_sha256"]
        if (not isinstance(sources, list) or not isinstance(hashes, list) or not sources
                or len(sources) != len(hashes) or not all(isinstance(value, str) for value in sources + hashes)):
            raise ValueError(f"episode {index} has invalid source_mcap/source_mcap_sha256")
        calibration, sha = episode["calibration"], episode["calibration_sha256"]
        if calibration is None:
            if sha is not None:
                raise ValueError(f"episode {index} has calibration_sha256 without calibration")
        else:
            if not isinstance(calibration, str) or Path(calibration).is_absolute():
                raise ValueError(f"episode {index} calibration must be a relative path")
            path = (root / calibration).resolve()
            if not path.is_relative_to((meta / "calibration").resolve()):
                raise ValueError(f"episode {index} calibration path is outside meta/calibration")
            if not path.is_file() or recording_source.file_sha256(path) != sha:
                raise ValueError(f"episode {index} calibration file is missing or its sha256 differs")

    fps = int(info["fps"])
    parquet_total = 0
    global_index = 0
    cameras = list(CAMERAS.values())
    dataset = _load_dataset(root, info)
    for row in episode_rows:
        episode_index = int(row["episode_index"])
        table = pq.read_table(root / dataset.meta.get_data_file_path(episode_index))
        length = int(row.get("length", row.get("total_frames", table.num_rows)))
        if table.num_rows != length:
            raise ValueError(f"episode {episode_index} parquet length mismatch")
        for column in ("episode_index", "index", "frame_index", "timestamp", "action", "observation.state"):
            if column not in table.column_names:
                raise ValueError(f"episode {episode_index} parquet lacks {column}")
        if not np.all(np.asarray(table["episode_index"].to_numpy()) == episode_index):
            raise ValueError(f"episode_index column mismatch in episode {episode_index}")
        frame_indices = np.asarray(table["frame_index"].to_numpy())
        if not np.array_equal(frame_indices, np.arange(length)):
            raise ValueError(f"frame_index mismatch in episode {episode_index}")
        indices = np.asarray(table["index"].to_numpy())
        if not np.array_equal(indices, np.arange(global_index, global_index + length)):
            raise ValueError(f"index mismatch in episode {episode_index}")
        timestamps = table["timestamp"].to_numpy()
        expected_timestamps = (np.arange(length, dtype=np.float64) / fps).astype(timestamps.dtype)
        if not np.allclose(timestamps, expected_timestamps, rtol=0, atol=2e-6):
            raise ValueError(f"timestamp mismatch in episode {episode_index}")
        for column in ("action", "observation.state"):
            values = table[column].combine_chunks().values.to_numpy().reshape(-1, STATE_ACTION_DIM)
            if values.shape != (length, STATE_ACTION_DIM) or not np.isfinite(values).all():
                raise ValueError(f"invalid 76D {column} in episode {episode_index}")
            unpaired = values[:, 72] if column == "action" else values[:, 73:76]
            if np.any(unpaired != 0):
                raise ValueError(f"nonzero unpaired dimensions in {column} in episode {episode_index}")
        for camera in cameras:
            path = _video_path(dataset, episode_index, camera)
            feature = dataset.meta.features[f"observation.images.{camera}"]
            height, width = feature["shape"][:2]
            verify_video_file(path, width, height, fps, length)
        parquet_total += length
        global_index += length
    if parquet_total != total_frames:
        raise ValueError("total parquet frames do not match info.json")

    audit = _jsonl(meta / "dinosaur_episodes.jsonl")
    checked = _spot_check(dataset, episode_rows, audit)
    return {
        "dataset": str(root),
        "codebase_version": info["codebase_version"],
        "episodes": total_episodes,
        "frames": total_frames,
        "videos": int(info["total_videos"]),
        "spot_checked_episodes": checked,
        "valid": True,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        report = verify_dataset(args.dataset_dir)
        text = json.dumps(report, indent=2, allow_nan=False)
        print(text)
        if args.report:
            args.report.write_text(text + "\n", encoding="utf-8")
    except Exception as exc:
        print(json.dumps({"valid": False, "error": str(exc)}, indent=2), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

