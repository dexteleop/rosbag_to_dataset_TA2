"""Convert standalone Dinosaur D-series MCAP recordings to LeRobot v2.1."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import shutil
import sys
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from scripts import recording_source

from .reader import (
    CAMERAS,
    COMMAND,
    CORE_TOPICS,
    FK,
    NS,
    STATE,
    STATE_ACTION_DIM,
    TARGET,
    EpisodeInterval,
    discover_mcaps,
    extract_xy_events,
    feature_names,
    iter_mcap,
    nearest_indices,
    pack76,
    parse_command,
    parse_fk,
    parse_state,
    parse_target,
    parse_video_packet,
    probe_camera_shapes,
    segment_xy_events,
    ticks_for_interval,
    whole_bag_interval,
)
from .video import AllIdrVideoBuffer, detect_gpu_count, has_idr, set_nvenc_sessions, verify_video_file

MAX_STALENESS_NS = 100_000_000


def action_offset_ns(fps: int) -> int:
    return min(round(NS / 90), round(NS / (2 * fps)))


def build_features(shapes: dict[str, tuple[int, int, int]]) -> dict:
    names = feature_names()
    features = {
        "action": {"dtype": "float32", "shape": (STATE_ACTION_DIM,), "names": names},
        "observation.state": {"dtype": "float32", "shape": (STATE_ACTION_DIM,), "names": names},
    }
    for camera in CAMERAS.values():
        features[f"observation.images.{camera}"] = {
            "dtype": "video", "shape": shapes[camera], "names": ["height", "width", "channels"]
        }
    return features


def source_recording(path: Path, input_directory: Path) -> str:
    return path.parent.name if input_directory.is_dir() and path.parent != input_directory else path.stem


def resolve_task(path: Path, recording: str, task_map: dict[str, str], default: str) -> str:
    return next((task_map[key] for key in (recording, path.stem, path.name) if key in task_map), default)


def _robot_id(recording: str, config: dict, calibration: dict) -> str | None:
    if isinstance(config, dict):
        for key in ("device_code", "hdid"):
            value = config.get(key)
            if isinstance(value, str) and value.strip():
                return value
    metadata = calibration.get("metadata", {})
    value = metadata.get("device_id") if isinstance(metadata, dict) else None
    if isinstance(value, str) and value.strip() and value != "default":
        return value
    value = recording_source.robot_id_of(recording)
    return value if value != "rec" else None


def recording_metadata(path: Path, recording: str, calibrations: recording_source.CalibrationStore) -> dict:
    config = {}
    try:
        data = recording_source.mcap_attachment(path, "robot_config.json")
        if data is not None:
            config = json.loads(data)
    except (OSError, ValueError) as exc:
        logging.warning("%s: robot_config.json unreadable (%s)", path.name, exc)

    calibration = {}
    try:
        data = recording_source.mcap_attachment(path, recording_source.CALIBRATION_ATTACHMENT)
        if data is None:
            logging.warning("%s: no calibration.json; its episodes get calibration=null", path.name)
        else:
            parsed = json.loads(data)
            if not isinstance(parsed, dict):
                raise ValueError("calibration.json is not a JSON object")
            calibration = parsed
    except (OSError, ValueError) as exc:
        logging.warning("%s: calibration.json unreadable (%s)", path.name, exc)
        data = None
    robot_id = _robot_id(recording, config, calibration)
    stored, sha = calibrations.add(data, robot_id) if data is not None else (None, None)
    return {
        "source_recording": recording,
        "source_mcap": [path.name],
        "source_mcap_sha256": [recording_source.file_sha256(path)],
        "robot_id": robot_id,
        "calibration": stored,
        "calibration_sha256": sha,
    }


@contextmanager
def _episode_extra(fields: dict):
    from lerobot.datasets import lerobot_dataset

    original = lerobot_dataset.write_episode

    def write_episode(episode, local_dir):
        episode.update(fields)
        original(episode, local_dir)

    lerobot_dataset.write_episode = write_episode
    try:
        yield
    finally:
        lerobot_dataset.write_episode = original


def _mask_ranges(values: np.ndarray) -> list[dict]:
    masked = np.asarray(values) != 63
    edges = np.diff(np.r_[False, masked, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [{"start": int(a), "end": int(b - 1)} for a, b in zip(starts, ends)]


def _age_spans(ages_ns: np.ndarray) -> tuple[list[dict], float]:
    ages_ms = np.asarray(ages_ns, dtype=np.float64) / 1_000_000
    ranges = _mask_ranges(np.where(ages_ms > MAX_STALENESS_NS / 1_000_000, 0, 63))
    return ranges, float(ages_ms.max(initial=0))


def _quaternion_norms(values: np.ndarray, label: str) -> None:
    for left, right in ((51, 55), (58, 62)):
        norms = np.linalg.norm(values[:, left:right], axis=1)
        if not np.allclose(norms, 1.0, atol=0.003):
            raise ValueError(f"{label} has non-unit quaternions")


def prepare_episode(
    path: Path,
    interval: EpisodeInterval,
    origin_ns: int,
    fps: int,
    action_offset_ns: int,
    shapes: dict[str, tuple[int, int, int]],
    camera_idrs: dict[str, int],
    root_dir: Path,
    *,
    whole_bag: bool = False,
    crf: int = 28,
    nvenc_preset: str = "p5",
    cpu_preset: str = "ultrafast",
    allow_cpu_fallback: bool = True,
    output_sizes: dict[str, tuple[int, int]] | None = None,
) -> dict:
    ticks = interval.ticks if len(interval.ticks) else ticks_for_interval(interval.a_ns, interval.b_ns, fps, action_offset_ns)
    if not len(ticks):
        raise ValueError("episode has no sampling ticks")
    core_start = interval.a_ns - MAX_STALENESS_NS
    if whole_bag:
        read_start = min(core_start, min(camera_idrs.values()))
    else:
        read_start = interval.a_ns - 3 * NS
    video = AllIdrVideoBuffer(
        root_dir, fps, crf, nvenc_preset, cpu_preset,
        spill_to_disk=whole_bag, allow_cpu_fallback=allow_cpu_fallback,
        output_sizes=output_sizes,
    )
    parsers = {STATE: parse_state, FK: parse_fk, COMMAND: parse_command, TARGET: parse_target}
    records = {topic: ([], []) for topic in CORE_TOPICS}
    camera_times = {camera: [] for camera in CAMERAS.values()}
    try:
        for _, channel, message in iter_mcap(
            path, topics=[*CORE_TOPICS, *CAMERAS],
            start_time=max(0, origin_ns + read_start), end_time=origin_ns + interval.b_ns,
        ):
            relative = int(message.log_time) - origin_ns
            topic = channel.topic
            if topic in parsers:
                if relative >= core_start:
                    records[topic][0].append(relative)
                    records[topic][1].append(parsers[topic](message.data))
                continue

            camera = CAMERAS[topic]
            if whole_bag and relative < camera_idrs[camera]:
                continue
            packet = parse_video_packet(message.data)
            times = camera_times[camera]
            if relative <= ticks[0] and packet["keyframe"] and has_idr(packet["data"]):
                if not whole_bag:
                    video.reset_camera(camera)
                    times.clear()
            elif not times:
                continue
            video.add_packet(camera, packet["data"], packet["width"], packet["height"], packet["codec"], relative)
            times.append(relative)

        missing = [name for name, times in camera_times.items() if not times]
        if missing:
            raise ValueError(f"could not stage an IDR for cameras: {missing}")
        missing = [topic for topic in CORE_TOPICS if not records[topic][0]]
        if missing:
            raise ValueError(f"episode is missing core samples: {missing}")

        action_ticks = ticks + action_offset_ns
        sampled = {}
        max_ages = {}
        for topic, (times, values) in records.items():
            query_times = ticks if topic in (STATE, FK) else action_ticks
            indices, ages = nearest_indices(times, query_times)
            max_age = int(ages.max(initial=0))
            if max_age > MAX_STALENESS_NS:
                raise ValueError(f"{topic} is stale by {max_age / 1e6:.1f} ms")
            max_ages[topic] = max_age
            sampled[topic] = [values[i] for i in indices]

        state_obs, fk_obs = sampled[STATE], sampled[FK]
        command_action, target_action = sampled[COMMAND], sampled[TARGET]
        fk_valid = np.asarray([row[0] for row in fk_obs], dtype=np.uint32)
        if np.any((fk_valid & 3) != 3):
            raise ValueError("FK is missing a left or right end-effector pose")
        target_space = np.asarray([row[0] for row in target_action], dtype=np.uint8)
        if np.any(target_space != 0):
            raise ValueError("target contains a joint-space command; task-space is required")

        obs_motors = np.stack([row[0] for row in state_obs])
        obs_pose = np.stack([row[1] for row in fk_obs])
        action_motors = np.stack([row[0] for row in command_action])
        action_pose = np.stack([row[2] for row in target_action])
        chassis_vel = np.stack([row[3] for row in target_action])
        observation = pack76(obs_motors, obs_pose, lift_position=obs_motors[:, 0, 19])
        action = pack76(action_motors, action_pose, chassis_target_vel=chassis_vel)
        _quaternion_norms(observation, "observation")
        action_masks = np.asarray([row[1] for row in target_action], dtype=np.uint8)
        enabled = (action_masks & 3) == 3
        _quaternion_norms(action[enabled], "action")

        masks = {
            "state": np.asarray([row[1] for row in state_obs], dtype=np.uint8),
            "command": np.asarray([row[1] for row in command_action], dtype=np.uint8),
            "target": action_masks,
        }
        mask_audit = {name: _mask_ranges(values) for name, values in masks.items()}
        camera_gaps = {}
        for camera, times in camera_times.items():
            _, ages = nearest_indices(times, ticks)
            spans, max_age_ms = _age_spans(ages)
            camera_gaps[camera] = {"ranges": spans, "max_age_ms": max_age_ms}
        audit = {
            "id": interval.id,
            "source": str(path),
            "start_ns": interval.a_ns,
            "end_ns": interval.b_ns,
            "frames": len(ticks),
            "max_staleness_ms": {k: v / 1_000_000 for k, v in max_ages.items()},
            "mask_ranges": mask_audit,
            "camera_gaps": camera_gaps,
        }
        return {
            "interval": interval,
            "ticks": ticks,
            "observation": observation,
            "action": action,
            "masks": masks,
            "shapes": shapes,
            "audit": audit,
            "video": video,
        }
    except Exception:
        video.cleanup()
        raise


def _sample_video(path: Path, length: int, fps: int, width: int, height: int, sample_frames_from_video):
    kwargs = {"video_path": path, "episode_length": length, "fps": fps}
    parameters = inspect.signature(sample_frames_from_video).parameters
    if "width" in parameters:
        kwargs["width"] = width
    if "height" in parameters:
        kwargs["height"] = height
    return sample_frames_from_video(**kwargs)


def _encode_job(data: dict, paths: dict[str, Path], fps: int, gpu: int | None, sample_frames_from_video) -> dict:
    video = data["video"]
    length = len(data["ticks"])
    try:
        video.encode_episode(paths, length, int(data["ticks"][0]), gpu)
        sampled = {}
        for camera, tmp in paths.items():
            height, width, _ = data["shapes"][camera]
            verify_video_file(tmp, width, height, fps, length)
            sampled[camera] = _sample_video(tmp, length, fps, width, height, sample_frames_from_video)
        return {"paths": paths, "sampled": sampled}
    except Exception:
        for tmp in paths.values():
            tmp.unlink(missing_ok=True)
        raise
    finally:
        video.cleanup()


def _roundtrip_parquet(dataset, episode_index: int, observation: np.ndarray, action: np.ndarray) -> None:
    import pyarrow.parquet as pq

    parquet_path = dataset.root / dataset.meta.get_data_file_path(episode_index)
    table = pq.read_table(parquet_path, columns=["action", "observation.state"])
    for column, expected in (("action", action), ("observation.state", observation)):
        actual = table[column].combine_chunks().values.to_numpy().reshape(-1, STATE_ACTION_DIM)
        if not np.array_equal(actual, expected):
            raise ValueError(f"Parquet {column} differs for episode {episode_index}")


def _write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def _commit_episode(dataset, data: dict, encoded: dict, task: str) -> None:
    n = len(data["ticks"])
    episode_index = dataset.num_episodes
    buf = dataset.create_episode_buffer()
    buf.update(
        size=n,
        task=[task] * n,
        frame_index=list(range(n)),
        timestamp=(np.arange(n) / dataset.fps).tolist(),
        action=data["action"],
    )
    buf["observation.state"] = data["observation"]
    for camera, tmp in encoded["paths"].items():
        key = f"observation.images.{camera}"
        final = dataset.root / dataset.meta.get_video_file_path(episode_index, key)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, final)
        buf[key] = encoded["sampled"][camera]
    dataset.episode_buffer = buf
    with _episode_extra(data["source"]):
        dataset.save_episode()
    _roundtrip_parquet(dataset, episode_index, data["observation"], data["action"])


@contextmanager
def _staging_dir(output_dir: Path):
    staging_root = output_dir.with_name(output_dir.name + ".staging")
    staging_root.mkdir()
    try:
        yield staging_root
    finally:
        shutil.rmtree(staging_root)


def run(args) -> None:
    # Load cv2 before PyAV to avoid libtiff/libjpeg conflicts in unactivated conda environments.
    from lerobot.record import sample_frames_from_video
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger("dinosaur.convert")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    output_dir = args.output_dir.expanduser().resolve()
    inprogress = output_dir.with_name(output_dir.name + ".inprogress")
    if output_dir.exists() or inprogress.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir} or {inprogress}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    paths = discover_mcaps(args.input_directory, args.multibag)
    if not paths:
        raise FileNotFoundError(f"no MCAP files found under {args.input_directory}")
    recordings = {path: source_recording(path, args.input_directory) for path in paths}
    task_keys = {key for path, recording in recordings.items() for key in (recording, path.stem, path.name)}
    unknown = sorted(set(args.task_map) - task_keys)
    if unknown:
        logger.warning("--task_map keys match no MCAP: %s", unknown)
    output_sizes = {
        camera: size for camera, size in (
            ("head_camera", args.head_resolution),
            ("left_color", args.wrist_resolution),
            ("right_color", args.wrist_resolution),
        ) if size is not None
    }
    calibrations = recording_source.CalibrationStore(inprogress)
    sources = {}
    repo_id = args.repo_id or f"local/{output_dir.name}"
    offset_ns = action_offset_ns(args.fps)
    gpu_count = detect_gpu_count()
    set_nvenc_sessions(args.nvenc_sessions)
    workers = max(1, 2 * gpu_count)
    max_pending = max(3, 2 * workers)
    queue = deque()
    skipped_records = []
    audit_path = inprogress / "meta" / "dinosaur_episodes.jsonl"
    dataset = None
    expected_shapes = None
    submitted = saved = saved_frames = 0

    def drain_one():
        nonlocal dataset, saved, saved_frames
        data, future = queue.popleft()
        try:
            encoded = future.result()
        except Exception as exc:
            skipped_records.append({
                "source": data["audit"]["source"], "episode_id": data["interval"].id, "reason": str(exc),
            })
            logger.warning("skipping episode %s: %s", data["interval"].id, exc)
            if args.strict:
                raise
            return
        if dataset is None:
            dataset = LeRobotDataset.create(
                repo_id=repo_id, root=inprogress, fps=args.fps,
                features=build_features(data["shapes"]), robot_type="teleavatar", use_videos=True,
            )
        path = Path(data["audit"]["source"])
        if path not in sources:
            sources[path] = recording_metadata(path, recordings[path], calibrations)
        data["source"].update(sources[path])
        _commit_episode(dataset, data, encoded, data["task"])
        data["audit"]["episode_index"] = int(dataset.num_episodes - 1)
        _write_jsonl(audit_path, data["audit"])
        saved += 1
        saved_frames += len(data["ticks"])
        logger.info("saved episode %s (%d frames)", data["interval"].id, len(data["ticks"]))

    with _staging_dir(output_dir) as staging_root, ThreadPoolExecutor(max_workers=workers) as executor:
        for path in paths:
            logger.info("scanning %s", path)
            try:
                if args.whole_bag:
                    whole = whole_bag_interval(path, args.fps, offset_ns)
                    intervals = [EpisodeInterval("whole_bag", whole.a_ns, whole.b_ns, whole.ticks)]
                    origin_ns = whole.origin_ns
                    shapes = whole.camera_shapes
                    camera_idrs = {
                        camera: times[bisect_right(times, whole.ticks[0]) - 1]
                        for camera, times in whole.camera_idrs.items()
                    }
                else:
                    camera_idrs = {}
                    shapes = probe_camera_shapes(path)
                    if set(shapes) != set(CAMERAS.values()):
                        raise ValueError("bag does not contain all three camera streams")
                    events, origin_ns = extract_xy_events(path)
                    intervals, counts = segment_xy_events(events, args.fps, offset_ns)
                    logger.info("%s: %s", path.name, counts)
                if not intervals:
                    continue

                shapes = {
                    camera: (output_sizes[camera][1], output_sizes[camera][0], 3) if camera in output_sizes else shape
                    for camera, shape in shapes.items()
                }
                if expected_shapes is None:
                    expected_shapes = shapes
                elif shapes != expected_shapes:
                    raise ValueError(f"camera resolutions in {path} differ from the first bag with episodes")
            except Exception as exc:
                skipped_records.append({"source": str(path), "reason": str(exc)})
                if args.strict:
                    raise
                logger.warning("skipping %s: %s", path, exc)
                continue

            task = resolve_task(path, recordings[path], args.task_map, args.task)
            for interval in intervals:
                if args.max_episodes is not None and submitted >= args.max_episodes:
                    break
                stage_root = staging_root / f"{submitted:06d}"
                try:
                    data = prepare_episode(
                        path, interval, origin_ns, args.fps, offset_ns, shapes, camera_idrs,
                        stage_root, whole_bag=args.whole_bag, crf=args.crf,
                        nvenc_preset=args.nvenc_preset, allow_cpu_fallback=not args.no_cpu_fallback,
                        output_sizes=output_sizes,
                    )
                except Exception as exc:
                    skipped_records.append({"source": str(path), "episode_id": interval.id, "reason": str(exc)})
                    if args.strict:
                        raise
                    logger.warning("skipping episode %s from %s: %s", interval.id, path, exc)
                    continue
                data["source"] = {
                    "source_start_ns": origin_ns + interval.a_ns,
                    "source_end_ns": origin_ns + interval.b_ns,
                }
                data["task"] = task
                outputs = {camera: stage_root / f"{camera}.mp4.tmp" for camera in CAMERAS.values()}
                gpu = submitted % gpu_count if gpu_count else None
                future = executor.submit(_encode_job, data, outputs, args.fps, gpu, sample_frames_from_video)
                queue.append((data, future))
                submitted += 1
                if len(queue) >= max_pending:
                    drain_one()
            if args.max_episodes is not None and submitted >= args.max_episodes:
                break
        while queue:
            drain_one()

    if dataset is None or saved == 0:
        raise RuntimeError("no episodes were converted; no dataset was created")
    for record in skipped_records:
        _write_jsonl(inprogress / "meta" / "skipped_episodes.jsonl", record)
    os.replace(inprogress, output_dir)
    report = {"output": str(output_dir), "episodes": saved, "skipped": len(skipped_records), "frames": saved_frames}
    print(json.dumps(report, indent=2))


def parse_size(value: str) -> tuple[int, int] | None:
    if value.strip().lower() in ("source", "original"):
        return None
    match = re.fullmatch(r"(\d+)[xX*](\d+)", value.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, e.g. 1920x960, got {value!r}")
    width, height = map(int, match.groups())
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise argparse.ArgumentTypeError(f"{value}: width and height must be positive even numbers")
    return width, height


def load_task_map(path) -> dict[str, str]:
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"{path}: {exc}") from exc
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and key.strip() and isinstance(value, str) and value.strip()
        for key, value in data.items()
    ):
        raise argparse.ArgumentTypeError(f"{path}: expected a JSON object of recording name -> task")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_directory", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--repo_id")
    parser.add_argument("--fps", type=int, default=45)
    parser.add_argument("--task", default="Teleoperated manipulation")
    parser.add_argument("--task_map", type=load_task_map, default={}, metavar="FILE")
    parser.add_argument("--head_resolution", type=parse_size, default=(1920, 960), metavar="WIDTHxHEIGHT|source")
    parser.add_argument("--wrist_resolution", type=parse_size, default=None, metavar="WIDTHxHEIGHT|source")
    parser.add_argument("--multibag", action="store_true")
    parser.add_argument("--whole_bag", action="store_true")
    parser.add_argument("--crf", type=int, default=28)
    parser.add_argument("--nvenc_preset", default="p5")
    parser.add_argument("--nvenc_sessions", type=int, default=7)
    parser.add_argument("--no_cpu_fallback", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--max_episodes", type=int)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        print(f"conversion failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

