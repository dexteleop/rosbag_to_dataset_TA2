"""Readers and sampling helpers for raw Dinosaur D-series MCAP files."""

from __future__ import annotations

import importlib
import logging
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

NS = 1_000_000_000
STATE_ACTION_DIM = 76
STATE = "/hal/joint/state"
FK = "/kinematics/robot/whole_body_state"
COMMAND = "/kinematics/control/joint_cmd"
TARGET = "/control_gateway/robot/hybrid_cmd"
CAMERAS = {
    "/video/left_wrist/h265": "left_color",
    "/video/right_wrist/h265": "right_color",
    "/video/head/h265": "head_camera",
}
CORE_TOPICS = (STATE, FK, COMMAND, TARGET)
TAG_TASK_START = 10002001
TAG_TASK_OVER = 10002002
MIN_EPISODE_LENGTH = 30
Y_FAILURE_TAP_WINDOW_S = 6.0
Y_FAILURE_TAP_COUNT = 3
SLOTS = (*range(11, 19), *range(8))
_PROTO_PATH = Path(__file__).with_name("protocol")
_PROTO_PATH_ADDED = False


@dataclass(frozen=True)
class XYEvent:
    tag_id: int
    time_us: int
    time_ns: int

    @property
    def id(self) -> str:
        return f"{self.tag_id}-{self.time_us}"


@dataclass(frozen=True)
class EpisodeInterval:
    id: str
    a_ns: int
    b_ns: int
    ticks: np.ndarray
    tag_id: int = 0
    time_us: int = 0


@dataclass(frozen=True)
class WholeBagInterval:
    a_ns: int
    b_ns: int
    origin_ns: int
    ticks: np.ndarray
    camera_idrs: dict[str, tuple[int, ...]]
    camera_shapes: dict[str, tuple[int, int, int]]


def _add_protocol_path() -> None:
    global _PROTO_PATH_ADDED
    if not _PROTO_PATH_ADDED:
        sys.path.insert(0, str(_PROTO_PATH))
        _PROTO_PATH_ADDED = True


def _protobuf_classes():
    _add_protocol_path()
    semantic = importlib.import_module("remote_semantic_info_pb2")
    robot_cmd = importlib.import_module("robot_cmd_info_pb2")
    return semantic.RemoteSemanticInfo, robot_cmd.RobotCmdInfo


def iter_mcap(path: str | Path, *, validate_crcs: bool = True, topics=None, start_time=None, end_time=None):
    """Yield MCAP schema/channel/message triples without requiring rosbag metadata."""
    from mcap.reader import make_reader

    with Path(path).open("rb") as stream:
        yield from make_reader(stream, validate_crcs=validate_crcs).iter_messages(
            topics=topics, start_time=start_time, end_time=end_time
        )


def discover_mcaps(input_path: str | Path, multibag: bool = False) -> list[Path]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() != ".mcap" or path.name.startswith("._"):
            raise ValueError(f"Not an MCAP file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    if multibag:
        candidates = (
            Path(root) / name
            for root, _, files in os.walk(path, followlinks=True)
            for name in files if name.endswith(".mcap")
        )
    else:
        candidates = path.glob("*.mcap")
    return sorted(p for p in candidates if not p.name.startswith("._"))


def parse_video_packet(payload: bytes) -> dict:
    if len(payload) < 116:
        raise ValueError("video packet is shorter than its 112-byte header and NAL prefix")
    width, height, codec = struct.unpack_from("<ii4s", payload, 16)
    flags = payload[40]
    data_size = struct.unpack_from("<Q", payload, 56)[0]
    if codec != b"H265" or width <= 0 or height <= 0:
        raise ValueError("invalid Dinosaur H.265 video header")
    if len(payload) != 112 + data_size or payload[112:116] != b"\x00\x00\x00\x01":
        raise ValueError("invalid Dinosaur H.265 payload length or Annex-B prefix")
    return {
        "width": width,
        "height": height,
        "codec": codec.decode("ascii"),
        "flags": flags,
        "keyframe": bool(flags & 1),
        "data": payload[112:],
    }


def parse_state(payload: bytes) -> tuple[np.ndarray, int]:
    if len(payload) != 401:
        raise ValueError(f"STATE payload must be 401 bytes, got {len(payload)}")
    arrays = np.frombuffer(payload, dtype="<f4", count=80, offset=16).reshape(4, 20)
    return arrays[:3].copy(), int(payload[336])


def parse_fk(payload: bytes) -> tuple[int, np.ndarray]:
    if len(payload) != 472:
        raise ValueError(f"FK payload must be 472 bytes, got {len(payload)}")
    valid = struct.unpack_from("<I", payload, 16)[0]
    poses = np.concatenate((
        np.frombuffer(payload, dtype="<f4", count=7, offset=20),
        np.frombuffer(payload, dtype="<f4", count=7, offset=96),
    )).copy()
    return valid, poses


def parse_command(payload: bytes) -> tuple[np.ndarray, int]:
    if len(payload) != 321:
        raise ValueError(f"COMMAND payload must be 321 bytes, got {len(payload)}")
    arrays = np.frombuffer(payload, dtype="<f4", count=60, offset=16).reshape(3, 20).copy()
    return arrays, int(payload[256])


def parse_target(payload: bytes) -> tuple[int, int, np.ndarray, np.ndarray]:
    if len(payload) != 185:
        raise ValueError(f"TARGET payload must be 185 bytes, got {len(payload)}")
    space = payload[16]
    mask = struct.unpack_from("<I", payload, 17)[0] & 0xFF
    poses = np.frombuffer(payload, dtype="<f4", count=14, offset=25).copy()
    chassis_vel = np.frombuffer(payload, dtype="<f4", count=3, offset=81).copy()
    return space, mask, poses, chassis_vel


def pack76(
    motors: np.ndarray,
    ee_pose: np.ndarray,
    *,
    lift_position: np.ndarray | None = None,
    chassis_target_vel: np.ndarray | None = None,
) -> np.ndarray:
    motors = np.asarray(motors, dtype=np.float32)
    ee_pose = np.asarray(ee_pose, dtype=np.float32)
    if motors.ndim != 3 or motors.shape[1:] != (3, 20):
        raise ValueError(f"motors must have shape (N, 3, 20), got {motors.shape}")
    if ee_pose.shape != (motors.shape[0], 14):
        raise ValueError(f"ee_pose must have shape ({motors.shape[0]}, 14), got {ee_pose.shape}")
    out = np.zeros((len(motors), STATE_ACTION_DIM), dtype=np.float32)
    out[:, :48] = motors[:, :, SLOTS].reshape(-1, 48)
    out[:, 48:62] = ee_pose
    out[:, 62:71] = motors[:, :, 8:11].reshape(-1, 9)
    out[:, 71] = motors[:, 1, 19]
    if lift_position is not None:
        out[:, 72] = lift_position
    if chassis_target_vel is not None:
        out[:, 73:76] = chassis_target_vel
    if not np.isfinite(out).all():
        raise ValueError("packed Dinosaur state/action contains non-finite values")
    return out


def feature_names() -> list[str]:
    joints = [f"left_joint{i}_position" for i in range(1, 8)] + ["left_gripper_position"]
    joints += [f"right_joint{i}_position" for i in range(1, 8)] + ["right_gripper_position"]
    names = joints[:]
    for suffix in ("velocity", "effort"):
        names.extend(name.rsplit("_", 1)[0] + f"_{suffix}" for name in joints)
    for side in ("left", "right"):
        names.extend(f"{side}_ee_position_{axis}" for axis in "xyz")
        names.extend(f"{side}_ee_orientation_{axis}" for axis in "xyzw")
    names.extend(f"chassis_motor{i}_{kind}" for kind in ("position", "velocity", "effort") for i in range(1, 4))
    names.extend(("kinco_velocity", "kinco_position"))
    names.extend(f"chassis_target_vel_{axis}" for axis in ("x", "y", "yaw"))
    return names


def ticks_for_interval(a_ns: int, b_ns: int, fps: int, action_offset_ns: int = 0) -> np.ndarray:
    if fps <= 0 or b_ns <= a_ns:
        return np.empty(0, dtype=np.int64)
    k = np.arange(1, (b_ns - a_ns) * fps // NS + 1, dtype=np.int64)
    ticks = a_ns + (k * NS + fps // 2) // fps
    return ticks[ticks + action_offset_ns < b_ns]


def _deduplicate_events(events: Iterable[XYEvent]) -> list[XYEvent]:
    result, seen = [], set()
    for event in events:
        key = (event.tag_id, event.time_us)
        if key not in seen:
            seen.add(key)
            result.append(event)
    return result


def segment_xy_events(
    events: Iterable[XYEvent],
    fps: int,
    action_offset_ns: int,
    *,
    min_episode_length: int = MIN_EPISODE_LENGTH,
    y_failure_tap_window_s: float = Y_FAILURE_TAP_WINDOW_S,
    y_failure_tap_count: int = Y_FAILURE_TAP_COUNT,
) -> tuple[list[EpisodeInterval], dict[str, int]]:
    counts = {key: 0 for key in ("dup_x", "too_short", "orphan_y", "y3_discarded", "y2_warned", "unclosed_x")}
    result: list[EpisodeInterval] = []
    active: XYEvent | None = None
    start_ns = 0
    pending: tuple[EpisodeInterval, int, int] | None = None
    window_ns = round(y_failure_tap_window_s * NS)

    def resolve_pending() -> None:
        nonlocal pending
        if pending is None:
            return
        interval, taps, _ = pending
        if taps >= y_failure_tap_count:
            counts["y3_discarded"] += 1
        else:
            if taps == 2:
                counts["y2_warned"] += 1
                logging.warning("Episode %s ended with two Y taps; keeping it as ambiguous", interval.id)
            result.append(interval)
        pending = None

    for event in _deduplicate_events(events):
        if pending is not None and event.time_ns - pending[2] >= window_ns:
            resolve_pending()
        if event.tag_id == TAG_TASK_START:
            resolve_pending()
            if active is not None:
                counts["dup_x"] += 1
            active, start_ns = event, event.time_ns
        elif event.tag_id == TAG_TASK_OVER:
            if active is not None:
                ticks = ticks_for_interval(start_ns, event.time_ns, fps, action_offset_ns)
                ended = EpisodeInterval(active.id, start_ns, event.time_ns, ticks, active.tag_id, active.time_us)
                active = None
                if len(ticks) < min_episode_length:
                    counts["too_short"] += 1
                else:
                    pending = (ended, 1, event.time_ns)
            elif pending is not None and event.time_ns - pending[2] < window_ns:
                pending = (pending[0], pending[1] + 1, event.time_ns)
            else:
                counts["orphan_y"] += 1
    if active is not None:
        counts["unclosed_x"] += 1
    resolve_pending()
    return result, counts


def _summary(path: Path):
    from mcap.reader import make_reader

    with path.open("rb") as stream:
        return make_reader(stream, validate_crcs=True).get_summary()


def _summary_origin(summary) -> int | None:
    stats = getattr(summary, "statistics", None) if summary else None
    value = getattr(stats, "message_start_time", None)
    return int(value) if value is not None else None


def extract_xy_events(path: str | Path) -> tuple[list[XYEvent], int]:
    path = Path(path)
    summary = _summary(path)
    semantic_topic = "/control_gateway/remote_semantic_info"
    command_topic = "/quic_gateway/teleop/cmd"
    scans = [[semantic_topic, command_topic]]
    if summary is not None:
        available = {c.topic for c in summary.channels.values()}
        scans = [[topic] for topic in (semantic_topic, command_topic) if topic in available] or [[command_topic]]
    semantic_cls, command_cls = _protobuf_classes()
    classes = {semantic_topic: semantic_cls, command_topic: command_cls}
    origin = _summary_origin(summary)
    found = {semantic_topic: [], command_topic: []}
    for topics in scans:
        for _, channel, message in iter_mcap(path, topics=topics):
            stamp = int(message.log_time)
            if origin is None:
                origin = stamp
            record = classes[channel.topic]()
            record.ParseFromString(message.data)
            for tag in record.tags:
                if tag.tag_id in (TAG_TASK_START, TAG_TASK_OVER):
                    found[channel.topic].append(XYEvent(int(tag.tag_id), int(tag.time_us), stamp - origin))
        if found[semantic_topic]:
            break
    return _deduplicate_events(found[semantic_topic] or found[command_topic]), origin or 0


def probe_camera_shapes(path: str | Path) -> dict[str, tuple[int, int, int]]:
    found: dict[str, tuple[int, int, int]] = {}
    for _, channel, message in iter_mcap(path, topics=list(CAMERAS)):
        camera = CAMERAS[channel.topic]
        if camera not in found:
            packet = parse_video_packet(message.data)
            found[camera] = (packet["height"], packet["width"], 3)
        if len(found) == len(CAMERAS):
            break
    return found


def _scan_bag(path: Path) -> dict:
    first: dict[str, int] = {}
    camera_idrs: dict[str, list[int]] = {name: [] for name in CAMERAS.values()}
    camera_shapes: dict[str, tuple[int, int, int]] = {}
    origin = end = None
    from .video import has_idr

    for _, channel, message in iter_mcap(path, topics=[*CORE_TOPICS, *CAMERAS]):
        t = int(message.log_time)
        if origin is None:
            origin = t
        end = t
        topic = channel.topic
        if topic in CORE_TOPICS:
            first.setdefault(topic, t)
        elif topic in CAMERAS:
            packet = parse_video_packet(message.data)
            camera = CAMERAS[topic]
            camera_shapes.setdefault(camera, (packet["height"], packet["width"], 3))
            if packet["keyframe"] and has_idr(packet["data"]):
                camera_idrs[camera].append(t)
    return {
        "origin_ns": int(origin or 0),
        "end_ns": int(end or 0),
        "first": first,
        "camera_idrs": camera_idrs,
        "camera_shapes": camera_shapes,
    }


def whole_bag_interval(mcap_path: str | Path, fps: int = 45, action_offset_ns: int = 0) -> WholeBagInterval:
    scan = _scan_bag(Path(mcap_path))
    first, idrs = scan["first"], scan["camera_idrs"]
    missing = set(CORE_TOPICS) - set(first)
    missing_cameras = [camera for camera, times in idrs.items() if not times]
    if missing or missing_cameras:
        raise ValueError(f"whole bag lacks required data: topics={sorted(missing)}, cameras={sorted(missing_cameras)}")
    origin = scan["origin_ns"]
    end = scan["end_ns"] - origin
    a = max(max(first.values()), max(times[0] for times in idrs.values())) - origin
    ticks = ticks_for_interval(a, end, fps, action_offset_ns)
    if not len(ticks):
        raise ValueError("no whole-bag sampling tick has all required topics and camera IDRs")
    relative_idrs = {camera: tuple(t - origin for t in times) for camera, times in idrs.items()}
    return WholeBagInterval(a, end, origin, ticks, relative_idrs, scan["camera_shapes"])


def nearest_indices(sample_times: Sequence[int], query_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(sample_times, dtype=np.int64)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_indices = np.searchsorted(sorted_values, query_times, side="right") - 1
    if np.any(sorted_indices < 0):
        raise ValueError("a requested tick precedes the first sample")
    ages = query_times - sorted_values[sorted_indices]
    return order[sorted_indices], ages



