"""Fast unit and MCAP integration tests for Dinosaur conversion helpers."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dinosaur.convert import (
    _encode_job,
    _episode_extra,
    _robot_id,
    action_offset_ns,
    build_features,
    build_parser,
    load_task_map,
    parse_size,
    prepare_episode,
    recording_metadata,
    resolve_task,
    source_recording,
)
from dinosaur.reader import (
    CAMERAS,
    COMMAND,
    CORE_TOPICS,
    FK,
    NS,
    STATE,
    STATE_ACTION_DIM,
    TAG_TASK_OVER,
    TAG_TASK_START,
    TARGET,
    XYEvent,
    _protobuf_classes,
    _summary,
    discover_mcaps,
    extract_xy_events,
    feature_names,
    pack76,
    parse_command,
    parse_fk,
    parse_state,
    parse_target,
    parse_video_packet,
    probe_camera_shapes,
    segment_xy_events,
    whole_bag_interval,
)
from dinosaur.verify import verify_dataset
from dinosaur.video import AllIdrVideoBuffer, has_idr, video_filters
from scripts import recording_source

SEMANTIC = "/control_gateway/remote_semantic_info"
TELEOP = "/quic_gateway/teleop/cmd"


def event(tag_id: int, seconds: float, time_us: int | None = None) -> XYEvent:
    return XYEvent(tag_id, round(seconds * 1_000_000) if time_us is None else time_us, round(seconds * NS))


def annexb(nal_type: int) -> bytes:
    return b"\x00\x00\x00\x01" + bytes((nal_type << 1, 1)) + b"\x80"


def video_payload(width: int, height: int, *, keyframe: bool = True, nal_type: int = 19) -> bytes:
    data = annexb(nal_type)
    payload = bytearray(112 + len(data))
    struct.pack_into("<ii4s", payload, 16, width, height, b"H265")
    payload[40] = int(keyframe)
    struct.pack_into("<Q", payload, 56, len(data))
    payload[112:] = data
    return bytes(payload)


class TestActionOffset(unittest.TestCase):
    def test_action_offset_ns(self):
        self.assertEqual(action_offset_ns(45), round(NS / 90))
        self.assertEqual(action_offset_ns(30), round(NS / 90))
        offset_ns = action_offset_ns(120)
        self.assertEqual(offset_ns, round(NS / 240))
        self.assertLess(offset_ns, NS // 120)


class TestCli(unittest.TestCase):
    def test_parse_size(self):
        for text in ("1920x960", " 1920X960 ", "1920*960"):
            self.assertEqual(parse_size(text), (1920, 960))
        for text in ("source", " original ", "SOURCE"):
            self.assertIsNone(parse_size(text))
        for text in ("1921x960", "1920x959", "0x960", "-2x960", "1920", "1920xabc", ""):
            with self.subTest(text=text), self.assertRaises(argparse.ArgumentTypeError):
                parse_size(text)

    def test_task_map_validation_and_lookup(self):
        path = Path("/recordings/rec_20261212_120000/part.mcap")
        mapping = {"rec_20261212_120000": "folder task", "part": "stem task", "part.mcap": "file task"}
        with tempfile.TemporaryDirectory() as tmp:
            task_map = Path(tmp) / "tasks.json"
            task_map.write_text(json.dumps(mapping), encoding="utf-8")
            loaded = load_task_map(task_map)
            self.assertEqual(loaded, mapping)
            for key, expected in mapping.items():
                self.assertEqual(resolve_task(path, path.parent.name, loaded, "default"), expected)
                del loaded[key]
            self.assertEqual(resolve_task(path, path.parent.name, loaded, "default"), "default")
            for invalid in ([], {"": "task"}, {" ": "task"}, {"bag": " "}, {"bag": 4}, None):
                with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                    task_map.write_text(json.dumps(invalid), encoding="utf-8")
                    load_task_map(task_map)
            task_map.write_text("invalid JSON", encoding="utf-8")
            with self.assertRaises(argparse.ArgumentTypeError):
                load_task_map(task_map)
            with self.assertRaises(argparse.ArgumentTypeError):
                load_task_map(Path(tmp) / "missing.json")

    def test_defaults_and_resolution_options(self):
        parser = build_parser()
        required = ["--input_directory", "input.mcap", "--output_dir", "output"]
        args = parser.parse_args(required)
        self.assertEqual((args.head_resolution, args.wrist_resolution), ((1920, 960), None))
        self.assertEqual((args.crf, args.nvenc_preset, args.task_map), (28, "p5", {}))
        args = parser.parse_args(required + ["--head_resolution", "source", "--wrist_resolution", "1280x400"])
        self.assertEqual((args.head_resolution, args.wrist_resolution), (None, (1280, 400)))


class TestProvenance(unittest.TestCase):
    def test_robot_id_precedence_and_recording_fallback(self):
        recording = "4ACO_20261212_120000"
        calibration = {"metadata": {"device_id": "calibration-robot"}}
        for config, expected in (
            ({"device_code": "D123", "hdid": "H456"}, "D123"),
            ({"device_code": " ", "hdid": "H456"}, "H456"),
            ({"device_code": 12, "hdid": "H456"}, "H456"),
            ({}, "calibration-robot"),
            ([], "calibration-robot"),
        ):
            with self.subTest(config=config):
                self.assertEqual(_robot_id(recording, config, calibration), expected)
        self.assertEqual(_robot_id(recording, {}, {}), "4ACO")
        for device_id in ("default", "", " ", None, 12):
            self.assertIsNone(_robot_id("rec_20261212_120000", {}, {"metadata": {"device_id": device_id}}))
        self.assertIsNone(_robot_id("unnamed", {}, {}))

    def test_source_recording_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            direct = root / "one.mcap"
            direct.touch()
            nested = root / "rec_20261212_120000" / "part.mcap"
            nested.parent.mkdir()
            nested.touch()
            self.assertEqual(source_recording(direct, root), "one")
            self.assertEqual(source_recording(direct, direct), "one")
            self.assertEqual(source_recording(nested, root), nested.parent.name)

    def test_episode_extra_adds_fields_and_restores_writer(self):
        module = ModuleType("lerobot.datasets.lerobot_dataset")
        module.write_episode = Mock()
        original = module.write_episode
        datasets = ModuleType("lerobot.datasets")
        datasets.lerobot_dataset = module
        modules = {"lerobot": ModuleType("lerobot"), "lerobot.datasets": datasets,
                   "lerobot.datasets.lerobot_dataset": module}
        with patch.dict(sys.modules, modules):
            row = {"episode_index": 0}
            with self.assertRaisesRegex(RuntimeError, "save failed"):
                with _episode_extra({"robot_id": "D123", "calibration": None}):
                    module.write_episode(row, Path("dataset"))
                    raise RuntimeError("save failed")
            self.assertIs(module.write_episode, original)
        self.assertEqual(row, {"episode_index": 0, "robot_id": "D123", "calibration": None})
        original.assert_called_once_with(row, Path("dataset"))


class TestVerifyDataset(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.meta = self.root / "meta"
        (self.meta / "calibration").mkdir(parents=True)

    def _verify(self, length=1, *, unpaired=None, **provenance):
        import pyarrow as pa
        import pyarrow.parquet as pq

        fps = 45
        features = build_features(dict.fromkeys(CAMERAS.values(), (2, 2, 3)))
        info = dict(codebase_version="v2.1", fps=fps, features=features,
                    total_episodes=1, total_frames=length, total_videos=3)
        episode = dict(episode_index=0, length=length, source_recording="rec", robot_id=None,
                       source_mcap=["rec.mcap"], source_mcap_sha256=["a" * 64],
                       source_start_ns=0, source_end_ns=length * NS // fps,
                       calibration=None, calibration_sha256=None)
        episode.update(provenance)
        (self.meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
        (self.meta / "episodes.jsonl").write_text(json.dumps(episode) + "\n", encoding="utf-8")
        (self.meta / "episodes_stats.jsonl").write_text('{"episode_index": 0}\n', encoding="utf-8")

        indices = np.arange(length)
        vectors = {key: np.zeros((length, STATE_ACTION_DIM), dtype=np.float32)
                   for key in ("action", "observation.state")}
        if unpaired is not None:
            column, dim = unpaired
            vectors[column][0, dim] = 1
        table = pa.table({
            "episode_index": np.zeros_like(indices), "index": indices, "frame_index": indices,
            "timestamp": (indices / fps).astype(np.float32),
            **{key: pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), STATE_ACTION_DIM)
               for key, values in vectors.items()},
        })
        pq.write_table(table, self.root / "episode.parquet")

        with patch("dinosaur.verify._load_dataset") as load_dataset, patch("dinosaur.verify.verify_video_file"):
            dataset = load_dataset.return_value
            dataset.root = self.root
            dataset.meta.features = features
            dataset.meta.get_data_file_path.return_value = "episode.parquet"
            dataset.meta.get_video_file_path.return_value = "camera.mp4"
            dataset.__getitem__.return_value = {
                **{key: values[0] for key, values in vectors.items()},
                **{f"observation.images.{camera}": np.arange(12).reshape(3, 2, 2) for camera in CAMERAS.values()},
            }
            return verify_dataset(self.root)

    def test_long_float32_timestamps(self):
        self.assertTrue(self._verify(length=3000)["valid"])

    def test_invalid_calibration_provenance(self):
        outside = self.meta / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        sha = recording_source.file_sha256(outside)
        for path in ("meta/calibration/../outside.json", None):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "calibration"):
                self._verify(calibration=path, calibration_sha256=sha)

    def test_nonzero_unpaired_dimensions(self):
        for column, dim in (("action", 72), ("observation.state", 73)):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "nonzero unpaired dimensions"):
                self._verify(unpaired=(column, dim))


class TestSegmentation(unittest.TestCase):
    def test_normal_pair_and_deduplicated_retransmission(self):
        events = [event(TAG_TASK_START, 0), event(TAG_TASK_OVER, 2), event(TAG_TASK_OVER, 2.013, 2_000_000)]
        episodes, counts = segment_xy_events(events, 45, round(NS / 90))
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].id, f"{TAG_TASK_START}-0")
        self.assertGreaterEqual(len(episodes[0].ticks), 30)
        self.assertEqual(counts["orphan_y"], 0)

    def test_duplicate_x_restarts_open_segment(self):
        episodes, counts = segment_xy_events(
            [event(TAG_TASK_START, 0), event(TAG_TASK_START, 1), event(TAG_TASK_OVER, 3)], 45, 0
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].time_us, 1_000_000)
        self.assertEqual(counts["dup_x"], 1)

    def test_orphan_y_and_unclosed_x(self):
        episodes, counts = segment_xy_events(
            [event(TAG_TASK_OVER, 0), event(TAG_TASK_START, 1)], 45, 0
        )
        self.assertEqual(episodes, [])
        self.assertEqual(counts["orphan_y"], 1)
        self.assertEqual(counts["unclosed_x"], 1)

    def test_short_segment_is_discarded(self):
        episodes, counts = segment_xy_events(
            [event(TAG_TASK_START, 0), event(TAG_TASK_OVER, 0.2)], 45, 0
        )
        self.assertEqual(episodes, [])
        self.assertEqual(counts["too_short"], 1)

    def test_three_y_taps_within_window_discard(self):
        episodes, counts = segment_xy_events(
            [event(TAG_TASK_START, 0), event(TAG_TASK_OVER, 2), event(TAG_TASK_OVER, 3), event(TAG_TASK_OVER, 4)],
            45, 0,
        )
        self.assertEqual(episodes, [])
        self.assertEqual(counts["y3_discarded"], 1)

    def test_y_taps_after_window_keep_first_episode(self):
        episodes, counts = segment_xy_events(
            [event(TAG_TASK_START, 0), event(TAG_TASK_OVER, 2), event(TAG_TASK_OVER, 8.1), event(TAG_TASK_OVER, 8.2)],
            45, 0,
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(counts["orphan_y"], 2)

    def test_two_y_taps_warn_and_keep(self):
        episodes, counts = segment_xy_events(
            [event(TAG_TASK_START, 0), event(TAG_TASK_OVER, 2), event(TAG_TASK_OVER, 3)], 45, 0
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(counts["y2_warned"], 1)

    def test_three_y_taps_at_exact_six_second_gap(self):
        for taps, orphans in (((2, 8, 9), 2), ((2, 3, 9), 1)):
            with self.subTest(taps=taps):
                events = [event(TAG_TASK_START, 0)] + [event(TAG_TASK_OVER, t) for t in taps]
                episodes, counts = segment_xy_events(events, 45, 0)
                self.assertEqual([e.b_ns for e in episodes], [2 * NS])
                self.assertEqual(counts["y3_discarded"], 0)
                self.assertEqual(counts["orphan_y"], orphans)


class TestBinaryHelpers(unittest.TestCase):
    def test_parse_state(self):
        payload = struct.pack("<16x80fB64x", *range(1, 81), 0x37)
        motors, mask = parse_state(payload)
        np.testing.assert_array_equal(motors, np.arange(1, 61).reshape(3, 20))
        self.assertEqual(mask, 0x37)

    def test_parse_fk(self):
        payload = struct.pack("<16xI7f48x7f348x", 0x10203, *range(11, 25))
        valid, pose = parse_fk(payload)
        self.assertEqual(valid, 0x10203)
        np.testing.assert_array_equal(pose, np.arange(11, 25))

    def test_parse_command(self):
        payload = struct.pack("<16x60fB64x", *range(101, 161), 0x2B)
        motors, mask = parse_command(payload)
        np.testing.assert_array_equal(motors, np.arange(101, 161).reshape(3, 20))
        self.assertEqual(mask, 0x2B)

    def test_parse_target(self):
        payload = struct.pack("<16xBI4x17f92x", 2, 0x1234562F, *range(31, 48))
        space, mask, pose, chassis_vel = parse_target(payload)
        self.assertEqual((space, mask), (2, 0x2F))
        np.testing.assert_array_equal(pose, np.arange(31, 45))
        np.testing.assert_array_equal(chassis_vel, np.arange(45, 48))

    def test_task_target_preserves_disabled_chassis_velocity(self):
        payload = struct.pack("<16xBI4x17f92x", 0, 0, *range(17))
        space, mask, _, chassis_vel = parse_target(payload)
        self.assertEqual((space, mask), (0, 0))
        np.testing.assert_array_equal(chassis_vel, [14, 15, 16])
        self.assertTrue(chassis_vel.flags.owndata)

    def test_malformed_core_lengths(self):
        for parse, size in ((parse_state, 401), (parse_fk, 472), (parse_command, 321), (parse_target, 185)):
            for length in (size - 1, size + 1):
                with self.subTest(parser=parse.__name__, length=length), self.assertRaises(ValueError):
                    parse(bytes(length))

    def test_pack76_slot_mapping(self):
        motors = np.arange(120, dtype=np.float32).reshape(2, 3, 20)
        pose = np.arange(28, dtype=np.float32).reshape(2, 14)
        output = pack76(motors, pose, lift_position=motors[:, 0, 19])
        self.assertEqual(output.shape, (2, STATE_ACTION_DIM))
        slots = [*range(11, 19), *range(8)]
        for index in range(2):
            expected = np.concatenate([motors[index, field, slots] for field in range(3)])
            np.testing.assert_array_equal(output[index, :48], expected)
            np.testing.assert_array_equal(output[index, 48:62], pose[index])
            np.testing.assert_array_equal(output[index, 62:71], motors[index, :, 8:11].reshape(-1))
        np.testing.assert_array_equal(output[:, 71], motors[:, 1, 19])
        np.testing.assert_array_equal(output[:, 72], motors[:, 0, 19])
        np.testing.assert_array_equal(output[:, 73:76], np.zeros((2, 3)))
        chassis_vel = np.arange(6, dtype=np.float32).reshape(2, 3)
        action = pack76(motors, pose, chassis_target_vel=chassis_vel)
        np.testing.assert_array_equal(action[:, :72], output[:, :72])
        np.testing.assert_array_equal(action[:, 72], np.zeros(2))
        np.testing.assert_array_equal(action[:, 73:76], chassis_vel)
        np.testing.assert_array_equal(pack76(motors, pose)[:, 72:], np.zeros((2, 4)))

    def test_pack76_rejects_non_finite(self):
        motors = np.zeros((1, 3, 20), dtype=np.float32)
        pose = np.zeros((1, 14), dtype=np.float32)
        for value in (np.nan, np.inf, -np.inf):
            for target in (motors[:, 0, 0], pose[:, 0]):
                target[:] = value
                with self.assertRaises(ValueError):
                    pack76(motors, pose)
                target[:] = 0
            for kwargs in ({"lift_position": [value]}, {"chassis_target_vel": [[0, value, 0]]}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    pack76(motors, pose, **kwargs)

    def test_feature_names_and_shapes(self):
        expected = []
        for kind in ("position", "velocity", "effort"):
            for side in ("left", "right"):
                expected.extend(f"{side}_joint{i}_{kind}" for i in range(1, 8))
                expected.append(f"{side}_gripper_{kind}")
        for side in ("left", "right"):
            expected.extend(f"{side}_ee_position_{axis}" for axis in "xyz")
            expected.extend(f"{side}_ee_orientation_{axis}" for axis in "xyzw")
        expected.extend(f"chassis_motor{i}_{kind}" for kind in ("position", "velocity", "effort") for i in range(1, 4))
        expected.extend(["kinco_velocity", "kinco_position", "chassis_target_vel_x", "chassis_target_vel_y", "chassis_target_vel_yaw"])
        self.assertEqual(len(feature_names()), 76)
        self.assertEqual(feature_names(), expected)
        shapes = {camera: (960, 1920, 3) for camera in CAMERAS.values()}
        features = build_features(shapes)
        for key in ("action", "observation.state"):
            self.assertEqual(features[key], {"dtype": "float32", "shape": (76,), "names": expected})
        for camera, shape in shapes.items():
            self.assertEqual(features[f"observation.images.{camera}"]["shape"], shape)

    def test_parse_video_packet_and_malformed_payload(self):
        parsed = parse_video_packet(video_payload(2560, 800))
        self.assertEqual((parsed["width"], parsed["height"]), (2560, 800))
        self.assertTrue(parsed["keyframe"])
        with self.assertRaises(ValueError):
            parse_video_packet(b"bad")
        malformed = bytearray(video_payload(1, 1))
        malformed[56] += 1
        with self.assertRaises(ValueError):
            parse_video_packet(malformed)

    def test_has_idr(self):
        self.assertTrue(has_idr(annexb(19)))
        self.assertTrue(has_idr(annexb(20)))
        self.assertFalse(has_idr(annexb(1)))
        self.assertTrue(has_idr(annexb(32) + annexb(33) + annexb(34) + annexb(19)))


class TestDiscovery(unittest.TestCase):
    def test_file_directory_multibag_and_appledouble(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as external:
            root = Path(tmp)
            direct = root / "one.mcap"
            direct.touch()
            (root / "._hidden.mcap").touch()
            nested = root / "bag" / "nested.mcap"
            nested.parent.mkdir()
            nested.touch()
            linked = root / "linked" / "other.mcap"
            linked.parent.symlink_to(external, target_is_directory=True)
            linked.touch()
            self.assertEqual(discover_mcaps(direct), [direct])
            self.assertEqual(discover_mcaps(root), [direct])
            self.assertEqual(discover_mcaps(root, multibag=True), sorted([direct, nested, linked]))


class TestVideo(unittest.TestCase):
    def test_resize_filters(self):
        base = "fps=45:start_time=0.125000:round=up,setpts=PTS-STARTPTS"
        self.assertEqual(video_filters(45, 0.125, (1920, 960), gpu=True),
                         base + ",scale_cuda=1920:960:interp_algo=bilinear")
        self.assertEqual(video_filters(45, 0.125, (1280, 400)), base + ",scale=1280:400:flags=area")
        self.assertEqual(video_filters(45, 0.125), base)
        self.assertEqual(video_filters(45, 0.125, gpu=True), base)

    def test_encoder_uses_camera_output_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = AllIdrVideoBuffer(root, 45, output_sizes={"head_camera": (1920, 960)})
            video._closed = True
            video._ts_paths = {camera: root / f"{camera}.ts" for camera in CAMERAS.values()}
            video._first_ts = dict.fromkeys(CAMERAS.values(), 0)
            with patch("dinosaur.video.subprocess.run") as run, patch("dinosaur.video._finalize_video"):
                for camera, gpu in (("head_camera", 0), ("head_camera", None), ("left_color", 0)):
                    video.encode_camera(camera, root / f"{camera}.mp4", 10, 0, gpu)
            filters = [call.args[0][call.args[0].index("-vf") + 1] for call in run.call_args_list]
            self.assertIn(",scale_cuda=1920:960:interp_algo=bilinear", filters[0])
            self.assertIn(",scale=1920:960:flags=area", filters[1])
            self.assertNotIn("scale", filters[2])

    def test_encode_job_checks_and_samples_output_shapes(self):
        paths = {camera: Path(f"{camera}.mp4") for camera in CAMERAS.values()}
        shapes = {"head_camera": (960, 1920, 3), "left_color": (400, 1280, 3), "right_color": (400, 1280, 3)}
        video = Mock()
        sampler = Mock()

        def sample_frames_from_video(video_path, episode_length, fps, width, height):
            return sampler(video_path, episode_length, fps, width, height)

        with patch("dinosaur.convert.verify_video_file") as verify:
            encoded = _encode_job({"video": video, "ticks": np.array([100, 200]), "shapes": shapes},
                                  paths, 45, 0, sample_frames_from_video)
        self.assertEqual(encoded["paths"], paths)
        for camera, path in paths.items():
            height, width, _ = shapes[camera]
            verify.assert_any_call(path, width, height, 45, 2)
            sampler.assert_any_call(path, 2, 45, width, height)
        video.cleanup.assert_called_once()


class McapTests(unittest.TestCase):
    def _writer(self, path: Path, **options):
        from mcap.writer import Writer

        stream = path.open("wb")
        writer = Writer(stream, **options)
        writer.start()
        return writer, stream

    def _write_tags(self, writer, topic: str, tags, log_time: int):
        semantic_cls, command_cls = _protobuf_classes()
        message = semantic_cls() if topic == SEMANTIC else command_cls()
        for tag_id, time_us in tags:
            tag = message.tags.add()
            tag.tag_id, tag.time_us = tag_id, time_us
        schema_id = writer.register_schema(message.DESCRIPTOR.name, "protobuf", b"")
        channel_id = writer.register_channel(topic, "protobuf", schema_id)
        writer.add_message(channel_id, log_time, message.SerializeToString(), publish_time=log_time)

    def test_attachments_and_calibration_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = b'{"device_code":"D123","hdid":"H456"}'
            calibration = b'{"metadata":{"device_id":"calibration-robot"},"offsets":[1,2]}'
            store = recording_source.CalibrationStore(root / "dataset")
            rows = []
            for name in ("one.mcap", "two.mcap"):
                path = root / name
                writer, stream = self._writer(path)
                for attachment, data in (("robot_config.json", config), ("calibration.json", calibration)):
                    writer.add_attachment(0, NS, attachment, "application/json", data)
                writer.finish()
                stream.close()
                self.assertEqual(recording_source.mcap_attachment(path, "robot_config.json"), config)
                self.assertEqual(recording_source.mcap_attachment(path, "calibration.json"), calibration)
                self.assertIsNone(recording_source.mcap_attachment(path, "absent.json"))
                row = recording_metadata(path, "rec_20261212_120000", store)
                self.assertEqual(row["robot_id"], "D123")
                self.assertEqual(row["source_recording"], "rec_20261212_120000")
                self.assertEqual(row["source_mcap"], [name])
                self.assertEqual(row["source_mcap_sha256"], [recording_source.file_sha256(path)])
                rows.append(row)
            self.assertEqual(rows[0]["calibration"], rows[1]["calibration"])
            stored = root / "dataset" / rows[0]["calibration"]
            self.assertEqual(stored.read_bytes(), calibration)
            self.assertEqual(recording_source.file_sha256(stored), rows[0]["calibration_sha256"])
            self.assertEqual(len(list(stored.parent.iterdir())), 1)
            self.assertEqual(store.add(calibration, "different-robot"),
                             (rows[0]["calibration"], rows[0]["calibration_sha256"]))

    def test_missing_and_invalid_attachment_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = recording_source.CalibrationStore(root / "dataset")
            cases = (
                (None, None, None),
                (b"broken", b"broken", None),
                (b"[]", b"[]", None),
                (b'{"hdid":"H456"}', None, "H456"),
                (None, b'{"metadata":{"device_id":"D789"}}', "D789"),
            )
            for config, calibration, expected_id in cases:
                with self.subTest(config=config, calibration=calibration):
                    path = root / "source.mcap"
                    writer, stream = self._writer(path)
                    for name, data in (("robot_config.json", config), ("calibration.json", calibration)):
                        if data is not None:
                            writer.add_attachment(0, NS, name, "application/json", data)
                    writer.finish()
                    stream.close()
                    if expected_id == "D789":
                        row = recording_metadata(path, "rec_20261212_120000", store)
                    else:
                        with self.assertLogs(level="WARNING"):
                            row = recording_metadata(path, "rec_20261212_120000", store)
                        self.assertIsNone(row["calibration"])
                        self.assertIsNone(row["calibration_sha256"])
                    self.assertEqual(row["robot_id"], expected_id)

    def test_extract_semantic_events_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            semantic_path = Path(tmp) / "semantic.mcap"
            writer, stream = self._writer(semantic_path)
            for index, tag in enumerate(((TAG_TASK_START, 1), (TAG_TASK_OVER, 2), (TAG_TASK_OVER, 2))):
                self._write_tags(writer, SEMANTIC, [tag], 10_000 + index * 1_000)
            self._write_tags(writer, TELEOP, [(TAG_TASK_START, 3)], 13_000)
            writer.finish()
            stream.close()
            events, origin = extract_xy_events(semantic_path)
            self.assertEqual([(e.tag_id, e.time_us) for e in events], [(TAG_TASK_START, 1), (TAG_TASK_OVER, 2)])
            self.assertEqual([e.time_ns for e in events], [0, 1_000])
            self.assertEqual(origin, 10_000)

            fallback_path = Path(tmp) / "fallback.mcap"
            writer, stream = self._writer(fallback_path)
            self._write_tags(writer, TELEOP, [(TAG_TASK_START, 10), (TAG_TASK_OVER, 20)], 50_000)
            writer.finish()
            stream.close()
            events, _ = extract_xy_events(fallback_path)
            self.assertEqual([e.tag_id for e in events], [TAG_TASK_START, TAG_TASK_OVER])
            self.assertEqual(events[0].time_ns, events[1].time_ns)

    def test_multiple_tags_in_one_message_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two_y.mcap"
            writer, stream = self._writer(path)
            self._write_tags(writer, SEMANTIC, [(TAG_TASK_START, 1)], NS)
            self._write_tags(writer, SEMANTIC, [(TAG_TASK_OVER, 3), (TAG_TASK_OVER, 2)], 3 * NS)
            writer.finish()
            stream.close()
            events, _ = extract_xy_events(path)
            self.assertEqual([e.time_us for e in events], [1, 3, 2])
            episodes, counts = segment_xy_events(events, 45, 0)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(counts["y2_warned"], 1)

    def test_summary_falls_back_when_semantic_has_no_xy_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty_semantic.mcap"
            writer, stream = self._writer(path)
            self._write_tags(writer, SEMANTIC, [], NS)
            self._write_tags(writer, TELEOP, [(TAG_TASK_START, 1), (TAG_TASK_OVER, 2)], 2 * NS)
            writer.finish()
            stream.close()
            self.assertEqual({c.topic for c in _summary(path).channels.values()}, {SEMANTIC, TELEOP})
            events, origin = extract_xy_events(path)
            self.assertEqual(origin, NS)
            self.assertEqual(events, [XYEvent(TAG_TASK_START, 1, NS), XYEvent(TAG_TASK_OVER, 2, NS)])

    def test_summaryless_event_preference_and_fallback(self):
        from mcap.writer import IndexType

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summaryless.mcap"
            for semantic_tags in ([(TAG_TASK_OVER, 2)], []):
                with self.subTest(semantic_tags=semantic_tags):
                    writer, stream = self._writer(
                        path, index_types=IndexType.NONE, use_chunking=False, use_statistics=False,
                        repeat_channels=False, repeat_schemas=False, use_summary_offsets=False,
                    )
                    self._write_tags(writer, TELEOP, [(TAG_TASK_START, 1)], NS)
                    self._write_tags(writer, SEMANTIC, semantic_tags, 2 * NS)
                    writer.finish()
                    stream.close()
                    self.assertIsNone(_summary(path))
                    events, origin = extract_xy_events(path)
                    self.assertEqual(origin, NS)
                    expected = XYEvent(TAG_TASK_OVER, 2, NS) if semantic_tags else XYEvent(TAG_TASK_START, 1, 0)
                    self.assertEqual(events, [expected])

    def _write_whole_bag(self, path, missing_idr=None):
        writer, stream = self._writer(path)
        channels = {topic: writer.register_channel(topic, "raw", 0) for topic in (*CORE_TOPICS, *CAMERAS)}
        pose = (1, 2, 3, 0, 0, 0, 1)
        core = {
            STATE: struct.pack("<336xB64x", 63),
            FK: struct.pack("<16xI7f48x7f348x", 3, *pose, *pose),
            COMMAND: struct.pack("<256xB64x", 63),
            TARGET: struct.pack("<16xBI4x14f104x", 0, 63, *pose, *pose),
        }
        for index in range(101):
            stamp = NS + index * 20_000_000
            for topic, payload in core.items():
                writer.add_message(channels[topic], stamp, payload, publish_time=stamp)
            for offset, (topic, camera) in enumerate(CAMERAS.items(), 1):
                size = (3840, 1920) if camera == "head_camera" else (2560, 800)
                keyframe = index % 25 == 0
                nal_type = 19 if keyframe and camera != missing_idr else 1
                payload = video_payload(*size, keyframe=keyframe, nal_type=nal_type)
                t = stamp + offset * 1_000_000
                writer.add_message(channels[topic], t, payload, publish_time=t)
        writer.finish()
        stream.close()

    def test_probe_shapes_and_whole_bag_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "whole.mcap"
            self._write_whole_bag(path)
            shapes = probe_camera_shapes(path)
            self.assertEqual(shapes["head_camera"], (1920, 3840, 3))
            self.assertEqual(shapes["left_color"], (800, 2560, 3))
            interval = whole_bag_interval(path, fps=45, action_offset_ns=round(NS / 90))
            self.assertEqual(interval.origin_ns, NS)
            self.assertEqual(interval.a_ns, 3_000_000)
            self.assertEqual(interval.b_ns, 2 * NS + 3_000_000)
            self.assertEqual(set(interval.camera_idrs), set(CAMERAS.values()))
            self.assertEqual(interval.ticks[0], interval.a_ns + round(NS / 45))

    def test_whole_bag_missing_idr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing_idr.mcap"
            self._write_whole_bag(path, missing_idr="head_camera")
            with self.assertRaisesRegex(ValueError, "head_camera"):
                whole_bag_interval(path)

    def test_prepare_episode_76d_and_unmasked_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "episode.mcap"
            writer, stream = self._writer(path)
            channels = {topic: writer.register_channel(topic, "raw", 0) for topic in (*CORE_TOPICS, *CAMERAS)}
            motors = np.arange(80, dtype=np.float32)
            pose = (1, 2, 3, 0, 0, 0, 1)
            core = {
                STATE: struct.pack("<16x80fB64x", *motors, 63),
                FK: struct.pack("<16xI7f48x7f348x", 3, *pose, *pose),
                COMMAND: struct.pack("<16x60fB64x", *motors[:60], 63),
                TARGET: struct.pack("<16xBI4x17f92x", 0, 0, *pose, *pose, 1, 2, 3),
            }
            for index in range(51):
                stamp = NS + index * 20_000_000
                for topic, payload in core.items():
                    writer.add_message(channels[topic], stamp, payload, publish_time=stamp)
                for topic in CAMERAS:
                    writer.add_message(channels[topic], stamp, video_payload(2560, 800), publish_time=stamp)
            writer.finish()
            stream.close()
            from dinosaur.reader import EpisodeInterval

            interval = EpisodeInterval("test", 0, NS, np.array([round(NS / 45), round(2 * NS / 45)]))
            shapes = dict.fromkeys(CAMERAS.values(), (400, 1280, 3))
            sizes = dict.fromkeys(CAMERAS.values(), (1280, 400))
            data = prepare_episode(path, interval, NS, 45, action_offset_ns(45), shapes, {}, root / "staging",
                                   output_sizes=sizes)
            try:
                self.assertEqual(data["observation"].shape, (2, 76))
                self.assertEqual(data["action"].shape, (2, 76))
                np.testing.assert_array_equal(data["observation"][:, 72], [19, 19])
                np.testing.assert_array_equal(data["observation"][:, 73:76], np.zeros((2, 3)))
                np.testing.assert_array_equal(data["action"][:, 72], [0, 0])
                np.testing.assert_array_equal(data["action"][:, 73:76], [[1, 2, 3], [1, 2, 3]])
                self.assertEqual(data["audit"]["mask_ranges"]["target"], [{"start": 0, "end": 1}])
                self.assertEqual(data["shapes"], shapes)
                self.assertEqual(data["video"].output_sizes, sizes)
            finally:
                data["video"].cleanup()


if __name__ == "__main__":
    unittest.main()

