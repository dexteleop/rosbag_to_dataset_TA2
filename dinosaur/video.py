"""All-IDR H.265 staging and encoding for Dinosaur episode videos."""

from __future__ import annotations

import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

NS = 1_000_000_000
_nvenc_slots = threading.BoundedSemaphore(7)


def detect_gpu_count() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(line.startswith("GPU ") for line in result.stdout.splitlines())


def set_nvenc_sessions(n: int) -> None:
    if n < 1:
        raise ValueError("NVENC session count must be positive")
    global _nvenc_slots
    _nvenc_slots = threading.BoundedSemaphore(n)


def _annexb_nal_types(data: bytes):
    starts = []
    i = 0
    while i + 3 <= len(data):
        if data[i:i + 4] == b"\x00\x00\x00\x01":
            starts.append((i, 4))
            i += 4
        elif data[i:i + 3] == b"\x00\x00\x01":
            starts.append((i, 3))
            i += 3
        else:
            i += 1
    for index, (start, size) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(data)
        if start + size < end:
            yield (data[start + size] >> 1) & 0x3F


def has_idr(data: bytes) -> bool:
    return next((nal_type in (19, 20) for nal_type in _annexb_nal_types(data) if nal_type < 32), False)


def _length_prefixed_has_idr(data: bytes) -> bool:
    offset = 0
    while offset + 4 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        offset += 4
        if size == 0 or offset + size > len(data):
            return False
        nal_type = (data[offset] >> 1) & 0x3F
        if nal_type < 32:
            return nal_type in (19, 20)
        offset += size
    return False


def verify_video_file(path: str | Path, width: int, height: int, fps: int, frames: int) -> dict:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if (stream.width, stream.height) != (width, height):
            raise ValueError(f"video dimensions are {stream.width}x{stream.height}, expected {width}x{height}")
        if stream.codec_context.name != "hevc":
            raise ValueError(f"video codec is {stream.codec_context.name}, expected hevc")
        rate = float(stream.average_rate or 0)
        if abs(rate - fps) > 0.01:
            raise ValueError(f"video rate is {rate:g}, expected {fps}")
        if stream.frames != frames:
            raise ValueError(f"video has {stream.frames} frames, expected {frames}")
        extradata = stream.codec_context.extradata or b""
        if len(extradata) < 22 or (extradata[21] & 3) != 3:
            raise ValueError("expected four-byte HEVC NAL length prefixes")
        count = 0
        for packet in container.demux(stream):
            if packet.size == 0:
                continue
            if not packet.is_keyframe or not _length_prefixed_has_idr(bytes(packet)):
                raise ValueError("video contains a packet without an IDR keyframe")
            if packet.pts is None:
                raise ValueError("video packet has no PTS")
            pts = round(int(packet.pts) * float(packet.time_base or stream.time_base) * 90_000)
            if pts != round(count * 90_000 / fps):
                raise ValueError(f"unexpected video PTS {pts} at frame {count}")
            count += 1
        if count != frames:
            raise ValueError(f"video has {count} packets, expected {frames}")
        return {"width": width, "height": height, "fps": rate, "frames": count, "codec": "hevc"}


def video_filters(fps: int, grid_start: float, output_size: tuple[int, int] | None = None, *, gpu: bool = False) -> str:
    filters = f"fps={fps}:start_time={grid_start:.6f}:round=up,setpts=PTS-STARTPTS"
    if output_size is not None:
        width, height = output_size
        filters += (f",scale_cuda={width}:{height}:interp_algo=bilinear" if gpu
                    else f",scale={width}:{height}:flags=area")
    return filters


class AllIdrVideoBuffer:
    def __init__(
        self,
        root_dir: str | Path,
        fps: int,
        crf: int = 28,
        nvenc_preset: str = "p5",
        cpu_preset: str = "ultrafast",
        spill_to_disk: bool = False,
        allow_cpu_fallback: bool = True,
        output_sizes: dict[str, tuple[int, int]] | None = None,
    ):
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.root_dir = Path(root_dir)
        self.fps = fps
        self.crf = crf
        self.nvenc_preset = nvenc_preset
        self.cpu_preset = cpu_preset
        self.spill_to_disk = spill_to_disk
        self.allow_cpu_fallback = allow_cpu_fallback
        self.output_sizes = output_sizes or {}
        self._packets: dict[str, list[tuple[bytes, int]]] = {}
        self._containers = {}
        self._streams = {}
        self._first_ts: dict[str, int] = {}
        self._last_data: dict[str, bytes] = {}
        self._last_pts: dict[str, int] = {}
        self._dimensions: dict[str, tuple[int, int]] = {}
        self._ts_paths: dict[str, Path] = {}
        self._closed = False

    def reset_camera(self, camera_name: str) -> None:
        if self.spill_to_disk or self._closed:
            raise RuntimeError("only open RAM buffers can reset a camera")
        self._packets.pop(camera_name, None)
        self._first_ts.pop(camera_name, None)
        self._dimensions.pop(camera_name, None)

    def add_packet(self, camera_name: str, packet_data: bytes, width: int, height: int, codec: str, ts: int) -> None:
        if self._closed:
            raise RuntimeError("video buffer is already closed")
        if codec != "H265" or not packet_data:
            raise ValueError("expected non-empty Annex-B H.265 packet data")
        dimensions = (width, height)
        if camera_name in self._dimensions and self._dimensions[camera_name] != dimensions:
            raise ValueError(f"camera {camera_name} changed dimensions during an episode")
        self._dimensions[camera_name] = dimensions
        self._first_ts.setdefault(camera_name, int(ts))
        if self.spill_to_disk:
            self._write_ts(camera_name, packet_data, int(ts))
        else:
            self._packets.setdefault(camera_name, []).append((bytes(packet_data), int(ts)))

    def _write_ts(self, camera_name: str, data: bytes, ts: int | None) -> None:
        import av

        container = self._containers.get(camera_name)
        if container is None:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            path = self.root_dir / f"{camera_name}.ts"
            container = av.open(str(path), mode="w", format="mpegts")
            self._ts_paths[camera_name] = path
            self._containers[camera_name] = container
            stream = container.add_stream("hevc", rate=self.fps)
            stream.codec_context.options = {"x265-params": "log-level=none"}
            stream.width, stream.height = self._dimensions[camera_name]
            stream.time_base = Fraction(1, 90_000)
            self._streams[camera_name] = stream
        last_pts = self._last_pts.get(camera_name, -1)
        if ts is None:
            # Hold the last frame for one second so the fps filter emits the final tick.
            pts = last_pts + 90_000
        else:
            pts = ((ts - self._first_ts[camera_name]) * 90_000 + NS // 2) // NS
            pts = max(pts, last_pts + 1)
        packet = av.Packet(data)
        packet.stream = self._streams[camera_name]
        packet.time_base = Fraction(1, 90_000)
        packet.pts = packet.dts = pts
        packet.duration = 90_000 if ts is None else round(90_000 / self.fps)
        container.mux(packet)
        self._last_data[camera_name] = data
        self._last_pts[camera_name] = pts

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for camera in self._first_ts:
            for data, ts in self._packets.pop(camera, ()):
                self._write_ts(camera, data, ts)
            self._write_ts(camera, self._last_data[camera], None)
            self._containers.pop(camera).close()

    def encode_camera(
        self, camera_name: str, output_tmp: str | Path, episode_length: int, first_tick_ns: int, gpu: int | None = None
    ) -> Path:
        self.close()
        ts_path = self._ts_paths[camera_name]
        output_tmp = Path(output_tmp)
        output_tmp.parent.mkdir(parents=True, exist_ok=True)
        encoded = output_tmp.with_name(output_tmp.name + ".encode.mp4")
        grid_start = max((first_tick_ns - self._first_ts[camera_name]) / NS, 0.0)
        output_size = self.output_sizes.get(camera_name)
        common = ["ffmpeg", "-y", "-v", "error", "-xerror"]
        gpu_command = common + [
            "-hwaccel", "cuda", "-hwaccel_device", str(gpu), "-hwaccel_output_format", "cuda",
            "-c:v", "hevc_cuvid", "-i", str(ts_path),
            "-vf", video_filters(self.fps, grid_start, output_size, gpu=True),
            "-frames:v", str(episode_length + 1), "-c:v", "hevc_nvenc", "-gpu", str(gpu),
            "-g", "1", "-forced-idr", "1", "-strict_gop", "1", "-preset", self.nvenc_preset,
            "-tune", "ull", "-qp", str(self.crf), "-color_range", "pc", "-f", "mp4", str(encoded),
        ]
        cpu_command = common + [
            "-i", str(ts_path), "-vf", video_filters(self.fps, grid_start, output_size),
            "-frames:v", str(episode_length + 1),
            "-c:v", "libx265", "-x265-params", "keyint=1:min-keyint=1:open-gop=0:log-level=error",
            "-preset", self.cpu_preset, "-crf", str(self.crf), "-pix_fmt", "yuv420p",
            "-color_range", "pc", "-f", "mp4", str(encoded),
        ]
        try:
            if gpu is not None:
                with _nvenc_slots:
                    try:
                        subprocess.run(gpu_command, check=True, stdin=subprocess.DEVNULL)
                    except (OSError, subprocess.CalledProcessError):
                        encoded.unlink(missing_ok=True)
                        if not self.allow_cpu_fallback:
                            raise RuntimeError(f"GPU encode failed for {camera_name}")
                        subprocess.run(cpu_command, check=True, stdin=subprocess.DEVNULL)
            else:
                if not self.allow_cpu_fallback:
                    raise RuntimeError("no CUDA GPU is available and CPU fallback is disabled")
                subprocess.run(cpu_command, check=True, stdin=subprocess.DEVNULL)
            _finalize_video(encoded, output_tmp, episode_length, self.fps)
            return output_tmp
        finally:
            encoded.unlink(missing_ok=True)

    def encode_episode(
        self, outputs: dict[str, Path], episode_length: int, first_tick_ns: int, gpu: int | None = None
    ) -> dict[str, Path]:
        self.close()
        with ThreadPoolExecutor(max_workers=len(outputs)) as pool:
            futures = {
                name: pool.submit(self.encode_camera, name, path, episode_length, first_tick_ns, gpu)
                for name, path in outputs.items()
            }
            return {name: future.result() for name, future in futures.items()}

    def cleanup(self) -> None:
        for container in self._containers.values():
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
        for path in self._ts_paths.values():
            path.unlink(missing_ok=True)
        self._containers.clear()
        self._streams.clear()
        self._packets.clear()
        self._last_data.clear()
        self._ts_paths.clear()


def _finalize_video(source: Path, destination: Path, episode_length: int, fps: int) -> None:
    import av

    staging = destination.with_name(destination.name + ".remux")
    try:
        with av.open(str(source)) as input_container, av.open(
            str(staging), mode="w", format="mp4", options={"video_track_timescale": "90000"}
        ) as output_container:
            input_stream = input_container.streams.video[0]
            output_stream = output_container.add_stream_from_template(input_stream)
            output_stream.time_base = Fraction(1, 90_000)

            def mux(packet, count: int) -> None:
                pts = round(count * 90_000 / fps)
                packet.stream = output_stream
                packet.time_base = Fraction(1, 90_000)
                packet.pts = packet.dts = pts
                packet.duration = round((count + 1) * 90_000 / fps) - pts
                output_container.mux(packet)

            count = 0
            last_data = None
            for packet in input_container.demux(input_stream):
                if packet.size == 0 or packet.dts is None:
                    continue
                if count >= episode_length:
                    break
                last_data = bytes(packet)
                mux(packet, count)
                count += 1
            if last_data is None:
                raise ValueError("ffmpeg produced no video packets")
            if count < episode_length and not _length_prefixed_has_idr(last_data):
                raise ValueError("cannot pad video with a non-IDR packet")
            while count < episode_length:
                packet = av.Packet(last_data)
                packet.is_keyframe = True
                mux(packet, count)
                count += 1
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)

