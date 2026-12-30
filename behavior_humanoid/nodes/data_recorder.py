#!/usr/bin/env python
"""Record synchronized episodes under a unique session directory.

Only **successful** episodes are kept: when reset_event reports
reason='success' the episode is saved; any other ending (manual stick reset,
failure, timeout, or shutdown mid-episode) discards the in-progress episode
dir. Episode indices only advance on a save, so saved episodes stay contiguous.

Each `dora run` creates one timestamped session folder (matching the canonical
EpisodeWriter naming), and writes per-episode dirs under it (episodes delimited
by reset_event):

  <RECORDER_OUT_DIR>/
    <task_name>_<YYYYMMDD_HHMM>/       # one per `dora run`
      episode_0000/
        data.npz     # compressed columnar episode (see behavior_humanoid/recording/episode_io.py)
        rgb.mp4      # H.264 stereo view; frame k IS data.npz row k
      episode_0001/
        data.npz
        rgb.mp4

Video frame k is data.npz row k, always: a row with no new camera frame repeats the
previous image. `has_rgb` is true only when the image
matches the row's snapshot ID; missing first images use black pixels after the
startup gate. Episodes whose
frame and row counts disagree are discarded rather than published.

Each frame dict (accumulated in memory, then serialised columnarly to data.npz by
episode_io.write_episode at close) mirrors the canonical schema (the fields the
existing training-data converters expect):
  idx, t_state, t_sim_action, t_img,
  state_root_qpos[7], state_root_qvel[6], state_body[29], state_body_vel[29],
  state_hand_left[7], state_hand_left_vel[7], state_hand_right[7],
  state_hand_right_vel[7], state_neck[2], state_neck_vel[2],
  state_objects {name: {position, quaternion, linear_velocity, angular_velocity,
                       joint_positions}} -- free-body pose where the body has one,
                 plus EVERY articulation joint (fridge doors, drawers). A body
                 bolted to the floor has no pose and only joints; it is still
                 recorded, because those joints are its whole state,
  sim_action_hand_left[7], sim_action_hand_right[7], sim_action_neck[2],
  policy_encoder_tokens[64], sim_xrt_raw_body_poses[168] when available,
  rgb_fresh (bool → has_rgb: exact snapshot image),
  info {success, stage, progress, goal_success_raw} (BHDDL info),
  teleop_state  the operator state machine's own string. Mostly "teleop".
                "pause" marks the final synchronized frame at a coordinated
                pause boundary; other paused frames are skipped. "idle"
                appears only when the idle skip is disabled. Falls back to
                "teleop" when the teleop_state edge is absent (replay graphs).

Subscribed inputs:
  record_snapshot (atomic robot/object/info/link bundle at 50 Hz;
                   plus the last-applied command; read into the existing frame fields)
  vision_frame   (uint8 stereo concat; REQUIRED — encoded into rgb.mp4. Recording
                  waits for the first one: a row without an image cannot exist.)
  teleop_state   ("idle"/"teleop"/"pause"; gates recording, see the pause skip
                  below. Optional: unwired means "always recording")
  reset_event    (delimits episodes)

Env vars:
  RECORDER_HZ         must be 50, matching the simulator snapshot rate.
  RECORDER_RGB_WAIT_MS  bounded image wait, default 250 ms; never blocks physics.
  RECORDER_RGB_BUFFER   maximum pending rows/images, default 32. Missing images
                       repeat the last committed image with has_rgb=False.
  RECORDER_OUT_DIR    output root (created if missing); default /tmp/dora_recorded_<ts>
  RECORDER_AUTHOR     author string written into data.npz's top-level info; default "dora-rs recorder"
  RECORDER_VIDEO_CRF    x264 quality for rgb.mp4, lower = better; default 14
  RECORDER_VIDEO_PRESET x264 preset; default "veryfast". Slower presets spike past
                       the 20 ms frame budget next to a 1 kHz sim.
  RECORDER_VIDEO_PIX_FMT  default "yuv420p", which needs even dimensions; "yuv444p"
                       keeps full chroma at ~2.5x the decode cost
  RECORDER_VIDEO_QUEUE  frames buffered ahead of the encoder thread; default 64
                       (~1.3 s at 50 Hz). A full queue blocks; it never drops.
  RECORDER_RESIZE       per-eye downscale of recorded RGB as "WxH" (e.g. "424x240");
                       empty = keep native render size. Affects ONLY rgb.mp4,
                       NOT the PICO stream (which is rendered upstream).
                       Stereo frames resize each eye half independently.
  RECORDER_WRITE_VIDEO_3RD  "1" to ALSO write a per-episode vision_3rd.mp4 from the
                       follow camera (needs vision_3rd wired); default "0". The ego
                       rgb.mp4 is always written and is not gated by this.
  RECORDER_SKIP_IDLE_XRT  "1" (default) to drop frames whose XRT equals the
                       default/idle pose (operator not teleoperating); "0" to keep them
  RECORDER_IDLE_XRT_ATOL  allclose tolerance for the idle match; default 1e-4
  SIM_COORDINATED_PAUSE  "1" in the live graph: one final synchronized frame,
                       then no recording until the resume barrier completes.
  RECORDER_REQUIRE_READY_STREAMS  "1" (default) to skip startup/reset frames
                       until xrt, hands, neck, latent, obj_states, info, and
                       vision_frame have all arrived.
                       Prevents incomplete frame 0 records. vision_frame is also
                       enforced unconditionally, so "0" still cannot produce a row
                       without an image.
  SIM_SONIC_VARIANT    selects the idle XRT pose and identifies the model in episode metadata
  RECORDER_REQUIRE_NONEMPTY_OBJECTS  "1" (default) to require state_objects to
                       be non-empty before recording the first frame; set "0"
                       only for tasks with legitimately empty object state.
"""
from __future__ import annotations

import gc
import json
import orjson
import os
import queue
import shutil
import signal
import sys
import uuid
import threading
import time
from pathlib import Path

import numpy as np
from dora import Node
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from behavior_humanoid.runtime.pause_runtime import PauseNode, read_json
from behavior_humanoid.recording.flow_recording import from_metadata as flow_from_metadata
from behavior_humanoid.recording.recording_sync import (ImageStateJoin, SnapshotBuilder, snapshot_key,
                                              snapshot_metadata)

from behavior_humanoid.recording import episode_io, episode_video
from behavior_humanoid.config import (
    bhddl_problem, default_xrt_pose_path, required_bhddl_activity,
)
from behavior_humanoid.runtime.monitor import FreqMonitor
from behavior_humanoid.recording.provenance import runtime_info
from behavior_humanoid.runtime.control_bundle import control_bundle, RECORDED_CONTROLS


_received_term = False


def _term_handler(_signum, _frame):
    global _received_term
    _received_term = True


signal.signal(signal.SIGTERM, _term_handler)
signal.signal(signal.SIGINT, _term_handler)


from behavior_humanoid.recording.episode_io import STATE_SLICES  # on-disk schema lives there


def _state_to_dict(state_flat: list[float]) -> dict:
    s = np.asarray(state_flat, dtype=np.float64)
    out = {}
    for k, (a, b) in STATE_SLICES.items():
        out[k] = s[a:b].tolist()
    return out


class _VideoSettings:
    """Encoder knobs for a per-episode mp4, resolved once from the environment."""

    def __init__(self, fps: int):
        self.fps = int(fps)
        self.crf = os.environ.get("RECORDER_VIDEO_CRF", "14").strip()
        self.preset = os.environ.get("RECORDER_VIDEO_PRESET", "veryfast").strip()
        self.pix_fmt = os.environ.get("RECORDER_VIDEO_PIX_FMT", "yuv420p").strip()
        self.queue_size = int(os.environ.get("RECORDER_VIDEO_QUEUE", "64"))

    def as_meta(self) -> dict:
        return {
            "codec": "libx264",
            "crf": self.crf,
            "preset": self.preset,
            "pix_fmt": self.pix_fmt,
            "fps": self.fps,
        }


class _VideoAppender:
    """Encode a frame stream to mp4 on a background thread.

    Off the event loop because that loop also services `state` at 1 kHz: a synchronous
    pipe write (610 KB frames into a 64 KB pipe) blocks for milliseconds at p99, which
    would skew the record-rate accumulator. A full queue blocks rather than drops --
    a dropped frame would break the frame-k-is-row-k invariant.
    """

    _SENTINEL = object()

    def __init__(self, path: Path, settings: _VideoSettings):
        self.path = Path(path)
        # ".tmp" before the suffix: imageio picks its backend from the extension.
        self.tmp_path = self.path.with_name(f"{self.path.stem}.tmp{self.path.suffix}")
        self.settings = settings
        self.shape: tuple[int, int, int] | None = None
        self.n_conformed = 0
        self.error: BaseException | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, settings.queue_size))
        self._n_encoded = 0
        self._n_submitted = 0
        self._warned_shape = False
        self._thread = threading.Thread(
            target=self._run, name=f"video-{self.path.parent.name}", daemon=True
        )
        self._thread.start()

    # -- producer side (event loop) ------------------------------------------ #
    def append(self, rgb: np.ndarray) -> None:
        """Queue exactly one frame. Raises if the encoder thread has already failed."""
        self._raise_if_failed()
        if self.shape is None:
            self.shape = tuple(int(v) for v in rgb.shape)
        elif tuple(rgb.shape) != self.shape:
            rgb = self._conform(rgb)
        self._enqueue(rgb)
        self._n_submitted += 1

    @property
    def drained(self) -> bool:
        """All accepted frames encoded, without closing the episode writer."""
        self._raise_if_failed()
        return self._n_encoded == self._n_submitted

    def finish(self) -> int:
        """Flush, close the encoder, publish the mp4. Returns the frames encoded."""
        self._enqueue(self._SENTINEL)
        self._thread.join(timeout=60.0)
        if self._thread.is_alive():
            raise TimeoutError(f"video encoder for {self.path.name} did not finish in 60 s")
        self._raise_if_failed()
        if self.tmp_path.exists():
            self.tmp_path.replace(self.path)   # atomic publish, on the caller's thread
        return self._n_encoded

    def abort(self) -> None:
        """Tear down without publishing. Safe to call twice, never raises."""
        while True:
            try:
                self._queue.get_nowait()       # drop the backlog so the thread exits now
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(self._SENTINEL)
        except queue.Full:
            pass
        self._thread.join(timeout=10.0)
        # After the join: ffmpeg must not still hold an fd on these paths.
        self.tmp_path.unlink(missing_ok=True)
        self.path.unlink(missing_ok=True)

    def _enqueue(self, item):
        # A failed encoder cannot drain a full queue. Wake up to report its exception.
        while True:
            self._raise_if_failed()
            try:
                self._queue.put(item, timeout=0.25)
                return
            except queue.Full:
                if not self._thread.is_alive():
                    self._raise_if_failed()
                    raise RuntimeError("video encoder stopped")

    def _raise_if_failed(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"video encoder for {self.path.name} failed") from self.error

    def _conform(self, rgb: np.ndarray) -> np.ndarray:
        """Resize an off-size frame to the episode's resolution.

        An mp4 is constant-resolution, and the alternatives are worse: dropping breaks
        frame k == row k, raising destroys an in-flight episode. Cannot fire while
        RECORDER_RESIZE is set, since _resize_eyes already pins the output size.
        """
        import cv2

        if not self._warned_shape:
            print(
                f"[recorder] vision_frame shape changed {tuple(rgb.shape)} -> {self.shape}; "
                "resizing to keep the mp4 constant-resolution",
                flush=True,
            )
            self._warned_shape = True
        self.n_conformed += 1
        h, w = self.shape[0], self.shape[1]
        return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    # -- consumer side (encoder thread) -------------------------------------- #
    def _run(self) -> None:
        writer = None
        try:
            while True:
                item = self._queue.get()
                if item is self._SENTINEL:
                    break
                if writer is None:
                    writer = self._open()
                writer.append_data(item)
                self._n_encoded += 1
        except BaseException as exc:                      # noqa: BLE001 - reported to producer
            self.error = exc
        finally:
            if writer is not None:
                try:
                    writer.close()
                except BaseException as exc:              # noqa: BLE001
                    if self.error is None:
                        self.error = exc

    def _open(self):
        import imageio.v2 as imageio

        s = self.settings
        return imageio.get_writer(
            str(self.tmp_path),
            fps=s.fps,
            codec="libx264",
            macro_block_size=1,      # never let imageio silently rescale the frame
            quality=None,            # -crf is the only quality knob in play
            pixelformat=s.pix_fmt,
            ffmpeg_log_level="error",
            ffmpeg_params=[
                "-preset", s.preset,
                "-crf", str(s.crf),
                "-g", str(s.fps),    # 1 keyframe/s: sub-second seeks for ~3% of the bytes
                # Deliberately not fragmented: a fragmented mp4 has no sample-size
                # table, so `stream.frames` reads 0 and close() cannot verify the count.
                "-movflags", "+faststart",
            ],
        )


class TextureSetTracker:
    """The texture-set map of the episode CURRENTLY being recorded.

    The ordering trap this class exists for: the reset_event that closes episode N
    already carries episode N+1's map in its metadata. Stamping straight from the
    event would record every episode with its successor's look. So the map is
    captured at each episode's START — episode 0's from the scene_ready marker,
    every later one from the reset_event that opened it — and `advance` is only
    called after `stamp` has written the closing episode's meta.

    `current` stays None until scene_ready: a physics node from before the feature
    then never sets the key at all, which is how replay tells "recorded pre-feature"
    (force vendor defaults) from "recorded with no randomization" (empty map).
    """

    def __init__(self) -> None:
        self.current: dict[str, int] | None = None

    def on_scene_ready(self, scene_xml: str) -> None:
        """Episode 0's map, from the marker the env stamped into the scene text."""
        from behavior_humanoid.scene_parser import scene_root, scene_texture_sets
        self.current = scene_texture_sets(scene_root(scene_xml))

    def stamp(self, info: dict) -> None:
        """Write the CLOSING episode's map into its meta info. Key absent = pre-feature."""
        if self.current is not None:
            info["texture_sets"] = dict(self.current)

    def advance(self, metadata: dict) -> None:
        """Adopt the NEXT episode's map from the reset_event that ended this one.

        Absent means a physics node from before the feature. sim_1k_physics always sends
        the key, "{}" included. Unparseable is not handled: the same repo's physics node
        json.dumps it a moment earlier, so a failure here is our bug, not input.
        """
        raw = (metadata or {}).get("texture_sets")
        if raw is not None:
            self.current = json.loads(raw)


def _new_session(root: Path, name: str) -> Path:
    """Keep historical names when available. Concurrent launches cannot share a directory."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    try:
        path.mkdir()
    except FileExistsError:
        path = root / f"{name}_{uuid.uuid4().hex[:12]}"
        path.mkdir()
    return path


class _EpisodeWriter:
    def __init__(
        self,
        out_root: Path,
        episode_idx: int,
        info: dict,
        video: _VideoSettings,
        write_video_3rd: bool,
    ):
        self.destination = out_root / f"episode_{episode_idx:04d}"
        if self.destination.exists():
            raise FileExistsError(self.destination)
        self.dir = out_root / f".{self.destination.name}.partial-{uuid.uuid4().hex}"
        self.dir.mkdir()
        self._published = False
        self.frames: list[dict] = []
        self.info = info
        self.video_settings = video
        self.write_video_3rd = write_video_3rd
        self.video = _VideoAppender(self.dir / episode_io.RGB_VIDEO_FILENAME, video)
        # Replay sidecar streams to disk DURING the episode (background thread,
        # like the mp4 encoder) — close() is then a rename instead of a minute of
        # compression that blocked this loop and died on a second Ctrl-C.
        self.sidecar = episode_io.ReplaySidecarStream(self.dir)
        self.video_3rd_writer = None
        self.first_t_recv: float | None = None

    def add_frame(self, frame: dict, rgb: np.ndarray) -> None:
        """Append one npz row AND exactly one video frame.

        One operation on purpose: it makes frame k == row k true by construction. The
        frame is queued first, so a dead encoder appends no row either.
        """
        self.video.append(rgb)
        self.frames.append(frame)
        self.sidecar.append(
            frame.get("state_objects"), (frame.get("info") or {}).get("lights"),
            burners=(frame.get("info") or {}).get("burners"),
            appearance=(frame.get("info") or {}).get("appearance"),
            flow=frame.get("flow"),
        )
        if self.first_t_recv is None:
            self.first_t_recv = frame.get("t_state", time.time() * 1000) / 1000.0

    def append_3rd_frame(self, rgb: np.ndarray) -> None:
        if not self.write_video_3rd:
            return
        if self.video_3rd_writer is None:
            import imageio.v2 as imageio

            self.video_3rd_writer = imageio.get_writer(
                str(self.dir / "vision_3rd.tmp.mp4"),
                fps=self.video_settings.fps,
                codec="libx264",
                macro_block_size=1,
                quality=8,
                ffmpeg_params=["-g", str(self.video_settings.fps),
                               "-movflags", "+faststart"],
            )
        self.video_3rd_writer.append_data(rgb)

    def _image_meta(self, n_rows: int) -> dict:
        meta = dict(self.video_settings.as_meta())
        shape = self.video.shape or (0, 0, 0)
        meta.update({
            "file": episode_io.RGB_VIDEO_FILENAME,
            "n_frames": n_rows,
            "height": int(shape[0]),
            "width": int(shape[1]),
            "frame_mapping": "row_index",
            "conformed_frames": self.video.n_conformed,
        })
        return meta

    def close(self) -> bool:
        """Finalise and publish the episode. False = inconsistent, nothing written.

        The video is verified before data.npz is written, so a rejected episode leaves
        nothing readable behind -- every reader discovers episodes by data.npz.
        """
        n_rows = len(self.frames)
        if n_rows == 0:
            # A success landing between episode start and the first decimated row.
            print(f"[recorder] {self.dir.name}: no frames recorded — discarding", flush=True)
            return False
        try:
            n_video = self.video.finish()
        except Exception as e:
            print(f"[recorder] {self.dir.name}: video encode failed: {e}", flush=True)
            return False
        if not self.video.path.is_file() or self.video.path.stat().st_size == 0:
            print("[recorder] missing or empty video — discarding", flush=True)
            return False
        if n_video != n_rows:
            print(
                f"[recorder] {self.dir.name}: encoded {n_video} video frames for "
                f"{n_rows} rows — discarding",
                flush=True,
            )
            return False
        # Independent check against the container's own index; None = cannot tell.
        probed = episode_video.video_frame_count(self.dir / episode_io.RGB_VIDEO_FILENAME)
        if probed is not None and probed != n_rows:
            print(
                f"[recorder] {self.dir.name}: {episode_io.RGB_VIDEO_FILENAME} holds "
                f"{probed} frames, expected {n_rows} — discarding",
                flush=True,
            )
            return False

        # Flush the per-episode payload as a single compressed data.npz (columnar,
        # float64 state / float32 control).
        # See behavior_humanoid/recording/episode_io.py for the schema.
        n_side = self.sidecar.close()
        if n_side != n_rows:
            print(
                f"[recorder] {self.dir.name}: sidecar streamed {n_side} rows for "
                f"{n_rows} frames — discarding",
                flush=True,
            )
            return False
        episode_io.write_episode(
            self.dir, self.info, text="", frames=self.frames,
            image_meta=self._image_meta(n_rows),
            skip_sidecar=True,
        )
        if self.video_3rd_writer is not None:
            try:
                self.video_3rd_writer.close()
            except Exception:
                pass
            tmp = self.dir / "vision_3rd.tmp.mp4"
            if tmp.exists():
                tmp.replace(self.dir / "vision_3rd.mp4")
        # Only a successful episode becomes visible under episode_NNNN.
        if self.destination.exists():
            raise FileExistsError(self.destination)
        self.dir.rename(self.destination)
        self._published = True
        self.dir = self.destination
        # Convert the streamed checkpoint to the canonical replay.npz in the
        # BACKGROUND: the loop stays responsive for the next episode, and the
        # episode is replayable at every instant (readers prefer replay.npz and
        # fall back to replay.jsonl.gz until the swap lands). Non-daemon: a
        # graceful stop waits for the conversion; a hard kill loses only the
        # conversion, never the sidecar.
        threading.Thread(
            target=self._finalize_sidecar,
            name=f"sidecar-npz-{self.dir.name}",
            daemon=False,
        ).start()
        print(f"[recorder] episode written: {self.dir.name} ({n_rows} frames)", flush=True)
        return True

    def _finalize_sidecar(self) -> None:
        try:
            episode_io._write_replay_sidecar(self.dir, self.frames)
            # Written (or judged unnecessary) — either way the canonical state is
            # in place, so the checkpoint goes.
            (self.dir / episode_io.REPLAY_STREAM_FILENAME).unlink(missing_ok=True)
            print(f"[recorder] {self.dir.name}: replay.npz finalized", flush=True)
        except Exception as e:
            # Keep the checkpoint: the episode stays replayable via replay.jsonl.gz.
            print(f"[recorder] {self.dir.name}: replay.npz conversion failed "
                  f"({e}) — keeping replay.jsonl.gz", flush=True)

    def discard(self) -> None:
        """Throw away the in-progress episode: stop the encoders and delete the
        episode dir. Used when an episode ends for any reason other than success,
        and when close() rejects the episode as inconsistent."""
        if self._published:
            raise RuntimeError("refusing to discard a published recording")
        try:
            self.sidecar.close(discard=True)
        except Exception:
            pass
        try:
            self.video.abort()
        except Exception:
            pass
        if self.video_3rd_writer is not None:
            try:
                self.video_3rd_writer.close()
            except Exception:
                pass
        # Only now that no subprocess holds an fd under it can the dir go. Not
        # best-effort: the index is reused, so a surviving dir leaves the discarded
        # episode's high-index JPGs inside the shorter episode written over it.
        shutil.rmtree(self.dir)
        print(f"[recorder] episode discarded: {self.dir.name} ({len(self.frames)} frames)", flush=True)


def main() -> None:
    # Avoid cyclic-GC scans of the growing frame history during recording.
    # Reference counting still frees acyclic objects; cycles wait until process exit.
    gc.disable()
    out_root = Path(os.environ.get(
        "RECORDER_OUT_DIR", f"/tmp/dora_recorded_{int(time.time())}"
    ))
    write_video_3rd = os.environ.get("RECORDER_WRITE_VIDEO_3RD", "0") == "1"

    # Optional per-eye downscale of the recorded RGB (does NOT touch the PICO
    # stream — that frame is rendered upstream in bhddl_sim and sent separately).
    # Format "WxH", e.g. "424x240"; empty keeps the native render size.
    resize_spec = os.environ.get("RECORDER_RESIZE", "").strip()
    resize_wh: tuple[int, int] | None = None
    if resize_spec:
        try:
            _w_s, _h_s = resize_spec.lower().split("x")
            resize_wh = (int(_w_s), int(_h_s))
        except Exception:
            print(f"[recorder] bad RECORDER_RESIZE={resize_spec!r}; expected WxH; ignoring", flush=True)

    def _resize_eyes(img: np.ndarray, stereo: bool) -> np.ndarray:
        """Downscale recorded RGB to the per-eye target (resize_wh). Stereo frames
        resize each eye half independently and re-concatenate so the left|right
        seam stays exactly at the midpoint; mono frames resize the whole image.
        INTER_AREA is the right filter for downscaling. No-op when resize_wh unset."""
        if resize_wh is None:
            return img
        import cv2
        tw, th = resize_wh
        if stereo:
            w = img.shape[1]
            left = cv2.resize(img[:, :w // 2], (tw, th), interpolation=cv2.INTER_AREA)
            right = cv2.resize(img[:, w // 2:], (tw, th), interpolation=cv2.INTER_AREA)
            return np.hstack([left, right])
        return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)

    # Snapshots drive one row per 50 Hz boundary, also the mp4's frame rate.
    record_hz = float(os.environ.get("RECORDER_HZ", "50"))
    if record_hz != 50:
        raise ValueError("Snapshot recording requires RECORDER_HZ=50 (the simulator snapshot rate)")
    image_join = ImageStateJoin(
        wait_s=float(os.environ.get("RECORDER_RGB_WAIT_MS", "250")) / 1000,
        capacity=int(os.environ.get("RECORDER_RGB_BUFFER", "32")),
    )
    record_generation = 0
    last_snapshot_key = None
    # Snapshots carry only the parts that moved; rows store every part's latest pose.
    part_merge = SnapshotBuilder()

    # One frame per row, so the video rate IS the record rate. No separate fps knob:
    # any other value could only produce a wrong-speed mp4.
    video_settings = _VideoSettings(fps=int(round(record_hz)))
    if resize_wh is not None and video_settings.pix_fmt == "yuv420p":
        # 4:2:0 needs even dimensions, and macro_block_size=1 passes the size straight
        # through. Only height can offend; the stereo width is a per-eye width doubled.
        if resize_wh[1] % 2:
            raise SystemExit(
                f"[recorder] RECORDER_RESIZE={resize_spec!r} gives an odd frame height "
                f"({resize_wh[1]}); {video_settings.pix_fmt} requires even dimensions "
                "(use an even per-eye height, or set RECORDER_VIDEO_PIX_FMT=yuv444p)"
            )

    # One timestamped session folder per `dora run`, matching the canonical
    # EpisodeWriter layout: <out_root>/<task_name>_<YYYYMMDD_HHMM>/episode_NNNN/.
    # This keeps each run's episodes separate instead of overwriting episode_0000.
    task_name = required_bhddl_activity("data_recorder")
    problem = bhddl_problem("data_recorder")
    # problem 0 keeps the historical folder name; any other problem says so in it.
    session = (f"{task_name}_{time.strftime('%Y%m%d_%H%M')}" if problem == 0
               else f"{task_name}_problem{problem}_{time.strftime('%Y%m%d_%H%M')}")
    session_dir = _new_session(out_root, session)

    print(
        f"[recorder] writing per-episode dirs under {session_dir} "
        f"(rgb.mp4 crf={video_settings.crf} preset={video_settings.preset} "
        f"{video_settings.pix_fmt}; vision_3rd={write_video_3rd})",
        flush=True,
    )
    print(f"[recorder] target record rate: {record_hz:.0f} Hz", flush=True)

    sonic_variant = os.environ.get("SIM_SONIC_VARIANT", "release")

    info = {
        "version": episode_io.RECORDER_VERSION,
        "runtime": runtime_info(variant=sonic_variant),
        "date": time.strftime("%Y-%m-%d"),
        "author": os.environ.get("RECORDER_AUTHOR", "dora-rs recorder"),
        "task_name": task_name,
        "bhddl_problem": problem,
        "encoder_mode": "smpl",
        "sonic_variant": sonic_variant,
        "image": (
            {"height": resize_wh[1], "width": resize_wh[0] * 2, "fps": int(record_hz)}
            if resize_wh is not None
            else {"height": 360, "width": 1280, "fps": int(record_hz)}
        ),
    }

    # Idle-frame skip: teleop_source streams the EXACT default/idle XRT pose while
    # idle (teleop_source.py: idle → xrt = default_xrt) and snaps to it on reset,
    # so xrt == default ⇒ the operator isn't actively teleoperating. Don't record
    # those frames — it trims the idle preamble from each episode. Idle is ONLY
    # ever a preamble: the A button never maps back to "idle", so the
    # single route there is the reset handler, and a reset IS the episode boundary.
    # Mid-episode the operator is in "pause" instead — a different pose and a
    # separate gate (see the pause skip below). RECORDER_SKIP_IDLE_XRT=0 disables;
    # tolerance is float32-tight since idle is an exact match.
    skip_idle_xrt = os.environ.get("RECORDER_SKIP_IDLE_XRT", "1") == "1"
    idle_xrt_atol = float(os.environ.get("RECORDER_IDLE_XRT_ATOL", "1e-4"))
    default_xrt = None
    if skip_idle_xrt:
        default_xrt = (
            np.load(default_xrt_pose_path(sonic_variant))["xrt_raw_body_poses"]
            .reshape(-1)
            .astype(np.float32)
        )

    def _is_idle_xrt(xrt_list) -> bool:
        """True when the applied XRT equals the default/idle pose (no live motion)."""
        if default_xrt is None or xrt_list is None:
            return False
        a = np.asarray(xrt_list, dtype=np.float32).ravel()
        return a.shape == default_xrt.shape and np.allclose(a, default_xrt, atol=idle_xrt_atol)

    require_ready_streams = os.environ.get("RECORDER_REQUIRE_READY_STREAMS", "1") == "1"
    require_nonempty_objects = os.environ.get("RECORDER_REQUIRE_NONEMPTY_OBJECTS", "1") == "1"

    # Used for startup readiness and the initial placeholder's image dimensions.
    last_vision: np.ndarray | None = None
    cached_teleop_state: str | None = None

    def _clear_caches() -> None:
        nonlocal last_vision, cached_teleop_state
        last_vision = None
        # "idle", not None: the source snaps to idle on this same reset_event, and
        # None would wrongly mean "no teleop_state edge, record everything".
        if cached_teleop_state is not None:
            cached_teleop_state = "idle"

    def _missing_ready_streams(command, objects, task_info) -> list[str]:
        missing: list[str] = []
        if command.get("xrt") is None:
            missing.append("xrt")
        if objects is None:
            missing.append("obj_states")
        elif require_nonempty_objects and not objects:
            missing.append("obj_states(nonempty)")
        if task_info is None:
            missing.append("info")
        if last_vision is None:
            missing.append("vision_frame")
        return missing

    episode_idx = 0
    ep: _EpisodeWriter | None = None
    frame_idx_in_ep = 0
    warmup_skip_count = 0
    no_vision_skip = 0

    def _start_episode() -> _EpisodeWriter:
        nonlocal frame_idx_in_ep
        frame_idx_in_ep = 0
        return _EpisodeWriter(
            session_dir,
            episode_idx,
            info,
            video_settings,
            write_video_3rd,
        )

    counts: dict[str, int] = {}
    texture_tracker = TextureSetTracker()
    pause_interval = None
    info["pause_intervals"] = []

    rec_freq = FreqMonitor(
        "recorder", expected_hz=record_hz, interval_s=5.0,
        is_active=lambda: ep is not None,
    )

    node = PauseNode(Node(), "recorder")

    def report_recording():
        if ep is not None and ep.frames:
            state = "paused" if cached_teleop_state == "pause" else "recording"
            print(f"[recorder] status episode={episode_idx} frames={len(ep.frames)} "
                  f"missing_rgb={image_join.missing} state={state}", flush=True)

    def write_ready_frames(*, force=False):
        if ep is None:
            return
        for row, rgb, third in image_join.ready(force=force, wait_third=write_video_3rd):
            if third is not None:
                ep.append_3rd_frame(third)
            ep.add_frame(row, rgb)
            if (len(ep.frames) == 1 or len(ep.frames) % 10 == 0
                    or (not row["rgb_fresh"] and image_join.missing == 1)):
                report_recording()
            rec_freq.tick(extra=lambda: f"ep{episode_idx} matched={image_join.matched} "
                          f"missing_rgb={image_join.missing}")
        if force:
            report_recording()

    def encoding_drained():
        if ep is None:
            return True
        return not image_join.pending and ep.video.drained and ep.sidecar.drained

    node.ready = encoding_drained
    for event in node:
        if _received_term:
            break
        write_ready_frames()
        if event["type"] != "INPUT":
            continue
        eid = event["id"]
        counts[eid] = counts.get(eid, 0) + 1

        if eid == "pause_control":
            message = read_json(event)
            if message["phase"] == "pausing":
                cached_teleop_state = "pause"
                report_recording()
                rec_freq.reset_window()
                if ep is not None:
                    pause_interval = {"pause_id": message["pause_id"], "start": time.time(), "end": None}
                    info["pause_intervals"].append(pause_interval)
            elif message["phase"] == "running":
                rec_freq.reset_window()
                cached_teleop_state = "teleop"
                report_recording()
                if pause_interval is not None:
                    pause_interval["end"] = time.time()
                    pause_interval = None
            continue
        if eid == "pause_snapshot":
            if pause_interval is not None:
                pause_interval["start"] = read_json(event)["wall_time"]
            continue
        if eid == "scene_ready":
            info["scene_xml"] = event["value"][0].as_py()
            texture_tracker.on_scene_ready(info["scene_xml"])
            continue
        if eid == "teleop_state":
            new_teleop_state = event["value"][0].as_py()
            if new_teleop_state != cached_teleop_state:
                rec_freq.reset_window()
                cached_teleop_state = new_teleop_state
                report_recording()
            continue
        if eid == "vision_frame":
            # Both renderers stamp h/w on every frame; a frame claiming none is our bug,
            # and skipping it silently recorded episodes with no RGB at all.
            md = event["metadata"]
            key = snapshot_key(md)
            if key is None or key[0] != record_generation:
                continue
            # Copy: to_numpy() views the Dora buffer, whose lifetime ends with this
            # event, but the array outlives it in the encoder queue.
            last_vision = np.ascontiguousarray(
                _resize_eyes(
                    event["value"].to_numpy().reshape(int(md["h"]), int(md["w"]), 3),
                    stereo=True)
            )
            image_join.image(md, last_vision, flow_from_metadata(md))
            write_ready_frames()
            continue
        if eid == "vision_3rd":
            md = event["metadata"]
            key = snapshot_key(md)
            if key is None or key[0] != record_generation:
                continue
            vision_3rd = _resize_eyes(
                event["value"].to_numpy().reshape(int(md["h"]), int(md["w"]), 3), stereo=False)
            image_join.image(md, np.ascontiguousarray(vision_3rd).copy(), third=True)
            write_ready_frames()
            continue
        if eid == "reset_event":
            metadata = event.get("metadata", {}) or {}
            if ep is not None:
                reason = metadata.get("reason", "")
                if reason == "success":
                    write_ready_frames(force=True)
                    # Stamp BEFORE advancing: this event's metadata already carries
                    # the NEXT episode's texture map, not this one's.
                    info["runtime"] = {
                        **info["runtime"],
                        **{key: int(metadata[key]) for key in
                           ("episode", "layout_seed", "goal_hold_ticks", "control_hz", "physics_hz")
                           if key in metadata},
                    }
                    texture_tracker.stamp(info)
                    # close() publishes nothing unless mp4 and rows agree; a rejected
                    # episode is discarded exactly like a failed one.
                    if ep.close():
                        episode_idx += 1   # only successful episodes advance the index
                    else:
                        ep.discard()
                else:
                    report_recording()
                    ep.discard()       # delete dir; reuse the same index next time
                ep = None
            info = {**info, "pause_intervals": []}
            pause_interval = None
            texture_tracker.advance(metadata)
            _clear_caches()
            record_generation = int(metadata.get("next_generation", record_generation + 1))
            last_snapshot_key = None
            image_join.reset()
            continue
        if eid != "record_snapshot":
            continue
        md = event.get("metadata") or {}
        boundary = node.enabled and md.get("pause_boundary") == "1"
        snapshot = orjson.loads(event["value"][0].as_py())
        md = {**md, **snapshot_metadata(snapshot, boundary=boundary)}
        key = snapshot_key(md)
        if (key[0] != record_generation
                or (last_snapshot_key is not None and key <= last_snapshot_key)):
            continue
        last_snapshot_key = key
        state_flat = snapshot["state"]
        # Before any skip below: a part that moves during an idle or paused row must
        # still be current in the next recorded one.
        objects = part_merge.merge_objects(key[0], snapshot["obj_states"] or {})
        task_info = snapshot["info"]
        applied = snapshot.get("applied_control")
        if applied is None:
            continue  # Startup/reset observations have no applied action yet.
        try:
            command = control_bundle(**applied)
        except (ValueError, TypeError, KeyError) as exc:
            print(f"[recorder] rejected snapshot control: {exc}", flush=True)
            continue
        if (command["generation"] != record_generation
                or command["run_epoch"] != int(md["run_epoch"])):
            continue

        if boundary and ep is None:
            continue  # Pausing before recording starts must not create an episode.

        if require_ready_streams and not boundary:
            missing = _missing_ready_streams(command, objects, task_info)
            if missing:
                warmup_skip_count += 1
                if warmup_skip_count <= 5 or warmup_skip_count % 100 == 0:
                    print(
                        f"[recorder] waiting for ready streams before frame 0 "
                        f"(skip {warmup_skip_count}; missing: {', '.join(missing)})",
                        flush=True,
                    )
                continue
            warmup_skip_count = 0

        # Unconditional, because the gate above can be switched off: one frame per row
        # is structural, so a row with no image cannot exist.
        if last_vision is None:
            no_vision_skip += 1
            if no_vision_skip <= 5 or no_vision_skip % 100 == 0:
                print(
                    f"[recorder] waiting for the first vision_frame "
                    f"(skip {no_vision_skip})",
                    flush=True,
                )
            continue
        no_vision_skip = 0

        # Don't record idle frames (operator not actively teleoperating): the XRT
        # stream is the default/idle pose. Skipping before episode-start trims
        # the idle preamble (an all-idle episode records nothing).
        if not boundary and _is_idle_xrt(command.get("xrt")):
            rec_freq.reset_window()
            continue

        # Only the coordinated boundary may add a final paused row/image.
        # Without coordination, stop immediately when teleop reports pause.
        if cached_teleop_state == "pause" and not boundary:
            rec_freq.reset_window()
            continue

        if ep is None:
            ep = _start_episode()

        idx = frame_idx_in_ep
        now_ms = int(time.time() * 1000)
        frame: dict = {"idx": idx, "t_state": now_ms, "t_sim_action": now_ms, "t_img": now_ms}
        frame.update(run_epoch=int(md["run_epoch"]), sim_step=int(md["sim_step"]),
                     pause_boundary=boundary)
        frame.update(_state_to_dict(state_flat))
        frame.update({field: command[key] for key, field in RECORDED_CONTROLS.items()
                      if key in command})
        frame["state_objects"] = objects if objects is not None else {}
        # "pause" identifies the final synchronized boundary row. The fallback
        # keeps graphs without a teleop_state edge writing "teleop" as before.
        frame["teleop_state"] = cached_teleop_state or "teleop"
        frame["info"] = task_info if task_info is not None else {"progress": 0.0}
        image_join.append(md, frame, last_vision)
        # PauseNode has already delivered the matching final image. Drain
        # preceding rows before acknowledging the pause barrier.
        write_ready_frames(force=boundary)
        frame_idx_in_ep += 1

    # Shutdown: an episode still in progress never reached success → discard it.
    if ep is not None:
        report_recording()
        ep.discard()
        ep = None
    print(f"[recorder] final counts: {counts}", flush=True)
    if episode_idx == 0:
        # Nothing was published, so the session folder is empty — the eager mkdir at
        # startup is the only reason it exists. rmdir, NOT rmtree: it removes an empty
        # directory and refuses a non-empty one, so a surprise file costs a log line
        # instead of somebody's episodes.
        try:
            session_dir.rmdir()
            print(f"[recorder] no episodes recorded — removed empty {session_dir}", flush=True)
        except OSError as e:
            print(f"[recorder] no episodes recorded, but kept {session_dir}: {e}", flush=True)
    else:
        print(f"[recorder] {episode_idx} successful episode(s) written under {session_dir}",
              flush=True)


if __name__ == "__main__":
    main()
