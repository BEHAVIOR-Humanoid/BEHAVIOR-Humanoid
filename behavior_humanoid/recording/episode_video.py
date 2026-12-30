"""Read recorded images and write rollout videos.

``episode_io.image_source`` picks the layout; see that module's "Images" section.
``EpisodeImages`` hides the difference behind ``frame(i)`` / ``iter_frames()``, and
returns ``None`` only where an image genuinely does not exist -- which, for mp4
episodes, is never.

Separate from ``episode_io`` because the realtime recorder imports that module and
must not pull PyAV into its process. Video codecs load on first use.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from behavior_humanoid.recording import episode_io


def video_frame_count(path) -> int | None:
    """Exact frame count of an mp4, from the container index, without decoding.

    None when it cannot be established: PyAV missing, file unreadable, or a fragmented
    mp4 (no sample-size table, reports 0). None means "unknown", never "empty".
    """
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            streams = container.streams.video
            if not streams:
                return None
            n = int(streams[0].frames)
    except Exception:
        return None
    return n or None


class EpisodeImages:
    """Sequential-first access to one episode's images. Use as a context manager.

    ``frame(i)`` is O(1) amortised for non-decreasing ``i`` -- what replay and dataset
    conversion both do -- since the mp4 backend keeps one decoder open and walks it
    forward. A backward jump costs a keyframe seek.
    """

    def __init__(self, ep_dir, *, n_rows: int, has_rgb=None, idx=None) -> None:
        self.dir = Path(ep_dir)
        self.n_rows = int(n_rows)
        self._source = episode_io.image_source(self.dir)
        self._has_rgb = None if has_rgb is None else np.asarray(has_rgb, dtype=bool)
        # Legacy jpgs are named by the `idx` column, not the row number.
        self._idx = None if idx is None else np.asarray(idx, dtype=np.int64)

        self._container = None
        self._stream = None
        self._decoder = None
        self._next_index = 0

        if self._source.kind == "mp4":
            probed = video_frame_count(self._source.path)
            if probed is not None and probed != self.n_rows:
                raise ValueError(
                    f"{self._source.path} holds {probed} video frames but the episode "
                    f"has {self.n_rows} rows; frame k must be row k"
                )

    # -- introspection ------------------------------------------------------- #
    @property
    def kind(self) -> str:
        """"mp4" | "jpg" | "none"."""
        return self._source.kind

    @property
    def path(self) -> Path | None:
        return self._source.path

    def __len__(self) -> int:
        return self.n_rows

    def __enter__(self) -> "EpisodeImages":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def close(self) -> None:
        container, self._container = self._container, None
        self._stream = None
        self._decoder = None
        if container is not None:
            try:
                container.close()
            except Exception:
                pass

    # -- reading ------------------------------------------------------------- #
    def frame(self, i: int) -> np.ndarray | None:
        """Row ``i``'s image as HxWx3 uint8 RGB, or None if the row has no image."""
        if not (0 <= i < self.n_rows):
            raise IndexError(i)
        if self._source.kind == "none":
            return None
        if self._source.kind == "jpg":
            return self._jpg_frame(i)
        return self._mp4_frame(i)

    def iter_frames(self, start: int = 0, step: int = 1):
        """Yield ``(row_index, image_or_None)`` from ``start``, every ``step`` rows.

        mp4 decodes every intervening frame -- inter-frame compression leaves no
        choice -- but only converts the ones it yields, which is where the cost is.
        """
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        if self._source.kind != "mp4":
            for i in range(start, self.n_rows, step):
                yield i, self.frame(i)
            return

        self._ensure_decoder(start)
        for decoded in self._decoder:
            i = self._advance(decoded)
            if i >= self.n_rows:
                break
            if i < start or (i - start) % step:
                continue
            yield i, decoded.to_ndarray(format="rgb24")

    # -- backends ------------------------------------------------------------ #
    def _jpg_frame(self, i: int) -> np.ndarray | None:
        if self._has_rgb is not None and not bool(self._has_rgb[i]):
            return None
        name = i if self._idx is None else int(self._idx[i])
        path = self._source.path / f"{name:06d}.jpg"
        if not path.is_file():
            return None
        import imageio.v2 as imageio

        return np.asarray(imageio.imread(path))

    def _mp4_frame(self, i: int) -> np.ndarray | None:
        if self._decoder is None or i < self._next_index:
            self._ensure_decoder(i)
        for decoded in self._decoder:
            at = self._advance(decoded)
            if at == i:
                return decoded.to_ndarray(format="rgb24")
            if at > i:
                # Seek landed past the target (or pts are non-monotonic). Rewind and
                # walk forward; cannot loop, since from frame 0 overshoot is impossible.
                self._ensure_decoder(0)
                for again in self._decoder:
                    if self._advance(again) == i:
                        return again.to_ndarray(format="rgb24")
                break
        raise ValueError(f"{self._source.path}: could not decode frame {i}")

    def _ensure_decoder(self, target: int) -> None:
        """Open (or re-seek) the decoder so it is positioned at or before ``target``."""
        import av

        if self._container is None:
            self._container = av.open(str(self._source.path))
            self._stream = self._container.streams.video[0]
            self._stream.thread_type = "AUTO"

        if target > 0:
            rate = self._stream.average_rate
            time_base = self._stream.time_base
            if rate and time_base:
                pts = int(round(float(target) / float(rate) / float(time_base)))
                self._container.seek(pts, stream=self._stream, backward=True)
            else:
                self._container.seek(0, stream=self._stream, backward=True)
        else:
            self._container.seek(0, stream=self._stream, backward=True)

        self._decoder = self._container.decode(video=0)
        self._next_index = 0 if target == 0 else -1  # -1 = "unknown, derive from pts"

    def _advance(self, decoded) -> int:
        """Index of a just-decoded frame, from its pts.

        A keyframe seek resumes the decoder at some earlier frame, so a plain counter
        would be wrong; pts is authoritative. The counter only covers streams without it.
        """
        index = None
        if decoded.pts is not None:
            rate = self._stream.average_rate
            time_base = self._stream.time_base
            if rate and time_base:
                index = int(round(float(decoded.pts * time_base) * float(rate)))
        if index is None:
            index = max(self._next_index, 0)
        self._next_index = index + 1
        return index


class ReplayVideoWriter:
    """Stream RGB frames to an atomically published MP4."""

    def __init__(self, path: Path, *, fps: int, camera: str) -> None:
        self.path = path.expanduser().resolve()
        self.temporary_path = self.path.with_name(
            f"{self.path.stem}.tmp{self.path.suffix}"
        )
        self.fps = fps
        self.camera = camera
        self.writer: Any | None = None
        self.frames = 0
        self.shape: tuple[int, ...] | None = None

    def append(self, rgb: np.ndarray) -> None:
        import imageio.v2 as imageio

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"video frame must be HxWx3 RGB, got {image.shape}")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(
                str(self.temporary_path),
                fps=self.fps,
                codec="libx264",
                macro_block_size=1,
                quality=None,
                ffmpeg_params=[
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-movflags",
                    "+faststart",
                ],
            )
            self.shape = tuple(int(value) for value in image.shape)
        elif tuple(image.shape) != self.shape:
            raise ValueError(
                f"video frame shape changed from {self.shape} to {image.shape}"
            )
        self.writer.append_data(np.ascontiguousarray(image))
        self.frames += 1

    def close(self) -> dict[str, Any]:
        if self.writer is None:
            raise RuntimeError(f"no frames were written to {self.path}")
        writer = self.writer
        self.writer = None
        try:
            writer.close()
            self.temporary_path.replace(self.path)
        except BaseException:
            self.temporary_path.unlink(missing_ok=True)
            raise
        return {
            "path": str(self.path),
            "frames": self.frames,
            "fps": self.fps,
            "duration_seconds": self.frames / self.fps,
            "camera": self.camera,
            "shape": list(self.shape or ()),
        }

    def abort(self) -> None:
        writer = self.writer
        self.writer = None
        try:
            if writer is not None:
                writer.close()
        finally:
            self.temporary_path.unlink(missing_ok=True)
