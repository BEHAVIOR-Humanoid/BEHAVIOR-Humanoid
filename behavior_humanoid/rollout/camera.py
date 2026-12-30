"""Third-person camera poses for a single rollout."""

import numpy as np


_FOLLOW_SMOOTH = 0.15
_FOLLOW_DIST = 2.85 * 0.75
_FOLLOW_RISE = 1.2
_FOLLOW_AIM = 0.2


def _heading_xy(pose):
    w, x, y, z = (float(v) for v in np.asarray(pose, dtype=np.float64)[3:7])
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)
    n = float(np.hypot(fx, fy))
    return None if n < 1e-6 else np.array([fx / n, fy / n])


class FollowCamera:
    """Track the robot or hold the first frame's viewpoint for the trial."""

    def __init__(self, mode="follow", distance=_FOLLOW_DIST, height=None):
        if mode not in ("follow", "fix"):
            raise ValueError(f"Expected follow or fix, got {mode!r}")
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("camera distance must be finite and positive")
        if height is not None and (not np.isfinite(height) or height <= _FOLLOW_AIM):
            raise ValueError(f"camera height must be finite and above {_FOLLOW_AIM} m")
        self.height = height
        self.distance = float(distance)
        self.mode = mode
        self._pos = None
        self._fwd = None
        self._fixed = None

    def step(self, root):
        """Return the eye and target for a root pose in xyz, wxyz order."""
        t = np.asarray(root, dtype=np.float64)
        if self.mode == "fix":
            if self._fixed is None:
                self._fixed = self._place(t[0:3], self._bearing(t, None))
            return self._fixed
        if self._pos is None:
            self._pos = t[0:3].copy()
        else:
            self._pos += _FOLLOW_SMOOTH * (t[0:3] - self._pos)
        fwd = self._bearing(t, self._fwd)
        if self._fwd is None:
            self._fwd = fwd
        else:
            self._fwd = self._fwd + _FOLLOW_SMOOTH * (fwd - self._fwd)
            n = float(np.linalg.norm(self._fwd))
            self._fwd = fwd if n < 1e-6 else self._fwd / n
        return self._place(self._pos, self._fwd)

    @staticmethod
    def _bearing(root, prev):
        fwd = _heading_xy(root)
        if fwd is None:
            fwd = prev if prev is not None else np.array([1.0, 0.0])
        return np.asarray(fwd, dtype=np.float64).copy()

    def _place(self, pos, fwd):
        rise = self.height
        if rise is None:
            rise = _FOLLOW_AIM + (_FOLLOW_RISE - _FOLLOW_AIM) * self.distance / _FOLLOW_DIST
        return ((pos[0] - self.distance * fwd[0], pos[1] - self.distance * fwd[1],
                 pos[2] + rise),
                (pos[0], pos[1], pos[2] + _FOLLOW_AIM))
