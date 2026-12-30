#!/usr/bin/env python
"""isaac_viewer: local windows for the ISAAC render backend's frames.

  SIM_EMIT_VISION_EGO=1     ego window   ← vision_frame  (head-mounted ZED stereo)
  SIM_EMIT_VISION_3RD=1     3rd window   ← vision_3rd    (follow camera)
  SIM_EMIT_VISION_DEBUG=1   not drawn here — free orbit is a camera you fly, so
                            isaac_renderer boots Kit's own GUI for it.

Inputs:
  vision_frame  pa.uint8[H*W*3]  stereo (left|right) RGB  ← renderer
  vision_3rd    pa.uint8[H*W*3]  follow-camera RGB        ← renderer
"""
from __future__ import annotations

import os
import sys
import time

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

import pyarrow as pa
from dora import Node
from behavior_humanoid.runtime.pause_runtime import PauseNode

# input id -> (env switches that open it, window title). --debug is not here: free orbit is
# Kit's own GUI, which isaac_renderer boots directly.
_VIEWS = {
    "vision_frame": (("SIM_EMIT_VISION_EGO",), "Isaac — egocentric (stereo)"),
    "vision_3rd": (("SIM_EMIT_VISION_3RD",), "Isaac — 3rd person"),
}


def main() -> None:
    wanted = {eid: title for eid, (vars_, title) in _VIEWS.items()
              if any(os.environ.get(v, "0") == "1" for v in vars_)}

    cv2 = None
    if wanted:
        try:
            import cv2 as _cv2
            cv2 = _cv2
            for title in wanted.values():
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            print(f"[isaac_viewer] windows: {', '.join(wanted.values())}", flush=True)
        except Exception as e:
            print(f"[isaac_viewer] windows unavailable ({e}) — consuming only", flush=True)
            cv2 = None

    node = PauseNode(Node(), "isaac_viewer")
    space_prev = False
    for event in node:
        if event["type"] != "INPUT" or cv2 is None:
            continue
        if event["id"] == "ui_tick":
            space_now = cv2.waitKey(1) == 32
            if space_now and not space_prev:
                node.send_output("reset_request", pa.array([int(time.time() * 1000)], type=pa.int64()))
            space_prev = space_now
            continue
        title = wanted.get(event["id"])
        if title is None:
            continue
        md = event.get("metadata", {}) or {}
        h, w = int(md.get("h", 0)), int(md.get("w", 0))
        if h <= 0 or w <= 0:
            continue
        rgb = event["value"].to_numpy().reshape(h, w, 3)
        cv2.imshow(title, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        space_now = cv2.waitKey(1) == 32
        if space_now and not space_prev:
            node.send_output("reset_request",
                             pa.array([int(time.time() * 1000)], type=pa.int64()))
            print("[isaac_viewer] reset_request sent (SPACE)", flush=True)
        space_prev = space_now

    print("[isaac_viewer] exiting", flush=True)


if __name__ == "__main__":
    main()
