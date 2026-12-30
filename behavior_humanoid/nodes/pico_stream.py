#!/usr/bin/env python
"""Stream vision_frame to the PICO headset over H.264 TCP.

Wraps the vendored behavior_humanoid.teleop.h264_pico_server.H264MuJoCoServer so the
XRobotToolkit Android client connects unchanged on the cmd port.

Inputs:
  vision_frame  pa.uint8[H*W*3]  RGB row-major stereo (left|right), with
                                 metadata fields h, w.

Env vars:
  PICO_HOST          bind address (default 0.0.0.0)
  PICO_STREAM_PORT   H.264 stream TCP port (default 12345)
  PICO_CMD_PORT      command channel TCP port (default 13579; 0 = skip)
  PICO_FPS           encoder fps tag (default 60)
  PICO_BITRATE       H.264 bitrate in bps (default 4_000_000; the headset
                     overrides this in the OPEN_CAMERA handshake)
  PICO_STREAM_HOST   override the dial-back address for the video stream.
                     Unset, we dial the address the headset reports (its own
                     LAN IP) -- correct on the lab subnet. Set this to a relay
                     that can reach the headset when it is off-subnet, e.g. a
                     home PC forwarding 12345 on to a headset run over a VPN.
"""
from __future__ import annotations

import os
import sys
import threading
import time

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

import cv2
import numpy as np
from dora import Node
from behavior_humanoid.runtime.pause_runtime import PauseNode

cv2.setNumThreads(1)

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from behavior_humanoid.teleop.h264_pico_server import H264MuJoCoServer
from behavior_humanoid.runtime.monitor import FreqMonitor

# H264MuJoCoServer._build_pipeline calls Gst.parse_launch, which needs the
# GStreamer runtime initialized. We use the class as a library (not via its
# standalone main), so initialize here.
Gst.init(None)


def _opt_int(s):
    """Parse a metadata string to int, or None if missing/empty/invalid."""
    try:
        return int(s) if s not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _opt_float(s):
    """Parse a metadata string to float, or None if missing/empty/invalid."""
    try:
        return float(s) if s not in (None, "") else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    host = os.environ.get("PICO_HOST", "0.0.0.0")
    stream_port = int(os.environ.get("PICO_STREAM_PORT", "12345"))
    cmd_port = int(os.environ.get("PICO_CMD_PORT", "13579"))
    fps = int(os.environ.get("PICO_FPS", "60"))
    bitrate = int(os.environ.get("PICO_BITRATE", str(4_000_000)))

    streamer = H264MuJoCoServer(
        host=host, stream_port=stream_port, cmd_port=cmd_port,
        fps=fps, bitrate=bitrate, stereo=True,
    )
    streamer.running = True

    if cmd_port > 0:
        print(f"[pico_stream] waiting for XR OPEN_CAMERA on {host}:{cmd_port} "
              f"(stream port {stream_port})", flush=True)
        threading.Thread(target=streamer._start_cmd_server, daemon=True).start()
    else:
        print(f"[pico_stream] H.264 TCP server listening on {host}:{stream_port}", flush=True)
        threading.Thread(target=streamer._start_stream_server, daemon=True).start()

    # Static HUD field — SONIC is the low-level controller for both modes.
    policy_name = os.environ.get("PICO_POLICY_NAME", "sonic")

    node = PauseNode(Node(), "pico_stream")
    pushed = 0
    dropped_not_connected = 0
    last_connected = None
    last_frame_delay = None  # fed back from the previous push_frame return
    bgr = None

    freq = FreqMonitor(
        "pico_stream", expected_hz=50, interval_s=5.0,
        is_active=lambda: streamer.connected,
    )

    for event in node:
        if event["type"] == "INPUT" and event["id"] == "pause_control":
            freq.reset_window()
            continue
        if event["type"] != "INPUT" or event["id"] != "vision_frame":
            continue

        if streamer.connected != last_connected:
            last_connected = streamer.connected
            print(f"[pico_stream] connected={last_connected}", flush=True)
        freq.tick(extra=lambda: f"pushed={pushed} dropped_no_client={dropped_not_connected} "
                               f"connected={streamer.connected}")

        if not streamer.connected:
            dropped_not_connected += 1
        else:
            meta = event.get("metadata", {}) or {}
            h, w = int(meta["h"]), int(meta["w"])
            rgb = event["value"].to_numpy().reshape(h, w, 3)
            if bgr is None or bgr.shape != (h, w, 3):
                bgr = np.empty((h, w, 3), np.uint8)
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR, dst=bgr)

            stage = _opt_int(meta.get("stage"))
            episode = _opt_int(meta.get("episode"))
            action_delay = _opt_float(meta.get("action_ms"))

            pc_delay = streamer.push_frame(
                bgr,
                render_time=time.time(),
                frame_delay=last_frame_delay,
                action_delay=action_delay,
                policy_name=policy_name,
                n_complete_episodes=episode,
                stage=stage,
            )
            if pc_delay is not None:
                last_frame_delay = pc_delay
            pushed += 1

    streamer.stop()


if __name__ == "__main__":
    main()
