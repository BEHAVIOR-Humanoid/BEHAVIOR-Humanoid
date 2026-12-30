"""H.264 TCP streaming server for the PICO headset.

The XRobotToolkit Android client connects to the cmd port and the server
streams H.264 back over TCP.
"""

import os
import time
import socket
import struct
import threading
from typing import Optional, Tuple

import numpy as np
import cv2

os.environ.setdefault("MUJOCO_GL", "egl")

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst


class H264MuJoCoServer:
    def __init__(
        self,
        host: str = "0.0.0.0",
        stream_port: int = 12345,
        cmd_port: int = 13579,
        fps: int = 60,
        bitrate: int = 4_000_000,
        stereo: bool = False,
    ):
        self.host = host
        self.stream_port = stream_port
        self.cmd_port = cmd_port
        self.fps = fps
        self.bitrate = bitrate
        self.stereo = stereo

        self.stream_sock = None
        self.stream_conn = None
        self.cmd_sock = None
        self.cmd_conn = None

        self.running = False
        self.connected = False
        self.connected_event = threading.Event()
        self.send_lock = threading.Lock()
        self.remote_ip = None
        self.remote_port = None

        self.pipeline = None
        self.appsrc = None
        self.appsink = None
        self.width = None
        self.height = None
        self.frame_id = 0
        self.target_width = None
        self.target_height = None
        self.target_fps = fps

        # Per-frame scratch for push_frame, reallocated only on a shape change.
        self._bgra = None     # encoder input, (h, w, 4) uint8 at the RENDERED size
        
        # Render time of the most-recently pushed frame. We deliberately track
        # only the latest (not a FIFO of every frame): appsrc → x264enc →
        # appsink is not 1-input-1-output (encoder buffering, B-frames, startup
        # coalescing), so pairing the Nth packet with the Nth render time lets a
        # backlog build up and the reported delay climbs monotonically and never
        # recovers. The latest-render-time model self-corrects every frame.
        self.last_render_time = None
        self.last_delay_ms = 0.0
        self.delay_lock = threading.Lock()
        self.last_frame_delay = None  # Last frame delay (PC render → network send)
        self.last_action_delay = None  # Last action delay
        self.last_policy_name = None  # Last policy name (homie/twist)
        self.last_n_complete_episodes = None  # Last number of completed episodes
        self.last_stage = None  # Last task stage (int from env info)
        self.hud_disparity_px = -16

    def _start_stream_server(self):
        self.stream_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.stream_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.stream_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stream_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
        self.stream_sock.bind((self.host, self.stream_port))
        self.stream_sock.listen(1)

        self.stream_conn, addr = self.stream_sock.accept()
        self.stream_conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stream_conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
        self.connected = True
        self.connected_event.set()

    def _cmd_loop(self, conn):
        try:
            while True:
                data = conn.recv(4096)
                if not data:
                    break
                
                if len(data) >= 4:
                    try:
                        protocol_data = self._strip_length_header(data)
                        if protocol_data is None or len(protocol_data) < 8:
                            continue

                        cmd_len = struct.unpack('<I', protocol_data[:4])[0]
                        if cmd_len <= 0 or cmd_len >= len(protocol_data):
                            continue

                        cmd = protocol_data[4:4+cmd_len].decode('utf-8', errors='ignore').rstrip('\x00')
                        payload = self._extract_payload(protocol_data, 4 + cmd_len)

                        if cmd == "OPEN_CAMERA":
                            self._handle_open_camera(payload)
                        elif cmd == "CLOSE_CAMERA":
                            self._handle_close_camera()
                    except Exception:
                        pass
        except Exception:
            pass

    def _strip_length_header(self, data: bytes) -> Optional[bytes]:
        if len(data) < 4:
            return None
        body_len = struct.unpack('>I', data[:4])[0]
        if 4 + body_len <= len(data):
            return data[4:4+body_len]
        return data

    def _extract_payload(self, protocol_data: bytes, offset: int) -> Optional[bytes]:
        if offset + 4 > len(protocol_data):
            return None
        data_len = struct.unpack('<I', protocol_data[offset:offset+4])[0]
        payload_start = offset + 4
        payload_end = payload_start + data_len
        if payload_end > len(protocol_data):
            return None
        return protocol_data[payload_start:payload_end]

    def _parse_camera_config(self, payload: Optional[bytes]) -> Optional[dict]:
        if payload is None or len(payload) < 34:
            return None
        if payload[0] != 0xCA or payload[1] != 0xFE:
            return None

        try:
            offset = 2
            version = payload[offset]
            offset += 1
            if version != 1:
                return None

            width = struct.unpack('<I', payload[offset:offset+4])[0]
            height = struct.unpack('<I', payload[offset+4:offset+8])[0]
            fps = struct.unpack('<I', payload[offset+8:offset+12])[0]
            bitrate = struct.unpack('<I', payload[offset+12:offset+16])[0]
            port = struct.unpack('<I', payload[offset+24:offset+28])[0]
            offset += 28

            def read_compact_string(data: bytes, idx: int) -> Tuple[str, int]:
                if idx >= len(data):
                    return "", idx
                length = data[idx]
                idx += 1
                if idx + length > len(data):
                    return "", idx
                value = data[idx:idx+length].decode('utf-8', errors='ignore')
                idx += length
                return value, idx

            _, offset = read_compact_string(payload, offset)
            ip_addr, offset = read_compact_string(payload, offset)

            return {
                "width": width,
                "height": height,
                "fps": fps,
                "bitrate": bitrate,
                "port": port,
                "ip": ip_addr,
            }
        except Exception:
            return None

    def _handle_open_camera(self, payload: Optional[bytes]):
        config = self._parse_camera_config(payload)
        if not config:
            return
        target_ip = os.environ.get("PICO_STREAM_HOST") or config.get("ip")
        target_port = config.get("port")
        if not target_ip or not target_port:
            return

        self.remote_ip = target_ip
        self.remote_port = target_port

        width = config.get("width")
        height = config.get("height")
        fps = config.get("fps")
        bitrate = config.get("bitrate")
        
        needs_rebuild = False
        if width and height:
            if self.target_width != width or self.target_height != height:
                needs_rebuild = True
            self.target_width = width
            self.target_height = height
        if fps:
            self.fps = fps
        if bitrate and self.bitrate != bitrate:
            needs_rebuild = True
            self.bitrate = bitrate

        if needs_rebuild:
            self._reset_pipeline()

        # The headset dictates the encode resolution, and push_frame upscales every frame
        # on the CPU to reach it. That upscale sizes every buffer in the hot path, so the
        # number belongs in the log rather than being inferred from fault rates later.
        print(f"[h264] OPEN_CAMERA from {target_ip}:{target_port} — "
              f"encode {self.target_width}x{self.target_height} @ {self.fps} fps, "
              f"{self.bitrate // 1000} kbps", flush=True)

        threading.Thread(
            target=self._connect_stream_client,
            args=(target_ip, target_port),
            daemon=True,
        ).start()

    def _handle_close_camera(self):
        self._close_stream_connection()
        self.connected_event.clear()

    def _connect_stream_client(self, ip: str, port: int, retries: int = 5,
                               connect_timeout_s: float = 2.0):
        for attempt in range(1, retries + 1):
            if not self.running:
                return
            try:
                self._close_stream_connection()
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
                sock.settimeout(connect_timeout_s)
                sock.connect((ip, port))
                sock.settimeout(None)  # restore blocking mode for streaming sends
                self.stream_conn = sock
                self.connected = True
                self.connected_event.set()
                return
            except Exception:
                time.sleep(1.0)

    def _close_stream_connection(self):
        if self.stream_conn is not None:
            try:
                self.stream_conn.close()
            except Exception:
                pass
        self.stream_conn = None
        self.connected = False
        self.connected_event.clear()

    def _reset_pipeline(self):
        if self.pipeline is not None:
            try:
                self.pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
        self.pipeline = None
        self.appsrc = None
        self.appsink = None
        self.width = None
        self.height = None
        self.frame_id = 0
        self._bgra = None

    def _start_cmd_server(self):
        if self.cmd_port is None:
            return

        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.cmd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.cmd_sock.bind((self.host, self.cmd_port))
        self.cmd_sock.listen(1)

        conn, addr = self.cmd_sock.accept()
        self.cmd_conn = conn

        threading.Thread(target=self._cmd_loop, args=(conn,), daemon=True).start()

    def send_h264_packet(self, data: bytes):
        if not self.connected or self.stream_conn is None:
            return

        send_time = time.time()
        with self.delay_lock:
            # Delay from the latest pushed frame's PC render to this network
            # send. Using the latest render time (rather than a per-frame FIFO)
            # keeps this bounded — it reflects current pipeline latency and
            # falls back down as soon as the encoder catches up.
            if self.last_render_time is not None:
                self.last_delay_ms = (send_time - self.last_render_time) * 1000.0

        header = struct.pack(">I", len(data))
        packet = header + data

        with self.send_lock:
            try:
                self.stream_conn.sendall(packet)
            except Exception:
                self.connected = False
                try:
                    self.stream_conn.close()
                except Exception:
                    pass
                self.stream_conn = None

    #: Which encoder to build. "auto" takes NVENC when the plugin is present and falls
    #: back to x264 on any failure; "x264" and "nvenc" force one and do not fall back,
    #: so a run meant to measure one of them cannot silently measure the other.
    ENCODER_ENV = "BH_PICO_ENCODER"

    def _pipeline_str(self, encoder: str) -> str:
        """The GStreamer graph for one encoder choice.

        Both graphs take BGRA at the RENDERED size and emit H.264 Annex-B with access
        unit delimiters at the size the headset asked for; only where the colour convert,
        the upscale and the entropy coding happen differs.

        x264 does all three on the CPU. Measured on this machine at the live shape
        (1280x360 -> 2160x810, 21 Mbps): 7.03 ms of CPU per frame against NVENC's 3.50,
        i.e. ~18% of a core at 50 fps, and x264's share grows with the bitrate while
        NVENC's does not (5.98 -> 7.03 vs 3.51 -> 3.50 between 20 kbps and 21 Mbps).
        That matters most on a laptop, where the CPU and the GPU draw on one power
        budget and the 1 kHz physics loop already pins a core while the cart is loaded.

        nvh264enc already emits stream-format=byte-stream, alignment=au and sets aud by
        default, so the bytes on the wire keep the shape the Pico client expects without
        a capsfilter; gop-size mirrors x264's key-int-max.
        """
        src = ("appsrc name=mysource is-live=true format=time "
               f"caps=video/x-raw,format=BGRA,width={self.width},height={self.height},"
               f"framerate={self.fps}/1 ! ")
        sink = ("queue max-size-buffers=1 leaky=downstream ! "
                "{enc} ! "
                "appsink name=mysink emit-signals=true sync=false max-buffers=1 drop=true")
        rescale = bool(self.target_width and self.target_height and (
            self.target_width != self.width or self.target_height != self.height))
        if encoder == "nvenc":
            scale = (f",width={self.target_width},height={self.target_height}"
                     if rescale else "")
            body = ("cudaupload ! cudaconvert ! cudascale ! "
                    f"video/x-raw(memory:CUDAMemory),format=NV12{scale} ! ")
            # h264parse config-interval=-1 re-inserts SPS/PPS ahead of every IDR.
            # nvh264enc emits them ONCE, at the head of the stream, and has no property
            # to repeat them (x264enc does it per IDR on its own: measured 12 SPS and 12
            # PPS against NVENC's 1 over 120 frames). A client that joins late, or that
            # loses the first packet, can then never decode again -- a permanent black
            # view that looks like a broken encoder rather than a lost parameter set.
            enc = ("nvh264enc preset=low-latency-hq zerolatency=true "
                   f"gop-size=10 bitrate={self.bitrate // 1000} ! "
                   "h264parse config-interval=-1")
        else:
            scale = (f"videoscale add-borders=false ! video/x-raw,"
                     f"width={self.target_width},height={self.target_height} ! "
                     if rescale else "")
            body = f"videoconvert ! video/x-raw,format=NV12 ! {scale}"
            enc = ("x264enc tune=zerolatency speed-preset=ultrafast "
                   "byte-stream=true sliced-threads=false aud=true "
                   f"threads=1 key-int-max=10 bitrate={self.bitrate // 1000}")
        return src + body + sink.format(enc=enc)

    def _build_pipeline(self):
        if self.width is None or self.height is None:
            raise RuntimeError("Width/height not set before building pipeline.")

        want = (os.environ.get(self.ENCODER_ENV) or "auto").strip().lower()
        if want not in ("auto", "nvenc", "x264"):
            print(f"[h264] {self.ENCODER_ENV}={want!r} not in auto|nvenc|x264 — using auto",
                  flush=True)
            want = "auto"
        order = {"auto": ("nvenc", "x264"), "nvenc": ("nvenc",), "x264": ("x264",)}[want]

        last = None
        for encoder in order:
            if encoder == "nvenc" and Gst.Registry.get().lookup_feature("nvh264enc") is None:
                last = "nvh264enc plugin not present"
                continue
            try:
                pipeline = Gst.parse_launch(self._pipeline_str(encoder))
                appsrc = pipeline.get_by_name("mysource")
                appsink = pipeline.get_by_name("mysink")
                if appsrc is None or appsink is None:
                    raise RuntimeError("no appsrc/appsink in the built pipeline")
                # PLAYING can still fail on a GPU that refuses an encode session, and it
                # fails asynchronously, so ask rather than assume: a NULL return here is
                # what sends `auto` back to x264 instead of streaming nothing.
                if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                    pipeline.set_state(Gst.State.NULL)
                    raise RuntimeError("pipeline refused to start")
            except Exception as exc:                      # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
                print(f"[h264] {encoder} encoder unavailable ({last})", flush=True)
                continue
            self.pipeline, self.appsrc, self.appsink = pipeline, appsrc, appsink
            self.appsink.connect("new-sample", self._on_new_sample)
            print(f"[h264] encoder: {encoder}"
                  f"{' (GPU, NVENC)' if encoder == 'nvenc' else ' (CPU, software)'}",
                  flush=True)
            return
        raise RuntimeError(f"no usable H.264 encoder ({want}): {last}")

    def _on_new_sample(self, sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR

        buffer = sample.get_buffer()
        try:
            success, mapinfo = buffer.map(Gst.MapFlags.READ)
            if success:
                data = mapinfo.data
                if data and len(data) > 0 and self.connected:
                    self.send_h264_packet(data)
            buffer.unmap(mapinfo)
        except Exception:
            pass

        return Gst.FlowReturn.OK

    def push_frame(self, frame_bgr: np.ndarray, render_time: Optional[float] = None,
                   frame_delay: Optional[float] = None, action_delay: Optional[float] = None,
                   policy_name: Optional[str] = None, n_complete_episodes: Optional[int] = None,
                   stage: Optional[int] = None):
        if not self.connected or frame_bgr is None:
            return None

        # The frame's PC render time; default to now if the caller didn't pass
        # one. send_h264_packet measures the delay against this latest value.
        if render_time is None:
            render_time = time.time()
        with self.delay_lock:
            self.last_render_time = render_time

        # Store delays and metadata for rendering
        with self.delay_lock:
            if frame_delay is not None:
                self.last_frame_delay = frame_delay
            if action_delay is not None:
                self.last_action_delay = action_delay
            if policy_name is not None:
                self.last_policy_name = policy_name
            if n_complete_episodes is not None:
                self.last_n_complete_episodes = n_complete_episodes
            if stage is not None:
                self.last_stage = stage
        
        hud_scale = frame_bgr.shape[1] / (self.target_width or frame_bgr.shape[1])

        # Draw delay information on frame (centered)
        with self.delay_lock:
            frame_delay = self.last_frame_delay
            action_delay = self.last_action_delay
            policy_name = self.last_policy_name
            n_complete_episodes = self.last_n_complete_episodes
            stage = self.last_stage
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8 * hud_scale
        thickness = max(1, round(2 * hud_scale))

        # Row 1: status (policy / episodes / stage)
        row1 = []
        if policy_name is not None:
            row1.append((f"Policy: {policy_name.upper()}", (0, 0, 0)))
        else:
            row1.append(("Policy: N/A", (128, 128, 128)))
        if n_complete_episodes is not None:
            row1.append((f"Episodes: {n_complete_episodes}", (255, 255, 0)))
        else:
            row1.append(("Episodes: 0", (128, 128, 128)))
        if stage is not None:
            row1.append((f"Stage: {int(stage)}", (255, 0, 255)))
        else:
            row1.append(("Stage: N/A", (128, 128, 128)))

        # Row 2: latency (frame / action)
        row2 = []
        if frame_delay is not None:
            color = (0, 255, 0) if frame_delay < 50 else (0, 165, 255) if frame_delay < 100 else (0, 0, 255)
            row2.append((f"Frame: {frame_delay:.1f}ms", color))
        else:
            row2.append(("Frame: N/A", (0, 255, 0)))
        if action_delay is not None:
            color = (0, 255, 0) if action_delay < 10 else (0, 165, 255) if action_delay < 20 else (0, 0, 255)
            row2.append((f"Action: {action_delay:.1f}ms", color))
        else:
            row2.append(("Action: N/A", (128, 128, 128)))

        img_height, img_width = frame_bgr.shape[:2]
        if self.stereo:
            # Stereo composite: left eye = left half, right eye = right half.
            # Horizontal disparity gives the HUD perceived depth.
            half_disp = self.hud_disparity_px * hud_scale / 2.0
            eye_centers_x = (img_width * 0.25 - half_disp, img_width * 0.75 + half_disp)
        else:
            # Mono frame: draw the HUD once at the image center.
            eye_centers_x = (img_width * 0.5,)
        separator = " | "
        sep_width, _ = cv2.getTextSize(separator, font, font_scale, thickness)[0]

        # Reference text height (capital letter), used for consistent line spacing
        (_, ref_text_height), _ = cv2.getTextSize("Ag", font, font_scale, thickness)
        line_gap = int(ref_text_height * 0.6)
        first_baseline_y = 30 + int(img_height * 0.20) + ref_text_height

        def _draw_row(parts, baseline_y, center_x):
            combined = separator.join([text for text, _ in parts])
            (row_width, _), _ = cv2.getTextSize(combined, font, font_scale, thickness)
            current_x = int(center_x - row_width // 2)
            for i, (text, color) in enumerate(parts):
                if i > 0:
                    cv2.putText(frame_bgr, separator, (current_x, baseline_y), font, font_scale, (128, 128, 128), thickness)
                    current_x += sep_width
                cv2.putText(frame_bgr, text, (current_x, baseline_y), font, font_scale, color, thickness)
                seg_width, _ = cv2.getTextSize(text, font, font_scale, thickness)[0]
                current_x += seg_width

        row2_baseline_y = first_baseline_y + ref_text_height + line_gap
        for cx in eye_centers_x:
            _draw_row(row1, first_baseline_y, cx)
            _draw_row(row2, row2_baseline_y, cx)

        out_h, out_w = frame_bgr.shape[:2]
        if self._bgra is None or self._bgra.shape != (out_h, out_w, 4):
            self._bgra = np.empty((out_h, out_w, 4), np.uint8)
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA, dst=self._bgra)
        frame_bgra = self._bgra

        if self.pipeline is None:
            self.height, self.width = frame_bgra.shape[:2]
            self._build_pipeline()

        data = frame_bgra.tobytes()
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)

        pts = int(self.frame_id * Gst.SECOND / self.fps)
        dur = int(Gst.SECOND / self.fps)
        buf.pts = pts
        buf.duration = dur
        self.frame_id += 1

        appsrc = self.appsrc
        if appsrc is None:
            return None
        appsrc.emit("push-buffer", buf)

        # Return the latest measured render→send delay (computed in
        # send_h264_packet from last_render_time). Bounded — reflects current
        # pipeline latency rather than an accumulating backlog.
        with self.delay_lock:
            return self.last_delay_ms

    def stop(self):
        self.running = False
        if self.appsrc is not None:
            try:
                self.appsrc.emit("end-of-stream")
            except Exception:
                pass
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)

        self._close_stream_connection()

        if self.stream_sock is not None:
            try:
                self.stream_sock.close()
            except Exception:
                pass
            self.stream_sock = None

        if self.cmd_conn is not None:
            try:
                self.cmd_conn.close()
            except Exception:
                pass
        if self.cmd_sock is not None:
            try:
                self.cmd_sock.close()
            except Exception:
                pass


# NOTE: the original standalone main()/run_with_env demo (which imported the
# external `env.base.BaseEnv` simulator) was dropped when vendoring — this
# module is used purely as a library by behavior_humanoid.nodes.pico_stream.
