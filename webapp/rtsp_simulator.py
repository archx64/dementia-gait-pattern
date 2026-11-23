"""
Simulated RTSP cameras for trying the web app's recording without cameras: serves <videos>/c1.mp4, c2.mp4, ... in a
loop as rtsp://<host>:8554/cam1, cam2, ... The H.264 frames are sent as they are (no decoding or re-encoding), and
one clock sends frame k of every camera at the same moment, so the cameras stay frame-synchronized like real cameras
filming the same scene. RTP goes over the RTSP connection (TCP), which the web app's recorder asks for.

Run from the repo root:  python webapp/rtsp_simulator.py sim_videos
"""
import argparse
import base64
import itertools
import random
import re
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2

PAYLOAD = 1400  # RTP payload bytes per packet, as cameras send them
cameras = {}  # RTSP path ("cam1", ...) -> Camera


def nal_units(frame):
    """The NAL units of one H.264 frame in Annex-B format, without their start codes."""
    return [nal.rstrip(b"\0") for nal in frame.split(b"\0\0\1") if nal.rstrip(b"\0")]


class Camera:
    """One video looping as a live H.264 stream."""

    def __init__(self, path):
        self.path, self.clients = path, set()
        self.cap = self.open()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        nals = {nal[0] & 0x1F: nal for nal in nal_units(self.read())}  # NAL type -> unit, of the first frame
        if not {7, 8} <= nals.keys():
            sys.exit(f"{path}: not an H.264 video")
        sps, pps = nals[7], nals[8]  # the sequence and picture parameter sets, which the SDP announces
        self.cap = self.open()  # back to the first frame
        self.ssrc, self.seq = random.getrandbits(32), 0
        self.sdp = ("v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=Simulated camera\r\nc=IN IP4 0.0.0.0\r\nt=0 0\r\n"
                    "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
                    f"a=fmtp:96 packetization-mode=1;profile-level-id={sps[1:4].hex()};sprop-parameter-sets="
                    f"{base64.b64encode(sps).decode()},{base64.b64encode(pps).decode()}\r\na=control:trackID=0\r\n")

    def open(self):
        # CAP_PROP_FORMAT -1: the encoded frames (Annex-B, keyframes with SPS/PPS), not decoded images
        return cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_FORMAT, -1])

    def read(self):
        """The next frame, starting over at the end of the video."""
        ok, frame = self.cap.read()
        if not ok:
            self.cap = self.open()
            ok, frame = self.cap.read()
        return frame.tobytes()

    def send(self, frame, timestamp):
        """Send one frame as RTP (RFC 6184: a NAL unit per packet, or FU-A fragments of a larger one) to the clients
        playing this camera; a new client starts at a keyframe."""
        nals, payloads = nal_units(frame), []
        for nal in nals:
            if len(nal) <= PAYLOAD:
                payloads.append(nal)
                continue
            chunks = [nal[i:i + PAYLOAD] for i in range(1, len(nal), PAYLOAD)]
            # FU indicator (type 28), FU header (start / end bits and the NAL type), then the chunk
            payloads += [bytes([nal[0] & 0xE0 | 28, (i == 0) << 7 | (i == len(chunks) - 1) << 6 | nal[0] & 0x1F])
                         + chunk for i, chunk in enumerate(chunks)]
        packets = []
        for i, payload in enumerate(payloads):  # the marker bit flags the frame's last packet
            last = i == len(payloads) - 1
            packets.append(struct.pack(">BBHII", 0x80, last << 7 | 96, self.seq, timestamp, self.ssrc) + payload)
            self.seq = (self.seq + 1) & 0xFFFF
        keyframe = any(nal[0] & 0x1F == 5 for nal in nals)
        for client in list(self.clients):
            client.waiting &= not keyframe
            if client.waiting:
                continue
            try:  # interleaved: "$", channel, length, RTP packet
                client.send(b"".join(struct.pack(">cBH", b"$", client.channel, len(p)) + p for p in packets))
            except OSError:  # gone, or stopped reading
                self.clients.discard(client)


def broadcast(fps):
    """Send frame k of every camera at start + k / fps: one clock keeps the cameras in sync."""
    start = time.monotonic()
    for k in itertools.count():
        timestamp = round(k * 90000 / fps) & 0xFFFFFFFF  # RTP's 90 kHz video clock
        for camera in cameras.values():
            camera.send(camera.read(), timestamp)
        time.sleep(max(0.0, start + (k + 1) / fps - time.monotonic()))


class Connection(socketserver.StreamRequestHandler):
    """One RTSP client: OPTIONS, DESCRIBE, SETUP (RTP over this connection only), PLAY, GET_PARAMETER, TEARDOWN."""

    def setup(self):
        super().setup()
        # a client that stops reading for 2 s is dropped instead of holding up every camera
        self.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 2, 0))
        self.lock, self.camera, self.channel, self.waiting = threading.Lock(), None, 0, True
        self.session = f"{random.getrandbits(32):08X}"

    def send(self, data):
        with self.lock:  # RTP packets and RTSP replies share the connection
            self.request.sendall(data)

    def handle(self):
        try:
            while byte := self.rfile.read(1):
                if byte == b"$":  # interleaved RTCP from the client: skip it
                    self.rfile.read(struct.unpack(">xH", self.rfile.read(3))[0])
                    continue
                lines = [(byte + self.rfile.readline()).decode(errors="replace").strip()]
                while lines[-1]:
                    lines.append(self.rfile.readline().decode(errors="replace").strip())
                method, url, _ = lines[0].split(" ", 2)
                headers = {key.strip().lower(): value.strip()
                           for key, _, value in (line.partition(":") for line in lines[1:-1])}
                self.rfile.read(int(headers.get("content-length", 0)))
                self.reply(method, url, headers)
                if method == "TEARDOWN":
                    break
        except OSError:  # the client hung up (clients often close right after TEARDOWN, before its reply)
            pass

    def reply(self, method, url, headers):
        name = urlparse(url).path.strip("/").split("/")[0]
        camera, status, fields, body = cameras.get(name), "200 OK", {}, ""
        if method in ("DESCRIBE", "SETUP", "PLAY") and camera is None:
            status = "404 Not Found"
        elif method == "OPTIONS":
            fields["Public"] = "OPTIONS, DESCRIBE, SETUP, PLAY, GET_PARAMETER, TEARDOWN"
        elif method == "DESCRIBE":
            fields["Content-Base"], fields["Content-Type"], body = url.rstrip("/") + "/", "application/sdp", camera.sdp
        elif method == "SETUP":
            interleaved = re.search(r"interleaved=(\d+)", headers.get("transport", ""))
            if interleaved:
                self.channel = int(interleaved[1])
                fields["Transport"] = f"RTP/AVP/TCP;unicast;interleaved={self.channel}-{self.channel + 1}"
                fields["Session"] = f"{self.session};timeout=60"
            else:  # RTP over UDP is not offered; clients then retry over TCP
                status = "461 Unsupported Transport"
        elif method == "PLAY":
            fields["Session"], fields["Range"] = self.session, "npt=0.000-"
        elif method not in ("GET_PARAMETER", "TEARDOWN"):
            status = "405 Method Not Allowed"
        self.send((f"RTSP/1.0 {status}\r\nCSeq: {headers.get('cseq', 0)}\r\n"
                   + "".join(f"{key}: {value}\r\n" for key, value in fields.items())
                   + f"Content-Length: {len(body)}\r\n\r\n{body}").encode())
        if method == "PLAY" and camera:  # stream once the client has its reply
            self.camera = camera
            camera.clients.add(self)
            print(f"{self.client_address[0]} plays {name}", flush=True)

    def finish(self):
        if self.camera:
            self.camera.clients.discard(self)
        super().finish()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description="Simulated RTSP cameras: loops c1.mp4, c2.mp4, ... as cam1, cam2, ...")
    parser.add_argument("videos", nargs="?", default="sim_videos", help="folder with one synchronized round's videos")
    parser.add_argument("--port", type=int, default=8554)
    args = parser.parse_args()
    paths = sorted((p for p in Path(args.videos).glob("c*.mp4") if p.stem[1:].isdigit()), key=lambda p: int(p.stem[1:]))
    if not paths:
        sys.exit(f"No c1.mp4, c2.mp4, ... in {args.videos}")
    for path in paths:
        cameras[f"cam{path.stem[1:]}"] = camera = Camera(path)
        print(f"rtsp://localhost:{args.port}/cam{path.stem[1:]}  <-  {path} ({camera.fps:g} fps)", flush=True)
    with Server(("", args.port), Connection) as server:  # bound first, so a busy port fails before streaming starts
        threading.Thread(target=broadcast, args=(next(iter(cameras.values())).fps,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
