"""Servizio locale Kokoro per la dock: riceve testo, restituisce WAV.

Avvio:
    python kokoro_server.py <model.onnx> <voices.bin> <porta>

Dipendenze (nel .venv di dock-rs/voice):
    pip install kokoro-onnx numpy
"""
import http.server
import json
import os
import socketserver
import struct
import sys

import numpy as np
from kokoro_onnx import Kokoro


def lang_for_voice(voice):
    prefix = voice[:1].lower() if voice else "a"
    return {
        "a": "en-us",
        "b": "en-gb",
        "e": "es",
        "f": "fr-fr",
        "h": "hi",
        "i": "it",
        "j": "ja",
        "p": "pt-br",
        "z": "cmn",
    }.get(prefix, "en-us")


def to_wav(samples, sample_rate):
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    buf = bytearray()
    # WAV header
    data_size = pcm.nbytes
    buf += b"RIFF"
    buf += struct.pack("<I", 36 + data_size)
    buf += b"WAVE"
    buf += b"fmt "
    buf += struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    buf += b"data"
    buf += struct.pack("<I", data_size)
    buf += pcm.tobytes()
    return bytes(buf)


def main():
    if len(sys.argv) < 4:
        print("Uso: kokoro_server.py <model.onnx> <voices.bin> <porta>", file=sys.stderr)
        sys.exit(1)
    model_path = sys.argv[1]
    voices_path = sys.argv[2]
    port = int(sys.argv[3])

    kokoro = Kokoro(model_path, voices_path)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/tts":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                self.send_response(400)
                self.end_headers()
                return
            text = (req.get("text") or "").strip()
            voice = (req.get("voice") or "if_sara").strip()
            speed = float(req.get("speed") or 1.0)
            lang = lang_for_voice(voice)
            try:
                samples, sample_rate = kokoro.create(text, voice, speed=speed, lang=lang)
                wav = to_wav(samples, int(sample_rate))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.end_headers()
                self.wfile.write(wav)
            except Exception as exc:
                msg = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        def log_message(self, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", port), Handler)
    httpd.allow_reuse_address = True
    httpd.serve_forever()


if __name__ == "__main__":
    main()