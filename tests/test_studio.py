"""Tests for the local duckmix studio HTTP Web UI server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from duckmix.demo import generate_demo_tracks
from duckmix.studio import create_studio_server


def test_studio_server_endpoints() -> None:
    voice, bgm = generate_demo_tracks(duration_s=4.0, sample_rate=48000, seed=10)
    server = create_studio_server(host="127.0.0.1", port=0, voice=voice, bgm=bgm)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML index
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert r.status == 200
            assert "DUCKMIX STUDIO" in html

        # 2. Presets API
        with urllib.request.urlopen(f"{base}/api/presets") as r:
            presets = json.loads(r.read().decode("utf-8"))
            assert len(presets) == 4

        # 3. Mix API
        req = urllib.request.Request(
            f"{base}/api/mix",
            data=json.dumps({"preset": "shorts-punch", "duck_depth_db": 14.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            data = json.loads(r.read().decode("utf-8"))
            assert abs(data["summary"]["loudness_after"]["integrated_lufs"] - (-13.0)) < 0.35
            assert len(data["gr_db"]) == 220

        # 4. Audio audition & WAV export
        with urllib.request.urlopen(f"{base}/api/audio/master.wav") as r:
            wav_bytes = r.read()
            assert wav_bytes[:4] == b"RIFF"

        with urllib.request.urlopen(f"{base}/api/export?fmt=wav") as r:
            exp_bytes = r.read()
            assert exp_bytes[:4] == b"RIFF"

        # 5. Invalid preset -> HTTP 400
        bad_req = urllib.request.Request(
            f"{base}/api/mix",
            data=json.dumps({"preset": "invalid-one"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
