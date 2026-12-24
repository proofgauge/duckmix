"""Local dark-mode Web UI server for duckmix (duckmix studio)."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from duckmix.demo import generate_demo_tracks
from duckmix.dsp import DuckingConfig, MixResult, mix_and_master
from duckmix.io import AudioBuffer, _read_wav_bytes, encode_wav_bytes
from duckmix.presets import get_preset, list_presets

_STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>duckmix studio — Broadcast Narration Mastering & Sidechain Ducking</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #11161f; --card: #161c28; --border: #263042;
    --text: #ecf1f9; --muted: #92a0b8; --cyan: #38d3e8; --gold: #f5b441;
    --coral: #f86c5e; --emerald: #34d399; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
         background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center;
           padding: 16px 24px; background: var(--panel); border-bottom: 1px solid var(--border); }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.04em; }
  .badge { font-size: 12px; color: var(--cyan); background: #142734;
           padding: 4px 10px; border-radius: 999px; border: 1px solid #1f4c63; }
  main { display: grid; grid-template-columns: 340px 1fr; gap: 18px; padding: 18px 24px; max-width: 1480px; margin: 0 auto; }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .control { margin-bottom: 12px; }
  .control label { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .control input[type=range] { width: 100%; accent-color: var(--cyan); }
  select, button { width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
                   background: var(--card); color: var(--text); font-size: 13px; cursor: pointer; }
  button.primary { background: linear-gradient(90deg, #1b8fa8, #22b8cf); border: none; font-weight: 700; color: #06131a; }
  button.primary:hover { filter: brightness(1.08); }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
  .metric { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .metric .v { font-size: 20px; font-weight: 700; font-family: ui-monospace, monospace; margin-top: 4px; }
  canvas { width: 100%; height: 420px; background: #0c1017; border: 1px solid var(--border); border-radius: 10px; display: block; }
  .audio-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; }
  .audio-box { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .audio-box h3 { margin: 0 0 8px 0; font-size: 12px; color: var(--muted); }
  audio { width: 100%; height: 36px; }
  .status { font-size: 12px; color: var(--muted); margin-top: 8px; min-height: 18px; }
</style>
</head>
<body>
<header>
  <h1>DUCKMIX STUDIO</h1>
  <span class="badge">ITU-R BS.1770-4 / EBU R128 • Lookahead Sidechain</span>
</header>
<main>
  <section class="panel">
    <div class="control">
      <label><span>Mastering Preset</span></label>
      <select id="preset"></select>
    </div>
    <div class="control">
      <label><span>Target Loudness</span><strong id="v_lufs">-14.0 LUFS</strong></label>
      <input id="target_lufs" type="range" min="-26" max="-10" step="0.5" value="-14" />
    </div>
    <div class="control">
      <label><span>True Peak Ceiling</span><strong id="v_tp">-1.0 dBTP</strong></label>
      <input id="true_peak_dbtp" type="range" min="-3.0" max="-0.3" step="0.1" value="-1.0" />
    </div>
    <div class="control">
      <label><span>Duck Depth</span><strong id="v_depth">13.5 dB</strong></label>
      <input id="duck_depth_db" type="range" min="0" max="24" step="0.5" value="13.5" />
    </div>
    <div class="control">
      <label><span>Sidechain Threshold</span><strong id="v_thresh">-28.0 dB</strong></label>
      <input id="duck_threshold_db" type="range" min="-45" max="-12" step="1" value="-28" />
    </div>
    <div class="control">
      <label><span>Attack / Release</span><strong id="v_ar">35 / 420 ms</strong></label>
      <input id="duck_attack_ms" type="range" min="5" max="120" step="5" value="35" />
      <input id="duck_release_ms" type="range" min="100" max="1000" step="20" value="420" />
    </div>
    <div class="control">
      <label><span>Lookahead</span><strong id="v_la">30 ms</strong></label>
      <input id="duck_lookahead_ms" type="range" min="0" max="80" step="5" value="30" />
    </div>
    <div class="control">
      <label><span>BGM Base Trim</span><strong id="v_bgm">-7.5 dB</strong></label>
      <input id="bgm_gain_db" type="range" min="-20" max="0" step="0.5" value="-7.5" />
    </div>
    <button class="primary" id="renderBtn">Process &amp; Measure</button>
    <div class="btn-row">
      <button id="dlWav">Export WAV</button>
      <button id="dlMp3">Export MP3</button>
    </div>
    <div class="status" id="status">Ready. Using built-in synthetic narration + stereo BGM demo.</div>
  </section>

  <section class="panel">
    <div class="metrics">
      <div class="metric"><div class="k">Integrated LUFS</div><div class="v" id="m_lufs" style="color:var(--emerald)">--</div></div>
      <div class="metric"><div class="k">True Peak</div><div class="v" id="m_tp" style="color:var(--gold)">--</div></div>
      <div class="metric"><div class="k">Max Duck GR</div><div class="v" id="m_gr" style="color:var(--coral)">--</div></div>
      <div class="metric"><div class="k">Loudness Range</div><div class="v" id="m_lra" style="color:var(--violet)">--</div></div>
    </div>
    <canvas id="chart" width="1020" height="420"></canvas>
    <div class="audio-bar">
      <div class="audio-box">
        <h3>Mastered Output (Ducked + Normalized)</h3>
        <audio id="audioMaster" controls></audio>
      </div>
      <div class="audio-box">
        <h3>Raw Unprocessed Mix (A/B Reference)</h3>
        <audio id="audioRaw" controls></audio>
      </div>
    </div>
  </section>
</main>
<script>
let PRESETS = [];
const el = id => document.getElementById(id);

function syncLabels() {
  el('v_lufs').textContent = Number(el('target_lufs').value).toFixed(1) + ' LUFS';
  el('v_tp').textContent = Number(el('true_peak_dbtp').value).toFixed(1) + ' dBTP';
  el('v_depth').textContent = Number(el('duck_depth_db').value).toFixed(1) + ' dB';
  el('v_thresh').textContent = Number(el('duck_threshold_db').value).toFixed(1) + ' dB';
  el('v_ar').textContent = el('duck_attack_ms').value + ' / ' + el('duck_release_ms').value + ' ms';
  el('v_la').textContent = el('duck_lookahead_ms').value + ' ms';
  el('v_bgm').textContent = Number(el('bgm_gain_db').value).toFixed(1) + ' dB';
}

function applyPreset(name) {
  const p = PRESETS.find(x => x.name === name);
  if (!p) return;
  el('target_lufs').value = p.target_lufs;
  el('true_peak_dbtp').value = p.true_peak_dbtp;
  el('duck_depth_db').value = p.duck_depth_db;
  el('duck_threshold_db').value = p.duck_threshold_db;
  el('duck_attack_ms').value = p.duck_attack_ms;
  el('duck_release_ms').value = p.duck_release_ms;
  el('duck_lookahead_ms').value = p.duck_lookahead_ms;
  el('bgm_gain_db').value = p.bgm_gain_db;
  syncLabels();
}

function drawChart(data) {
  const c = el('chart');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.fillStyle = '#0c1017';
  ctx.fillRect(0, 0, W, H);

  const lanes = [
    { y0: 12, y1: 125, title: 'VOICE NARRATION (CYAN) & DUCKED BGM (GOLD)' },
    { y0: 145, y1: 265, title: 'SIDECHAIN GAIN REDUCTION ENVELOPE (dB)' },
    { y0: 285, y1: 405, title: 'MOMENTARY (VIOLET) & SHORT-TERM (GREEN) LUFS' }
  ];

  lanes.forEach(l => {
    ctx.strokeStyle = '#1f2838';
    ctx.strokeRect(12, l.y0, W - 24, l.y1 - l.y0);
    ctx.fillStyle = '#92a0b8';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(l.title, 20, l.y0 + 14);
  });

  const n = data.voice_env.length;
  const x0 = 16, x1 = W - 16, pw = x1 - x0;
  const mid0 = (lanes[0].y0 + 20 + lanes[0].y1) / 2;
  const hh0 = (lanes[0].y1 - lanes[0].y0 - 26) / 2;
  for (let i = 0; i < n; i++) {
    const x = x0 + (i / Math.max(1, n - 1)) * pw;
    const va = data.voice_env[i] * hh0;
    const ba = data.bgm_ducked_env[i] * hh0;
    ctx.strokeStyle = 'rgba(245,180,65,0.65)';
    ctx.beginPath(); ctx.moveTo(x, mid0 - ba); ctx.lineTo(x, mid0 + ba); ctx.stroke();
    ctx.strokeStyle = 'rgba(56,211,232,0.85)';
    ctx.beginPath(); ctx.moveTo(x, mid0 - va); ctx.lineTo(x, mid0 + va); ctx.stroke();
  }

  // GR curve
  const gr = data.gr_db;
  ctx.beginPath();
  const grTop = lanes[1].y0 + 22, grBot = lanes[1].y1 - 8;
  ctx.moveTo(x0, grTop);
  for (let i = 0; i < gr.length; i++) {
    const x = x0 + (i / Math.max(1, gr.length - 1)) * pw;
    const frac = Math.min(1, Math.max(0, -gr[i] / 20));
    ctx.lineTo(x, grTop + frac * (grBot - grTop));
  }
  ctx.lineTo(x1, grTop);
  ctx.closePath();
  ctx.fillStyle = 'rgba(248,108,94,0.28)';
  ctx.fill();
  ctx.strokeStyle = '#f86c5e';
  ctx.lineWidth = 2;
  ctx.stroke();

  // LUFS curves
  const lTop = lanes[2].y0 + 22, lBot = lanes[2].y1 - 8;
  const mapL = v => lTop + Math.min(1, Math.max(0, (-6 - v) / 24)) * (lBot - lTop);
  const ty = mapL(data.summary.target_lufs);
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = '#f5b441';
  ctx.beginPath(); ctx.moveTo(x0, ty); ctx.lineTo(x1, ty); ctx.stroke();
  ctx.setLineDash([]);

  const drawSeries = (arr, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    arr.forEach((v, i) => {
      const x = x0 + (i / Math.max(1, arr.length - 1)) * pw;
      const y = mapL(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawSeries(data.momentary_lufs, '#a78bfa', 1.5);
  drawSeries(data.short_term_lufs, '#34d399', 2.5);
}

async function runMix() {
  el('status').textContent = 'Processing DSP chain & ITU-R BS.1770-4 meter...';
  const payload = {
    preset: el('preset').value,
    target_lufs: Number(el('target_lufs').value),
    true_peak_dbtp: Number(el('true_peak_dbtp').value),
    duck_depth_db: Number(el('duck_depth_db').value),
    duck_threshold_db: Number(el('duck_threshold_db').value),
    duck_attack_ms: Number(el('duck_attack_ms').value),
    duck_release_ms: Number(el('duck_release_ms').value),
    duck_lookahead_ms: Number(el('duck_lookahead_ms').value),
    bgm_gain_db: Number(el('bgm_gain_db').value),
  };
  const res = await fetch('/api/mix', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  const data = await res.json();
  const after = data.summary.loudness_after;
  el('m_lufs').textContent = after.integrated_lufs.toFixed(1) + ' LUFS';
  el('m_tp').textContent = after.true_peak_dbtp.toFixed(2) + ' dBTP';
  el('m_gr').textContent = data.summary.max_duck_gr_db.toFixed(1) + ' dB';
  el('m_lra').textContent = after.lra_lu.toFixed(1) + ' LU';
  el('audioMaster').src = '/api/audio/master.wav?t=' + Date.now();
  el('audioRaw').src = '/api/audio/raw.wav?t=' + Date.now();
  drawChart(data);
  el('status').textContent = 'Master ready (' + after.integrated_lufs.toFixed(2) + ' LUFS, ' + after.true_peak_dbtp.toFixed(2) + ' dBTP).';
}

async function init() {
  const res = await fetch('/api/presets');
  PRESETS = await res.json();
  const sel = el('preset');
  PRESETS.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.name; opt.textContent = p.label + ' (' + p.target_lufs + ' LUFS)';
    sel.appendChild(opt);
  });
  sel.addEventListener('change', () => { applyPreset(sel.value); runMix(); });
  ['target_lufs','true_peak_dbtp','duck_depth_db','duck_threshold_db','duck_attack_ms','duck_release_ms','duck_lookahead_ms','bgm_gain_db']
    .forEach(id => el(id).addEventListener('input', syncLabels));
  el('renderBtn').addEventListener('click', runMix);
  el('dlWav').addEventListener('click', () => window.location.href = '/api/export?fmt=wav');
  el('dlMp3').addEventListener('click', () => window.location.href = '/api/export?fmt=mp3');
  applyPreset('youtube-doc');
  await runMix();
}
init();
</script>
</body>
</html>
"""


class StudioState:
    """Thread-safe audio state held by a duckmix studio server instance."""

    def __init__(self, voice: AudioBuffer | None = None, bgm: AudioBuffer | None = None) -> None:
        if voice is None or bgm is None:
            voice, bgm = generate_demo_tracks(duration_s=10.0, sample_rate=48000, seed=42)
        self.voice = voice
        self.bgm = bgm
        self.last_result: MixResult | None = None
        self.lock = threading.Lock()

    def process(self, params: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            preset_name = str(params.get("preset", "youtube-doc"))
            p = get_preset(preset_name)
            duck_cfg = DuckingConfig(
                threshold_db=float(params.get("duck_threshold_db", p.duck_threshold_db)),
                depth_db=float(params.get("duck_depth_db", p.duck_depth_db)),
                attack_ms=float(params.get("duck_attack_ms", p.duck_attack_ms)),
                hold_ms=float(params.get("duck_hold_ms", p.duck_hold_ms)),
                release_ms=float(params.get("duck_release_ms", p.duck_release_ms)),
                lookahead_ms=float(params.get("duck_lookahead_ms", p.duck_lookahead_ms)),
                knee_db=float(params.get("duck_knee_db", p.duck_knee_db)),
                bgm_gain_db=float(params.get("bgm_gain_db", p.bgm_gain_db)),
            )
            res = mix_and_master(
                self.voice,
                self.bgm,
                preset=p,
                target_lufs=float(params.get("target_lufs", p.target_lufs)),
                true_peak_dbtp=float(params.get("true_peak_dbtp", p.true_peak_dbtp)),
                ducking=duck_cfg,
            )
            self.last_result = res

            bins = 220
            v_mono = np.abs(res.voice_processed.to_mono())
            b_mono = np.abs(res.bgm_ducked.to_mono())
            edges = np.linspace(0, v_mono.size, bins + 1, dtype=np.int64)
            v_env = [float(np.max(v_mono[edges[i] : edges[i + 1]])) if edges[i + 1] > edges[i] else 0.0 for i in range(bins)]
            b_env = [float(np.max(b_mono[edges[i] : edges[i + 1]])) if edges[i + 1] > edges[i] else 0.0 for i in range(bins)]
            peak_norm = max(max(v_env), max(b_env), 1e-6)
            v_env = [round(v / peak_norm, 4) for v in v_env]
            b_env = [round(b / peak_norm, 4) for b in b_env]

            gr_idx = np.linspace(0, max(0, res.gain_reduction_db.size - 1), bins, dtype=np.int64)
            gr_ds = [round(float(res.gain_reduction_db[i]), 2) for i in gr_idx] if res.gain_reduction_db.size else [0.0] * bins

            rep = res.loudness_after
            if rep.momentary_lufs.size:
                l_idx = np.linspace(0, rep.momentary_lufs.size - 1, bins, dtype=np.int64)
                m_ds = [round(float(rep.momentary_lufs[i]), 2) for i in l_idx]
                s_ds = [round(float(rep.short_term_lufs[i]), 2) for i in l_idx]
            else:
                m_ds = [-70.0] * bins
                s_ds = [-70.0] * bins

            return {
                "summary": res.summary_dict(),
                "voice_env": v_env,
                "bgm_ducked_env": b_env,
                "gr_db": gr_ds,
                "momentary_lufs": m_ds,
                "short_term_lufs": s_ds,
            }


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    voice: AudioBuffer | None = None,
    bgm: AudioBuffer | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the duckmix studio Web UI."""
    state = StudioState(voice=voice, bgm=bgm)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(self, data: bytes, ctype: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            if path == "/" or path == "/index.html":
                self._send_bytes(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/presets":
                self._send_json([p.to_dict() for p in list_presets()])
                return
            if path == "/api/audio/master.wav":
                if state.last_result is None:
                    state.process({"preset": "youtube-doc"})
                assert state.last_result is not None
                self._send_bytes(encode_wav_bytes(state.last_result.master), "audio/wav")
                return
            if path == "/api/audio/raw.wav":
                if state.last_result is None:
                    state.process({"preset": "youtube-doc"})
                assert state.last_result is not None
                raw = AudioBuffer(
                    state.voice.to_stereo().samples + state.last_result.bgm_before.samples,
                    state.voice.sample_rate,
                )
                self._send_bytes(encode_wav_bytes(raw), "audio/wav")
                return
            if path == "/api/export":
                if state.last_result is None:
                    state.process({"preset": "youtube-doc"})
                assert state.last_result is not None
                wav_bytes = encode_wav_bytes(state.last_result.master, subtype="pcm16")
                if "fmt=mp3" in query and shutil.which("ffmpeg"):
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_in, tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp_out:
                        tmp_in.write(wav_bytes)
                        tmp_in.flush()
                        subprocess.run(
                            ["ffmpeg", "-y", "-v", "error", "-i", tmp_in.name, "-codec:a", "libmp3lame", "-b:a", "192k", tmp_out.name],
                            check=True,
                        )
                        mp3_bytes = Path(tmp_out.name).read_bytes()
                    self._send_bytes(mp3_bytes, "audio/mpeg", filename="duckmix-master.mp3")
                else:
                    self._send_bytes(wav_bytes, "audio/wav", filename="duckmix-master.wav")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/upload":
                with state.lock:
                    if "voice_b64" in payload:
                        state.voice = _read_wav_bytes(base64.b64decode(payload["voice_b64"]))
                    if "bgm_b64" in payload:
                        state.bgm = _read_wav_bytes(base64.b64decode(payload["bgm_b64"]))
                self._send_json({"ok": True})
                return

            if path == "/api/mix":
                try:
                    out = state.process(payload)
                    self._send_json(out)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def launch_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    voice: AudioBuffer | None = None,
    bgm: AudioBuffer | None = None,
) -> None:
    """Start the local duckmix studio HTTP server and block until interrupted."""
    server = create_studio_server(host=host, port=port, voice=voice, bgm=bgm)
    url = f"http://{host}:{port}/"
    print(f"duckmix studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
