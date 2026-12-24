"""Command-line interface for duckmix."""

from __future__ import annotations

import argparse
import json
import sys

from duckmix import __version__
from duckmix.demo import generate_demo_tracks
from duckmix.dsp import DuckingConfig, mix_and_master
from duckmix.io import read_audio, write_audio
from duckmix.loudness import measure_loudness
from duckmix.presets import get_preset, list_presets
from duckmix.studio import launch_studio
from duckmix.visual import render_demo_gif, render_proof_sheet


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="duckmix",
        description="Broadcast YouTube narration mastering & lookahead sidechain BGM ducking (EBU R128 / ITU-R BS.1770-4).",
    )
    parser.add_argument("--version", action="version", version=f"duckmix {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # mix
    p_mix = sub.add_parser("mix", help="Mix & master narration + optional BGM with sidechain ducking.")
    p_mix.add_argument("--voice", required=True, help="Input narration audio file (WAV/MP3/FLAC/M4A).")
    p_mix.add_argument("--bgm", default=None, help="Optional BGM audio file to duck under narration.")
    p_mix.add_argument("-o", "--output", required=True, help="Output master path (.wav or .mp3).")
    p_mix.add_argument("--preset", default="youtube-doc", help="Mastering preset (default: youtube-doc).")
    p_mix.add_argument("--target-lufs", type=float, default=None, help="Override target integrated LUFS.")
    p_mix.add_argument("--true-peak", type=float, default=None, help="Override true-peak ceiling in dBTP.")
    p_mix.add_argument("--duck-depth", type=float, default=None, help="Override BGM duck depth in dB.")
    p_mix.add_argument("--duck-threshold", type=float, default=None, help="Override sidechain threshold in dB.")
    p_mix.add_argument("--duck-attack", type=float, default=None, help="Override attack time in ms.")
    p_mix.add_argument("--duck-hold", type=float, default=None, help="Override hold time in ms.")
    p_mix.add_argument("--duck-release", type=float, default=None, help="Override release time in ms.")
    p_mix.add_argument("--duck-lookahead", type=float, default=None, help="Override lookahead in ms.")
    p_mix.add_argument("--bgm-gain", type=float, default=None, help="Override base BGM trim in dB.")
    p_mix.add_argument("--no-voice-cleanup", action="store_true", help="Disable voice HPF/EQ/compressor.")
    p_mix.add_argument("--json", action="store_true", dest="as_json", help="Print JSON loudness report.")

    # analyze
    p_ana = sub.add_parser("analyze", help="Measure ITU-R BS.1770-4 / EBU R128 loudness & True Peak.")
    p_ana.add_argument("input", help="Audio file to analyze.")
    p_ana.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    # demo
    p_demo = sub.add_parser("demo", help="Generate synthetic voice+BGM demo and master it end-to-end.")
    p_demo.add_argument("-o", "--output", default="duckmix-demo.wav", help="Output master audio path.")
    p_demo.add_argument("--preset", default="youtube-doc", help="Mastering preset.")
    p_demo.add_argument("--duration", type=float, default=12.0, help="Duration in seconds.")
    p_demo.add_argument("--proof-sheet", default=None, help="Optional path to also write a proof sheet PNG.")
    p_demo.add_argument("--json", action="store_true", dest="as_json", help="Print JSON report.")

    # proof-sheet
    p_ps = sub.add_parser("proof-sheet", help="Render broadcast metering proof sheet PNG (and optional demo GIF).")
    p_ps.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path.")
    p_ps.add_argument("--gif", default=None, help="Optional animated demo GIF output path.")
    p_ps.add_argument("--preset", default="youtube-doc", help="Primary preset to highlight.")
    p_ps.add_argument("--voice", default=None, help="Optional voice WAV path (defaults to synthetic demo).")
    p_ps.add_argument("--bgm", default=None, help="Optional BGM WAV path (defaults to synthetic demo).")

    # presets
    p_pre = sub.add_parser("presets", help="List all built-in mastering presets.")
    p_pre.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    # studio
    p_stu = sub.add_parser("studio", help="Launch local dark-mode duckmix studio Web UI.")
    p_stu.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_stu.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_stu.add_argument("--open", action="store_true", dest="open_browser", help="Open browser automatically.")
    p_stu.add_argument("--voice", default=None, help="Optional voice audio file to preload.")
    p_stu.add_argument("--bgm", default=None, help="Optional BGM audio file to preload.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        items = [p.to_dict() for p in list_presets()]
        if args.as_json:
            print(json.dumps(items, indent=2))
        else:
            for p in list_presets():
                print(f"{p.name:16s}  {p.target_lufs:+5.1f} LUFS  TP {p.true_peak_dbtp:+.1f} dBTP  Duck -{p.duck_depth_db:.1f} dB  ({p.label})")
        return 0

    if args.command == "analyze":
        audio = read_audio(args.input)
        rep = measure_loudness(audio)
        if args.as_json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            d = rep.to_dict()
            print(f"File:        {args.input}")
            print(f"Integrated:  {d['integrated_lufs']:+.2f} LUFS")
            print(f"True Peak:   {d['true_peak_dbtp']:+.2f} dBTP")
            print(f"Sample Peak: {d['sample_peak_dbfs']:+.2f} dBFS")
            print(f"LRA:         {d['lra_lu']:.2f} LU")
            print(f"Momentary M: {d['momentary_max_lufs']:+.2f} LUFS")
            print(f"Short-Term:  {d['short_term_max_lufs']:+.2f} LUFS")
        return 0

    if args.command == "mix":
        p = get_preset(args.preset)
        voice = read_audio(args.voice)
        bgm = read_audio(args.bgm) if args.bgm else None
        duck_cfg = DuckingConfig(
            threshold_db=p.duck_threshold_db if args.duck_threshold is None else args.duck_threshold,
            depth_db=p.duck_depth_db if args.duck_depth is None else args.duck_depth,
            attack_ms=p.duck_attack_ms if args.duck_attack is None else args.duck_attack,
            hold_ms=p.duck_hold_ms if args.duck_hold is None else args.duck_hold,
            release_ms=p.duck_release_ms if args.duck_release is None else args.duck_release,
            lookahead_ms=p.duck_lookahead_ms if args.duck_lookahead is None else args.duck_lookahead,
            knee_db=p.duck_knee_db,
            bgm_gain_db=p.bgm_gain_db if args.bgm_gain is None else args.bgm_gain,
        )
        res = mix_and_master(
            voice,
            bgm,
            preset=p,
            target_lufs=args.target_lufs,
            true_peak_dbtp=args.true_peak,
            ducking=duck_cfg,
            enable_voice_cleanup=not args.no_voice_cleanup,
        )
        write_audio(args.output, res.master)
        if args.as_json:
            print(json.dumps(res.summary_dict(), indent=2))
        else:
            la = res.loudness_after
            print(
                f"Wrote {args.output} | preset={res.preset_name} | "
                f"integrated={la.integrated_lufs:+.2f} LUFS | "
                f"true_peak={la.true_peak_dbtp:+.2f} dBTP | max_duck={res.max_duck_gr_db:.1f} dB"
            )
        return 0

    if args.command == "demo":
        voice, bgm = generate_demo_tracks(duration_s=args.duration, sample_rate=48000)
        res = mix_and_master(voice, bgm, preset=args.preset)
        write_audio(args.output, res.master)
        if args.proof_sheet:
            render_proof_sheet(args.proof_sheet, voice=voice, bgm=bgm, primary_preset=args.preset)
        if args.as_json:
            print(json.dumps(res.summary_dict(), indent=2))
        else:
            la = res.loudness_after
            print(
                f"Demo master written to {args.output} | "
                f"{la.integrated_lufs:+.2f} LUFS | {la.true_peak_dbtp:+.2f} dBTP | max_duck={res.max_duck_gr_db:.1f} dB"
            )
        return 0

    if args.command == "proof-sheet":
        voice = read_audio(args.voice) if args.voice else None
        bgm = read_audio(args.bgm) if args.bgm else None
        out = render_proof_sheet(args.output, voice=voice, bgm=bgm, primary_preset=args.preset)
        print(f"Proof sheet written to {out}")
        if args.gif:
            gout = render_demo_gif(args.gif, voice=voice, bgm=bgm, preset=args.preset)
            print(f"Demo GIF written to {gout}")
        return 0

    if args.command == "studio":
        voice = read_audio(args.voice) if args.voice else None
        bgm = read_audio(args.bgm) if args.bgm else None
        launch_studio(host=args.host, port=args.port, open_browser=args.open_browser, voice=voice, bgm=bgm)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
