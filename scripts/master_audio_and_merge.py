#!/usr/bin/env python3
"""
Merges 20 GitHub Actions video chunks, normalizes & mixes 48kHz stereo PCM WAV audio
(VO + procedural Midwest rain bed + transient SFX + emotional piano-strings pad)
to -14.0 LUFS / -1.0 dBTP, burns safe-zone American English captions, and runs QC.
"""
import argparse
import json
import math
import os
import subprocess
import numpy as np
from scipy.io import wavfile

SR = 48000


def fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_captions_ass(beats: list, ass_path: str):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,DejaVu Sans,84,&H0000D7FF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,1,0,1,6,3,5,70,70,220,1
Style: Body,DejaVu Sans,62,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,80,80,380,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for b in beats:
        txt = b.get("caption", "").strip()
        if not txt:
            continue
        style = "Hook" if b.get("is_hook") else "Body"
        hl = b.get("highlight", "")
        if hl and hl in txt:
            txt = txt.replace(hl, r"{\c&H0000D7FF&}" + hl + r"{\c&H00FFFFFF&}", 1)
        lines.append(
            f"Dialogue: 0,{fmt_ass_time(b['start'])},{fmt_ass_time(b['end'])},{style},,0,0,0,,{txt}\n"
        )
    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def build_ambient_and_score(duration: float, beats: list, out_wav: str):
    n = int(duration * SR)
    t = np.linspace(0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)

    # 1. Soft stereo Midwest rain bed (filtered pink-ish noise)
    noise_l = rng.normal(0, 1, n).astype(np.float32)
    noise_r = rng.normal(0, 1, n).astype(np.float32)
    kernel = np.ones(18, dtype=np.float32) / 18.0
    rain_l = np.convolve(noise_l, kernel, mode="same") * 0.055
    rain_r = np.convolve(noise_r, kernel, mode="same") * 0.055

    # 2. Emotional warm chord progression (A minor -> F -> C -> G) swelling in Acts 4-5
    chords = [
        (220.0, 261.63, 329.63),  # Am
        (174.61, 220.0, 261.63),  # F
        (130.81, 196.0, 261.63),  # C
        (196.0, 246.94, 293.66),  # G
    ]
    pad = np.zeros(n, dtype=np.float32)
    bar_len = 4.0
    for idx in range(int(math.ceil(duration / bar_len))):
        s0 = int(idx * bar_len * SR)
        s1 = min(n, int((idx + 1) * bar_len * SR))
        tt = t[s0:s1] - idx * bar_len
        env = np.sin(np.pi * np.clip(tt / bar_len, 0, 1)) ** 0.6
        freqs = chords[idx % len(chords)]
        sig = sum(np.sin(2 * np.pi * f * tt) for f in freqs) / 3.0
        pad[s0:s1] = sig * env

    # Emotional swell curve (quiet in Acts 1-3, warm rise in Acts 4-5)
    swell = np.clip((t - 45.0) / 45.0, 0.18, 0.95) * 0.085
    pad *= swell

    # 3. Transient SFX cues (metal latch CLACK, heartbeat thump)
    sfx = np.zeros(n, dtype=np.float32)
    for b in beats:
        cue = b.get("sfx", "")
        idx0 = int(b["start"] * SR)
        if cue == "clack" and idx0 + int(0.18 * SR) < n:
            L = int(0.18 * SR)
            tt = np.linspace(0, 0.18, L, dtype=np.float32)
            click = (np.sin(2 * np.pi * 1450 * tt) + 0.6 * np.sin(2 * np.pi * 2900 * tt)) * np.exp(-tt * 38.0)
            sfx[idx0:idx0 + L] += click * 0.35
        elif cue == "heartbeat" and idx0 + int(0.65 * SR) < n:
            L = int(0.65 * SR)
            tt = np.linspace(0, 0.65, L, dtype=np.float32)
            hb = np.sin(2 * np.pi * 55 * tt) * np.exp(-tt * 14.0)
            hb2 = np.sin(2 * np.pi * 48 * np.maximum(0, tt - 0.22)) * np.exp(-np.maximum(0, tt - 0.22) * 16.0) * (tt > 0.22)
            sfx[idx0:idx0 + L] += (hb + 0.75 * hb2) * 0.38

    stereo = np.stack([rain_l + pad + sfx, rain_r + pad + sfx], axis=-1)
    stereo = np.clip(stereo, -0.95, 0.95)
    wavfile.write(out_wav, SR, (stereo * 32767).astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--chunks-dir", required=True)
    ap.add_argument("--total-chunks", type=int, default=20)
    ap.add_argument("--vo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.storyboard, "r", encoding="utf-8") as f:
        sb = json.load(f)

    # 1. Concat all 20 rendered chunks
    concat_txt = "/tmp/usshorts_concat.txt"
    with open(concat_txt, "w", encoding="utf-8") as f:
        for i in range(args.total_chunks):
            p = os.path.abspath(os.path.join(args.chunks_dir, f"chunk_{i}.mp4"))
            if os.path.exists(p):
                f.write(f"file '{p}'\n")

    raw_video = "/tmp/usshorts_video_concat.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-c", "copy", raw_video
    ], check=True)

    # 2. Normalize VO to 48kHz stereo PCM WAV & synthesize matched bed/SFX/score
    vo_norm = "/tmp/usshorts_vo_48k.wav"
    subprocess.run([
        "ffmpeg", "-y", "-i", args.vo,
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", vo_norm
    ], check=True)

    bed_wav = "/tmp/usshorts_bed_48k.wav"
    build_ambient_and_score(sb["duration"], sb["beats"], bed_wav)

    # 3. Mix VO + ducked bed/score and master to -14.0 LUFS / -1.0 dBTP
    master_audio = "/tmp/usshorts_master_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-i", vo_norm, "-i", bed_wav,
        "-filter_complex",
        "[1:a][0:a]sidechaincompress=threshold=0.03:ratio=4:attack=25:release=320[ducked];"
        "[0:a][ducked]amix=inputs=2:duration=first:dropout_transition=2,"
        "loudnorm=I=-14.0:TP=-1.0:LRA=9[aout]",
        "-map", "[aout]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
        master_audio
    ], check=True)

    # 4. Write safe-zone American English captions to /tmp (avoids '=' path issues)
    ass_path = "/tmp/usshorts_captions.ass"
    write_captions_ass(sb["beats"], ass_path)

    # 5. Burn captions & mux final 1080x1920 30fps MP4
    subprocess.run([
        "ffmpeg", "-y", "-i", raw_video, "-i", master_audio,
        "-vf", f"ass={ass_path}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        args.out
    ], check=True)

    # 6. Mandatory make-the-film Step 5 QC verification
    print("=== QC: FFprobe Streams ===")
    subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", args.out], check=True)
    print("=== QC: Full Decode Check ===")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", args.out, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], check=True)
    print("=== QC: EBU R128 Loudness ===")
    subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", args.out, "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"], check=True)
    print(f"SUCCESS: Final master ready -> {args.out}")


if __name__ == "__main__":
    main()
