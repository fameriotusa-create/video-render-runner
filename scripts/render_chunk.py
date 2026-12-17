#!/usr/bin/env python3
"""
usshorts Living Environment 3D Chunk Renderer (Zero Character Wobble).
Keeps foreground characters 100% static/rock-solid while animating layered 3D
environmental elements (rain, puddle ripples, headlight flares, flashlight beams,
rising hot steam, window raindrops, warm lamp flicker, dust motes, film grain).
"""
import argparse
import json
import math
import os
import subprocess
import cv2
import numpy as np

W, H, FPS = 1080, 1920, 30


def apply_static_framing(img: np.ndarray, framing: str) -> np.ndarray:
    """Applies a fixed per-beat lens crop (wide/medium/closeup/macro) with ZERO motion."""
    if framing == "wide":
        return img
    h, w = img.shape[:2]
    crops = {
        "medium": (0.06, 0.04, 0.94, 0.92),
        "closeup": (0.12, 0.06, 0.88, 0.82),
        "closeup_low": (0.10, 0.20, 0.90, 0.96),
        "macro": (0.16, 0.14, 0.84, 0.82),
        "upper": (0.08, 0.02, 0.92, 0.86),
    }
    x0, y0, x1, y1 = crops.get(framing, (0.0, 0.0, 1.0, 1.0))
    crop = img[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC)


def draw_rain_layer(frame: np.ndarray, t: float, count: int, speed: float,
                    length: int, alpha: float, seed: int, thickness: int = 1):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, W, count)
    y0 = rng.uniform(0, H, count)
    spd = rng.uniform(0.8, 1.3, count) * speed
    xs = (x0 - t * spd * 0.22) % W
    ys = (y0 + t * spd) % H
    overlay = frame.copy()
    dx = int(length * 0.22)
    for x, y in zip(xs.astype(np.int32), ys.astype(np.int32)):
        cv2.line(overlay, (x, y), (x - dx, y + length), (215, 228, 245), thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def draw_puddle_ripples(frame: np.ndarray, t: float, seed: int):
    rng = np.random.default_rng(seed)
    cx = rng.uniform(W * 0.12, W * 0.88, 10)
    cy = rng.uniform(H * 0.72, H * 0.96, 10)
    phase = rng.uniform(0.0, 1.0, 10)
    overlay = frame.copy()
    for x, y, ph in zip(cx, cy, phase):
        p = (t * 0.85 + ph) % 1.0
        rx = int(8 + p * 68)
        ry = max(3, int(rx * 0.28))
        fade = (1.0 - p) * 0.45
        if fade > 0.04:
            cv2.ellipse(overlay, (int(x), int(y)), (rx, ry), 0, 0, 360, (205, 220, 240), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)


def draw_headlight_flare(frame: np.ndarray, t: float):
    sweep = 0.5 + 0.5 * math.sin(t * 2.4)
    cx = int(W * (0.18 + 0.15 * sweep))
    cy = int(H * 0.42)
    yy, xx = np.ogrid[:H, :W]
    dist = np.sqrt((xx - cx) ** 2 + ((yy - cy) * 1.4) ** 2)
    glow = np.exp(-dist / 360.0) * (0.14 + 0.08 * sweep)
    glow_bgr = np.stack([glow * 185, glow * 225, glow * 255], axis=-1).astype(np.float32)
    np.clip(frame.astype(np.float32) + glow_bgr, 0, 255, out=glow_bgr)
    frame[:] = glow_bgr.astype(np.uint8)


def draw_flashlight_beam(frame: np.ndarray, t: float):
    sway = math.sin(t * 2.1) * 75.0
    cx = int(W * 0.50 + sway)
    cy = int(H * 0.54 + math.cos(t * 1.7) * 35.0)
    yy, xx = np.ogrid[:H, :W]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    spot = np.exp(-(dist ** 2) / (2.0 * (380.0 ** 2))) * 0.28
    add = np.stack([spot * 210, spot * 235, spot * 255], axis=-1).astype(np.float32)
    out = np.clip(frame.astype(np.float32) + add, 0, 255)
    frame[:] = out.astype(np.uint8)


def draw_rising_steam(frame: np.ndarray, t: float, anchor_y: float = 0.66):
    overlay = np.zeros((H, W, 3), dtype=np.float32)
    for i in range(7):
        base_x = int(W * (0.28 + i * 0.075))
        for k in range(14):
            prog = ((t * 0.42 + i * 0.17 + k / 14.0) % 1.0)
            y = int(H * anchor_y - prog * 360)
            x = int(base_x + math.sin(prog * 6.0 + t * 2.2 + i) * (24 + prog * 32))
            rad = int(18 + prog * 42)
            strength = math.sin(prog * math.pi) * 0.065
            if 0 <= y < H and 0 <= x < W:
                cv2.circle(overlay, (x, y), rad, (strength * 235, strength * 238, strength * 245), -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), 21)
    frame[:] = np.clip(frame.astype(np.float32) + overlay, 0, 255).astype(np.uint8)


def draw_window_drops(frame: np.ndarray, t: float, seed: int):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(W * 0.08, W * 0.92, 42)
    y0 = rng.uniform(H * 0.04, H * 0.55, 42)
    spds = rng.uniform(35.0, 95.0, 42)
    overlay = frame.copy()
    for x, y, s in zip(xs, y0, spds):
        yy = int((y + t * s) % (H * 0.58))
        xx = int(x + math.sin(yy * 0.03 + s) * 3)
        cv2.circle(overlay, (xx, yy), 3, (220, 232, 245), -1, cv2.LINE_AA)
        cv2.line(overlay, (xx, yy), (xx, max(0, yy - 18)), (185, 200, 220), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)


def draw_dust_motes(frame: np.ndarray, t: float, seed: int, warm: bool = True):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, W, 55)
    y0 = rng.uniform(0, H, 55)
    rad = rng.integers(2, 5, 55)
    ph = rng.uniform(0, 6.28, 55)
    color = (175, 220, 255) if warm else (230, 235, 245)
    overlay = frame.copy()
    for x, y, r, p in zip(x0, y0, rad, ph):
        xx = int((x + math.sin(t * 0.7 + p) * 28) % W)
        yy = int((y - t * 18.0 + math.cos(t * 0.5 + p) * 18) % H)
        cv2.circle(overlay, (xx, yy), int(r), color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.24, frame, 0.76, 0, frame)


def apply_lamp_flicker(frame: np.ndarray, t: float, amount: float = 0.045):
    flick = 1.0 + amount * math.sin(t * 11.3) * math.cos(t * 4.7)
    frame[:] = np.clip(frame.astype(np.float32) * flick, 0, 255).astype(np.uint8)


def add_film_grain(frame: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    noise = rng.integers(-6, 7, (H // 2, W // 2, 1), dtype=np.int16)
    noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_NEAREST)[:, :, None]
    frame[:] = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def render_beat_frames(beat: dict, cache: dict, assets_dir: str, pipe):
    sc = beat["scene"]
    framing = beat.get("framing", "wide")
    key = (sc, framing)
    if key not in cache:
        bg = cv2.imread(os.path.join(assets_dir, f"{sc}_bg.jpg"), cv2.IMREAD_COLOR)
        fg = cv2.imread(os.path.join(assets_dir, f"{sc}_fg.png"), cv2.IMREAD_UNCHANGED)
        bg = apply_static_framing(bg, framing)
        fg = apply_static_framing(fg, framing)
        alpha = (fg[:, :, 3:4].astype(np.float32) / 255.0)
        fg_bgr = fg[:, :, :3].astype(np.float32)
        cache[key] = (bg, fg_bgr, alpha)

    bg_base, fg_bgr, alpha = cache[key]
    effects = set(beat.get("effects", []))
    n_frames = beat["frames"]
    t0 = beat["start"]
    has_fg = float(alpha.max()) > 0.05

    for f in range(n_frames):
        t = t0 + f / FPS
        frame = bg_base.copy()

        # --- BEHIND CHARACTER (3D Background Environment) ---
        if "rain_heavy" in effects:
            draw_rain_layer(frame, t, count=190, speed=1150.0, length=42, alpha=0.28, seed=101)
        if "rain_window" in effects:
            draw_window_drops(frame, t, seed=202)
        if "puddle_ripples" in effects:
            draw_puddle_ripples(frame, t, seed=303)
        if "headlight_flare" in effects:
            draw_headlight_flare(frame, t)
        if "porch_flicker" in effects:
            apply_lamp_flicker(frame, t, amount=0.055)
        if "warm_glow" in effects:
            apply_lamp_flicker(frame, t, amount=0.03)

        # --- STATIC CHARACTER LAYER (100% ZERO WOBBLE) ---
        if has_fg:
            comp = frame.astype(np.float32) * (1.0 - alpha) + fg_bgr * alpha
            frame = np.clip(comp, 0, 255).astype(np.uint8)

        # --- IN FRONT OF CHARACTER (Foreground 3D Depth Atmosphere) ---
        if "rain_heavy" in effects:
            draw_rain_layer(frame, t + 0.13, count=85, speed=1750.0, length=68, alpha=0.34, seed=404, thickness=2)
        if "steam_rising" in effects:
            draw_rising_steam(frame, t, anchor_y=0.68)
        if "flashlight_beam" in effects:
            draw_flashlight_beam(frame, t)
        if "dust_motes" in effects:
            draw_dust_motes(frame, t, seed=505, warm=("warm_glow" in effects))

        add_film_grain(frame, seed=beat["id"] * 1000 + f)
        pipe.stdin.write(frame.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--assets-dir", required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--total-chunks", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.storyboard, "r", encoding="utf-8") as f:
        sb = json.load(f)

    beats = sb["beats"]
    # Split beats evenly across total_chunks
    per = math.ceil(len(beats) / args.total_chunks)
    start_idx = args.chunk * per
    end_idx = min(len(beats), start_idx + per)
    my_beats = beats[start_idx:end_idx]

    if not my_beats:
        # Emit 1-frame dummy if chunk has no beats (safety guard)
        raise SystemExit(0)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        args.out
    ]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cache = {}
    for b in my_beats:
        print(f"[Chunk {args.chunk}] Rendering Beat {b['id']:02d} ({b['scene']}, {b['frames']} frames)...")
        render_beat_frames(b, cache, args.assets_dir, pipe)
    pipe.stdin.close()
    rc = pipe.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    print(f"[Chunk {args.chunk}] Done -> {args.out}")


if __name__ == "__main__":
    main()
