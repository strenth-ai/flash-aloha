"""Render a simple explanation of the rollout's five-command sigmoid bridge."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pi_rollout.smoothing import bridge_from_command

OUT = Path(__file__).resolve().parent
W, H, FPS, SECONDS = 1280, 720, 24, 25
BG = "#F3F6FA"
INK = "#17283F"
MUTED = "#586B82"
OLD = "#426597"
GREEN = "#00856B"
RED = "#C75243"
TRACK = "#DCE4ED"
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_PATH / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


FONTS = {s: font(s) for s in (16, 18, 20, 22, 24, 28, 32)}
TITLE = font(42, True)
BOLD = font(24, True)

# Use the real implementation, with no prior velocity and a constant new target.
TARGETS = bridge_from_command(
    np.full((1, 5, 1), 10.0, dtype=np.float32),
    np.array([0.0]), None, steps=5, interp_type="sigmoid",
)[0, :, 0]
INFLUENCE = TARGETS / 10.0


def text(draw, xy, value, size=24, fill=INK, anchor=None, bold=False):
    draw.text(xy, value, font=BOLD if bold else FONTS[size], fill=fill, anchor=anchor)


def circle(draw, x, y, radius, fill, outline=None, width=1):
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill, outline=outline, width=width)


def frame(t):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((48, 38), "Sigmoid blending, in 5 steps", font=TITLE, fill=INK)

    if t < 4:
        caption = "The old target is 0°. The next chunk asks for 10°."
        step = -1
    elif t < 7:
        caption = "An instant switch jumps straight to the new target."
        step = -1
    elif t < 9:
        caption = "The sigmoid blend eases the handoff over five commands."
        step = -1
    elif t < 19:
        step = min(4, int((t - 9) / 2))
        caption = [
            "Step 1: begin at the old target.",
            "Step 2: add a little of the new target.",
            "Step 3: mix half old and half new.",
            "Step 4: use mostly the new target.",
            "Step 5: fully follow the new target.",
        ][step]
    else:
        step = 4
        caption = "Start gently. Change most in the middle. Finish gently."
    text(d, (50, 103), caption, size=28)

    d.rounded_rectangle((48, 161, 1232, 410), radius=20, fill="white")
    left, right = 360, 1140
    text(d, (left, 184), "OLD TARGET · 0°", size=20, fill=OLD, anchor="mt")
    text(d, (right, 184), "NEW TARGET · 10°", size=20, fill=GREEN, anchor="mt")
    for y, label, color in [(258, "Instant switch", RED), (355, "Sigmoid blend", GREEN)]:
        text(d, (75, y), label, size=24, fill=color, anchor="lm", bold=True)
        d.line((left, y, right, y), fill=TRACK, width=6)
        for x in (left, right):
            circle(d, x, y, 8, "white", TRACK, 3)

    instant = 1.0 if t >= 4.3 else 0.0
    blend = float(INFLUENCE[step]) if step >= 0 else 0.0
    for y, val, color in [(258, instant, RED), (355, blend, GREEN)]:
        x = left + (right-left) * val
        d.line((left, y, x, y), fill=color, width=6)
        circle(d, x, y, 19, color)
        circle(d, x, y, 6, "white")
        text(d, (x, y-30), f"{10*val:.1f}°", size=24, fill=color, anchor="mb", bold=True)
    # The five exact command positions stay visible as small dots.
    for i, val in enumerate(INFLUENCE):
        circle(d, left+(right-left)*float(val), 355, 5, GREEN if i <= step else TRACK)

    d.rounded_rectangle((48, 434, 735, 642), radius=20, fill="white")
    text(d, (74, 454), "How much of each target?", size=24, bold=True)
    bar_left, bar_right, by = 76, 705, 510
    split = bar_left + (bar_right-bar_left)*(1-blend)
    d.rectangle((bar_left, by, bar_right, by+30), fill=GREEN)
    if split > bar_left:
        d.rectangle((bar_left, by, split, by+30), fill=OLD)
    text(d, (76, 552), f"Old: {100*(1-blend):.0f}%", size=22, fill=OLD)
    text(d, (705, 552), f"New: {100*blend:.0f}%", size=22, fill=GREEN, anchor="rt")
    result = f"Command {step+1} of 5  →  {10*blend:.2f}°" if step >= 0 else "Waiting at the old target: 0°"
    text(d, (76, 594), result, size=24, bold=True)

    d.rounded_rectangle((755, 434, 1232, 642), radius=20, fill="white")
    text(d, (782, 454), "The sigmoid's S-shaped mix", size=22)
    gx0, gx1, gy0, gy1 = 815, 1188, 593, 502
    d.line((gx0, gy1, gx0, gy0, gx1, gy0), fill=TRACK, width=2)
    text(d, (802, gy1), "100%", size=16, fill=MUTED, anchor="rm")
    text(d, (802, gy0), "0%", size=16, fill=MUTED, anchor="rm")
    p = np.linspace(0.0, 1.0, 160)
    sig = 1/(1+np.exp(6*(p-.5)))
    a = 1-(sig-sig[-1])/(sig[0]-sig[-1])
    points = [(gx0+(gx1-gx0)*float(x), gy0-(gy0-gy1)*float(y)) for x,y in zip(p,a)]
    d.line(points, fill=GREEN, width=4)
    for i, val in enumerate(INFLUENCE):
        x = gx0+(gx1-gx0)*i/4
        y = gy0-(gy0-gy1)*float(val)
        circle(d, x, y, 8 if i == step else 5, GREEN if i <= step else "white", GREEN, 2)
        text(d, (x, 609), str(i+1), size=16, fill=MUTED, anchor="mt")

    text(d, (640, 672), "One joint, starting at rest  ·  Five commands at 60 Hz ≈ 83 ms  ·  Shown slowly", size=20, fill=MUTED, anchor="mt")
    return im


def yuv420(im):
    """Avoid requiring this Jetson's FFmpeg build to provide software swscale."""
    yuv = np.asarray(im.convert("YCbCr"))
    y = yuv[:, :, 0]
    u = Image.fromarray(yuv[:, :, 1]).resize((W//2, H//2), Image.Resampling.BOX)
    v = Image.fromarray(yuv[:, :, 2]).resize((W//2, H//2), Image.Resampling.BOX)
    return y.tobytes() + u.tobytes() + v.tobytes()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    video = OUT / "sigmoid_blending.mp4"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{W}x{H}",
        "-framerate", str(FPS), "-color_range", "pc", "-i", "pipe:0", "-an", "-c:v", "h264_nvenc",
        "-preset", "p4", "-b:v", "1600k", "-profile:v", "main", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(video),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for i in range(FPS*SECONDS):
            process.stdin.write(yuv420(frame(i/FPS)))
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Video encoding failed")
    frame(14).save(OUT / "preview.png")
    # A small looping version is useful when the chat cannot play local MP4s.
    frames = [frame(i/6).resize((768,432), Image.Resampling.LANCZOS) for i in range(SECONDS*6)]
    frames[0].save(OUT / "sigmoid_blending.gif", save_all=True, append_images=frames[1:], duration=167, loop=0, optimize=True)
    print("Five target commands (degrees):", TARGETS.tolist())
    print(video)


if __name__ == "__main__":
    main()
