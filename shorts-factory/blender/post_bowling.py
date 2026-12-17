"""Post for the Bowling Ball vs Tennis Balls 3D Short: trim, overlay (Anton), sound from the real hit frames, encode,
metadata.

    py blender/post_bowling.py out/3d_bowling

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/bowling3d.py. Every recorded frame was
rendered; this script picks the first frame so the clip is 24-26 s and the reveal lands in the last 2-3 s.
Writes out/bowling_3d.mp4 and out/bowling_3d.json. On screen: one question line and one live "HIT" counter.
The measured answer and a one-line physics note appear only in the last ~2.3 s.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from engine import audio  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_bowling")
NAME = "bowling"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY TENNIS BALLS", "STOP A BOWLING BALL?"]
ACC = (205, 255, 40)
REVEAL_LAG = 0.3

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
BB_ALL, TB_ALL, MOV_ALL, V_ALL = npz["bbpos"], npz["tbpos"], npz["moved"], npz["vreal"]
ANSWER = sim["answer"]
STOP_ALL = sim["stop_frame"]                 # 1-based index into the recorded frames
REC = BB_ALL.shape[0]
assert ANSWER and STOP_ALL, sim
# choose the first frame: aim for 25.0 s, keep the ball moving on frame 1 (it is rolling from the ramp top on)
target_n = min(REC, 750)
S = REC - target_n + 1
N = REC - S + 1
DUR = N / FPS
STOP_F = STOP_ALL - S + 1
REVEAL_T = round((STOP_F - 1) / FPS + REVEAL_LAG, 3)
assert 24.0 <= DUR <= 26.0, (DUR, REC)
assert 2.0 <= DUR - REVEAL_T <= 3.0, (REVEAL_T, DUR)
assert V_ALL[S - 1] > 0.5, ("ball not moving on frame 1", float(V_ALL[S - 1]))
BB, TB, MOV, V = BB_ALL[S - 1:], TB_ALL[S - 1:], MOV_ALL[S - 1:], V_ALL[S - 1:]
SHOWN = np.minimum(np.maximum.accumulate(MOV.astype(int)), ANSWER)
SHOWN[STOP_F - 1:] = ANSWER
assert int(SHOWN.max()) == ANSWER
NOTE = "EACH HIT TAKES A LITTLE OF ITS MOMENTUM"


# ------------------------------------------------------------------ sound
def thock(rng, bright=1.0):
    """felt tennis ball struck by a hard ball: hollow pop with a short body"""
    n = int(0.12 * audio.SR)
    t = np.arange(n) / audio.SR
    pop = np.sin(2 * np.pi * (620 + 300 * np.exp(-t / 0.004)) * t) * np.exp(-t / 0.018)
    body = np.sin(2 * np.pi * 230 * t) * np.exp(-t / 0.03)
    fuzz = audio.bandpass(rng.standard_normal(n), 900, 5000) * np.exp(-t / 0.006)
    return 0.55 * pop + 0.35 * body + 0.5 * bright * fuzz


def rumble(rng, speed, dur):
    """bowling ball rolling on maple: low noise whose level follows the real speed"""
    n = int(dur * audio.SR)
    x = audio.bandpass(rng.standard_normal(n), 50, 420)
    tt = np.arange(n) / audio.SR
    env = np.interp(tt, np.arange(len(speed)) / FPS, np.clip(speed / 6.0, 0, 1)) ** 1.2
    return x * env


def build_audio(path):
    rng = np.random.default_rng(1312)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=43, seed=61, gain=0.22)
    rb = rumble(rng, V.astype(float), DUR)
    m = min(len(rb), len(mix))
    mix[:m] += 0.5 * np.stack([rb[:m], rb[:m]], axis=-1)
    # a hit when a resting tennis ball first moves (the real contact frame from the simulation)
    disp = np.linalg.norm(TB - npz["start"][None], axis=2)
    first = np.argmax(disp > 0.005, axis=0)
    ever = (disp > 0.005).any(axis=0)
    hits = 0
    for f in range(1, N):
        t = f / FPS
        if t >= REVEAL_T - 0.05:
            break
        idx = np.where(ever & (first == f))[0]
        if not len(idx):
            continue
        hits += len(idx)
        near = idx[np.linalg.norm(TB[f, idx, :2] - BB[f, None, :2], axis=1) < 0.25]
        k = max(1, len(near), len(idx) // 3)
        y = float(np.mean(TB[f, idx, 1]))
        gain = min(0.9, 0.4 * np.sqrt(k) * (0.7 + 0.6 * t / REVEAL_T))
        audio.place(mix, thock(rng, 0.8 + 0.4 * rng.random()), t, gain, pan=max(-0.6, min(0.6, y / 0.6)))
    t_stop = (STOP_F - 1) / FPS
    audio.place(mix, audio.boom(rng, 0.9, 80.0, 38.0), t_stop + 0.05, 0.35)
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -18), (45, -12), (90, -5), (150, -2), (220, 0), (400, 1), (1200, 3), (4000, 4),
                         (12000, 1), (24000, 0)])
    loud = audio.master(mix, path, ceiling_db=-2.2)
    return loud, hits


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(86), font(84), font(210), font(78), font(46)
Y_Q = 330


def text_c(d, y, s, f, fill=(255, 255, 255), stroke=9):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


def overlay(img, f):
    d = ImageDraw.Draw(img)
    t = (f - 1) / FPS
    if t < REVEAL_T:
        for i, line in enumerate(QUESTION):
            text_c(d, Y_Q + i * 104, line, F_Q)
        n = int(SHOWN[f - 1])
        shown = str(n) if n < 100 else f"{n // 50 * 50}+"        # exact number only at the reveal
        if n >= 100 and n // 50 * 50 >= ANSWER // 50 * 50:
            shown = f"{ANSWER // 50 * 50 - 50}+" if ANSWER // 50 * 50 - 50 >= 100 else shown
        text_c(d, Y_Q + 222, f"HIT: {shown}", F_C, fill=ACC, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(210 * (0.6 + 0.4 * k)) if k < 1 else 210
        fa = F_A if size == 210 else font(size)
        text_c(d, Y_Q - 40 + (210 - size) // 2, f"{ANSWER}", fa, fill=ACC, stroke=12)
        text_c(d, Y_Q + 200, "TENNIS BALLS", F_A2)
        text_c(d, Y_Q + 292, NOTE, F_NOTE, stroke=6)
    return img


def frame(f):
    img = Image.open(os.path.join(SRC, f"f_{f + S - 1:04d}.png")).convert("RGB")
    t = (f - 1) / FPS
    if t > DUR * 2 / 3:
        r = min(1.0, (t - DUR * 2 / 3) / 2.5)
        img = ImageEnhance.Contrast(img).enhance(1.0 + 0.1 * r)
    return img


def encode(wav, mp4):
    vf = ("scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,"
          "format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", wav, "-map", "0:v", "-map", "1:a", "-vf", vf,
           "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-force_key_frames", "expr:eq(n,0)+eq(n,%d)" % (N - 1),
           "-profile:v", "high", "-level", "4.2",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart", mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    first = overlay(frame(1), 1)
    for f in range(1, N + 1):
        img = first if f == 1 else overlay(frame(f), f)
        left = N - f
        if left < LOOP_FRAMES:
            img = Image.blend(img, first, 1.0 - left / LOOP_FRAMES)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main():
    if os.environ.get("BWP_PREVIEW"):
        for f in [int(v) for v in os.environ["BWP_PREVIEW"].split(",")]:
            overlay(frame(f), f).save(os.path.join(SRC, f"preview_{f:04d}.png"))
        return
    out = os.path.join(ROOT, "out")
    wav = os.path.join(out, f"{NAME}_3d.wav")
    mp4 = os.path.join(out, f"{NAME}_3d.mp4")
    t0 = time.time()
    loud, hits = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    meta = dict(
        title="How Many Tennis Balls Does It Take to Stop a Bowling Ball?",
        description=("Comment your number ðŸ‘‡\n"
                     f"A {sim['bowling_kg']} kg bowling ball rolls down a ramp at {sim['max_speed_ms']:.1f} m/s into a "
                     f"lane of {sim['tennis_d_cm']} cm, {sim['tennis_kg'] * 1000:.0f} g tennis balls. The rows get closer "
                     "and closer until they are packed two layers deep.\n"
                     "Why it stops: every tennis ball it hits takes a little of its momentum, and the balls it shoves "
                     "pile up in front of it and rub on the lane. Each tennis ball weighs 125 times less than the "
                     "bowling ball, so it takes a lot of them.\n"
                     "Every ball is a real rigid body in a Blender physics simulation, shown in slow motion. A tennis "
                     "ball counts once it has moved more than 3 cm, and the count stops when the bowling ball stops.\n"
                     "Made by Predixel: I picked the balls, the lane and the packing, the physics decides the rest. "
                     "No footage, samples or stock media. A new How Many? test every day.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "bowling ball", "tennis balls", "momentum", "slow motion", "how many",
              "blender", "3d", "satisfying", "made with code"],
        pinned_comment="How many tennis balls did you guess before the bowling ball stopped? Comment your number ðŸ‘‡ "
                       "A new How Many? test every day.",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of a bowling ball and tennis balls. "
                                          "It is not realistic footage of people, places or events.",
        family="CRUSH",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_tennis_balls=ANSWER, tennis_total=sim["tennis_total"], bowling_kg=sim["bowling_kg"],
                   max_speed_ms=sim["max_speed_ms"], stop_x_m=sim["stop_x_m"], slow_motion=sim["time_scale"],
                   stop_s=round((STOP_F - 1) / FPS, 3), reveal_s=REVEAL_T, first_recorded_frame=S,
                   hit_at_s={s: int(SHOWN[int(s * FPS) - 1]) for s in (3, 6, 10, 15, 20)},
                   hit_sounds=hits, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="HIT: n (rounded down to 50 with + from 100, exact number only at the reveal)", physics_note=NOTE),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
