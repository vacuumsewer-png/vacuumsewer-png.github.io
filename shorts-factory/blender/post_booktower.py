"""Post for the Book Tower 3D Short: overlay (Anton), sound from the real landing frames, encode, metadata.

    py blender/post_booktower.py out/3d_booktower

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/booktower3d.py.
Writes out/booktower_3d.mp4 and out/booktower_3d.json. On screen: one question line and one live book
counter; the measured answer and a one-line physics note appear only in the last ~2.5 s.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from engine import audio  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_booktower")
NAME = "booktower"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY BOOKS", "UNTIL IT FALLS?"]
GOLD = (255, 205, 70)

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
pos = npz["pos"]
released_by = npz["released_by"]
N = pos.shape[0]
DUR = N / FPS
ANSWER = sim["answer"]
COLLAPSE_F = sim["collapse_frame"]
REVEAL_T = round((COLLAPSE_F - 1) / FPS + 0.7, 2)
REL = sim["release_frames"]
OFFSET_CM = sim["offset_m"] * 100
assert ANSWER and REVEAL_T <= DUR - 2.0, (ANSWER, REVEAL_T)
NOTE = "Its balance point passed the bottom book's edge"


# ------------------------------------------------------------------ sound
def thud(rng, gain_mid=1.0):
    n = int(0.22 * audio.SR)
    body = audio.bandpass(rng.standard_normal(n), 140, 2400) * np.exp(-np.arange(n) / audio.SR / 0.035)
    slap = audio.bandpass(rng.standard_normal(n), 1500, 6000) * np.exp(-np.arange(n) / audio.SR / 0.008)
    return body + 0.5 * gain_mid * slap


def build_audio(path):
    rng = np.random.default_rng(30)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=50, seed=13)
    # each book settling on the stack (it is let go 3 mm above the book below)
    for k, rf in enumerate(REL):
        if rf > COLLAPSE_F:
            break
        t = rf / FPS
        g = 0.35 + 0.25 * k / max(1, len(REL) - 1)
        audio.place(mix, thud(rng), t, g)
        audio.place(mix, audio.kick(0.1), t, g * 0.35)
    # the collapse: a creak as it starts to lean, then every book that hits something on the way down
    audio.place(mix, audio.glide(220, 140, 0.9, harm=0.6), (COLLAPSE_F - 18) / FPS, 0.12)
    z = pos[:, :, 2]
    vz = np.diff(z, axis=0) * FPS
    landings = 0
    for f in range(max(1, COLLAPSE_F - 30), vz.shape[0]):
        hit = np.where((vz[f - 1] < -1.2) & (vz[f] > -0.4))[0]
        if not len(hit):
            continue
        landings += len(hit)
        speed = float(np.mean(-vz[f - 1][hit]))
        x = float(np.mean(pos[f + 1, hit, 0]))
        gain = min(0.75, 0.22 * np.sqrt(len(hit)) * min(2.0, speed / 2.5))
        audio.place(mix, thud(rng, 1.4), (f + 1) / FPS, gain, pan=max(-0.7, min(0.7, x / 2.0)))
    mix = mix[:n]
    loud = audio.master(mix, path)
    return loud, landings


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(96), font(84), font(250), font(80), font(46)


def text_c(d, y, s, f, fill=(255, 255, 255), stroke=9):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


def overlay(img, f):
    d = ImageDraw.Draw(img)
    t = (f - 1) / FPS
    if t < REVEAL_T:
        y0 = 480
        for i, line in enumerate(QUESTION):
            text_c(d, y0 + i * 118, line, F_Q)
        text_c(d, y0 + 270, f"BOOKS: {int(released_by[f - 1])}", F_C, fill=GOLD, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(250 * (0.6 + 0.4 * k)) if k < 1 else 250
        fa = F_A if size == 250 else font(size)
        text_c(d, 470 + (250 - size) // 2, f"{ANSWER}", fa, fill=GOLD, stroke=12)
        text_c(d, 760, "BOOKS", F_A2)
        if t >= REVEAL_T + 0.6:
            text_c(d, 880, NOTE, F_NOTE, stroke=6)
    return img


def frame(f):
    return Image.open(os.path.join(SRC, f"f_{f:04d}.png")).convert("RGB")


def encode(wav, mp4):
    vf = ("scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,"
          "format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", wav, "-map", "0:v", "-map", "1:a", "-vf", vf,
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high", "-level", "4.2",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart", mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    first = overlay(frame(1), 1)
    for f in range(1, N + 1):
        img = first if f == 1 else overlay(frame(f), f)
        left = N - f
        if left < LOOP_FRAMES:                       # dissolve back to frame 1 so the loop cut is seamless
            a = 1.0 - left / LOOP_FRAMES
            img = Image.blend(img, first, a)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main():
    out = os.path.join(ROOT, "out")
    wav = os.path.join(out, f"{NAME}_3d.wav")
    mp4 = os.path.join(out, f"{NAME}_3d.mp4")
    t0 = time.time()
    loud, landings = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    meta = dict(
        title="Each Book Sticks Out a Little More… How Many Until It Falls?",
        description=("Comment your number 👇\n"
                     f"Giant {sim['book_m'][0] * 100:.0f} cm books, {sim['book_kg']} kg each, stacked so every book "
                     f"sticks out {OFFSET_CM:.1f} cm further than the one below. The tower leans more with every book.\n"
                     "Every book is a real rigid body in a Blender physics simulation and nothing is scripted to fall: "
                     "the tower comes down when the balance point of the books above passes the edge of the bottom book. "
                     "The count is measured from the simulation, and simple statics predicts the same number.\n"
                     "Made by Predixel: I picked the overhang, the physics decides when it tips. "
                     "No footage, samples or stock media.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "leaning tower", "books", "center of mass", "blender", "3d", "how many",
              "satisfying", "balance", "made with code", "oddly satisfying"],
        pinned_comment="Comment your number 👇 How many books until the leaning tower fell?",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of a stack of books; "
                                          "not realistic footage of people, places or events.",
        family="SCALE",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_books=ANSWER, statics_prediction=sim["statics_prediction"],
                   start_stack=sim["start_stack"], offset_cm=round(OFFSET_CM, 2), book_m=sim["book_m"],
                   release_frames=REL, collapse_frame=COLLAPSE_F, collapse_s=sim["collapse_seconds"],
                   reveal_s=REVEAL_T, landing_sounds=landings, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="BOOKS: n", physics_note=NOTE),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
