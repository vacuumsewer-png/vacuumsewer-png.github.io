"""Post for the Pumpkin Vise 3D Short: overlay (Anton), sound from the real crack/landing frames, encode, metadata.

    py blender/post_pumpkinvise.py out/3d_pumpkinvise

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/pumpkinvise3d.py.
Writes out/pumpkinvise_3d.mp4 and out/pumpkinvise_3d.json. On screen: one question line and one live jaw-gap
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

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_pumpkinvise")
NAME = "pumpkinvise"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY PIECES", "GET SQUEEZED OUT?"]
GOLD = (255, 205, 70)
REVEAL_T = 23.8                 # last piece crosses the line at frame 706 (23.5 s); render is 780 frames
NOTE = "Squeezed flesh has only one way to go: out"

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
pos = npz["pos"]
gaps = npz["gaps"]
N = pos.shape[0]
DUR = N / FPS
ANSWER = sim["answer"]
REVEAL_F = int(REVEAL_T * FPS)
assert ANSWER and REVEAL_T <= DUR - 2.0 and REVEAL_T > sim["close_seconds"], (ANSWER, REVEAL_T)
assert sim["out_by_frame"][REVEAL_F - 1] == ANSWER, "count still changing after the reveal"


# ------------------------------------------------------------------ sound
def crack(rng, bright=1.0):
    n = int(0.18 * audio.SR)
    e = np.exp(-np.arange(n) / audio.SR / 0.02)
    body = audio.bandpass(rng.standard_normal(n), 180, 2200) * e
    snap = audio.bandpass(rng.standard_normal(n), 2000, 7000) * np.exp(-np.arange(n) / audio.SR / 0.006)
    return body + 0.55 * bright * snap


def squelch(rng):
    n = int(0.3 * audio.SR)
    return audio.bandpass(rng.standard_normal(n), 90, 900) * np.exp(-np.arange(n) / audio.SR / 0.06)


def build_audio(path):
    rng = np.random.default_rng(1201)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=48, seed=21)
    # jaws grinding shut: a low glide that rises as they speed up
    audio.place(mix, audio.glide(55, 95, sim["close_seconds"], decay=None, harm=0.4), 0.0, 0.05)
    # each piece breaking loose: first frame it moves > 8 cm relative to the pumpkin's centre of pieces
    # (plain displacement fires for every piece at once when the jaws first shove the whole pumpkin)
    org = npz["origin"]
    com = pos[:, :-1].mean(axis=1, keepdims=True)
    rel = np.linalg.norm((pos - com) - (org[None] - org[:-1].mean(axis=0)), axis=2) > 0.08
    first = np.array([int(np.argmax(rel[:, i])) + 1 if rel[:, i].any() else 0 for i in range(pos.shape[1])])
    cracks = 0
    for f in sorted(set(first[first > 0].tolist())):
        k = int((first == f).sum())
        t = (f - 1) / FPS
        if t >= REVEAL_T - 0.3:
            continue
        cracks += k
        g = min(0.7, 0.18 * np.sqrt(k) * (0.6 + 0.6 * t / REVEAL_T))
        audio.place(mix, crack(rng, 1.0 + 0.5 * t / REVEAL_T), t, g, pan=float(rng.uniform(-0.4, 0.4)))
    # pieces landing on the floor (falling fast, then stopped)
    z = pos[:, :, 2]
    vz = np.diff(z, axis=0) * FPS
    landings = 0
    for f in range(1, vz.shape[0]):
        if f / FPS >= REVEAL_T - 0.3:
            break
        hit = np.where((vz[f - 1] < -1.0) & (vz[f] > -0.3))[0]
        if not len(hit):
            continue
        landings += len(hit)
        x = float(np.mean(pos[f + 1, hit, 0]))
        gain = min(0.6, 0.2 * np.sqrt(len(hit)))
        audio.place(mix, squelch(rng), (f + 1) / FPS, gain, pan=max(-0.7, min(0.7, x / 2.0)))
    mix = mix[:n]
    # phone-speaker balance: less sub-bass, more crack/snap presence
    mix = audio.eq(mix, [(20, -9), (60, -6), (120, -2), (300, 0), (1200, 3), (4000, 4), (12000, 1), (24000, 0)])
    loud = audio.master(mix, path)
    return loud, cracks, landings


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
        y0 = 400
        for i, line in enumerate(QUESTION):
            text_c(d, y0 + i * 118, line, F_Q)
        text_c(d, y0 + 270, f"GAP: {int(round(gaps[f - 1] * 100))} CM", F_C, fill=GOLD, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(250 * (0.6 + 0.4 * k)) if k < 1 else 250
        fa = F_A if size == 250 else font(size)
        text_c(d, 390 + (250 - size) // 2, f"{ANSWER}", fa, fill=GOLD, stroke=12)
        text_c(d, 680, "PIECES OUT", F_A2)
        if t >= REVEAL_T + 0.6:
            text_c(d, 800, NOTE, F_NOTE, stroke=6)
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
    loud, cracks, landings = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    meta = dict(
        title="A Giant Vise Squeezes One Pumpkin… How Many Pieces Escape?",
        description=("Comment your number 👇\n"
                     f"A 2 m pumpkin, cut into {sim['pieces'] - 1} natural-looking cracks plus its stem, goes into a "
                     f"giant bench vise. The jaws close from {int(sim['gap_start_m'] * 100)} cm to "
                     f"{int(sim['gap_end_m'] * 100)} cm, faster and faster.\n"
                     "Every piece is a real rigid body in a Blender physics simulation and nothing is scripted: "
                     "a piece counts as squeezed out when it ends up outside the spot where the pumpkin stood. "
                     "The number is measured from the simulation.\n"
                     "Made by Predixel: I picked the pumpkin and how fast the vise closes, the physics decides "
                     "where every piece goes. No footage, samples or stock media.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "pumpkin", "vise", "crush", "blender", "3d", "how many", "satisfying",
              "rigid body", "made with code", "oddly satisfying"],
        pinned_comment="Comment your number 👇 How many pumpkin pieces got squeezed out of the vise?",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of a pumpkin in a vise; "
                                          "not realistic footage of people, places or events.",
        family="CRUSH",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_pieces_out=ANSWER, pieces_total=sim["pieces"], gap_start_m=sim["gap_start_m"],
                   gap_end_m=sim["gap_end_m"], close_s=sim["close_seconds"], reveal_s=REVEAL_T,
                   out_at_s={s: sim["out_by_frame"][int(s * FPS) - 1] for s in (5, 10, 15, 20, 22)},
                   crack_sounds=cracks, landing_sounds=landings, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="GAP: n CM", physics_note=NOTE),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
