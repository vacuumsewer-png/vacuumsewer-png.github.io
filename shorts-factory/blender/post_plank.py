"""Post for the Plank Snap 3D Short: overlay (Anton), sound from the real landing / snap frames, encode, metadata.

    py blender/post_plank.py out/3d_plank

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/plank3d.py.
Writes out/plank_3d.mp4 and out/plank_3d.json. On screen: one question line and one live "in the crate" counter.
The measured answer (kettlebells resting in the crate on the first frame the plank's bending moment passes its
strength) and a one-line physics note appear only in the last ~2.4 s.
"""
import json
import math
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

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_plank")
NAME = "plank"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY KETTLEBELLS", "TO SNAP THE PLANK?"]
ACC = (255, 205, 20)
REVEAL_LAG = 0.3

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
bpos, settled, bend, crate_z = npz["bpos"], npz["settled"], npz["bend"], npz["crate_z"]
N = bpos.shape[0]
DUR = N / FPS
ANSWER = sim["answer"]
CROSS_F = sim["cross_frame"]
LAND_F = sim["land_frame"]
REVEAL_T = round(sim["cross_seconds"] + REVEAL_LAG, 3)
assert ANSWER and 2.0 <= DUR - REVEAL_T <= 3.0, (ANSWER, REVEAL_T, DUR)
assert 24.0 <= DUR <= 32.0, DUR
assert ANSWER == sim["by_formula"], (ANSWER, sim["by_formula"])
SHOWN = np.minimum(np.maximum.accumulate(settled.astype(int)), ANSWER)
SHOWN[CROSS_F - 1:] = ANSWER
assert int(SHOWN.max()) == ANSWER
NOTE = "BENDING STRESS PEAKS AT THE MIDDLE"


# ------------------------------------------------------------------ sound
def clunk(rng, bright=1.0):
    """16 kg of cast iron landing on wood / on other kettlebells"""
    n = int(0.25 * audio.SR)
    t = np.arange(n) / audio.SR
    body = np.sin(2 * np.pi * (130 + 90 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.03)
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((610, 0.6), (1470, 0.45), (2830, 0.25))) * np.exp(-t / 0.04)
    knock = audio.bandpass(rng.standard_normal(n), 600, 5000) * np.exp(-t / 0.012)
    return 0.28 * body + 0.6 * bright * ring + 0.6 * knock


def creak(rng, dur, pitch):
    """wood creak: stick-slip pulses through a narrow resonance"""
    n = int(dur * audio.SR)
    t = np.arange(n) / audio.SR
    rate = pitch * (1 + 0.25 * np.sin(2 * np.pi * 3 * t))
    ph = np.cumsum(rate) / audio.SR
    pulses = (np.mod(ph, 1.0) < 0.08).astype(float) * (0.6 + 0.4 * rng.random(n))
    tone = audio.bandpass(pulses + 0.05 * rng.standard_normal(n), 250, 1400)
    env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (dur - t) / 0.1)
    return tone * env


def snap(rng):
    n = int(0.9 * audio.SR)
    t = np.arange(n) / audio.SR
    crack = rng.standard_normal(n) * np.exp(-t / 0.018)
    splinter = audio.bandpass(rng.standard_normal(n), 1200, 7000) * np.exp(-t / 0.12) * (rng.random(n) < 0.3)
    low = np.sin(2 * np.pi * (70 + 60 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.2)
    return 0.9 * crack + 0.35 * splinter + 0.8 * low


def build_audio(path):
    rng = np.random.default_rng(1208)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=40, seed=48, gain=0.24)
    z = bpos[:, :, 2]
    vz = np.diff(z, axis=0) * FPS
    landings = 0
    last = np.full(bpos.shape[1], -99)
    for f in range(1, vz.shape[0]):
        t = (f + 1) / FPS
        if t >= DUR - 0.6 or f + 1 >= CROSS_F + 6:          # after the snap one crash sound covers the pile
            break
        near = (np.abs(bpos[f + 1, :, 0]) < 1.2) & (np.abs(bpos[f + 1, :, 1]) < 1.2)
        hit = np.where((vz[f - 1] < -2.0) & (vz[f] - vz[f - 1] > 1.5) & near & (f - last > 4))[0]
        if not len(hit):
            continue
        last[hit] = f
        landings += len(hit)
        x = float(np.mean(bpos[f + 1, hit, 0]))
        gain = min(0.85, 0.3 * np.sqrt(len(hit)) * (0.6 + 0.9 * t / REVEAL_T))
        audio.place(mix, clunk(rng, 0.8 + 0.5 * t / REVEAL_T), t, gain, pan=max(-0.5, min(0.5, x / 2.0)))
    # a creak each time the resting load (and so the bend) steps up, louder and higher as the plank nears its limit
    steps = np.where(np.diff(SHOWN) > 0)[0] + 1
    creaks = 0
    for f in steps:
        if f >= CROSS_F - 1:
            break
        frac = SHOWN[f] / ANSWER
        audio.place(mix, creak(rng, 0.18 + 0.12 * frac, 18 + 40 * frac), (f + 6) / FPS, 0.07 + 0.13 * frac ** 2, pan=-0.1)
        creaks += 1
    t_snap = (CROSS_F - 1) / FPS
    t_land = (LAND_F - 1) / FPS
    audio.place(mix, snap(rng), t_snap, 0.6)
    audio.place(mix, audio.boom(rng, 1.0, 110.0, 45.0), t_land, 0.4)
    audio.place(mix, clunk(rng, 1.3), t_land + 0.02, 0.6, pan=-0.2)
    audio.place(mix, clunk(rng, 1.3), t_land + 0.07, 0.5, pan=0.25)
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -18), (45, -14), (90, -7), (150, -3), (220, -1), (400, 1), (1200, 5), (4000, 6), (12000, 1), (24000, 0)])
    loud = audio.master(mix, path, ceiling_db=-2.2)
    return loud, landings, creaks


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(92), font(80), font(200), font(80), font(50)
Y_Q = 70


def text_c(d, y, s, f, fill=(255, 255, 255), stroke=9):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


def overlay(img, f):
    d = ImageDraw.Draw(img)
    t = (f - 1) / FPS
    if t < REVEAL_T:
        for i, line in enumerate(QUESTION):
            text_c(d, Y_Q + i * 112, line, F_Q)
        text_c(d, Y_Q + 225, f"IN THE CRATE: {int(SHOWN[f - 1])}", F_C, fill=ACC, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(200 * (0.6 + 0.4 * k)) if k < 1 else 200
        fa = F_A if size == 200 else font(size)
        text_c(d, 25 + (200 - size) // 2, f"{ANSWER}", fa, fill=ACC, stroke=12)
        text_c(d, 250, "KETTLEBELLS SNAP IT", F_A2)
        text_c(d, 345, NOTE, F_NOTE, stroke=6)
    return img


def frame(f):
    img = Image.open(os.path.join(SRC, f"f_{f:04d}.png")).convert("RGB")
    t = (f - 1) / FPS
    if t > DUR * 2 / 3:
        r = min(1.0, (t - DUR * 2 / 3) / 2.5)
        img = ImageEnhance.Contrast(img).enhance(1.0 + 0.12 * r)
    return img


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
        if left < LOOP_FRAMES:
            img = Image.blend(img, first, 1.0 - left / LOOP_FRAMES)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main():
    if os.environ.get("PKP_PREVIEW"):
        for f in [int(v) for v in os.environ["PKP_PREVIEW"].split(",")]:
            overlay(frame(f), f).save(os.path.join(SRC, f"preview_{f:04d}.png"))
        return
    out = os.path.join(ROOT, "out")
    wav = os.path.join(out, f"{NAME}_3d.wav")
    mp4 = os.path.join(out, f"{NAME}_3d.mp4")
    t0 = time.time()
    loud, landings, creaks = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    bk = sim["break_load_kg"]
    meta = dict(
        title="Wood Plank vs 16 kg Kettlebells: How Many Until It Snaps?",
        description=("Comment your number 👇\n"
                     f"Two spruce scaffold boards (225 x 38 mm) span {sim['span_m']} m between two concrete piers. "
                     f"A {int(sim['crate_kg'])} kg crate sits on a block in the middle and {int(sim['kettlebell_kg'])} kg "
                     "kettlebells drop into it, faster and faster.\n"
                     "The plank bends by the textbook beam formula and snaps when the bending stress in the middle "
                     f"passes {int(sim['strength_MPa'])} MPa, a typical average test strength for spruce "
                     f"(stiffness {int(sim['E_GPa'])} GPa). It sagged {sim['bend_at_break_mm'] / 10:.0f} cm before it went.\n"
                     "Every kettlebell is a real rigid body in a Blender physics simulation and lands where the physics "
                     "puts it. Only kettlebells resting in the crate count toward the load. The jolt of a landing is not "
                     "counted, only the weight at rest, so a real plank would break noticeably sooner.\n"
                     "Made by Predixel: I picked the plank, the crate and the kettlebells, the physics decides the rest. "
                     "No footage, samples or stock media. A new How Many? test every day.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "kettlebell", "wood", "plank", "beam bending", "how many", "blender", "3d",
              "satisfying", "made with code", "engineering"],
        pinned_comment="How many kettlebells did you guess before it snapped? Comment your number 👇 "
                       "A new How Many? test every day.",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of a plank, a crate and kettlebells. "
                                          "It is not realistic footage of people, places or events.",
        family="SCALE",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_kettlebells=ANSWER, by_formula=sim["by_formula"], break_load_kg=bk,
                   kettlebell_kg=sim["kettlebell_kg"], crate_kg=sim["crate_kg"], span_m=sim["span_m"],
                   strength_MPa=sim["strength_MPa"], E_GPa=sim["E_GPa"], bend_at_break_mm=sim["bend_at_break_mm"],
                   cross_s=sim["cross_seconds"], land_s=sim["land_seconds"], reveal_s=REVEAL_T,
                   in_crate_at_s={s: int(SHOWN[int(s * FPS) - 1]) for s in (5, 10, 15, 20, 21)},
                   landing_sounds=landings, creaks=creaks, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="IN THE CRATE: n", physics_note=NOTE),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
