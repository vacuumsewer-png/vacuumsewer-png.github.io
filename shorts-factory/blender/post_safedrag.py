"""Post for the Safe Drag 3D Short: overlay (Anton), sound from the real landing frames, encode, metadata.

    py blender/post_safedrag.py out/3d_safedrag

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/safedrag3d.py.
Writes out/safedrag_3d.mp4 and out/safedrag_3d.json. On screen: one question line and one live "in the tub"
counter. The measured answer (bottles resting in the tub on the first frame their weight beats the safe's static
friction) and a one-line physics note appear only in the last ~2.8 s.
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

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_safedrag")
NAME = "safedrag"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY SODA BOTTLES", "TO DRAG THE SAFE?"]
PINK = (150, 255, 110)
REVEAL_LAG = 0.3

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
bpos, slide, settled = npz["bpos"], npz["slide"], npz["settled"]
N = bpos.shape[0]
DUR = N / FPS
ANSWER = sim["answer"]
CROSS_F = sim["cross_frame"]
LAND_F = sim["land_frame"]
REVEAL_T = round(sim["cross_seconds"] + REVEAL_LAG, 3)
assert ANSWER and 2.0 <= DUR - REVEAL_T <= 3.3, (ANSWER, REVEAL_T, DUR)
assert N - (CROSS_F - 1) <= 3 * FPS, ("counter shows the answer too early", CROSS_F, N)
SHOWN = np.minimum(np.maximum.accumulate(settled.astype(int)), ANSWER)
SHOWN[CROSS_F - 1:] = ANSWER
assert int(SHOWN.max()) == ANSWER
NOTE = ["FRICTION HOLDS 0.6 x ITS WEIGHT"]
TX = 0.45 + 0.14


# ------------------------------------------------------------------ sound
def thunk(rng, bright=1.0):
    """hollow plastic bottle landing"""
    n = int(0.16 * audio.SR)
    t = np.arange(n) / audio.SR
    body = np.sin(2 * np.pi * (210 + 90 * np.exp(-t / 0.015)) * t) * np.exp(-t / 0.025)   # short tail: hits stay distinct
    knock = audio.bandpass(rng.standard_normal(n), 700, 5000) * np.exp(-t / 0.01)
    return 0.55 * body + 0.42 * bright * knock


def clank(rng):
    n = int(0.7 * audio.SR)
    t = np.arange(n) / audio.SR
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((240, 1.0), (590, 0.55), (1310, 0.35))) * np.exp(-t / 0.2)
    hit = audio.bandpass(rng.standard_normal(n), 150, 2500) * np.exp(-t / 0.03)
    return 0.6 * ring + 0.8 * hit


def scrape(rng, dur):
    n = int(dur * audio.SR)
    t = np.arange(n) / audio.SR
    grit = audio.bandpass(rng.standard_normal(n), 300, 3000)
    rough = 0.6 + 0.4 * np.sin(2 * np.pi * 23 * t) * np.sin(2 * np.pi * 7 * t)
    env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (dur - t) / 0.08)
    return grit * rough * env


def build_audio(path):
    rng = np.random.default_rng(1207)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=43, seed=41, gain=0.3)   # low bed so each landing reads as a hit
    z = bpos[:, :, 2]
    vz = np.diff(z, axis=0) * FPS
    landings = 0
    for f in range(1, vz.shape[0]):
        t = (f + 1) / FPS
        if t >= DUR - 0.6:
            break
        hit = np.where((vz[f - 1] < -2.0) & (vz[f] > -0.5) & (bpos[f + 1, :, 0] < 20))[0]
        if not len(hit):                                  # landed on the pile: sharp slowdown of a falling bottle
            hit = np.where((vz[f - 1] < -2.5) & (vz[f] - vz[f - 1] > 1.5) & (bpos[f + 1, :, 0] < 20)
                           & (np.hypot(bpos[f + 1, :, 0] - TX, bpos[f + 1, :, 1]) < 0.6))[0]
        if not len(hit):
            continue
        landings += len(hit)
        x = float(np.mean(bpos[f + 1, hit, 0]))
        gain = min(0.7, 0.3 * np.sqrt(len(hit)) * (0.7 + 0.5 * t / REVEAL_T))
        audio.place(mix, thunk(rng, 0.8 + 0.6 * t / REVEAL_T), t, gain, pan=max(-0.6, min(0.6, (x - TX) / 2.0)))
    t_go = (CROSS_F - 1) / FPS
    t_land = (LAND_F - 1) / FPS
    t_stop = (sim["safe_stop_frame"] - 1) / FPS if sim.get("safe_stop_frame") else t_land
    audio.place(mix, scrape(rng, max(0.2, t_stop - t_go)), t_go, 0.45, pan=-0.3)   # until the safe stops
    audio.place(mix, audio.glide(60, 120, max(0.3, t_land - t_go), decay=None, harm=0.5), t_go, 0.12)
    if t_land < DUR - 0.5:
        audio.place(mix, clank(rng), t_land, 0.8, pan=0.3)
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -15), (60, -14), (120, -9), (150, -6), (200, -2), (300, 0), (1200, 5), (4000, 6), (12000, 1), (24000, 0)])
    loud = audio.master(mix, path, ceiling_db=-2.1)       # softer clicks keep true peak under -1 dBTP after AAC
    return loud, landings


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(92), font(80), font(200), font(80), font(50)
Y_Q = int(os.environ.get("SDP_YQ", "70"))


def text_c(d, y, s, f, fill=(255, 255, 255), stroke=9):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


def overlay(img, f):
    d = ImageDraw.Draw(img)
    t = (f - 1) / FPS
    if t < REVEAL_T:
        for i, line in enumerate(QUESTION):
            text_c(d, Y_Q + i * 112, line, F_Q)
        text_c(d, Y_Q + 225, f"IN THE TUB: {int(SHOWN[f - 1])}", F_C, fill=PINK, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(200 * (0.6 + 0.4 * k)) if k < 1 else 200
        fa = F_A if size == 200 else font(size)
        text_c(d, 25 + (200 - size) // 2, f"{ANSWER}", fa, fill=PINK, stroke=12)
        text_c(d, 250, "BOTTLES MOVE IT", F_A2)
        text_c(d, 345, NOTE[0], F_NOTE, stroke=6)
    return img


PUSH = 0.0


def frame(f):
    img = Image.open(os.path.join(SRC, f"f_{f:04d}.png")).convert("RGB")
    t = (f - 1) / FPS
    z = 1.0 + PUSH * (1.0 - math.exp(-t / 1.6))
    if z > 1.0001:
        cw, ch = W / z, H / z
        x0, y0 = (W - cw) * 0.0, (H - ch) * 0.25        # keep the safe in frame and clear of the counter
        img = img.resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
    if t > DUR * 2 / 3:
        r = min(1.0, (t - DUR * 2 / 3) / 2.5)
        img = ImageEnhance.Contrast(img).enhance(1.0 + 0.15 * r)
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
    if os.environ.get("SDP_PREVIEW"):
        for f in [int(v) for v in os.environ["SDP_PREVIEW"].split(",")]:
            overlay(frame(f), f).save(os.path.join(SRC, f"preview_{f:04d}.png"))
        return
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
    fk = sim["friction_kg"]
    meta = dict(
        title="How Many Soda Bottles to Drag a 200 kg Safe?",
        description=("More or less than 100 bottles? 👇\n"
                     f"A {int(sim['safe_kg'])} kg steel safe stands on a concrete dock. A rope runs from the safe over a "
                     f"pulley to a {int(sim['tub_kg'])} kg steel tub hanging off the edge. 2-liter soda bottles "
                     f"({sim['bottle_kg']} kg each, soda plus bottle) drop into the tub, faster and faster.\n"
                     f"The safe will not budge until the hanging weight beats static friction: {sim['mu_s']} x its "
                     f"weight, so {fk:.0f} kg of pull. Steel on concrete was measured at 0.57 to 0.70 "
                     "(Rabbat and Russell, ASCE 1985), so we used 0.6. Once it slides, friction drops and it speeds up.\n"
                     "Every bottle is a real rigid body in a Blender physics simulation and lands where the physics puts "
                     "it. Only bottles resting in the tub count toward the pull. The jolt of a bottle landing is not counted, "
                     "only the weight at rest. When the tub hits the floor the rope goes slack and the safe coasts "
                     "to a stop on friction alone.\n"
                     "Made by Predixel: I picked the safe, the bottles and how fast they fall, the physics decides "
                     "the rest. No footage, samples or stock media.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "friction", "safe", "soda bottles", "pulley", "how many", "blender", "3d",
              "satisfying", "made with code", "static friction"],
        pinned_comment="More or less than 100 soda bottles to drag the safe? Comment your guess 👇",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of bottles, a tub and a safe. "
                                          "It is not realistic footage of people, places or events.",
        family="SCALE",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_bottles=ANSWER, by_formula=sim["by_formula"], safe_kg=sim["safe_kg"], mu_s=sim["mu_s"],
                   mu_k=sim["mu_k"], tub_kg=sim["tub_kg"], bottle_kg=sim["bottle_kg"], friction_kg=fk,
                   cross_s=sim["cross_seconds"], land_s=sim["land_seconds"], reveal_s=REVEAL_T,
                   in_tub_at_s={s: int(settled[int(s * FPS) - 1]) for s in (5, 10, 15, 20, 22, 23)},
                   landing_sounds=landings, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="IN THE TUB: n", physics_note=NOTE[0]),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
