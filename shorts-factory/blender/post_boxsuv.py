"""Post for the BOX SUV 3D Short: overlay (Anton), sound from the real crush / release / tyre frames, encode, metadata.

    py blender/post_boxsuv.py out/3d_boxsuv

Reads <dir>/f_0001.png ..., <dir>/frames.json and <dir>/sim.json written by blender/boxsuv3d.py.
Writes out/boxsuv_3d.mp4 and out/boxsuv_3d.json. On screen: one question line and one live counter (the load on the
most loaded box against its 284 kg limit, or CRUSHED). The answer and a one-line physics note appear only at the end.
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
sys.path.insert(0, HERE)
from engine import audio  # noqa: E402
import boxsuv_sim as S  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_boxsuv")
NAME = "boxsuv"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["CAN CARDBOARD BOXES", "HOLD UP AN SUV?"]
ACC = (255, 205, 20)
RED = (255, 70, 50)
NOTE = ["THE HEAVY ENGINE END", "CRUSHES ITS BOXES FIRST"]

sim = json.load(open(os.path.join(SRC, "sim.json")))
FR = json.load(open(os.path.join(SRC, "frames.json")))
N = len(FR)
DUR = N / FPS
ANSWER = sim["answer"]
REVEAL_F = sim["reveal_frame"]
REVEAL_T = (REVEAL_F - 1) / FPS
LIMIT_KG = sim["bct_kg"]
assert 24.0 <= DUR <= 32.0, DUR
assert 2.0 <= DUR - REVEAL_T <= 3.0, (DUR, REVEAL_T)
assert FR[-1]["n"] == ANSWER and not any(FR[-1]["failed"]), "the last try must hold"
assert all(not any(fr["failed"]) for fr in FR if fr["n"] == ANSWER)


def any_failed(fr):
    return any(fr["failed"])


def worst_kg(fr):
    return max(fr["load"]) / S.G if fr["load"] else 0.0


# ------------------------------------------------------------------ events from the simulation
EV_FAIL, EV_TYRE, EV_REL, EV_CUT = [], [], [], []
for f in range(1, N):
    a, b = FR[f - 1], FR[f]
    if a["seg"] != b["seg"]:
        EV_CUT.append(f)
        continue
    nf = sum(b["failed"]) - sum(a["failed"])
    if nf > 0:
        EV_FAIL.append((f, nf, b["xs"][[i for i in range(len(b["xs"])) if b["failed"][i] and not a["failed"][i]][0]]))
    if b["released"] and not a["released"]:
        EV_REL.append(f)
    ua = min(a["zc"] - a["th"] * (x - S.CG_X) for x in (S.AX, -S.AX))
    ub = min(b["zc"] - b["th"] * (x - S.CG_X) for x in (S.AX, -S.AX))
    if ua > S.TYRE_DROP >= ub:
        EV_TYRE.append(f)


# ------------------------------------------------------------------ sound
def crunch(rng, size=1.0):
    """corrugated board folding: a dry crack, then crackling paper"""
    n = int(0.7 * audio.SR)
    t = np.arange(n) / audio.SR
    crack = audio.bandpass(rng.standard_normal(n), 300, 4000) * np.exp(-t / 0.02)
    crackle = audio.bandpass(rng.standard_normal(n) * (rng.random(n) < 0.08), 900, 7000) * np.exp(-t / 0.25)
    thud = np.sin(2 * np.pi * (85 + 50 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.09)
    return size * (0.45 * crack + 0.7 * crackle + 0.5 * thud)


def creak(rng, dur, pitch):
    n = int(dur * audio.SR)
    t = np.arange(n) / audio.SR
    ph = np.cumsum(pitch * (1 + 0.2 * np.sin(2 * np.pi * 4 * t))) / audio.SR
    pulses = (np.mod(ph, 1.0) < 0.1).astype(float) * (0.6 + 0.4 * rng.random(n))
    tone = audio.bandpass(pulses + 0.05 * rng.standard_normal(n), 400, 2600)
    return tone * np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.08)


def clank(rng):
    n = int(0.5 * audio.SR)
    t = np.arange(n) / audio.SR
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((880, 0.6), (2310, 0.4), (3970, 0.2))) * np.exp(-t / 0.08)
    return 0.6 * ring + 0.5 * audio.bandpass(rng.standard_normal(n), 1500, 8000) * np.exp(-t / 0.01)


def build_audio(path):
    rng = np.random.default_rng(2312)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=41, seed=23, gain=0.24)
    for f, k, x in EV_FAIL:
        t = f / FPS
        audio.place(mix, crunch(rng, 0.8 + 0.15 * min(k, 3)), t, 0.4, pan=max(-0.5, min(0.5, x / 3)))
    for f in EV_TYRE:
        audio.place(mix, audio.boom(rng, 0.8, 100.0, 40.0), f / FPS, 0.45)
    for f in EV_REL:
        audio.place(mix, clank(rng), f / FPS, 0.3, pan=0.1)
    for f in EV_CUT:
        audio.place(mix, audio.tick(1400.0, 0.05), f / FPS, 0.25)
    creaks = 0
    last = -99
    for f in range(N):
        fr = FR[f]
        if any_failed(fr) or (f + 1) >= REVEAL_F:
            continue
        frac = worst_kg(fr) / LIMIT_KG
        gap = int(18 - 12 * frac)
        if fr["n"] == ANSWER and frac > 0.5:
            gap = 14                                     # the holding try: a strained creak every ~0.5 s
        if frac > 0.2 and f - last >= gap:
            audio.place(mix, creak(rng, 0.15 + 0.1 * frac, 25 + 45 * frac), f / FPS, 0.2 + 0.45 * frac ** 2, pan=-0.15)
            last = f
            creaks += 1
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -18), (45, -14), (90, -7), (150, -3), (220, -1), (400, 1), (1200, 5), (4000, 6),
                         (12000, 1), (24000, 0)])
    loud = audio.master(mix, path, ceiling_db=-3.5)
    return loud, creaks


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(96), font(78), font(220), font(84), font(56)
Y_Q = 330


def text_c(d, y, s, f, fill=(255, 255, 255), stroke=9):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


def overlay(img, f):
    d = ImageDraw.Draw(img)
    fr = FR[f - 1]
    if f < REVEAL_F:
        for i, line in enumerate(QUESTION):
            text_c(d, Y_Q + i * 116, line, F_Q)
        if any_failed(fr):
            text_c(d, Y_Q + 250, "CRUSHED!", F_C, fill=RED, stroke=8)
        else:
            kg = int(round(worst_kg(fr)))
            text_c(d, Y_Q + 250, f"WORST BOX: {kg} / {int(LIMIT_KG)} KG", F_C, fill=ACC, stroke=8)
    else:
        k = min(1.0, (f - REVEAL_F) / 6.0)
        size = int(220 * (0.6 + 0.4 * k))
        text_c(d, Y_Q - 60 + (220 - size) // 2, f"{ANSWER}", font(size), fill=ACC, stroke=12)
        text_c(d, Y_Q + 190, "BOXES HOLD IT", F_A2)
        for i, line in enumerate(NOTE):
            text_c(d, Y_Q + 300 + i * 70, line, F_NOTE, stroke=6)
    return img


def frame(f):
    img = Image.open(os.path.join(SRC, f"f_{f:04d}.png")).convert("RGB")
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
    if os.environ.get("BXP_PREVIEW"):
        for f in [int(v) for v in os.environ["BXP_PREVIEW"].split(",")]:
            overlay(frame(f), f).save(os.path.join(SRC, f"preview_{f:04d}.png"))
        return
    out = os.path.join(ROOT, "out")
    wav = os.path.join(out, f"{NAME}_3d.wav")
    mp4 = os.path.join(out, f"{NAME}_3d.mp4")
    t0 = time.time()
    loud, creaks = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    tries = sim["tries"]
    fails = sim["fails"]
    meta = dict(
        title="Can Cardboard Boxes Hold Up a 2,400 kg SUV?",
        description=("Comment your number 👇\n"
                     "A crane lowers a 2,400 kg SUV onto 45 cm cardboard moving boxes, two more boxes every try, "
                     f"the same slow crane every time ({int(S.V_HOOK * 100)} cm/s). Once the boxes carry 85% of the weight "
                     "the hook lets go.\n"
                     f"Each box can take about {int(LIMIT_KG)} kg from the top (McKee box-strength formula: "
                     "5.6 kN/m single-wall board, 4 mm thick). Divide the weight by that and you get 9 boxes. "
                     f"It took {ANSWER}. The SUV is heavier at the engine end, so from 4 boxes up the front pair always went first, "
                     f"and the little jolt when the hook let go finished off {tries[-2]}.\n"
                     "The SUV is a rigid body on spring models of the boxes, straps and tyres, simulated step by step. "
                     "Real boxes vary a lot (damp cardboard can lose half its strength).\n"
                     "Made by Predixel: I picked the SUV, the boxes and the crane rule, the physics decides the rest. "
                     "No footage, samples or stock media. A new test every day.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "cardboard", "box", "suv", "car", "crush", "how many", "blender", "3d",
              "satisfying", "engineering", "made with code"],
        pinned_comment="Did you guess more or less than 10 boxes? Comment your number 👇 A new test every day.",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of an SUV and cardboard boxes. "
                                          "It is not realistic footage of people, places or events.",
        family="TRIES",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_boxes=ANSWER, tries=tries, naive_boxes=sim["naive"], box_limit_kg=LIMIT_KG,
                   box_limit_n=sim["bct_n"], suv_kg=sim["suv_kg"], cg_ahead_m=sim["cg_ahead_m"],
                   fails=fails, hold_peak_kg=sim["hold_peak_kg"], reveal_s=round(REVEAL_T, 3),
                   crush_events=len(EV_FAIL), tyre_hits=len(EV_TYRE), releases=len(EV_REL), creaks=creaks,
                   rule="smallest even number of boxes (2 per row) where no box's spring force passes the McKee "
                        "box strength during the same crane lowering and hook release"),
        on_screen=dict(question=" ".join(QUESTION), counter="WORST BOX: kg / 284 KG, or CRUSHED!",
                       physics_note=" ".join(NOTE)),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
