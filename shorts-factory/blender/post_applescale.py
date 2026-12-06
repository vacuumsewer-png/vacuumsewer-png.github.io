"""Post for the Apple Scale 3D Short: overlay (Anton), sound from the real landing frames, encode, metadata.

    py blender/post_applescale.py out/3d_applescale

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/applescale3d.py.
Writes out/applescale_3d.mp4 and out/applescale_3d.json. On screen: one question line and one live
"apples in the pan" counter. The measured answer (apples in the pan on the first frame their torque beats the
ball's) and a one-line physics note appear only in the last ~2.6 s.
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

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_applescale")
NAME = "applescale"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY APPLES", "LIFT A BOWLING BALL?"]
GOLD = (255, 205, 70)
REVEAL_LAG = 0.3                # reveal 0.3 s after the counter freezes on the frame the beam starts to lift

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
apos, ang, in_count = npz["apos"], npz["angle"], npz["in_count"]
N = apos.shape[0]
DUR = N / FPS
ANSWER = sim["answer"]
BY_WEIGHT = math.ceil(sim["ball_kg"] / sim["apple_kg"])
CROSS_F = sim["cross_frame"]
REVEAL_T = round(sim["cross_seconds"] + REVEAL_LAG, 3)
REVEAL_F = int(REVEAL_T * FPS)
assert ANSWER and 2.0 <= DUR - REVEAL_T <= 3.3, (ANSWER, REVEAL_T, DUR)
# counter: settled apples in the pan, never going down, frozen at the answer once the beam starts to lift
SHOWN = np.minimum(np.maximum.accumulate(in_count.astype(int)), ANSWER)
SHOWN[CROSS_F - 1:] = ANSWER
assert int(SHOWN.max()) == ANSWER
NOTE = ["THE TILT SHORTENS THEIR LEVER"]


# ------------------------------------------------------------------ sound
def thud(rng, bright=1.0):
    n = int(0.22 * audio.SR)
    t = np.arange(n) / audio.SR
    body = np.sin(2 * np.pi * (150 + 60 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.04)
    knock = audio.bandpass(rng.standard_normal(n), 500, 4000) * np.exp(-t / 0.012)
    return 0.6 * body + 0.7 * bright * knock


def clunk(rng):
    n = int(0.6 * audio.SR)
    t = np.arange(n) / audio.SR
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((180, 1.0), (412, 0.5), (905, 0.3))) * np.exp(-t / 0.18)
    hit = audio.bandpass(rng.standard_normal(n), 120, 1800) * np.exp(-t / 0.03)
    return 0.6 * ring + 0.8 * hit


def build_audio(path):
    rng = np.random.default_rng(1206)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=45, seed=36)
    # each apple landing: first frame it is counted in the pan (or hits the floor after spilling)
    z = apos[:, :, 2]
    vz = np.diff(z, axis=0) * FPS
    landings = 0
    new_in = np.diff(in_count.astype(int), prepend=0)
    for f in range(1, vz.shape[0]):
        t = (f + 1) / FPS
        if t >= REVEAL_T - 0.2:
            break
        hit = np.where((vz[f - 1] < -2.0) & (vz[f] > -0.5) & (apos[f + 1, :, 0] < 20))[0]
        if not len(hit) and new_in[f + 1] > 0:        # landed on the pile: counted into the pan this frame
            hit = np.where((vz[f - 1] < -1.0) & (apos[f + 1, :, 0] < 20))[0][:max(1, int(new_in[f + 1]))]
        if not len(hit):
            continue
        landings += len(hit)
        x = float(np.mean(apos[f + 1, hit, 0]))
        gain = min(0.7, 0.28 * np.sqrt(len(hit)) * (0.7 + 0.5 * t / REVEAL_T))
        audio.place(mix, thud(rng, 0.8 + 0.6 * t / REVEAL_T), t, gain, pan=max(-0.7, min(0.7, x / 3.0)))
    # the beam leaving its stop, and slamming into the other stop
    lim = sim["limit_rad"]
    moved = int(np.argmax(ang > -lim + 1e-3)) if (ang > -lim + 1e-3).any() else None
    stop = int(np.argmax(ang >= lim - 1e-3)) if (ang >= lim - 1e-3).any() else None
    if moved:
        audio.place(mix, audio.glide(70, 140, max(0.3, ((stop or moved + 30) - moved) / FPS), decay=None, harm=0.5),
                    moved / FPS, 0.12)
    if stop and stop / FPS < DUR - 0.5:
        audio.place(mix, clunk(rng), stop / FPS, 0.75, pan=0.3)
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -15), (60, -14), (120, -9), (150, -6), (200, -2), (300, 0), (1200, 5), (4000, 6), (12000, 1), (24000, 0)])
    loud = audio.master(mix, path)
    return loud, landings, moved, stop


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(96), font(84), font(250), font(80), font(50)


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
        text_c(d, y0 + 270, f"IN THE PAN: {int(SHOWN[f - 1])}", F_C, fill=GOLD, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(250 * (0.6 + 0.4 * k)) if k < 1 else 250
        fa = F_A if size == 250 else font(size)
        text_c(d, 360 + (250 - size) // 2, f"{ANSWER}", fa, fill=GOLD, stroke=12)
        text_c(d, 650, "APPLES LIFT IT", F_A2)
        if t >= REVEAL_T:
            for i, line in enumerate(NOTE):
                text_c(d, 770 + i * 66, line, F_NOTE, stroke=6)
    return img


PUSH = 0.09                      # extra eased push-in on top of the 3D camera move, fastest on frame 1
XSHIFT = 20                      # pans sit ~20 px left of centre while the ball is down, ~20 px right after the swing


def frame(f):
    img = Image.open(os.path.join(SRC, f"f_{f:04d}.png")).convert("RGB")
    t = (f - 1) / FPS
    z = 1.0 + PUSH * (1.0 - math.exp(-t / 1.6))
    if t > 22.0:                                         # ease back to 1.07 by 25 s so both pans stay in frame
        u = min(1.0, (t - 22.0) / 3.0)
        z = z + (1.07 - z) * (3 * u * u - 2 * u ** 3)
    if z > 1.0001:
        cw, ch = W / z, H / z
        x0, y0 = (W - cw) / 2 + max(-(W - cw) / 2, min((W - cw) / 2, XSHIFT * float(ang[f - 1]) / sim["limit_rad"])), (H - ch) * 0.55   # a little below centre (the balance)
        img = img.resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
    if t > DUR * 2 / 3:                                  # contrast builds over the last third
        r = min(1.0, (t - DUR * 2 / 3) / 2.5)
        img = ImageEnhance.Contrast(img).enhance(1.0 + 0.18 * r)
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
        if left < LOOP_FRAMES:                       # dissolve back to frame 1 so the loop cut is seamless
            img = Image.blend(img, first, 1.0 - left / LOOP_FRAMES)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main():
    out = os.path.join(ROOT, "out")
    wav = os.path.join(out, f"{NAME}_3d.wav")
    mp4 = os.path.join(out, f"{NAME}_3d.mp4")
    t0 = time.time()
    loud, landings, moved, stop = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    tc = sim["torque_check"]
    meta = dict(
        title="Apples vs a Bowling Ball: When Does the Scale Tip?",
        description=(f"More or less than {BY_WEIGHT} apples? 👇\n"
                     f"A 16 lb bowling ball ({sim['ball_kg']} kg) sits in one pan of a giant balance. Apples "
                     f"({int(sim['apple_kg'] * 1000)} g each) drop into the other pan, faster and faster.\n"
                     f"By weight alone, {BY_WEIGHT} apples should be enough. But the beam rests tilted toward the ball, "
                     f"so the ball's pan leans out (lever arm {tc['ball_arm_m']} m) and the raised apple pan leans in "
                     f"(average arm {tc['apple_mean_arm_m']} m). It takes more than {BY_WEIGHT}. Watch to the end for the count.\n"
                     "On a rigid beam like this one, what counts is turning force (weight x distance from the pivot), "
                     "not weight alone.\n"
                     "Every apple is a real rigid body in a Blender physics simulation and lands where the physics "
                     "puts it. The beam turns from the measured torque of the apples resting in the pan against the ball.\n"
                     "Made by Predixel: I picked the ball, the apples and how fast they fall, the physics decides "
                     "the rest. No footage, samples or stock media.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "apples", "bowling ball", "balance", "scale", "torque", "blender", "3d",
              "how many", "satisfying", "made with code"],
        pinned_comment=f"More or less than {BY_WEIGHT} apples to tip the bowling ball? Comment your guess 👇",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of apples on a balance. "
                                          "It is not realistic footage of people, places or events.",
        family="SCALE",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_apples=ANSWER, by_weight=BY_WEIGHT, ball_kg=sim["ball_kg"], apple_kg=sim["apple_kg"],
                   cross_s=sim["cross_seconds"], tip_past_level_s=sim["tip_seconds"], reveal_s=REVEAL_T,
                   beam_moves_frame=moved, beam_stop_frame=stop, torque_check=tc,
                   in_pan_at_s={s: int(in_count[int(s * FPS) - 1]) for s in (5, 10, 15, 20, 22, 25)},
                   landing_sounds=landings, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="IN THE PAN: n", physics_note=" ".join(NOTE)),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
