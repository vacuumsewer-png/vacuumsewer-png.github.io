"""Post for the Basketballs vs Fridge 3D Short: trim, overlay (Anton), sound from the real hit frames, encode, metadata.

    py blender/post_fridge.py out/3d_fridge

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/fridge3d.py. Every recorded frame was
rendered. This script picks the first frame so the clip is 24-26 s and the reveal lands in the last 2-3 s.
Writes out/fridge_3d.mp4 and out/fridge_3d.json. On screen: one question line and one live "BALLS" counter.
The measured answer and a one-line physics note appear only in the last ~2.4 s.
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

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_fridge")
NAME = "fridge"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY BASKETBALLS", "TO TIP OVER A FRIDGE?"]
ACC = (90, 240, 220)
REVEAL_LAG = 0.25

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
BP_ALL, LEFT_ALL, TILT_ALL, FPOS_ALL = npz["bpos"], npz["left"], npz["tilt"], npz["fpos"]
LIP = npz["lip"]
# count every ball that has ever crossed the chute lip (balls that bounce back behind the lip still count)
_crossed = np.maximum.accumulate((BP_ALL[:, :, 0] > LIP[0]), axis=0)
LEFT_ALL = _crossed.sum(axis=1).astype(np.int32)
ANSWER = int(LEFT_ALL[sim["tip_frame"] - 1])
TIP_ALL = sim["tip_frame"]
REC = LEFT_ALL.shape[0]
assert ANSWER and TIP_ALL, sim
target_n = min(REC, int(os.environ.get("FRP_N", "730")))
S = REC - target_n + 1
N = REC - S + 1
DUR = N / FPS
TIP_F = TIP_ALL - S + 1
REVEAL_T = round((TIP_F - 1) / FPS + REVEAL_LAG, 3)
assert 24.0 <= DUR <= 26.0, (DUR, REC)
assert 2.0 <= DUR - REVEAL_T <= 3.0, (REVEAL_T, DUR)
BP, LEFT, TILT = BP_ALL[S - 1:], LEFT_ALL[S - 1:], TILT_ALL[S - 1:]
_mv = np.linalg.norm(BP[1] - BP[0], axis=1) * FPS
assert ((_mv > 1.0) & (BP[0][:, 0] > -2.5)).sum() >= 3, "fewer than 3 balls moving near the fridge on frame 1"
SHOWN = np.minimum(np.maximum.accumulate(LEFT.astype(int)), ANSWER)
SHOWN[TIP_F - 1:] = ANSWER
NOTE = ["HIGH HITS TIP IT, ITS WEIGHT PULLS IT BACK", "UNTIL IT LEANS PAST 20 DEGREES"]


# ------------------------------------------------------------------ sound
def knock(rng, bright=1.0):
    """rubber basketball on a steel fridge side: low hollow boom with a short ring"""
    n = int(0.16 * audio.SR)
    t = np.arange(n) / audio.SR
    body = np.sin(2 * np.pi * 120 * t) * np.exp(-t / 0.05)
    ring = np.sin(2 * np.pi * 1310 * t) * np.exp(-t / 0.03) + 0.6 * np.sin(2 * np.pi * 2170 * t) * np.exp(-t / 0.02)
    slap = audio.bandpass(rng.standard_normal(n), 700, 4500) * np.exp(-t / 0.005)
    return 0.6 * body + 0.22 * bright * ring + 0.5 * slap


def rattle(rng, dur):
    n = int(dur * audio.SR)
    return audio.bandpass(rng.standard_normal(n), 300, 2500)


def build_audio(path):
    rng = np.random.default_rng(1712)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=41, seed=83, gain=0.2)
    # chute rattle follows the real flow (balls leaving the lip per second)
    rate = np.clip(np.diff(LEFT.astype(float), prepend=LEFT[0]) * FPS, 0, None)
    rate = np.convolve(rate, np.ones(9) / 9, mode="same")
    rr = rattle(rng, DUR)
    env = np.interp(np.arange(len(rr)) / audio.SR, np.arange(N) / FPS, np.clip(rate / 40.0, 0, 1)) ** 0.8
    m = min(len(rr), len(mix))
    duck = np.where(np.arange(len(rr)) / audio.SR > 18.0, 0.7, 1.0)    # -3 dB from 18 s so the late knocks read
    mix[:m] += 0.18 * np.stack([rr[:m] * env[:m] * duck[:m]] * 2, axis=-1)
    # a knock on every real hit: a ball next to the fridge's left face whose x motion turns from toward to away
    face_x = FPOS_ALL[S - 1:, 0] - 0.325
    vx = np.diff(BP_ALL[:, :, 0], axis=0, prepend=BP_ALL[:1, :, 0])[S - 1:]
    hits = 0
    hz = []
    for f in range(2, N):
        t = f / FPS
        if t >= REVEAL_T - 0.05:
            break
        near = np.abs(BP[f, :, 0] - (face_x[f] - 0.121)) < 0.12
        near &= (BP[f, :, 2] > 0.3) & (np.abs(BP[f, :, 1]) < 0.45)
        k = int((near & (vx[f - 1] > 0.02) & (vx[f] < 0.005)).sum())
        if not k:
            continue
        hits += k
        hz.extend(BP[f, near & (vx[f - 1] > 0.02) & (vx[f] < 0.005), 2].tolist())
        gain = min(1.0 if t > 2 * REVEAL_T / 3 else 0.85, 0.32 * np.sqrt(k) * (0.7 + 0.8 * t / REVEAL_T))
        audio.place(mix, knock(rng, 0.8 + 0.4 * rng.random()), t, gain, pan=rng.uniform(-0.25, 0.25))
    t_tip = (TIP_F - 1) / FPS
    land = TIP_F - 1 + int(np.argmax(np.degrees(TILT[TIP_F - 1:]) > 80)) if (np.degrees(TILT[TIP_F - 1:]) > 80).any() \
        else TIP_F + 20
    audio.place(mix, audio.boom(rng, 1.0, 90.0, 34.0), land / FPS, 0.6)
    audio.place(mix, rattle(rng, 0.35) * np.exp(-np.arange(int(0.35 * audio.SR)) / audio.SR / 0.08), land / FPS, 0.5)
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -18), (45, -10), (90, -4), (150, -1), (220, 0), (400, 1), (1200, 3), (4000, 3),
                         (12000, 0), (24000, 0)])
    loud = audio.master(mix, path, ceiling_db=-2.2)
    global HIT_Z
    HIT_Z = (round(float(np.percentile(hz, 10)), 1), round(float(np.percentile(hz, 90)), 1))
    return loud, hits, round(t_tip, 3), round(land / FPS, 3)


# ------------------------------------------------------------------ overlay
def font(size):
    return ImageFont.truetype(FONT, size)


F_Q, F_C, F_A, F_A2, F_NOTE = font(84), font(84), font(210), font(78), font(48)
Y_Q = 300


def text_c(d, y, s, f, fill=(255, 255, 255), stroke=9):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))


def overlay(img, f):
    d = ImageDraw.Draw(img)
    t = (f - 1) / FPS
    if t < REVEAL_T:
        for i, line in enumerate(QUESTION):
            text_c(d, Y_Q + i * 106, line, F_Q)
        n = int(SHOWN[f - 1])
        shown = str(n) if n < 100 else f"{n // 50 * 50}+"        # exact number only at the reveal
        if n >= 100 and n // 50 * 50 >= ANSWER // 50 * 50:
            shown = f"{ANSWER // 50 * 50 - 50}+" if ANSWER // 50 * 50 - 50 >= 100 else shown
        text_c(d, Y_Q + 226, f"BALLS: {shown}", F_C, fill=ACC, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(210 * (0.6 + 0.4 * k)) if k < 1 else 210
        fa = F_A if size == 210 else font(size)
        text_c(d, Y_Q - 40 + (210 - size) // 2, f"{ANSWER}", fa, fill=ACC, stroke=12)
        text_c(d, Y_Q + 200, "BASKETBALLS", F_A2)
        for i, line in enumerate(NOTE):
            text_c(d, Y_Q + 296 + i * 62, line, F_NOTE, stroke=6)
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
    raw1 = frame(1)
    first = overlay(raw1.copy(), 1)
    for f in range(1, N + 1):
        left = N - f
        if f == 1:
            img = first
        elif left < LOOP_FRAMES:
            # blend the picture only, and switch the text to the opening text 6 frames before the cut (no text ghosting)
            img = Image.blend(frame(f), raw1, 1.0 - left / LOOP_FRAMES)
            img = overlay(img, f) if left >= 6 else overlay(img, 1)
        else:
            img = overlay(frame(f), f)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main():
    if os.environ.get("FRP_PREVIEW"):
        for f in [int(v) for v in os.environ["FRP_PREVIEW"].split(",")]:
            overlay(frame(f), f).save(os.path.join(SRC, f"preview_{f:04d}.png"))
        return
    out = os.path.join(ROOT, "out")
    wav = os.path.join(out, f"{NAME}_3d.wav")
    mp4 = os.path.join(out, f"{NAME}_3d.mp4")
    t0 = time.time()
    loud, hits, t_tip, t_land = build_audio(wav)
    t1 = time.time()
    encode(wav, mp4)
    os.remove(wav)
    t2 = time.time()
    timing = open(os.path.join(SRC, "timing.txt")).read().strip()
    kg = sim["fridge_kg"]
    d, w, h = sim["fridge_m"]
    meta = dict(
        title="This Fridge Is Getting Pelted With Basketballs. When Does It Fall?",
        description=("Comment your number \U0001F447\n"
                     f"An empty {kg:.0f} kg fridge ({h:.2f} m tall, {d:.2f} m deep) stands at the end of a steel chute. "
                     f"A hopper above it lets {sim['ball_kg'] * 1000:.0f} g basketballs roll down in surges, and the "
                     "later surges are bigger.\n"
                     "Why it tips: the balls that reach it hit high up (most between "
                     f"{HIT_Z[0]:.1f} and {HIT_Z[1]:.1f} m), and each hit turns "
                     "the fridge about its far bottom edge while its own weight pulls it back. Past "
                     f"{sim['tip_deg']:.0f} degrees its center of mass is over that edge and gravity pulls it the rest "
                     "of the way. (The fridge is modeled as a uniform box.)\n"
                     "How it was made: each basketball is its own rigid body in Blender's physics engine. The number "
                     "counts every ball that had left the chute when the fridge passed that point of no return, "
                     "including the ones that missed.\n"
                     "My part: the fridge, the chute and the timing of the surges. The physics decides the rest. "
                     "Built by Predixel from scratch, with no footage, samples or stock media.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "basketball", "fridge", "torque", "tipping point", "how many", "blender", "3d",
              "satisfying", "made with code"],
        pinned_comment="More or less than 250 basketballs to knock this fridge over? \U0001F447 Exact guess = ✅",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of basketballs and a fridge. It is not "
                                          "realistic footage of people, places or events.",
        family="SCALE",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_basketballs=ANSWER, balls_total=sim["balls_total"], fridge_kg=kg, tip_deg=sim["tip_deg"],
                   max_tilt_before_tip_deg=sim["max_tilt_before_tip_deg"], max_slide_m=sim["max_slide_m"],
                   gate=sim["gate"], tip_s=t_tip, land_s=t_land, reveal_s=REVEAL_T, first_recorded_frame=S,
                   balls_at_s={s: int(SHOWN[int(s * FPS) - 1]) for s in (3, 6, 10, 15, 20)},
                   hit_sounds=hits, answer_rule_note="every ball that crossed the chute lip at any frame up to the tip frame", raw_balls_past_lip_at_tip=sim["answer"], hit_height_m_p10_p90_top=HIT_Z, rule=sim["rule"].replace("centre", "center")),
        on_screen=dict(question=" ".join(QUESTION),
                       counter="BALLS: n (rounded down to 50 with + from 100, exact number only at the reveal)",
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
