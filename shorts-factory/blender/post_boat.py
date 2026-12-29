"""Post for the Rowboat 3D Short: overlay (Anton), sound from the real landing / swamp frames, encode, metadata.

    py blender/post_boat.py out/3d_boat

Reads <dir>/f_0001.png ... and <dir>/sim.json + sim.npz written by blender/boat3d.py.
Writes out/boat_3d.mp4 and out/boat_3d.json. On screen: one question line and one live "IN THE BOAT" counter.
The measured answer (boulders resting in the hull on the first frame the load passes the water displaced at the
gunwale) and a one-line physics note appear only in the last ~2.4 s.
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

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "3d_boat")
NAME = "boat"
FPS, W, H = 30, 1080, 1920
LOOP_FRAMES = 12
FONT = os.path.join(ROOT, "fonts", "Anton-Regular.ttf")
QUESTION = ["HOW MANY ROCKS", "SINK THIS BOAT?"]
ACC = (255, 205, 20)
REVEAL_LAG = 0.3

sim = json.load(open(os.path.join(SRC, "sim.json")))
npz = np.load(os.path.join(SRC, "sim.npz"))
bpos, settled = npz["bpos"], npz["settled"]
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
NOTE = "WATER COMES IN OVER THE GUNWALE"


# ------------------------------------------------------------------ sound
def clunk(rng, bright=1.0):
    """14 cm granite boulder landing on a wooden hull floor or on other boulders"""
    n = int(0.22 * audio.SR)
    t = np.arange(n) / audio.SR
    body = np.sin(2 * np.pi * (150 + 80 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.03)
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((480, 0.5), (1180, 0.35), (2300, 0.2))) * np.exp(-t / 0.05)
    knock = audio.bandpass(rng.standard_normal(n), 500, 4500) * np.exp(-t / 0.012)
    return 0.3 * body + 0.5 * bright * ring + 0.55 * knock


def splash(rng, dur=0.7, gain_hint=1.0):
    """water slap: filtered noise with a fast attack and a slow tail"""
    n = int(dur * audio.SR)
    t = np.arange(n) / audio.SR
    noise = audio.bandpass(rng.standard_normal(n), 300, 3200)
    env = (1 - np.exp(-t / 0.01)) * np.exp(-t / 0.22)
    bubbles = audio.bandpass(rng.standard_normal(n), 900, 2600) * (np.sin(2 * np.pi * 14 * t) > 0.6) * np.exp(-t / 0.4)
    return gain_hint * (0.9 * noise * env + 0.35 * bubbles)


def gurgle(rng, dur):
    """water pouring over the gunwale: rising filtered noise bursts"""
    n = int(dur * audio.SR)
    t = np.arange(n) / audio.SR
    burst = (np.mod(t * 9.0, 1.0) < 0.5).astype(float) * (0.6 + 0.4 * rng.random(n))
    tone = audio.bandpass(burst + 0.2 * rng.standard_normal(n), 200, 1600)
    env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (dur - t) / 0.2)
    return tone * env


def build_audio(path):
    rng = np.random.default_rng(1211)
    n = int(DUR * audio.SR)
    mix = audio.tension_bed(DUR, REVEAL_T, root=44, seed=51, gain=0.22)
    z = bpos[:, :, 2]
    vz = np.diff(z, axis=0) * FPS
    landings = 0
    last = np.full(bpos.shape[1], -99)
    for f in range(1, vz.shape[0]):
        t = (f + 1) / FPS
        if t >= DUR - 0.6 or f + 1 >= CROSS_F + 6:          # after the swamp one splash covers the rest
            break
        inside = (np.abs(bpos[f + 1, :, 0]) < 1.0) & (np.abs(bpos[f + 1, :, 1]) < 0.4)
        hit = np.where((vz[f - 1] < -2.0) & (vz[f] - vz[f - 1] > 1.2) & inside & (f - last > 4))[0]
        if not len(hit):
            continue
        last[hit] = f
        landings += len(hit)
        x = float(np.mean(bpos[f + 1, hit, 0]))
        gain = min(0.8, 0.3 * np.sqrt(len(hit)) * (0.6 + 0.9 * t / REVEAL_T))
        audio.place(mix, clunk(rng, 0.8 + 0.5 * t / REVEAL_T), t, gain, pan=max(-0.5, min(0.5, x / 2.0)))
    # a slap on the water every 1.4 s from 12 s to the reveal, louder as the load climbs, so the bed keeps its beat
    for tt in np.arange(12.0, REVEAL_T - 0.5, 1.4):
        audio.place(mix, splash(rng, 0.5), float(tt), 0.12 + 0.22 * float(tt) / REVEAL_T, pan=float(np.sin(tt)) * 0.3)
    # a slap on the water for each boulder that lands outside the hull, and the water pouring in as the load steps up
    t_swamp = (CROSS_F - 1) / FPS
    t_end = (LAND_F - 1) / FPS
    audio.place(mix, gurgle(rng, 1.6), t_swamp - 0.3, 0.32)
    audio.place(mix, splash(rng, 0.9), t_swamp, 0.55, pan=-0.1)
    audio.place(mix, splash(rng, 0.8), t_end + 0.25, 0.4, pan=0.2)
    audio.place(mix, clunk(rng, 1.2), t_end, 0.4, pan=-0.2)
    mix = mix[:n]
    mix = audio.eq(mix, [(20, -18), (45, -14), (90, -7), (150, -3), (220, -1), (400, 1), (1200, 4), (4000, 5),
                         (12000, 1), (24000, 0)])
    loud = audio.master(mix, path, ceiling_db=-2.2)
    return loud, landings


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
        text_c(d, Y_Q + 225, f"IN THE BOAT: {int(SHOWN[f - 1])}", F_C, fill=ACC, stroke=8)
    else:
        k = min(1.0, (t - REVEAL_T) / 0.2)
        size = int(200 * (0.6 + 0.4 * k)) if k < 1 else 200
        fa = F_A if size == 200 else font(size)
        text_c(d, 25 + (200 - size) // 2, f"{ANSWER}", fa, fill=ACC, stroke=12)
        text_c(d, 250, "ROCKS SWAMP IT", F_A2)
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
           "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-force_key_frames", "expr:eq(n,0)+eq(n,%d)" % (N - 1), "-profile:v", "high", "-level", "4.2",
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
    if os.environ.get("BTP_PREVIEW"):
        for f in [int(v) for v in os.environ["BTP_PREVIEW"].split(",")]:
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
    meta = dict(
        title="How Many 31 kg Boulders Sink a Rowboat?",
        description=("Comment your number 👇\n"
                     f"A {sim['length_m']} m wooden rowboat ({sim['boat_kg']:.0f} kg) sits on a calm lake. "
                     f"{sim['boulder_kg']:.0f} kg granite boulders drop into it, faster and faster.\n"
                     "The boat sinks lower as the load rises. It swamps when the water it pushes aside at the gunwale "
                     f"({sim['displacement_at_swamp_kg']:.0f} kg of water, Archimedes' law) is no longer enough for the "
                     "boulders and the boat together.\n"
                     "Every boulder is a real rigid body in a Blender physics simulation and lands where the physics "
                     "puts it. Only boulders resting inside the hull count. Real rowboats swamp sooner, because waves "
                     "and sloshing water are not modelled.\n"
                     "Made by Predixel: I picked the boat, the rocks and the lake, the physics decides the rest. "
                     "No footage, samples or stock media. A new How Many? test every day.\n"
                     "#simulation #physics #satisfying"),
        tags=["simulation", "physics", "boat", "rowboat", "buoyancy", "boulder", "how many", "blender", "3d",
              "satisfying", "made with code", "engineering"],
        pinned_comment="How many boulders did you guess before the boat swamped? Comment your number 👇 "
                       "A new How Many? test every day.",
        made_for_kids=False,
        synthetic_media_disclosure=False,
        synthetic_media_disclosure_reason="Clearly animated 3D simulation of a rowboat, boulders and a lake. "
                                          "It is not realistic footage of people, places or events.",
        family="SCALE",
        format="3D (Blender 4.5 EEVEE)",
        duration_seconds=round(DUR, 3),
        answer=ANSWER,
        drama=dict(answer_boulders=ANSWER, by_formula=sim["by_formula"], boulder_kg=sim["boulder_kg"],
                   boat_kg=sim["boat_kg"], displacement_at_swamp_kg=sim["displacement_at_swamp_kg"],
                   payload_kg=sim["payload_kg"], draft_at_swamp_mm=sim["draft_at_swamp_mm"],
                   cross_s=sim["cross_seconds"], land_s=sim["land_seconds"], reveal_s=REVEAL_T,
                   in_boat_at_s={s: int(SHOWN[int(s * FPS) - 1]) for s in (5, 10, 15, 20, 21)},
                   landing_sounds=landings, rule=sim["rule"]),
        on_screen=dict(question=" ".join(QUESTION), counter="IN THE BOAT: n", physics_note=NOTE),
        render=dict(blender=timing, post_audio_seconds=round(t1 - t0, 1), post_video_seconds=round(t2 - t1, 1),
                    loudness=loud),
    )
    with open(os.path.join(out, f"{NAME}_3d.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta["drama"]))
    print(mp4)


if __name__ == "__main__":
    main()
