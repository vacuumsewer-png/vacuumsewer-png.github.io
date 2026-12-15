"""HAIR HANG (SCALE family): how many single human hairs to hold up a full vending machine?

A full soda vending machine hangs under a steel beam in a brick workshop. A chain hoist holds it, and single human
hairs are tied one by one between the beam and a lifting plate on the machine's roof. Every few seconds the hoist
pays out its chain as a test: the machine drops onto the hairs, they pull tight and turn red, the machine sways and
creaks, and the hoist yanks it back. When the hairs together can carry the machine (the reveal), the hook lets go
and the machine stays hanging on hair alone.

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * one healthy human hair breaks at about 100 g of load (about 1 N). Popular and lab figures agree on roughly
    50 to 100 g for a typical 50 to 100 micrometre hair (breaking stress about 175 to 275 MPa, UC San Diego), so
    100 g is the generous end;
  * a full soda vending machine: 900 lb = 408.2 kg (full machines are usually quoted at 600 to 1,000 lb);
  * ANSWER = ceil(408,233 g / 100 g) = ceil(4,082.33) = 4,083 hairs.
Ideal case: every hair is equally strong and shares the load evenly, and the knots hold. The bundle on screen is
thinned out (1:1 up to 40 hairs, then log-scaled) while the counter shows every hair. The seed only changes
cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
HAIR_G = 100.0
LB_KG = 0.45359237
MACHINE_LB = 900.0
MACHINE_KG = MACHINE_LB * LB_KG
EXACT = MACHINE_KG * 1000.0 / HAIR_G
ANSWER = int(math.ceil(EXACT))
assert (ANSWER - 1) * HAIR_G < MACHINE_KG * 1000.0 <= ANSWER * HAIR_G

T_REVEAL = 22.6
T_TOTAL = 24.04

# ---------------------------------------------------------------------- layout (screen px)
HX = 480.0
BEAM_TOP, BEAM_BOT = 612.0, 668.0
PIVOT = (HX, BEAM_BOT)
HITCH = (HX, 900.0)                 # lifting plate eye on the roof (machine local origin)
EYE = (HX + 128.0, 906.0)           # chain eye on the roof, right
HOIST = (HX + 200.0, 770.0)         # bottom of the chain hoist block under the beam
FLOOR_Y = 1575.0
M_SLOTS = 360
ONE_TO_ONE = 40
DIPS = (2.2, 5.0, 7.3, 9.4, 11.3, 13.0, 14.6, 16.1, 17.5, 18.8, 20.0, 21.1)
HAIR_COLS = [hex_rgb(c) for c in ("#1B1410", "#3A2416", "#5A3720", "#7A4A26", "#A0652F", "#C99A5B", "#2A1C14")]


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (M_SLOTS - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def dip_shape(u):
    """Machine drop (0..1, can overshoot negative) u seconds after the hoist pays out."""
    if u <= 0 or u >= 1.3:
        return 0.0
    if u < 0.12:
        return ease_out(u / 0.12, 2)
    if u < 0.50:
        return 1.0 + 0.06 * math.sin((u - 0.12) * 60.0) * math.exp(-(u - 0.12) / 0.15)
    if u < 0.62:
        return lerp(1.0, -0.22, ease_in_out((u - 0.50) / 0.12))
    return -0.22 * math.exp(-(u - 0.62) / 0.18) * math.cos((u - 0.62) * 22.0)


# ---------------------------------------------------------------------- pre-rendered art
BLUE = hex_rgb("#2464E0")
BLUE_D = hex_rgb("#123A8C")
BLUE_L = hex_rgb("#6FA4FF")


def vgrad(ctx, x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def make_machine():
    """Vending machine, local origin at the roof lifting eye. Surface origin offset (260, 60)."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 560, 720)
    ctx = cairo.Context(surf)
    ctx.translate(260, 60)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    L, R, T, B = -195.0, 160.0, 20.0, 620.0
    dx, dy = 66.0, -36.0
    # side face
    ctx.move_to(R, T)
    ctx.line_to(R + dx, T + dy)
    ctx.line_to(R + dx, B + dy)
    ctx.line_to(R, B)
    ctx.close_path()
    ctx.set_source(vgrad(ctx, R, 0, R + dx, 0, ((0, mix(BLUE_D, BLUE, 0.35)), (1, mix(BLUE_D, INK, 0.25)))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(5)
    ctx.stroke()
    for j in range(7):                                     # vents on the side
        y = T + 70 + j * 16
        ctx.move_to(R + 14, y - 3)
        ctx.line_to(R + dx - 14, y - 3 - 0.55 * (dx - 28))
    ctx.set_source_rgba(0, 0, 0, 0.35)
    ctx.set_line_width(5)
    ctx.stroke()
    # top face
    ctx.move_to(L, T)
    ctx.line_to(L + dx, T + dy)
    ctx.line_to(R + dx, T + dy)
    ctx.line_to(R, T)
    ctx.close_path()
    ctx.set_source(vgrad(ctx, 0, T + dy, 0, T, ((0, mix(BLUE_L, BLUE, 0.3)), (1, BLUE))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(5)
    ctx.stroke()
    # lifting plate (hairs) and chain eye
    for (x, y, r) in ((0.0, 0.0, 15.0), (EYE[0] - HITCH[0], EYE[1] - HITCH[1], 12.0)):
        rounded_rect(ctx, x - 40, y + 4, 80, 14, 5)
        ctx.set_source(vgrad(ctx, 0, y + 4, 0, y + 18, ((0, (0.78, 0.80, 0.84)), (1, (0.40, 0.42, 0.47)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.arc(x, y, r, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(10)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.80, 0.82, 0.86)
        ctx.set_line_width(5)
        ctx.stroke()
    # front face
    rounded_rect(ctx, L, T, R - L, B - T, 16)
    ctx.set_source(vgrad(ctx, L, 0, R, 0, ((0, mix(BLUE, BLUE_L, 0.35)), (0.25, BLUE), (1, mix(BLUE, BLUE_D, 0.5)))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(6)
    ctx.stroke()
    # lit header band
    rounded_rect(ctx, L + 16, T + 16, R - L - 32, 74, 12)
    ctx.set_source(vgrad(ctx, L, 0, R, 0, ((0, hex_rgb("#FF3D8B")), (0.55, hex_rgb("#FF8A3D")),
                                           (1, hex_rgb("#FFD23D")))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(4)
    ctx.stroke()
    ctx.set_source_rgba(1, 1, 1, 0.55)
    for j in range(3):                                     # wave graphics instead of a brand name
        y = T + 40 + j * 16
        ctx.move_to(L + 36, y)
        for i in range(1, 21):
            x = L + 36 + i * (R - L - 72) / 20
            ctx.line_to(x, y + 5 * math.sin(i * 0.9 + j))
        ctx.set_line_width(4 - j)
        ctx.stroke()
    # window with products
    wx0, wx1, wy0, wy1 = L + 18, R - 106, T + 108, T + 480
    rounded_rect(ctx, wx0, wy0, wx1 - wx0, wy1 - wy0, 8)
    ctx.set_source(vgrad(ctx, 0, wy0, 0, wy1, ((0, hex_rgb("#BFE9FF")), (1, hex_rgb("#5FA2D8")))))
    ctx.fill()
    prod = [hex_rgb(c) for c in ("#E63946", "#7ED957", "#FF9F1C", "#9B5DE5", "#00BBF9", "#FEE440")]
    for r in range(6):
        y1 = wy0 + 12 + (r + 1) * 59
        for c in range(4):
            x = wx0 + 14 + c * 56
            col = prod[(r * 2 + c) % 6]
            hgt = 42 if r % 2 == 0 else 46
            wid = 34 if r % 2 == 0 else 26
            rounded_rect(ctx, x, y1 - hgt - 6, wid, hgt, 6 if r % 2 == 0 else 9)
            ctx.set_source(vgrad(ctx, x, 0, x + wid, 0, ((0, mix(col, (1, 1, 1), 0.35)), (0.4, col),
                                                          (1, mix(col, INK, 0.45)))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(2.5)
            ctx.stroke()
            ctx.set_source_rgba(1, 1, 1, 0.8)
            ctx.rectangle(x + 4, y1 - hgt + 2, 4, hgt - 14)
            ctx.fill()
        ctx.move_to(wx0 + 4, y1 - 2)                       # shelf with spiral coils
        ctx.line_to(wx1 - 4, y1 - 2)
        ctx.set_source_rgba(0.15, 0.20, 0.30, 0.8)
        ctx.set_line_width(5)
        ctx.stroke()
        for c in range(4):
            x = wx0 + 14 + c * 56
            for q in range(4):
                ctx.save()
                ctx.translate(x + 4 + q * 9, y1 - 8)
                ctx.scale(5, 4)
                ctx.arc(0, 0, 1, 0, TAU)
                ctx.restore()
            ctx.set_source_rgba(0.75, 0.78, 0.82, 0.8)
            ctx.set_line_width(1.6)
            ctx.stroke()
    ctx.save()                                             # glass glare
    rounded_rect(ctx, wx0, wy0, wx1 - wx0, wy1 - wy0, 8)
    ctx.clip()
    ctx.move_to(wx0 + 20, wy1)
    ctx.line_to(wx0 + 120, wy0)
    ctx.line_to(wx0 + 170, wy0)
    ctx.line_to(wx0 + 70, wy1)
    ctx.close_path()
    ctx.set_source_rgba(1, 1, 1, 0.22)
    ctx.fill()
    ctx.restore()
    rounded_rect(ctx, wx0, wy0, wx1 - wx0, wy1 - wy0, 8)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(5)
    ctx.stroke()
    # control panel
    px0, px1 = R - 92, R - 16
    rounded_rect(ctx, px0, wy0, px1 - px0, 300, 8)
    ctx.set_source(vgrad(ctx, px0, 0, px1, 0, ((0, (0.86, 0.88, 0.92)), (1, (0.55, 0.58, 0.64)))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(4)
    ctx.stroke()
    rounded_rect(ctx, px0 + 8, wy0 + 12, px1 - px0 - 16, 30, 4)
    ctx.set_source_rgb(0.05, 0.18, 0.10)
    ctx.fill()
    ctx.set_source_rgba(0.35, 1.0, 0.55, 0.85)
    for i in range(4):
        ctx.rectangle(px0 + 14 + i * 13, wy0 + 20, 8, 14)
    ctx.fill()
    for r in range(4):
        for c in range(3):
            x = px0 + 14 + c * 20
            y = wy0 + 60 + r * 22
            rounded_rect(ctx, x, y, 15, 15, 3)
            ctx.set_source(vgrad(ctx, 0, y, 0, y + 15, ((0, (0.98, 0.98, 1.0)), (1, (0.62, 0.66, 0.74)))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(1.8)
            ctx.stroke()
    for y, hh in ((wy0 + 162, 34), (wy0 + 214, 14)):       # coin and bill slots
        rounded_rect(ctx, px0 + 16, y, px1 - px0 - 32, hh, 5)
        ctx.set_source(vgrad(ctx, 0, y, 0, y + hh, ((0, (0.9, 0.92, 0.96)), (1, (0.45, 0.48, 0.54)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.move_to(px0 + 26, y + hh / 2)
        ctx.line_to(px1 - 26, y + hh / 2)
        ctx.set_line_width(3)
        ctx.stroke()
    # pickup door
    rounded_rect(ctx, L + 30, B - 88, 220, 58, 10)
    ctx.set_source(vgrad(ctx, 0, B - 88, 0, B - 30, ((0, (0.10, 0.12, 0.18)), (1, (0.25, 0.28, 0.36)))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(4)
    ctx.stroke()
    ctx.move_to(L + 46, B - 70)
    ctx.line_to(L + 234, B - 70)
    ctx.set_source_rgba(1, 1, 1, 0.3)
    ctx.set_line_width(4)
    ctx.stroke()
    # rim light on the front left edge, feet
    ctx.move_to(L + 6, T + 24)
    ctx.line_to(L + 6, B - 24)
    ctx.set_source_rgba(1, 1, 1, 0.35)
    ctx.set_line_width(5)
    ctx.stroke()
    for x in (L + 18, R - 58):
        rounded_rect(ctx, x, B - 2, 40, 16, 4)
        ctx.set_source_rgb(0.12, 0.13, 0.16)
        ctx.fill()
    surf.flush()
    return surf


def make_room():
    """Brick wall, the steel beam and the concrete floor (static)."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    rng = np.random.default_rng(5)
    ctx.set_source(vgrad(ctx, 0, 0, 0, FLOOR_Y, ((0, hex_rgb("#9C4E3A")), (0.45, hex_rgb("#D98A62")),
                                                   (1, hex_rgb("#E9A77C")))))
    ctx.rectangle(0, 0, W, FLOOR_Y)
    ctx.fill()
    bh, bw = 46.0, 132.0
    r = 0
    y = FLOOR_Y
    while y > -bh:
        off = (bw / 2) * (r % 2)
        x = -bw + off
        while x < W + bw:
            c = rng.uniform(-0.06, 0.06)
            ctx.rectangle(x + 3, y - bh + 3, bw - 6, bh - 6)
            ctx.set_source_rgba(0.55 + c, 0.24 + c * 0.6, 0.16, 0.16 + 0.10 * rng.random())
            ctx.fill()
            ctx.move_to(x + 4, y - bh + 5)
            ctx.line_to(x + bw - 6, y - bh + 5)
            ctx.set_source_rgba(1, 0.9, 0.8, 0.10)
            ctx.set_line_width(2)
            ctx.stroke()
            x += bw
        ctx.move_to(0, y)
        ctx.line_to(W, y)
        ctx.set_source_rgba(0.95, 0.85, 0.75, 0.22)
        ctx.set_line_width(4)
        ctx.stroke()
        y -= bh
        r += 1
    # floor: polished concrete with perspective seams
    ctx.set_source(vgrad(ctx, 0, FLOOR_Y, 0, H, ((0, hex_rgb("#8E8A88")), (1, hex_rgb("#3E3C3E")))))
    ctx.rectangle(0, FLOOR_Y, W, H - FLOOR_Y)
    ctx.fill()
    ctx.set_source_rgba(0, 0, 0, 0.18)
    ctx.set_line_width(2)
    for i in range(-8, 9):
        ctx.move_to(HX + i * 120, FLOOR_Y)
        ctx.line_to(HX + i * 420, H)
    ctx.stroke()
    for j, yy in enumerate((1640, 1730, 1860)):
        ctx.move_to(0, yy)
        ctx.line_to(W, yy)
    ctx.stroke()
    ctx.set_source(vgrad(ctx, 0, FLOOR_Y - 10, 0, FLOOR_Y + 30, ((0, (0, 0, 0, 0.0)), (0.3, (0, 0, 0, 0.35)),
                                                                  (1, (0, 0, 0, 0.0)))))
    ctx.rectangle(0, FLOOR_Y - 10, W, 40)
    ctx.fill()
    # hazard landing pad under the machine
    pts = [(HX - 300, 1615), (HX + 300, 1615), (HX + 380, 1720), (HX - 380, 1720)]
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    path = ctx.copy_path()
    ctx.save()
    ctx.clip()
    ctx.set_source_rgb(*hex_rgb("#FFC41F"))
    ctx.paint()
    ctx.set_source_rgb(0.08, 0.08, 0.09)
    for i in range(-14, 14):
        x = HX + i * 60
        ctx.move_to(x, 1615)
        ctx.line_to(x + 30, 1615)
        ctx.line_to(x + 30 - 70, 1720)
        ctx.line_to(x - 70, 1720)
        ctx.close_path()
    ctx.fill()
    ctx.restore()
    ctx.append_path(path)
    ctx.set_source_rgba(0.05, 0.05, 0.05, 0.8)
    ctx.set_line_width(4)
    ctx.stroke()
    # steel I-beam across the room
    ctx.set_source(vgrad(ctx, 0, BEAM_TOP, 0, BEAM_BOT, ((0, (0.55, 0.58, 0.64)), (0.12, (0.80, 0.83, 0.88)),
                                                         (0.22, (0.36, 0.39, 0.45)), (0.78, (0.30, 0.33, 0.38)),
                                                         (0.86, (0.68, 0.71, 0.77)), (1, (0.25, 0.27, 0.31)))))
    ctx.rectangle(-10, BEAM_TOP, W + 20, BEAM_BOT - BEAM_TOP)
    ctx.fill()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(4)
    for yy in (BEAM_TOP, BEAM_TOP + 12, BEAM_BOT - 9, BEAM_BOT):
        ctx.move_to(-10, yy)
        ctx.line_to(W + 10, yy)
    ctx.stroke()
    for x in range(30, W, 90):                             # rivets
        for yy in (BEAM_TOP + 6, BEAM_BOT - 4):
            ctx.arc(x, yy, 3.5, 0, TAU)
            ctx.set_source_rgb(0.85, 0.87, 0.9)
            ctx.fill()
    ctx.set_source(vgrad(ctx, 0, BEAM_BOT, 0, BEAM_BOT + 40, ((0, (0, 0, 0, 0.35)), (1, (0, 0, 0, 0.0)))))
    ctx.rectangle(0, BEAM_BOT, W, 40)
    ctx.fill()
    # chain hoist block under the beam
    hx, hy = HOIST
    ctx.move_to(hx, BEAM_BOT)
    ctx.line_to(hx, hy - 80)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(12)
    ctx.stroke()
    rounded_rect(ctx, hx - 46, hy - 84, 92, 84, 16)
    ctx.set_source(vgrad(ctx, hx - 46, 0, hx + 46, 0, ((0, hex_rgb("#FFD44A")), (0.5, hex_rgb("#F2A81D")),
                                                        (1, hex_rgb("#B87510")))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(5)
    ctx.stroke()
    ctx.arc(hx, hy - 42, 22, 0, TAU)
    ctx.set_source_rgba(0, 0, 0, 0.25)
    ctx.fill()
    surf.flush()
    return surf


# ---------------------------------------------------------------------- scene
class Scene(ScaleScene):
    QUESTION = ("HOW MANY HAIRS TO HOLD THIS UP?",)
    UNIT = ("HAIR", "HAIRS")
    WHY = "ONE HAIR SNAPS AT ABOUT 100 G"
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.44, 0.06)
    HX = HX
    ROOT = 47
    EQ = ((50, -12.0), (120, -6.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.5), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(7)
        slots = []
        for i in range(M_SLOTS):
            u = ((i * 0.6180339887 + 0.13) % 1.0) * 2.0 - 1.0
            u = math.copysign(abs(u) ** 0.8, u)
            slots.append(dict(xb=HX + 150 * u + rng.uniform(-4, 4), xo=34 * u + rng.uniform(-4, 4),
                              col=HAIR_COLS[int(rng.integers(len(HAIR_COLS)))], ph=TAU * rng.random(),
                              w=rng.uniform(1.3, 2.4), bow=rng.uniform(-1, 1)))
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = drawn(c)
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.02 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.snaps = []                                     # (dip time, slot indices) that snap with a ping
        for j, t0 in enumerate(DIPS):
            nv = min(120, sum(1 for sl in slots if sl["ta"] < t0 - 0.3))
            m = min(nv, 2 if j < 3 else 3)
            self.snaps.append((t0, sorted({(j * 7 + q * 13 + 3) % nv for q in range(m)}) if nv else []))
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            hair_breaking_load_g=HAIR_G, machine_lb=MACHINE_LB, machine_kg=round(MACHINE_KG, 3),
            exact_hairs=round(EXACT, 3), capacity_one_fewer_kg=round((ANSWER - 1) * HAIR_G / 1000, 1),
            capacity_answer_kg=round(ANSWER * HAIR_G / 1000, 1),
            capacity_before_reveal_pct=round(100 * pre[-1] * HAIR_G / (MACHINE_KG * 1000), 1),
            hairs_drawn_max=M_SLOTS, test_dips_s=list(DIPS), hook_released_s=T_REVEAL,
            note="answer = ceil(machine mass / breaking load of one hair); the hook lets go when the hairs together "
                 "can carry the machine; the bundle on screen is thinned out (1:1 up to 40, then log-scaled), the "
                 "counter is exact")

    # ------------------------------------------------------------ state
    def kick(self, t):
        age, e = self.since_event(t)
        if e <= 0 or t >= self.T_REV:
            return 0.0
        return math.exp(-age / 0.09)

    def dip(self, t):
        k = 0.0
        for i, t0 in enumerate(DIPS):
            if t0 - 0.01 < t < t0 + 1.3:
                k += (0.35 + 0.65 * i / (len(DIPS) - 1)) * dip_shape(t - t0)
        return k

    def slack(self, t):
        """Chain slack 0..1 (paid out during a test dip, gone after the release)."""
        return 0.0                                          # the chain always carries the load

    def pose(self, t):
        """(dy px, sway rad, tension 0..1) of the hanging machine."""
        d = t - self.T_REV
        k = self.progress(t)
        amp = 0.010 + 0.022 * k ** 1.5
        sway = amp * math.sin(TAU * t / 2.3 + 0.9)
        for i, t0 in enumerate(DIPS):
            u = t - t0
            if 0 < u < 3.0:
                sway += (0.010 + 0.022 * i / len(DIPS)) * math.sin(TAU * u / 1.15) * math.exp(-u / 0.9)
        dv = self.dip(t)
        dy = (25.0 + 38.0 * k) * dv + 1.5 * self.kick(t) * (0.5 + k)
        ten = clamp(0.25 + 0.75 * clamp(dv * 2.0))
        if d >= 0:
            dy = 30.0 * (1.0 - math.exp(-d / 0.05) * math.cos(d * 26.0)) * (1 - 0.35 * ramp(d, 0.2, 0.6)) + 4.0
            sway = amp * math.sin(TAU * t / 2.3 + 0.9) + 0.028 * math.sin(TAU * d / 1.0) * math.exp(-d / 0.8)
            ten = 1.0
        return dy, sway, ten

    def xf(self, p, dy, sway):
        """Machine-local screen point (hanging position) -> screen, after the drop and the sway about the beam."""
        x, y = p[0] - PIVOT[0], p[1] + dy - PIVOT[1]
        c, s = math.cos(sway), math.sin(sway)
        return PIVOT[0] + c * x - s * y, PIVOT[1] + s * x + c * y

    # ------------------------------------------------------------ frame
    def episode_resources(self, res):
        res["room"] = make_room()
        res["machine"] = make_machine()

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        dy, sway, ten = self.pose(t)
        dv = self.dip(t)
        zoom = 1.0 + 0.12 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.05 * k ** 1.5
        shake = 0.4 + 2.0 * k ** 2 + 5.0 * max(0.0, dv) * (0.3 + k) + (10.0 * math.exp(-d / 0.2) if d > 0 else 0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 67.0), 1050.0 + shake * math.cos(t * 51.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -1050.0)
        ctx.set_source_surface(res["room"], 0, 0)
        ctx.paint()
        self.draw_lights(ctx, t, k, d)
        # floor shadow of the hanging machine
        mx = self.xf((HX - 20, 1500), dy, sway)[0]
        ctx.save()
        ctx.translate(mx + 20, 1668)
        ctx.scale(1.0, 0.16)
        rr = 300 + 0.6 * dy
        g = cairo.RadialGradient(0, 0, 0, 0, 0, rr)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.55)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, rr, 0, TAU)
        ctx.fill()
        ctx.restore()
        self.draw_chain(ctx, t, d, dy, sway)
        self.draw_hairs(ctx, t, d, dy, sway, ten)
        # the machine
        hx, hy = self.xf(HITCH, dy, sway)
        ctx.save()
        ctx.translate(hx, hy)
        ctx.rotate(sway)
        ctx.set_source_surface(res["machine"], -260, -60)
        ctx.paint()
        # interior glow of the products, flickers on the jolts
        ctx.set_operator(cairo.OPERATOR_ADD)
        fl = 0.10 + 0.10 * max(0.0, dv) * math.sin(t * 90.0) ** 2
        glow(ctx, -70, 300, 260, (0.4, 0.7, 1.0), fl)
        ctx.restore()
        self.draw_hook(ctx, t, d, dy, sway)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.12)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HX, 780, 1000, (1.0, 0.92, 0.70), 0.75 * a)
                ctx.set_source_rgba(1.0, 0.97, 0.90, 0.25 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_lights(self, ctx, t, k, d):
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, HX, 760, 820, (1.0, 0.85, 0.55), 0.10 + 0.08 * k)          # work light on the rig
        # red warning beacon on the beam: switches on as the load builds, sweeps faster
        if k > 0.35:
            on = clamp((k - 0.35) / 0.1)
            ang = t * (5.0 + 9.0 * k)
            bx, by = 110.0, BEAM_TOP - 26
            a = on * (0.35 + 0.35 * max(0.0, math.cos(ang)))
            glow(ctx, bx + 340 * math.sin(ang), by + 200, 520, (1.0, 0.15, 0.10), 0.22 * a)
            glow(ctx, bx, by, 70, (1.0, 0.3, 0.2), 0.9 * a)
        ctx.restore()
        bx, by = 110.0, BEAM_TOP - 4
        rounded_rect(ctx, bx - 22, by - 44, 44, 44, 12)
        on = clamp((k - 0.35) / 0.1) if k > 0.35 else 0.0
        ctx.set_source(vgrad(ctx, bx - 22, 0, bx + 22, 0, ((0, mix((0.55, 0.12, 0.10), (1.0, 0.45, 0.35), on)),
                                                           (1, mix((0.30, 0.05, 0.05), (0.85, 0.10, 0.08), on)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()

    def draw_chain(self, ctx, t, d, dy, sway):
        """Chain from the hoist to the roof eye: straight when holding, a loose loop when paid out."""
        sl = self.slack(t)
        x0, y0 = HOIST
        if d >= 0:
            ex, ey = self.hook_pos(t, d, dy, sway)
        else:
            ex, ey = self.xf(EYE, dy, sway)
        mx, my = (x0 + ex) / 2 + 55 * sl, (y0 + ey) / 2 + 30 * sl
        n = 16
        pts = []
        for i in range(n + 1):
            u = i / n
            pts.append(((1 - u) ** 2 * x0 + 2 * u * (1 - u) * mx + u * u * ex,
                        (1 - u) ** 2 * y0 + 2 * u * (1 - u) * my + u * u * ey))
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[i + 1]
            ang = math.atan2(by - ay, bx - ax)
            ctx.save()
            ctx.translate((ax + bx) / 2, (ay + by) / 2)
            ctx.rotate(ang)
            ln = math.hypot(bx - ax, by - ay)
            ctx.scale(max(4.0, ln * 0.62), 5.0 if i % 2 else 2.6)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(7)
            ctx.stroke_preserve()
            ctx.set_source_rgb(0.72, 0.74, 0.78)
            ctx.set_line_width(3)
            ctx.stroke()

    def hook_pos(self, t, d, dy, sway):
        ex, ey = self.xf(EYE, 0.0, sway)
        q = ease_out(clamp(d / 0.45), 2)
        return lerp(ex, HOIST[0] + 30 * math.sin(d * 9) * math.exp(-d / 0.5), q), lerp(ey, HOIST[1] + 40, q)

    def draw_hook(self, ctx, t, d, dy, sway):
        if d >= 0:
            x, y = self.hook_pos(t, d, dy, sway)
        else:
            x, y = self.xf(EYE, dy, sway)
        ctx.new_path()
        ctx.arc(x, y + 6, 13, -0.3, math.pi + 0.9)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(11)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*hex_rgb("#FFC41F"))
        ctx.set_line_width(5)
        ctx.stroke()

    def draw_hairs(self, ctx, t, d, dy, sway, ten):
        strain = clamp((ten - 0.25) / 0.75)
        k = self.progress(t)
        n_vis = sum(1 for sl in self.slots if sl["ta"] - 0.3 < t) if d < 0 else M_SLOTS
        # translucent bundle body behind the strands once there are many
        hx, hy = self.xf((HITCH[0], HITCH[1] + 4), dy, sway)
        dens = clamp((n_vis - 30) / 300.0)
        if dens > 0:
            ctx.move_to(HX - 150, BEAM_BOT)
            ctx.line_to(HX + 150, BEAM_BOT)
            ctx.line_to(hx + 36, hy)
            ctx.line_to(hx - 36, hy)
            ctx.close_path()
            col = mix(hex_rgb("#3A2416"), (0.9, 0.25, 0.15), 0.5 * strain if d < 0 else 0.0)
            if d >= 0:
                col = mix(col, GOLD, 0.6 * math.exp(-d / 0.6))
            ctx.set_source_rgba(*col, 0.10 + 0.30 * dens)
            ctx.fill()
        snapped = {}
        if d < 0:
            for t0, idx in self.snaps:
                if t0 + 0.12 <= t < t0 + 0.95:
                    for i in idx:
                        snapped[i] = t - t0 - 0.12
        for i, sl in enumerate(self.slots):
            u = (t - (sl["ta"] - 0.3)) / 0.3 if d < 0 else 1.0
            if u <= 0:
                continue
            if i in snapped:
                a = snapped[i]
                if a < 0.48:                                # snapped: both ends recoil and curl, then it is retied
                    self.draw_snap(ctx, sl, a, dy, sway)
                    continue
                u = (a - 0.48) / 0.35
            x0, y0 = sl["xb"], BEAM_BOT - 2
            x1, y1 = self.xf((HITCH[0] + sl["xo"], HITCH[1] + 6), dy, sway)
            sag = (1.0 - strain) * (14.0 + 10.0 * sl["bow"]) + 3.0 * math.sin(t * 3.0 + sl["ph"]) * (1 - strain)
            mx = (x0 + x1) / 2 + sag * 0.6 * sl["bow"]
            my = (y0 + y1) / 2 + sag
            if u < 1.0:                                     # a new hair drops from the beam and is tied
                q = ease_out(u, 2)
                x1, y1 = lerp(x0, x1, q), lerp(y0, y1, q)
                mx, my = lerp(x0, mx, q), lerp(y0, my, q)
            col = sl["col"]
            if d < 0:
                col = mix(col, (0.95, 0.20, 0.12), 0.75 * strain * (0.5 + 0.5 * k))
            else:
                col = mix(col, GOLD, 0.85 * math.exp(-d / 0.7))
            ctx.move_to(x0, y0)
            ctx.curve_to(lerp(x0, mx, 0.66), lerp(y0, my, 0.66), lerp(x1, mx, 0.66), lerp(y1, my, 0.66), x1, y1)
            ctx.set_source_rgba(*col, 0.95 if i < ONE_TO_ONE else 0.75)
            ctx.set_line_width(sl["w"] * (1.4 if i < 12 else 1.0))
            ctx.stroke()
            if i < ONE_TO_ONE:                              # knot on the beam and a glint on the strand
                ctx.arc(x0, y0 + 2, 3.2, 0, TAU)
                ctx.set_source_rgba(*sl["col"], 1.0)
                ctx.fill()
                ctx.move_to(lerp(x0, mx, 0.35), lerp(y0, my, 0.35))
                ctx.line_to(lerp(x0, mx, 0.55), lerp(y0, my, 0.55))
                ctx.set_source_rgba(1, 0.95, 0.85, 0.45)
                ctx.set_line_width(1.0)
                ctx.stroke()
            if d < 0 and 0.9 < u < 2.5 and i < 120:         # sparkle where the new knot is tied
                a = 1.0 - (u - 0.9) / 1.6
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, x0, y0 + 2, 18, (1.0, 0.9, 0.6), 0.6 * a)
                ctx.restore()

    def draw_snap(self, ctx, sl, a, dy, sway):
        x0, y0 = sl["xb"], BEAM_BOT - 2
        x1, y1 = self.xf((HITCH[0] + sl["xo"], HITCH[1] + 6), dy, sway)
        q = ease_out(clamp(a / 0.25), 2)
        fade = 1.0 - ramp(a, 0.25, 0.48)
        ln = math.hypot(x1 - x0, y1 - y0) * 0.5
        for (ax, ay, dirn) in ((x0, y0, 1.0), (x1, y1, -1.0)):
            ctx.move_to(ax, ay)
            n = 10
            ang = math.atan2(y1 - y0, x1 - x0) if dirn > 0 else math.atan2(y0 - y1, x0 - x1)
            px, py = ax, ay
            for kk in range(1, n + 1):
                ang += dirn * 0.45 * q * (kk / n) * 2.2
                step = ln * (1.0 - 0.55 * q) / n
                px += step * math.cos(ang)
                py += step * math.sin(ang)
                ctx.line_to(px, py)
            ctx.set_source_rgba(1.0, 0.55, 0.25, fade)
            ctx.set_line_width(3.8)
            ctx.stroke()
        if a < 0.2:                                         # the ping flash at the break
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, (x0 + x1) / 2, (y0 + y1) / 2, 46, (1.0, 0.85, 0.6), 0.9 * (1 - a / 0.2))
            ctx.restore()

    # ------------------------------------------------------------ text
    QY = 372.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.62, self.T_TOTAL - 0.42)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 840.0, 90.0)
            font.draw(ctx, self.QUESTION[0], self.HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
        if d > 0.10:
            a = ramp(d, 0.10, 0.24) * self.tail(t)
            sz = self._fit(font, (self.WHY,), 840.0, 80.0)
            kk = 0.9 + 0.1 * ease_out_back(ramp(d, 0.10, 0.40))
            ctx.save()
            ctx.translate(self.HX, self.QY)
            ctx.scale(kk, kk)
            font.draw(ctx, self.WHY, 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    def draw_count(self, ctx, font, t, d):
        n = self.count(t)
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.04 + 0.07 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, hex_rgb("#FF7A59"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.16 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(self.HX, 500)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 300, (1.0, 0.78, 0.3), ta * 0.45 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        w = font.width(f"{n:,}", 118)
        unit = self.UNIT[0] if n == 1 else self.UNIT[1]
        wu = font.width(unit, 54, 3.0)
        x0 = -(w + 22 + wu) / 2
        font.draw(ctx, f"{n:,}", x0, 0, 118, col, anchor="l", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, unit, x0 + w + 22, 0, 54, CREAM, anchor="l", alpha=ta, stroke=INK, stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each new hair: a quick zip as it is pulled through, a tiny knot tick and a rising marimba step."""
        out = []
        f = 1800 + 1600 * k
        out.append((au.glide(f, f * 1.6, 0.06, decay=0.03, harm=0.2), 0.05 + 0.05 * k, rng.uniform(-0.5, 0.5),
                    -0.06))
        out.append((au.tick(3200 + 1500 * rng.random(), 0.03), 0.10 + 0.08 * k, rng.uniform(-0.4, 0.4), 0.0))
        scale = (0, 3, 5, 7, 10)
        step = scale[i % 5] + 12 * ((i // 5) % 3)
        out.append((au.marimba(au.hz(self.ROOT + 12 + step + int(5 * k)), 0.25), 0.07 + 0.07 * k,
                    -0.3 if i % 2 else 0.3, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        sr = au.SR
        for i, t0 in enumerate(DIPS):                       # test dips: chain rattle, creak, strain, yank
            k = (i + 1) / len(DIPS)
            for j in range(5 + int(6 * k)):
                au.place(fx, au.tick(2600 + 2200 * rng.random(), 0.03), t0 + 0.012 * j * (1 + rng.random()),
                         0.09 + 0.06 * k, 0.45)
            au.place(fx, au.glide(210 - 40 * k, 150 - 40 * k, 0.42, decay=0.2, harm=0.9), t0 + 0.06,
                     0.16 + 0.20 * k, -0.1)
            au.place(fx, au.glide(5200, 6400, 0.30, decay=0.12, harm=0.0), t0 + 0.08, 0.03 + 0.05 * k, 0.0)
            au.place(fx, au.boom(rng, 0.35, 140.0, 70.0), t0 + 0.50, 0.14 + 0.14 * k, 0.3)
            au.place(fx, au.tick(900, 0.08), t0 + 0.50, 0.20 + 0.10 * k, 0.4)
        for t0, idx in self.snaps:                          # each snapped hair: a bright ping
            for q, i in enumerate(idx):
                au.place(fx, au.pluck(4200 + 900 * q + 300 * rng.random(), 0.25), t0 + 0.12 + 0.03 * q, 0.16,
                         0.4 * (q - 1))
        T = self.T_REV
        for j in range(14):                                 # hook lets go, chain runs up
            au.place(fx, au.tick(2400 + 2600 * rng.random(), 0.03), T + 0.02 + 0.025 * j, 0.10, 0.5)
        au.place(fx, au.boom(rng, 1.0, 110.0, 42.0), T + 0.04, 0.40)
        au.place(fx, au.glide(240, 190, 0.5, decay=0.2, harm=0.8), T + 0.05, 0.22)
        wh = au.swept_noise(rng, 0.6, 600, 3800) * np.exp(-np.arange(int(0.6 * sr)) / sr / 0.25)
        au.place(fx, wh, T, 0.22)
        for j, off in enumerate((0, 3, 7, 12, 15, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.3), T + 0.03 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((79, 82, 86, 91)):
            au.place(fx, au.bell(au.hz(m_), 1.0), T + 0.25 + 0.07 * j, 0.08)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Hairs to Hold Up a Vending Machine?"
        assert len(title) <= 60
        desc = (
            "Pick one: 500, 2,000 or 8,000 hairs? \U0001F447\n"
            "A chain hoist keeps easing a full 900 lb (408 kg) soda vending machine onto a growing bundle of single "
            "human hairs, and any hair that takes too much snaps with a ping and gets tied again. The hook only lets "
            "go once the hairs, at about 100 g each before one breaks, can share every pound of it, assuming every "
            "hair is equally strong.\n"
            "Made by Predixel: I picked the generous 100 g end for each hair and a fully stocked machine, so the "
            "hair gets its best shot. Every frame and every sound here is generated by code, with nothing filmed, "
            "sampled or taken from stock libraries.\n"
            "New How Many? every day. Tomorrow: another famous heavy thing against a crowd of tiny ones.\n"
            "#simulation #satisfying #hair")
        pinned = ("Was it 500, 2,000 or 8,000 for you? Say which before the hook lets go \U0001F9F5 "
                  "And what should we try to hang from hair next?")
        for txt in (title, desc, pinned):
            assert ";" not in txt and f"{ANSWER:,}" not in txt and str(ANSWER) not in txt
        return dict(
            title=title,
            description=desc,
            tags=["human hair", "hair strength", "vending machine", "how many hairs", "tensile strength",
                  "how strong is hair", "physics", "physics simulation", "prediction", "satisfying",
                  "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon vending machine, hairs and "
                                              "a workshop, nothing realistic that could be mistaken for real people, "
                                              "places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
