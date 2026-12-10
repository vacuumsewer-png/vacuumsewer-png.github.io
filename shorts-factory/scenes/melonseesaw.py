"""MELON SEESAW (SCALE family, episode 5): how many watermelons does it take to lift an elephant?

A 6-tonne African elephant stands on one end of a giant steel-and-wood seesaw. Watermelons drop into a steel crate on
the other end in escalating batches; the counter climbs, the pile grows tall, the beam creaks and flexes, the crate
sways, the elephant watches. The elephant's end lifts only when the honest torque balance says so (the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * the elephant: an adult African elephant of 6,000 kg (shoulder height 3.2 m);
  * one watermelon: 9 kg, 33 cm long and 23 cm across (a 9.1 L spheroid, about water's density);
  * both seats (the elephant's platform and the melon crate) hang on pins ARM = 2.5 m from the pivot, so both stay
    level and both lever arms are equal at any tilt; the beam is symmetric and the platform and the crate weigh the
    same, so their torques cancel;
  * the elephant's end lifts when n x 9 kg x 2.5 m > 6,000 kg x 2.5 m, i.e. n > 666.7: ANSWER = 667 melons (6,003 kg);
  * the pile is honest: melons packed loose (packing fraction 0.60) in a 1.3 m x 1.3 m crate make layers of 20 melons
    0.18 m tall, so the pile at the answer is 6.0 m tall (the camera and the reference objects use that height).
The seed only changes cosmetics (melon jitter and spin). Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_in, ease_out, glow, hex_rgb, lighten, mix
from engine.scale import H, W, ScaleScene
from scenes.balloonlift import draw_car, draw_person, draw_tree

# ---------------------------------------------------------------------- physics
M_ELEPHANT = 6000.0         # kg
M_MELON = 9.0               # kg
ARM = 2.5                   # m, pivot to each seat's pin
ANSWER = int(M_ELEPHANT // M_MELON) + 1                       # first n with n * 9 kg > 6,000 kg (equal arms)
ML, MD = 0.33, 0.23         # m, melon length and diameter
V_MELON = 4.0 / 3.0 * math.pi * (ML / 2) * (MD / 2) ** 2      # 0.00914 m^3
PACK = 0.60
CRATE = 1.3                 # m, crate inside width and depth
PER_LAYER = 20              # 4 across x 5 deep
RH = PER_LAYER * V_MELON / (PACK * CRATE * CRATE)            # layer height, 0.180 m
PILE_M = ANSWER / PER_LAYER * RH                              # 6.0 m

# ---------------------------------------------------------------------- geometry (world metres, y up)
HP = 1.0                    # pivot pin height
RE = 3.0                    # beam half-length
STOP_H = 0.25               # concrete stop blocks under the beam ends
A0 = math.asin((HP - STOP_H) / RE)                            # 14.5 degrees, melon side up
BRK = 0.25                  # pin bracket height (pin to seat bottom)
FLOOR = 0.12                # crate floor thickness
TIP = 0.5                   # s, beam swing at the reveal
DX_D, DY_D = 0.035, 0.045   # oblique offset of one depth row (back rows sit up and to the right)
COLS_X = (-0.465, -0.155, 0.155, 0.465)
PERSON_X, CAR_X, TREE_X = 1.1, 5.8, -9.2
GRAY = (0.56, 0.56, 0.60)
OUT = (0.15, 0.15, 0.18)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def norm(x):
    return x / max(1e-9, np.abs(x).max())


def thunk(rng, f, dur=0.2):
    """A watermelon landing on melons: a low thump, a hollow knock and a short rind slap."""
    t = np.arange(int(dur * au.SR)) / au.SR
    x = 0.8 * np.sin(TAU * f * t) * np.exp(-t / 0.05)
    x += 0.55 * np.sin(TAU * f * 3.3 * t) * np.exp(-t / 0.035)
    x += 0.6 * norm(au.noise(rng, dur, 450, 2600)) * np.exp(-t / 0.012)
    return norm(x * np.minimum(1.0, t / 0.002))


def creak(f, dur, st):
    sr = au.SR
    tt = np.arange(int(dur * sr)) / sr
    return au.glide(f, f * 0.78, dur, decay=dur * 0.45, harm=0.9) * (0.6 + 0.4 * np.sign(np.sin(TAU * (34 + 40 * st) * tt)))


# ---------------------------------------------------------------------- drawing helpers (world metres, y up)
def melon(ctx, x, y, rot, px, shade=1.0):
    """One glossy striped watermelon centred at (x, y); px = pixels per metre (for line widths and detail)."""
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    ctx.save()
    ctx.scale(ML / 2, MD / 2)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    path = ctx.copy_path()
    g = cairo.RadialGradient(-0.05, 0.05, 0.0, 0.0, 0.0, 0.19)
    g.add_color_stop_rgb(0, *[c * shade for c in (0.55, 0.80, 0.36)])
    g.add_color_stop_rgb(0.6, *[c * shade for c in (0.24, 0.55, 0.18)])
    g.add_color_stop_rgb(1, *[c * shade for c in (0.08, 0.28, 0.08)])
    ctx.set_source(g)
    ctx.fill()
    if ML * px > 13:
        ctx.save()
        ctx.append_path(path)
        ctx.clip()
        ctx.set_source_rgba(0.04 * shade, 0.20 * shade, 0.05 * shade, 0.85)
        ctx.set_line_width(0.028)
        for v in (-1.0, -0.55, -0.15, 0.25, 0.65, 1.05):
            ctx.move_to(-ML / 2, 0)
            for i in range(1, 9):
                u = i / 8
                xx = -ML / 2 + u * ML
                yy = v * MD / 2 * math.sin(u * math.pi) * 1.05 + 0.012 * math.sin(u * 23 + v * 5)
                ctx.line_to(xx, yy)
        ctx.stroke()
        ctx.restore()
        ctx.save()                                             # specular highlight
        ctx.translate(-0.05, 0.055)
        ctx.scale(0.075, 0.026)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(1, 1, 1, 0.55 * shade)
        ctx.fill()
    ctx.append_path(path)
    ctx.set_source_rgb(0.03, 0.12, 0.04)
    ctx.set_line_width(min(2.4, 0.07 * ML * px) / px)
    ctx.stroke()
    ctx.restore()


def soft_shadow(ctx, x, w, a=0.4):
    ctx.save()
    ctx.translate(x, 0.0)
    ctx.scale(w, 0.10 * w)
    g = cairo.RadialGradient(0, 0, 0, 0, 0, 1)
    g.add_color_stop_rgba(0, 0, 0, 0, a)
    g.add_color_stop_rgba(1, 0, 0, 0, 0)
    ctx.set_source(g)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.fill()


def steel(x0, x1, col):
    g = cairo.LinearGradient(x0, 0, x1, 0)
    g.add_color_stop_rgb(0, *lighten(col, 0.25))
    g.add_color_stop_rgb(0.3, *col)
    g.add_color_stop_rgb(1, *darken(col, 0.35))
    return g


def draw_elephant(ctx, px, look, ear, raise_, sweat, t):
    """Side view, facing +x, feet centred at the origin. look = unit vector of the gaze; ear = flap angle;
    raise_ = 0..1 trunk up and eyes wide (the reveal); sweat = 0..1 drop opacity."""
    lw = 3.2 / px
    ctx.set_line_width(lw)

    def body_grad():
        g = cairo.RadialGradient(-0.6, 3.0, 0.1, -0.2, 2.0, 2.6)
        g.add_color_stop_rgb(0, 0.76, 0.76, 0.79)
        g.add_color_stop_rgb(0.5, *GRAY)
        g.add_color_stop_rgb(1, 0.30, 0.30, 0.34)
        return g

    # far legs (darker), then the tail
    for lx in (-1.05, 0.95):
        ctx.rectangle(lx - 0.24, 0.0, 0.48, 1.6)
        ctx.set_source_rgb(0.36, 0.36, 0.40)
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.stroke()
    ctx.move_to(-1.8, 2.45)
    ctx.curve_to(-2.05, 2.1, -2.0, 1.7, -2.02, 1.4)
    ctx.set_source_rgb(*OUT)
    ctx.set_line_width(0.07)
    ctx.stroke()
    ctx.set_line_width(lw)
    ctx.arc(-2.02, 1.36, 0.07, 0, TAU)
    ctx.fill()
    # body
    ctx.save()
    ctx.translate(-0.25, 2.15)
    ctx.scale(1.65, 1.05)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source(body_grad())
    ctx.fill_preserve()
    ctx.set_source_rgb(*OUT)
    ctx.stroke()
    # near legs with toenails
    for lx in (-1.35, 0.65):
        ctx.move_to(lx - 0.27, 1.5)
        ctx.line_to(lx - 0.27, 0.05)
        ctx.curve_to(lx - 0.27, -0.01, lx + 0.27, -0.01, lx + 0.27, 0.05)
        ctx.line_to(lx + 0.27, 1.5)
        g = cairo.LinearGradient(lx - 0.27, 0, lx + 0.27, 0)
        g.add_color_stop_rgb(0, 0.70, 0.70, 0.73)
        g.add_color_stop_rgb(1, 0.38, 0.38, 0.42)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.stroke()
        for k in (-0.14, 0.04, 0.2):
            ctx.save()
            ctx.translate(lx + k, 0.07)
            ctx.scale(0.07, 0.05)
            ctx.arc(0, 0, 1, 0, math.pi)
            ctx.restore()
            ctx.set_source_rgb(0.93, 0.90, 0.80)
            ctx.fill()
    # skin folds
    ctx.set_source_rgba(*OUT, 0.5)
    ctx.set_line_width(lw * 0.7)
    for y in (0.5, 0.75, 1.0):
        for lx in (-1.35, 0.65):
            ctx.move_to(lx - 0.18, y)
            ctx.curve_to(lx - 0.05, y + 0.04, lx + 0.05, y + 0.04, lx + 0.18, y)
    ctx.stroke()
    ctx.set_line_width(lw)
    # head
    ctx.save()
    ctx.translate(1.45, 2.55)
    ctx.scale(0.72, 0.8)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    g = cairo.RadialGradient(1.2, 3.0, 0.05, 1.45, 2.55, 0.9)
    g.add_color_stop_rgb(0, 0.78, 0.78, 0.81)
    g.add_color_stop_rgb(1, 0.38, 0.38, 0.42)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(*OUT)
    ctx.stroke()
    # trunk: rest pose hangs and curls forward; raise_ lifts it into a trumpet
    p0 = (1.95, 2.35)
    rest = ((2.35, 1.95), (2.30, 1.05), (2.15, 0.62))
    up = ((2.45, 2.75), (2.75, 3.30), (2.55, 3.85))
    c1, c2, tip = [(lerp_(a[0], b[0], raise_), lerp_(a[1], b[1], raise_)) for a, b in zip(rest, up)]
    for wdt, col in ((0.40 + 2 * lw, OUT), (0.40, (0.52, 0.52, 0.56))):
        ctx.move_to(*p0)
        ctx.curve_to(*c1, *c2, *tip)
        ctx.set_line_width(wdt)
        ctx.set_source_rgb(*col)
        ctx.stroke()
    ctx.set_line_width(lw * 0.7)
    ctx.set_source_rgba(*OUT, 0.55)
    for u in (0.35, 0.5, 0.65, 0.8):
        bx = (1 - u) ** 3 * p0[0] + 3 * (1 - u) ** 2 * u * c1[0] + 3 * (1 - u) * u * u * c2[0] + u ** 3 * tip[0]
        by = (1 - u) ** 3 * p0[1] + 3 * (1 - u) ** 2 * u * c1[1] + 3 * (1 - u) * u * u * c2[1] + u ** 3 * tip[1]
        ctx.move_to(bx - 0.14, by)
        ctx.line_to(bx + 0.14, by + 0.02)
    ctx.stroke()
    # tusk
    ctx.move_to(1.85, 2.02)
    ctx.curve_to(2.15, 1.72, 2.45, 1.72, 2.62, 1.98 + 0.3 * raise_)
    ctx.set_line_width(0.15)
    ctx.set_source_rgb(*OUT)
    ctx.stroke_preserve()
    ctx.set_line_width(0.10)
    ctx.set_source_rgb(0.97, 0.94, 0.84)
    ctx.stroke()
    ctx.set_line_width(lw)
    # ear (big African ear), flapping about its front edge
    ctx.save()
    ctx.translate(1.25, 2.95)
    ctx.rotate(ear - 0.35 * raise_)
    ctx.move_to(0.0, 0.1)
    ctx.curve_to(-0.55, 0.35, -1.05, 0.05, -1.0, -0.55)
    ctx.curve_to(-0.95, -1.05, -0.55, -1.25, -0.25, -1.3)
    ctx.curve_to(-0.05, -1.0, 0.1, -0.6, 0.05, -0.2)
    ctx.close_path()
    g = cairo.LinearGradient(-1.0, 0, 0.05, 0)
    g.add_color_stop_rgb(0, 0.40, 0.40, 0.45)
    g.add_color_stop_rgb(1, 0.66, 0.64, 0.68)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(*OUT)
    ctx.stroke()
    ctx.set_source_rgba(0.75, 0.55, 0.58, 0.35)
    ctx.move_to(-0.2, -0.1)
    ctx.curve_to(-0.6, -0.2, -0.75, -0.6, -0.4, -1.0)
    ctx.set_line_width(lw)
    ctx.stroke()
    ctx.restore()
    # eye looking at the pile
    ex, ey = 1.78, 2.78
    rw = 0.12 + 0.05 * raise_
    ctx.save()
    ctx.translate(ex, ey)
    ctx.scale(rw, 0.10 + 0.05 * raise_)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgb(0.98, 0.98, 0.96)
    ctx.fill_preserve()
    ctx.set_source_rgb(*OUT)
    ctx.stroke()
    ctx.arc(ex + 0.05 * look[0], ey + 0.045 * look[1], 0.055, 0, TAU)
    ctx.set_source_rgb(0.08, 0.06, 0.05)
    ctx.fill()
    ctx.arc(ex + 0.05 * look[0] - 0.018, ey + 0.045 * look[1] + 0.02, 0.016, 0, TAU)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill()
    ctx.move_to(ex - 0.15, ey + 0.16 + 0.08 * raise_)                 # brow
    ctx.curve_to(ex - 0.05, ey + 0.22 + 0.1 * raise_, ex + 0.08, ey + 0.21 + 0.1 * raise_, ex + 0.16, ey + 0.15)
    ctx.set_source_rgb(*OUT)
    ctx.stroke()
    if sweat > 0.01:
        ph = (t * 0.9) % 1.0
        sx, sy = 1.05, 3.25 - 0.5 * ph
        ctx.move_to(sx, sy + 0.12)
        ctx.curve_to(sx + 0.08, sy, sx + 0.07, sy - 0.07, sx, sy - 0.07)
        ctx.curve_to(sx - 0.07, sy - 0.07, sx - 0.08, sy, sx, sy + 0.12)
        ctx.set_source_rgba(0.55, 0.82, 1.0, sweat * (1 - ph))
        ctx.fill_preserve()
        ctx.set_source_rgba(0.1, 0.3, 0.5, sweat * (1 - ph))
        ctx.set_line_width(lw * 0.6)
        ctx.stroke()


def lerp_(a, b, k):
    return a + (b - a) * k


# ---------------------------------------------------------------------- the scene
class Scene(ScaleScene):
    QUESTION = ("HOW MANY WATERMELONS", "TO LIFT AN ELEPHANT?")
    UNIT = ("MELON", "MELONS")
    WHY = (f"{ANSWER} MELONS x 9 KG", "OUTWEIGH THE 6,000 KG ELEPHANT")
    T_TOTAL = 24.8
    T_REV = 22.2
    GY = 1600.0
    AX = 600.0
    TOP_PX = 770.0
    S0, DRIFT = 125.0, 0.0135
    INTRO_ZOOM, INTRO_T = 0.10, 0.9
    ROOT = 43
    SKY_COOL = (hex_rgb("#58A4E4"), hex_rgb("#D3ECFA"))
    SKY_WARM = (hex_rgb("#DA5F36"), hex_rgb("#FFCC86"))
    EQ = ((50, -11.0), (120, -6.0), (300, -2.0), (900, 0.0), (3000, 2.5), (8000, 1.0), (16000, -4.5))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.logc = np.log(np.array(self.ev_c, dtype=float))
        rng = np.random.default_rng(seed * 17 + 5)
        self.jit = [(rng.uniform(-0.03, 0.03), rng.uniform(-0.015, 0.015), rng.uniform(-0.3, 0.3),
                     rng.uniform(0.9, 1.05)) for _ in range(ANSWER + 1)]
        self.fly = [(rng.uniform(-0.5, 0.5), rng.uniform(-2.5, 2.5), rng.uniform(2.0, 4.5), rng.uniform(-8, 8))
                    for _ in range(7)]
        self.stats = self.base_drama(elephant_kg=M_ELEPHANT, melon_kg=M_MELON, arm_m=ARM,
                                     melons_kg_at_answer=ANSWER * M_MELON, pile_height_m=round(PILE_M, 2),
                                     note="equal arms: answer = floor(6000 / 9) + 1 = 667 (667 x 9 = 6,003 kg)")

    # ------------------------------------------------------------ state over time
    def cam_n(self, t):
        if t >= self.T_REV - 0.3:
            return float(ANSWER)
        return math.exp(np.interp(t + 0.3, self.ev_t, self.logc))

    def world_height(self, t):
        top = HP + ARM * math.sin(A0) + BRK + FLOOR + self.cam_n(t) / PER_LAYER * RH + MD + 0.5
        return max(4.6, top)

    def scale(self, t):
        tt = min(t, self.T_REV)
        s = min(self.S0 * math.exp(-self.DRIFT * tt), (self.GY - self.TOP_PX) / self.world_height(tt))
        return s * (1.0 + self.INTRO_ZOOM * (1.0 - ease_out(clamp(t / self.INTRO_T), 2)))

    def strain(self, t):
        return clamp((self.count_f(t) - 1.0) / (ANSWER - 1.0)) ** 0.8

    def phi(self, t):
        d = t - self.T_REV
        if d < 0:
            return A0
        if d < TIP:
            return A0 - 2 * A0 * ease_in(d / TIP, 2)
        return -A0 + 0.22 * A0 * math.exp(-(d - TIP) / 0.2) * abs(math.sin((d - TIP) * 11.0))

    def bend(self, t):
        """Downward flex (m) of the melon arm tip: grows with the load, rings after every landing."""
        if t >= self.T_REV:
            return 0.0
        st = self.strain(t)
        age, e = self.since_event(t)
        ring = (0.012 + 0.04 * st) * math.exp(-age / 0.16) * math.cos(age * 36.0) if e > 0 else 0.0
        return 0.11 * st ** 1.5 + ring

    def beam_pt(self, t, r):
        ph, b = self.phi(t), self.bend(t)
        dl = -b * (r / RE) ** 2 if r > 0 else 0.0
        return r * math.cos(ph) - dl * math.sin(ph), HP + r * math.sin(ph) + dl * math.cos(ph)

    def sway(self, t):
        if t >= self.T_REV:
            d = t - self.T_REV
            return 0.05 * math.exp(-max(0.0, d - TIP) / 0.25) * math.sin(max(0.0, d - TIP) * 16.0) if d > TIP else 0.0
        st = self.strain(t)
        age, e = self.since_event(t)
        return (0.012 + 0.03 * st) * math.exp(-age / 0.22) * math.sin(age * 20.0) if e > 0 else 0.0

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        amp = 0.0
        if 0 <= d < 0.4:
            amp = 6.0 * math.exp(-d / 0.12)
        if TIP <= d < TIP + 0.8:
            amp += 18.0 * math.exp(-(d - TIP) / 0.16)
        if amp > 0.2:
            ctx.save()
            ctx.translate(W / 2, H / 2)
            ctx.scale(1.03, 1.03)
            ctx.translate(-W / 2 + amp * math.sin(d * 93.0), -H / 2 + amp * math.cos(d * 71.0))
            super().draw(ctx, t, res)
            ctx.restore()
        else:
            super().draw(ctx, t, res)

    def draw_ground(self, ctx, t, s):
        k = self.warmth(t)
        gy = self.GY
        g = cairo.LinearGradient(0, gy, 0, H)
        g.add_color_stop_rgb(0, *mix((0.62, 0.66, 0.34), (0.74, 0.62, 0.32), k))
        g.add_color_stop_rgb(1, *mix((0.30, 0.36, 0.16), (0.38, 0.28, 0.13), k))
        ctx.set_source(g)
        ctx.rectangle(0, gy, W, H - gy)
        ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.22)
        ctx.rectangle(0, gy, W, 2)
        ctx.fill()

    # ------------------------------------------------------------ world pieces (inside the world transform)
    def draw_fulcrum(self, ctx, px):
        lw = 3.0 / px
        ctx.rectangle(-1.1, 0.0, 2.2, 0.14)                            # concrete pad
        ctx.set_source(steel(-1.1, 1.1, (0.66, 0.65, 0.62)))
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.set_line_width(lw)
        ctx.stroke()
        for sx in (-1, 1):                                              # A-frame legs
            ctx.move_to(sx * 0.85, 0.14)
            ctx.line_to(sx * 0.55, 0.14)
            ctx.line_to(sx * 0.06, HP)
            ctx.line_to(sx * 0.26, HP)
            ctx.close_path()
            ctx.set_source(steel(sx * 0.85, sx * 0.06, (0.85, 0.28, 0.18)))
            ctx.fill_preserve()
            ctx.set_source_rgb(*OUT)
            ctx.stroke()
        ctx.rectangle(-0.55, 0.48, 1.1, 0.09)
        ctx.set_source(steel(-0.55, 0.55, (0.80, 0.25, 0.16)))
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.stroke()

    def draw_pin(self, ctx, x, y, r, px):
        g = cairo.RadialGradient(x - 0.3 * r, y + 0.3 * r, 0.05 * r, x, y, r)
        g.add_color_stop_rgb(0, 0.96, 0.97, 0.99)
        g.add_color_stop_rgb(0.6, 0.62, 0.65, 0.70)
        g.add_color_stop_rgb(1, 0.32, 0.34, 0.38)
        ctx.arc(x, y, r, 0, TAU)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.set_line_width(2.5 / px)
        ctx.stroke()

    def draw_beam(self, ctx, t, px):
        lw = 3.0 / px
        ph, b = self.phi(t), self.bend(t)
        n = 24
        rs = [-RE + 2 * RE * i / n for i in range(n + 1)]
        ctx.save()
        ctx.translate(0, HP)
        ctx.rotate(ph)

        def dl(r):
            return -b * (r / RE) ** 2 if r > 0 else 0.0

        for (y0, y1, kind) in ((-0.20, 0.0, "steel"), (0.0, 0.13, "wood")):
            ctx.move_to(rs[0], y0 + dl(rs[0]))
            for r in rs[1:]:
                ctx.line_to(r, y0 + dl(r))
            for r in reversed(rs):
                ctx.line_to(r, y1 + dl(r))
            ctx.close_path()
            g = cairo.LinearGradient(0, y0, 0, y1)
            if kind == "steel":
                g.add_color_stop_rgb(0, 0.20, 0.24, 0.30)
                g.add_color_stop_rgb(0.55, 0.50, 0.56, 0.64)
                g.add_color_stop_rgb(0.75, 0.78, 0.83, 0.88)
                g.add_color_stop_rgb(1, 0.42, 0.47, 0.55)
            else:
                g.add_color_stop_rgb(0, 0.52, 0.32, 0.16)
                g.add_color_stop_rgb(0.6, 0.78, 0.55, 0.30)
                g.add_color_stop_rgb(1, 0.90, 0.70, 0.45)
            ctx.set_source(g)
            ctx.fill_preserve()
            ctx.set_source_rgb(*OUT)
            ctx.set_line_width(lw)
            ctx.stroke()
        ctx.set_source_rgba(0.25, 0.14, 0.06, 0.6)                    # plank seams and bolts
        ctx.set_line_width(lw * 0.7)
        for i in range(-4, 5):
            r = i * 0.6 + 0.3
            ctx.move_to(r, dl(r))
            ctx.line_to(r, 0.13 + dl(r))
        ctx.stroke()
        for i in range(-5, 6):
            r = i * 0.55
            ctx.arc(r, -0.1 + dl(r), 0.025, 0, TAU)
            ctx.set_source_rgb(0.85, 0.88, 0.92)
            ctx.fill()
        ctx.restore()
        self.draw_pin(ctx, 0.0, HP, 0.16, px)

    def bracket(self, ctx, x, y, px, w=0.5):
        ctx.move_to(x - w / 2, y + BRK)
        ctx.line_to(x + w / 2, y + BRK)
        ctx.line_to(x + 0.08, y)
        ctx.line_to(x - 0.08, y)
        ctx.close_path()
        ctx.set_source(steel(x - w / 2, x + w / 2, (0.45, 0.50, 0.58)))
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.set_line_width(2.5 / px)
        ctx.stroke()
        self.draw_pin(ctx, x, y, 0.09, px)

    def draw_elephant_end(self, ctx, t, px, look_to):
        d = t - self.T_REV
        x, y = self.beam_pt(t, -ARM)
        self.bracket(ctx, x, y, px)
        py = y + BRK
        ctx.rectangle(x - 1.75, py, 3.5, 0.16)
        ctx.set_source(steel(x - 1.75, x + 1.75, (0.50, 0.54, 0.60)))
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.set_line_width(2.5 / px)
        ctx.stroke()
        ex, ey = x + 0.25, py + 0.16
        st = self.strain(t)
        age, e = self.since_event(t)
        if d < 0:
            ear = (0.05 + 0.18 * st) * math.exp(-age / 0.3) * math.sin(age * 17.0) if e > 0 else 0.0
            ear += 0.04 * math.sin(t * 2.3)
            raise_ = 0.0
            sweat = clamp((st - 0.55) / 0.2)
        else:
            ear = 0.12 * math.sin(d * 14.0) * math.exp(-d / 0.8)
            raise_ = ease_out(clamp((d - 0.2) / 0.45), 2)
            sweat = 0.0
        lx, ly = look_to[0] - (ex + 1.78), look_to[1] - (ey + 2.78)
        ln = math.hypot(lx, ly) or 1.0
        ctx.save()
        ctx.translate(ex, ey)
        draw_elephant(ctx, px, (lx / ln, ly / ln), ear, raise_, sweat, t)
        ctx.restore()

    def melon_pos(self, i):
        """Crate-local centre of melon i (0-based): layer, depth row (back first), column."""
        layer, k = divmod(i, PER_LAYER)
        j, c = divmod(k, 4)                 # j = 0 is the back row
        depth = 4 - j
        jx, jy, rot, sh = self.jit[i]
        off = 0.07 if layer % 2 else -0.07
        x = COLS_X[c] + off * (1 if c % 2 else -1) * 0.5 + jx + depth * DX_D - 2 * DX_D
        y = FLOOR + MD / 2 + layer * RH + depth * DY_D + jy
        return x, y, rot, sh * (0.78 + 0.055 * (4 - depth)), depth

    def pile_top(self, n):
        return FLOOR + MD + (n / PER_LAYER) * RH + 4 * DY_D

    def draw_crate(self, ctx, t, px, n_landed, falling):
        lw = 2.6 / px
        x, y = self.beam_pt(t, ARM)
        self.bracket(ctx, x, y, px)
        cy = y + BRK
        ctx.save()
        ctx.translate(x, cy)
        ctx.rotate(self.sway(t))
        hw = CRATE / 2
        top = max(0.75, self.pile_top(n_landed) + 0.12)
        dxb, dyb = 4 * DX_D + 0.02, 4 * DY_D + 0.03
        # back posts and floor top face
        ctx.set_source(steel(-hw, hw, (0.42, 0.46, 0.52)))
        for px_ in (-hw + dxb, hw + dxb):
            ctx.rectangle(px_ - 0.035, FLOOR + dyb, 0.07, top - dyb)
        ctx.fill()
        ctx.move_to(-hw, FLOOR)
        ctx.line_to(hw, FLOOR)
        ctx.line_to(hw + dxb, FLOOR + dyb)
        ctx.line_to(-hw + dxb, FLOOR + dyb)
        ctx.close_path()
        ctx.set_source_rgb(0.46, 0.33, 0.22)
        ctx.fill()
        # melons, back rows first in each layer, layers bottom-up; only what can be seen
        n = n_landed
        full_layers = n // PER_LAYER
        for i in range(n):
            layer = i // PER_LAYER
            if layer < full_layers - 1 and (i % PER_LAYER) < 16:
                continue                    # buried behind the front row
            mx, my, rot, sh, depth = self.melon_pos(i)
            melon(ctx, mx, my, rot, px, sh)
        for (mx, my, rot) in falling:
            melon(ctx, mx, my, rot, px, 1.0)
        # cage: front posts, hoops, floor slab with lip
        ctx.set_source(steel(-hw, hw, (0.62, 0.66, 0.72)))
        for px_ in (-hw - 0.04, hw - 0.04):
            ctx.rectangle(px_, 0.0, 0.08, top)
        ctx.fill()
        ctx.set_line_width(lw * 0.9)
        ctx.set_source_rgba(0.85, 0.88, 0.92, 0.75)
        yy = 0.75
        while yy < top - 0.05:
            ctx.move_to(-hw, yy)
            ctx.line_to(hw, yy)
            ctx.line_to(hw + dxb, yy + dyb)
            yy += 0.75
        ctx.stroke()
        ctx.rectangle(-hw - 0.08, 0.0, CRATE + 0.16, FLOOR + 0.04)
        ctx.set_source(steel(-hw, hw, (0.55, 0.60, 0.68)))
        ctx.fill_preserve()
        ctx.set_source_rgb(*OUT)
        ctx.set_line_width(lw)
        ctx.stroke()
        ctx.restore()
        return x, cy, top

    def falling_melons(self, t, top_local):
        """Crate-local positions of the melons of the next batch while they drop in (plus melon 1 on frame 0)."""
        e = self.event_index(t)
        out = []
        if e == 0 and t < 0.15:
            u = t / 0.15
            mx, my, rot, _, _ = self.melon_pos(0)
            out.append((mx, my + 1.6 * (1 - u * u), rot + 0.8 * (1 - u)))
        if e + 1 < len(self.ev_t):
            te = self.ev_t[e + 1]
            tf = min(0.30, 0.85 * (te - self.ev_t[e]))
            if t >= te - tf:
                u = clamp((t - (te - tf)) / tf)
                nb = self.ev_c[e + 1] - self.ev_c[e]
                k = self.progress(t)
                nv = min(nb, 2 + int(12 * k))
                fall_h = 520.0 / self.scale(t)
                for m in range(nv):
                    idx = self.ev_c[e] + int(m * nb / nv)
                    mx, my, rot, _, _ = self.melon_pos(min(idx, ANSWER - 1))
                    lag = 0.25 * hash1(e, m)
                    uu = clamp(u * (1 + lag))
                    out.append((mx, my + fall_h * (1 - uu * uu) * (1 + 0.6 * hash1(m, e)), rot + 3 * (1 - uu)))
        return out

    def draw_flyers(self, ctx, t, px, cx, cy, top):
        d = t - self.T_REV - TIP
        if d <= 0 or d > 2.0:
            return
        for (ox, vx, vy, spin) in self.fly:
            x = cx + ox + vx * d
            y = cy + top + vy * d - 4.9 * d * d
            if y < MD / 2:
                y = MD / 2
            melon(ctx, x, y, spin * d, px, 1.0)

    def draw_world(self, ctx, t, s, res):
        e = self.event_index(t)
        n_landed = self.ev_c[e] if not (e == 0 and t < 0.15) else 0
        ctx.save()
        self.world_ctx(ctx, s)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        draw_tree(ctx, TREE_X)
        ctx.save()
        ctx.translate(CAR_X, 0)
        draw_car(ctx, 0.0, 0.0)
        ctx.restore()
        soft_shadow(ctx, -ARM, 2.4, 0.35)
        soft_shadow(ctx, 0.0, 1.4, 0.35)
        soft_shadow(ctx, ARM, 1.2, 0.35)
        for sx in (-1, 1):                                              # stop blocks
            bx = sx * RE * math.cos(A0)
            ctx.rectangle(bx - 0.3, 0, 0.6, STOP_H)
            ctx.set_source(steel(bx - 0.3, bx + 0.3, (0.70, 0.69, 0.66)))
            ctx.fill_preserve()
            ctx.set_source_rgb(*OUT)
            ctx.set_line_width(2.5 / s)
            ctx.stroke()
        draw_person(ctx, PERSON_X)
        self.draw_fulcrum(ctx, s)
        self.draw_beam(ctx, t, s)
        cx, cy = self.beam_pt(t, ARM)
        look = (cx, cy + BRK + self.pile_top(n_landed))
        self.draw_elephant_end(ctx, t, s, look)
        falling = self.falling_melons(t, 0.0)
        cx, cy, top = self.draw_crate(ctx, t, s, n_landed, falling)
        self.draw_flyers(ctx, t, s, cx, cy, top)
        ctx.restore()
        # glint where the last batch landed
        age = t - self.ev_t[e]
        d = t - self.T_REV
        if e > 0 and age < 0.25 and d < 0:
            sx, sy = self.to_screen(cx, cy + self.pile_top(n_landed), s)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, sx, sy, 90, (1.0, 0.95, 0.75), 0.45 * math.exp(-age / 0.08))
            ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Melon thumps (more, higher and tighter for bigger batches), a rising tick, the beam creaking."""
        nb = self.ev_c[i] - self.ev_c[i - 1]
        f0 = 110.0 * 2 ** (0.9 * k) * (1 + 0.06 * (hash1(i, 3.0) - 0.5))
        m = 1 + int(min(6, 1.2 * math.log10(max(1, nb)) + 2.5 * k))
        out = []
        for j in range(m):
            f = f0 * (1.0 + 0.07 * j) * (1 + 0.08 * (hash1(i, j) - 0.5))
            out.append((thunk(rng, f), (0.30 + 0.08 * k) / (1 + 0.25 * j), 0.5 * (hash1(j, i) - 0.5),
                        (0.035 - 0.015 * k) * j))
        out.append((au.tick(1300.0 * 2 ** (1.3 * k), 0.05), 0.08 + 0.08 * k, 0.15, 0.0))
        st = ((self.ev_c[i] - 1) / (ANSWER - 1)) ** 0.8
        if st > 0.06:
            out.append((creak(140.0 + 220.0 * st, 0.34, st), min(0.30, 0.08 + 0.3 * st), -0.2, 0.06))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, thunk(rng, 105.0), 0.15, 0.32)                     # melon 1 lands on frame 4
        au.place(fx, creak(120.0, 0.6, 1.0), T - 0.01, 0.45)            # the beam groans as it goes
        au.place(fx, au.tick(3000.0, 0.08), T, 0.25)
        au.place(fx, au.boom(rng, 1.6, 95.0, 32.0), T + TIP, 0.65)      # the crate slams onto the block
        au.place(fx, au.bell(au.hz(50), 1.4), T + TIP, 0.20)            # steel clang
        n = int(2.0 * sr)
        rum = au.swept_noise(rng, 2.0, 900, 150) * np.exp(-np.arange(n) / sr / 0.8)
        au.place(fx, norm(rum), T + TIP, 0.30)
        for j in range(7):                                              # melons bouncing off
            au.place(fx, thunk(rng, 150 + 80 * hash1(j, 5.0)), T + TIP + 0.35 + 0.18 * j * hash1(j, 2.0),
                     0.18, 0.8 * (hash1(j, 8.0) - 0.5))
        # the elephant trumpets as it rises
        dur = 0.95
        tt = np.arange(int(dur * sr)) / sr
        f = 470.0 * (1 + 0.5 * np.sin(np.minimum(1.0, tt / 0.5) * math.pi / 2)) * (1 + 0.025 * np.sin(TAU * 7 * tt))
        ph = TAU * np.cumsum(f) / sr
        x = sum(np.sin(h * ph) / h for h in range(1, 9))
        x += 0.4 * norm(au.noise(rng, dur, 900, 3500))
        x *= np.minimum(1.0, tt / 0.04) * np.minimum(1.0, (dur - tt) / 0.25)
        au.place(fx, norm(x), T + TIP + 0.1, 0.30, 0.1)
        for j, m_ in enumerate((67, 71, 74, 79)):                        # bright chord as the "why" line lands
            au.place(fx, au.bell(au.hz(m_), 1.6), T + 0.55 + 0.05 * j, 0.09)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Watermelons to Lift an Elephant? \U0001F349"
        assert len(title) <= 60 and str(ANSWER) not in title
        desc = (
            "Comment your number \U0001F447\n"
            "A 6,000 kg African elephant stands on one end of a giant steel seesaw. Watermelons, 9 kg each, drop into "
            "the crate on the other end, a few at first, then in bigger and bigger batches. The counter shows every "
            "melon in the crate.\n"
            "The physics is a simple torque balance. The elephant and the crate both sit 2.5 m from the pivot, and the "
            "beam, the platform and the crate balance each other, so the elephant's end lifts only when the melons "
            "outweigh the elephant: melons x 9 kg x 2.5 m must beat 6,000 kg x 2.5 m. The pile is drawn at its real "
            "size (loose melons in a 1.3 m x 1.3 m crate), and the person and the car show the scale.\n"
            "Made by Predixel: a 2D physics animation coded from scratch. No footage, samples or stock media.\n"
            "#simulation #satisfying #physics")
        assert str(ANSWER) not in desc
        return dict(
            title=title,
            description=desc,
            tags=["watermelon", "elephant", "seesaw", "how many watermelons", "lift an elephant", "lever", "torque",
                  "balance", "scale", "physics simulation", "exponential growth", "prediction", "satisfying",
                  "made with code", "simulation", "physics"],
            pinned_comment="Comment your number \U0001F447 How many watermelons does it take to lift an elephant?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon elephant, seesaw and "
                                              "watermelons; nothing realistic that could be mistaken for real "
                                              "people, places or events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
