"""EGG CAR (SCALE family): how many eggs standing on end does it take to hold up a car?

A compact car stands on a stiff clear plate that hangs from a crane by four straps. Under it sits a steel pan of eggs,
all standing on end. The crane lowers the car onto the eggs: too few, and they crack and splat. The crane lifts, the
tray is rebuilt bigger (the camera pulls back), and the car comes down again. The last tray is the same as the one
before plus ONE egg: that one holds, the straps go slack and the car rests on the eggs without a crack (the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * car: compact car, 1,360 kg (about 3,000 lb) -> weight 13,337 N;
  * egg on end: the dome carries about 47 N (10.6 lb, 4.8 kg) before it cracks (lab tests land around 40 to 50 N);
  * the plate shares the weight equally; plate weight not counted; slow lowering; no safety margin;
  * eggs needed = ceil(13,337 / 47) = ceil(283.77) = 284 (ANSWER). With 283, each egg gets 47.13 N and cracks.
Every failed tray is below the answer, so it must crack (asserted). Eggs drawn 2x life size. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
G = 9.80665
LB = 0.45359237
CAR_KG = 1360.0
CAR_N = CAR_KG * G
EGG_N = 47.0
EGG_LB = EGG_N / (LB * G)
ANSWER = int(math.ceil(CAR_N / EGG_N))
FAILS = [1, 3, 6, 10, 16, 24, 35, 50, 68, 90, 115, 145, 175, 205, 232, 255, 270, 280, ANSWER - 1]
assert all(CAR_N / n > EGG_N for n in FAILS) and CAR_N / ANSWER <= EGG_N

# ---------------------------------------------------------------------- timeline
T_REVEAL = 22.8
T_TOTAL = 25.5
TC = [0.5]                                        # crunch times (car meets a tray that is too small)
for _j in range(len(FAILS) - 1):
    TC.append(TC[-1] + lerp(1.5, 0.8, _j / (len(FAILS) - 2)))
TF = TC[-1]                                       # last crunch (ANSWER - 1 eggs)
T_HERO = T_REVEAL - 0.28                          # the one extra egg pops in (counter shows ANSWER from here)
T_TOUCH = T_REVEAL - 0.10
REBUILD = [TC[i] + 0.40 * (TC[i + 1] - TC[i]) for i in range(len(FAILS) - 1)]

# ---------------------------------------------------------------------- layout (units: 400 per metre at zoom 1)
CX, GY = 480.0, 1490.0
ES = 1.5                                          # egg drawing scale (eggs drawn 2 x 1.5 = 3x life size)
PITCH, ROWDY = 56.0, 12.0
EGG_H = 69.0
H_UP, CRUSH_H, HOVER = 55.0, -50.0, 8.0
PLATE_FW, PLATE_BW = 500.0, 362.0
PLATE_FY, PLATE_BY = -85.0, -258.0
CAR_BASE = -105.0


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


_LAY = {}


def layout(n):
    """Egg spots for a tray of n eggs: list of (x, y, scale, shade, rank), drawn back row first.
    Rows fill from the front; the back row is partial and centered. rank = 0 (center) .. 1 (edge), for the pop-in."""
    if n in _LAY:
        return _LAY[n]
    c = min(17, max(1, math.ceil(math.sqrt(1.6 * n))))
    r_n = math.ceil(n / c)
    pts = []
    for r in range(r_n):
        m = min(c, n - r * c)
        p = 1.0 - 0.02 * r
        for j in range(m):
            x = (j - (m - 1) / 2) * PITCH * p + 2.0 * (hash1(r, j) - 0.5)
            pts.append((x, -ROWDY * r, p, 1.0 - 0.035 * r, r, j))
    dmax = max(1e-6, max(math.hypot(q[0], q[1] * 2.5) for q in pts))
    out = [(x, y, p, sh, math.hypot(x, y * 2.5) / dmax) for x, y, p, sh, r, j in pts]
    out.sort(key=lambda q: q[1])               # back rows (more negative y) first
    _LAY[n] = out
    return out


def hero_layout():
    """The final tray: ANSWER eggs; the hero egg is the front-row egg nearest the center."""
    full = layout(ANSWER)
    front = [q for q in full if q[1] == 0.0]
    hero = min(front, key=lambda q: abs(q[0] + 1e-3))
    rest = [q for q in full if q is not hero]
    return rest, hero


def egg_path(ctx):
    ctx.new_path()
    ctx.move_to(0, 0)
    ctx.curve_to(-20, 0, -19, -28, -11, -39)
    ctx.curve_to(-6, -47, 6, -47, 11, -39)
    ctx.curve_to(19, -28, 20, 0, 0, 0)
    ctx.close_path()


def draw_egg(ctx, x, y, sc, shade, sx=1.0, sy=1.0, glint=0.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(sc * sx, sc * sy)
    ctx.save()
    ctx.scale(1.0, 0.28)
    ctx.arc(4, 0, 21, 0, TAU)
    ctx.restore()
    ctx.set_source_rgba(0, 0, 0, 0.32)
    ctx.fill()
    egg_path(ctx)
    g = cairo.RadialGradient(-7, -31, 2, -2, -20, 30)
    g.add_color_stop_rgb(0, 1.0 * shade, 0.98 * shade, 0.93 * shade)
    g.add_color_stop_rgb(0.55, 0.96 * shade, 0.82 * shade, 0.64 * shade)
    g.add_color_stop_rgb(1, 0.66 * shade, 0.46 * shade, 0.30 * shade)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(2.4)
    ctx.set_source_rgb(0.28, 0.15, 0.07)
    ctx.stroke()
    ctx.save()
    ctx.translate(-7, -32)
    ctx.scale(0.55, 1.0)
    ctx.arc(0, 0, 6.5, 0, TAU)
    ctx.restore()
    ctx.set_source_rgba(1, 1, 1, 0.75)
    ctx.fill()
    if glint > 0.01:
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, -4, -26, 30, (1.0, 0.85, 0.4), 0.5 * glint)
        ctx.restore()
    ctx.restore()


def draw_broken(ctx, x, y, sc, shade, b, seed):
    """An egg that just cracked: squashes for 70 ms, then a puddle with two shell shards."""
    if b < 0.07:
        q = b / 0.07
        draw_egg(ctx, x, y, sc, shade, 1.0 + 0.3 * q, 1.0 - 0.6 * q)
        return
    sp = 0.75 + 0.25 * ease_out(clamp((b - 0.07) / 0.25), 2)
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(sc, sc)
    ctx.save()
    ctx.scale(1.0, 0.32)
    ctx.arc(0, -8, 30 * sp, 0, TAU)
    ctx.restore()
    ctx.set_source_rgba(0.98, 0.96, 0.88, 0.62)
    ctx.fill()
    ctx.save()
    ctx.translate(2 + 6 * (hash1(seed) - 0.5), -4)
    ctx.scale(1.0, 0.55)
    g = cairo.RadialGradient(-3, -4, 1, 0, 0, 13)
    g.add_color_stop_rgb(0, 1.0, 0.92, 0.45)
    g.add_color_stop_rgb(0.6, 1.0, 0.68, 0.06)
    g.add_color_stop_rgb(1, 0.82, 0.42, 0.02)
    ctx.arc(0, 0, 12 * sp, 0, TAU)
    ctx.set_source(g)
    ctx.fill()
    ctx.restore()
    for side in (-1, 1):
        ctx.save()
        ctx.translate(side * 11 * sp, -2)
        ctx.rotate(side * (0.5 + 0.4 * hash1(seed, side)))
        ctx.scale(side, 1.0)
        ctx.move_to(-9, 0)
        for px, py in ((-10, -10), (-6, -8), (-4, -16), (0, -11), (3, -15), (6, -2)):
            ctx.line_to(px, py)
        ctx.close_path()
        ctx.set_source_rgb(0.97 * shade, 0.86 * shade, 0.70 * shade)
        ctx.fill_preserve()
        ctx.set_line_width(2.0)
        ctx.set_source_rgb(0.28, 0.15, 0.07)
        ctx.stroke()
        ctx.restore()
    ctx.restore()


def vgrad(ctx, y0, y1, *stops):
    g = cairo.LinearGradient(0, y0, 0, y1)
    for p, c in stops:
        g.add_color_stop_rgb(p, *c)
    ctx.set_source(g)


RED_L, RED_M, RED_D = (1.0, 0.50, 0.42), (0.86, 0.10, 0.13), (0.38, 0.02, 0.05)


def draw_car(ctx, t, glow_k):
    """A compact hatchback seen nose-on, origin at the bottom center of the tires."""
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for sx in (-1, 1):                                           # tires
        rounded_rect(ctx, sx * 262 - 52, -150, 104, 150, 24)
        g = cairo.LinearGradient(sx * 262 - 52, 0, sx * 262 + 52, 0)
        g.add_color_stop_rgb(0, 0.05, 0.05, 0.07)
        g.add_color_stop_rgb(0.4, 0.22, 0.23, 0.27)
        g.add_color_stop_rgb(1, 0.04, 0.04, 0.05)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        ctx.set_source_rgba(1, 1, 1, 0.10)
        for yy in range(-140, -10, 18):
            ctx.rectangle(sx * 262 - 40, yy, 80, 5)
        ctx.fill()
    # roof and windshield frame
    ctx.new_path()
    ctx.move_to(-300, -345)
    ctx.curve_to(-268, -450, -240, -530, -205, -572)
    ctx.curve_to(-190, -590, 190, -590, 205, -572)
    ctx.curve_to(240, -530, 268, -450, 300, -345)
    ctx.close_path()
    vgrad(ctx, -590, -345, (0, RED_L), (0.35, RED_M), (1, RED_D))
    ctx.fill_preserve()
    ctx.set_line_width(6)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    ctx.new_path()                                               # windshield glass
    ctx.move_to(-266, -352)
    ctx.curve_to(-240, -440, -218, -510, -190, -552)
    ctx.line_to(190, -552)
    ctx.curve_to(218, -510, 240, -440, 266, -352)
    ctx.close_path()
    g = cairo.LinearGradient(0, -552, 0, -352)
    g.add_color_stop_rgb(0, 0.10, 0.16, 0.28)
    g.add_color_stop_rgb(0.6, 0.20, 0.32, 0.50)
    g.add_color_stop_rgb(1, 0.08, 0.12, 0.22)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.save()
    ctx.clip()
    ctx.move_to(-150, -360)
    ctx.line_to(-60, -360)
    ctx.line_to(40, -560)
    ctx.line_to(-50, -560)
    ctx.close_path()
    ctx.set_source_rgba(1, 1, 1, 0.20)
    ctx.fill()
    ctx.move_to(-20, -360)
    ctx.line_to(10, -360)
    ctx.line_to(110, -560)
    ctx.line_to(80, -560)
    ctx.close_path()
    ctx.set_source_rgba(1, 1, 1, 0.12)
    ctx.fill()
    ctx.restore()
    ctx.set_line_width(4)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    for sx in (-1, 1):                                           # mirrors
        ctx.new_path()
        rounded_rect(ctx, (318 if sx > 0 else -378), -392, 60, 44, 12)
        vgrad(ctx, -392, -348, (0, RED_L), (1, RED_D))
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
    # hood
    ctx.new_path()
    ctx.move_to(-348, -282)
    ctx.line_to(-305, -350)
    ctx.line_to(305, -350)
    ctx.line_to(348, -282)
    ctx.close_path()
    vgrad(ctx, -350, -282, (0, (1.0, 0.62, 0.55)), (1, RED_M))
    ctx.fill_preserve()
    ctx.set_line_width(6)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    # lower body
    ctx.new_path()
    ctx.move_to(-345, -70)
    ctx.line_to(-352, -240)
    ctx.curve_to(-352, -266, -336, -284, -306, -284)
    ctx.line_to(306, -284)
    ctx.curve_to(336, -284, 352, -266, 352, -240)
    ctx.line_to(345, -70)
    ctx.curve_to(345, -52, 330, -44, 310, -44)
    ctx.line_to(-310, -44)
    ctx.curve_to(-330, -44, -345, -52, -345, -70)
    ctx.close_path()
    vgrad(ctx, -284, -44, (0, RED_L), (0.25, RED_M), (1, RED_D))
    ctx.fill_preserve()
    g = cairo.LinearGradient(-352, 0, 352, 0)
    g.add_color_stop_rgba(0, 0, 0, 0, 0.35)
    g.add_color_stop_rgba(0.3, 1, 1, 1, 0.10)
    g.add_color_stop_rgba(0.5, 1, 1, 1, 0.0)
    g.add_color_stop_rgba(1, 0, 0, 0, 0.35)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(6)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    rounded_rect(ctx, -332, -128, 664, 58, 22)                   # bumper
    vgrad(ctx, -128, -70, (0, (0.30, 0.31, 0.36)), (1, (0.08, 0.08, 0.10)))
    ctx.fill_preserve()
    ctx.set_line_width(4)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    rounded_rect(ctx, -150, -230, 300, 70, 16)                   # grille
    ctx.set_source_rgb(0.06, 0.06, 0.08)
    ctx.fill_preserve()
    ctx.set_line_width(4)
    ctx.set_source_rgb(0.5, 0.5, 0.55)
    ctx.stroke()
    ctx.set_source_rgba(0.55, 0.57, 0.62, 0.8)
    for yy in (-214, -198, -182):
        ctx.rectangle(-134, yy, 268, 4)
    ctx.fill()
    rounded_rect(ctx, -78, -120, 156, 40, 6)                     # blank plate
    vgrad(ctx, -120, -80, (0, (0.98, 0.98, 0.95)), (1, (0.78, 0.78, 0.74)))
    ctx.fill_preserve()
    ctx.set_line_width(3)
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    for sx in (-1, 1):                                           # headlights
        ctx.save()
        ctx.translate(sx * 240, -218)
        ctx.scale(1.0, 0.48)
        ctx.arc(0, 0, 70, 0, TAU)
        ctx.restore()
        g = cairo.RadialGradient(sx * 240 - 15, -228, 4, sx * 240, -218, 70)
        g.add_color_stop_rgb(0, 1.0, 1.0, 0.95)
        g.add_color_stop_rgb(0.5, 0.95, 0.92, 0.75)
        g.add_color_stop_rgb(1, 0.55, 0.55, 0.50)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        if glow_k > 0.01:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, sx * 240, -218, 150, (1.0, 0.9, 0.6), 0.35 * glow_k)
            ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY EGGS TO", "HOLD UP A CAR?")
    WHY = "EACH EGG'S DOME SPREADS THE LOAD"
    END = "Got it right? Subscribe for the next one."
    UNIT = ("EGG", "EGGS")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    HX = 480.0
    ROOT = 43
    EQ = ((50, -10.0), (120, -5.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t = [0.0] + REBUILD + [T_HERO]
        self.ev_c = [FAILS[0]] + FAILS[1:] + [ANSWER]
        self.hero_rest, self.hero = hero_layout()
        self.stats = self.base_drama(
            car_kg=CAR_KG, car_lb=round(CAR_KG / LB), car_weight_n=round(CAR_N, 1), egg_crack_n=EGG_N,
            egg_crack_lb=round(EGG_LB, 2), exact_eggs=round(CAR_N / EGG_N, 3), trays_that_crack=FAILS,
            load_per_egg_with_one_fewer_n=round(CAR_N / (ANSWER - 1), 2), load_per_egg_at_answer_n=round(CAR_N / ANSWER, 2),
            crunch_times_s=[round(x, 2) for x in TC], answer_first_on_screen_s=round(T_HERO, 2), car_holds_s=T_REVEAL,
            note="answer = ceil(car weight / crack load per egg); every smaller tray cracks; the plate shares the "
                 "weight equally; no safety margin")
        self.stats["last_count_before_reveal"] = ANSWER - 1
        self.stats["note_counter"] = ("the counter shows the eggs on the tray; it reaches the answer when the one "
                                      "extra egg pops in, 0.28 s before the car is let go")

    # ------------------------------------------------------------ state
    def zoom(self, t):
        return lerp(1.06, 0.84, ease_in_out(clamp(t / self.T_REV)))

    def plate_h(self, t):
        if t < TC[0]:
            x = t / TC[0]
            return H_UP * 0.55 * (1 - x) * (1 - 0.3 * x)
        i = min(len(TC) - 1, max(0, sum(1 for c in TC if c <= t) - 1))
        if i < len(TC) - 1:
            dd = TC[i + 1] - TC[i]
            u = (t - TC[i]) / dd
            if u < 0.06:
                return CRUSH_H * ease_out(u / 0.06, 2)
            if u < 0.2:
                return CRUSH_H
            if u < 0.42:
                return lerp(CRUSH_H, H_UP, ease_in_out((u - 0.2) / 0.22))
            if u < 0.58:
                return H_UP
            return H_UP * (1 - ease_in((u - 0.58) / 0.42, 2))
        s = t - TF
        if s < 0.08:
            return CRUSH_H * ease_out(s / 0.08, 2)
        if s < 0.3:
            return CRUSH_H
        if s < 0.6:
            return lerp(CRUSH_H, H_UP, ease_in_out((s - 0.3) / 0.3))
        if t < TF + 0.85:
            return H_UP
        if t < T_REVEAL - 0.4:
            return lerp(H_UP, HOVER, ease_in_out((t - TF - 0.85) / (T_REVEAL - 0.4 - TF - 0.85)))
        if t < T_TOUCH - 0.08:
            return HOVER + 1.5 * math.sin(t * 40)
        if t < T_TOUCH:
            return HOVER * (1 - ease_in((t - T_TOUCH + 0.08) / 0.08, 2))
        q = t - T_TOUCH
        return -1.5 * math.exp(-q / 0.25) * abs(math.sin(q * 30))

    def shake(self, t):
        amp = 0.0
        for i, c in enumerate(TC):
            u = t - c
            if 0 <= u < 0.6:
                k = c / self.T_REV
                amp += math.exp(-u / 0.10) * (3.0 + 20.0 * k * k)
        d = t - self.T_REV
        if 0 <= d < 0.8:
            amp += 12.0 * math.exp(-d / 0.18)
        if self.T_REV - 2.0 < t < self.T_REV:
            amp += 1.5 * ramp(t, self.T_REV - 2.0, self.T_REV - 0.4)
        return amp * math.sin(t * 91.0), amp * math.cos(t * 73.0)

    def trays(self, t):
        """What lies on the pan: list of (spots, mode, arg). mode 'egg' arg = pop-in start time (or None),
        mode 'broken' arg = (crunch time, sweep 0..1)."""
        if t < TC[0]:
            return [(layout(FAILS[0]), "egg", None)]
        i = max(0, sum(1 for c in TC if c <= t) - 1)
        out = []
        if i < len(TC) - 1:
            dd = TC[i + 1] - TC[i]
            out.append((layout(FAILS[i]), "broken", (TC[i], ramp(t, TC[i] + 0.22 * dd, TC[i] + 0.40 * dd), i)))
            if t >= REBUILD[i]:
                out.append((layout(FAILS[i + 1]), "egg", (REBUILD[i], 0.16 * dd)))
            return out
        out.append((layout(FAILS[i]), "broken", (TF, ramp(t, TF + 0.3, TF + 0.55), i)))
        if t >= TF + 0.55:
            out.append((self.hero_rest, "egg", (TF + 0.55, 0.22)))
        if t >= T_HERO:
            out.append(([self.hero], "hero", (T_HERO, 0.0)))
        return out

    # ------------------------------------------------------------ backdrop: test hall
    def draw_backdrop(self, ctx, t, k, z):
        hor = GY - 330 * z
        top = mix(hex_rgb("#1D3550"), hex_rgb("#4A2414"), k)
        mid = mix(hex_rgb("#5D86B3"), hex_rgb("#C9733A"), k)
        vgrad(ctx, 0, hor, (0, top), (1, mid))
        ctx.rectangle(0, 0, W, hor + 1)
        ctx.fill()
        for i in range(16):                                          # corrugated wall panels
            x = i * 72 - 20 + (1 - z) * 60 * (i - 7.5) / 7.5
            g = cairo.LinearGradient(x, 0, x + 72, 0)
            g.add_color_stop_rgba(0, 0, 0, 0, 0.20)
            g.add_color_stop_rgba(0.35, 1, 1, 1, 0.10)
            g.add_color_stop_rgba(1, 0, 0, 0, 0.22)
            ctx.set_source(g)
            ctx.rectangle(x, 0, 72, hor)
            ctx.fill()
        # hazard stripe band at the foot of the wall
        bh = 44 * z
        ctx.save()
        ctx.rectangle(0, hor - bh, W, bh)
        ctx.clip()
        ctx.set_source_rgb(0.98, 0.78, 0.10)
        ctx.paint()
        ctx.set_source_rgb(0.08, 0.08, 0.10)
        w = 46 * z
        x = -2 * w
        while x < W + w:
            ctx.move_to(x, hor)
            ctx.line_to(x + w, hor)
            ctx.line_to(x + 2 * w, hor - bh)
            ctx.line_to(x + w, hor - bh)
            ctx.close_path()
            x += 2 * w
        ctx.fill()
        ctx.restore()
        # concrete floor
        vgrad(ctx, hor, H, (0, mix((0.42, 0.46, 0.52), (0.55, 0.45, 0.38), k)),
              (1, mix((0.16, 0.18, 0.22), (0.24, 0.17, 0.13), k)))
        ctx.rectangle(0, hor, W, H - hor)
        ctx.fill()
        ctx.set_line_width(2)
        ctx.set_source_rgba(0, 0, 0, 0.18)
        for i in range(-8, 9):
            ctx.move_to(CX + i * 90 * z, hor)
            ctx.line_to(CX + i * 330 * z, H)
        ctx.stroke()
        # warning beacons: blue and slow at first, orange and fast at the end
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        col = mix((0.25, 0.55, 1.0), (1.0, 0.45, 0.10), k)
        w = TAU * (0.45 + 2.6 * k * k)
        for j, x in enumerate((70.0, 930.0)):
            p = max(0.0, math.cos(t * w + j * math.pi)) ** 3
            glow(ctx, x, 880, 260 + 140 * k, col, 0.10 + (0.25 + 0.35 * k) * p)
        ctx.restore()
        for j, x in enumerate((70.0, 930.0)):
            rounded_rect(ctx, x - 26, 858, 52, 46, 14)
            p = max(0.0, math.cos(t * w + j * math.pi)) ** 3
            ctx.set_source_rgb(*mix(mix((0.15, 0.30, 0.6), (0.7, 0.3, 0.08), k), (1, 1, 0.9), 0.5 * p))
            ctx.fill_preserve()
            ctx.set_line_width(4)
            ctx.set_source_rgb(*INK)
            ctx.stroke()
            ctx.rectangle(x - 32, 902, 64, 16)
            ctx.set_source_rgb(0.12, 0.12, 0.14)
            ctx.fill()

    def draw_pan(self, ctx):
        ctx.new_path()                                               # steel pan the eggs stand in
        ctx.move_to(-525, 18)
        ctx.line_to(525, 18)
        ctx.line_to(375, -275)
        ctx.line_to(-375, -275)
        ctx.close_path()
        vgrad(ctx, -275, 18, (0, (0.30, 0.32, 0.36)), (1, (0.55, 0.58, 0.63)))
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        rounded_rect(ctx, -535, 8, 1070, 26, 8)
        vgrad(ctx, 8, 34, (0, (0.80, 0.83, 0.88)), (1, (0.35, 0.37, 0.42)))
        ctx.fill_preserve()
        ctx.set_line_width(4)
        ctx.set_source_rgb(*INK)
        ctx.stroke()

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        z = self.zoom(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.draw_backdrop(ctx, t, k, z)
        dx, dy = self.shake(t)
        h = self.plate_h(t)
        ctx.save()
        ctx.translate(CX + dx, GY + dy)
        ctx.scale(z, z)
        self.draw_pan(ctx)
        self.draw_eggs(ctx, t, d)
        self.draw_rig(ctx, t, h, d, k)
        self.draw_particles(ctx, t)
        ctx.restore()
        self.draw_fx(ctx, t, d, z)
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_counter2(ctx, font, t, d)

    def draw_eggs(self, ctx, t, d):
        trem = 0.0
        if T_TOUCH <= t < self.T_REV + 0.5:
            trem = 1.2 * math.exp(-max(0.0, t - T_TOUCH) / 0.3)
        glint = math.exp(-max(0.0, d) / 0.8) * ramp(d, 0.0, 0.1) if d >= 0 else 0.0
        for spots, mode, arg in self.trays(t):
            if mode == "broken":
                tc, sweep, i = arg
                b = t - tc
                if sweep >= 1.0:
                    continue
                sc = 1.0 - ease_in(sweep, 2)
                for j, (x, y, p, sh, rk) in enumerate(spots):
                    draw_broken(ctx, x, y, ES * p * sc, sh, b, i * 31 + j)
                continue
            if arg is None:
                for x, y, p, sh, rk in spots:
                    draw_egg(ctx, x, y, ES * p, sh)
                continue
            t0, spread = arg
            for j, (x, y, p, sh, rk) in enumerate(spots):
                q = (t - t0 - spread * rk) / (0.12 if mode != "hero" else 0.14)
                if q <= 0:
                    continue
                pop = ease_out_back(clamp(q), 2.4)
                jx = trem * math.sin(t * 70 + j) if trem else 0.0
                gl = glint * (0.4 + 0.6 * hash1(j, 3)) if mode != "hero" else max(glint, 0.6 * clamp(q))
                draw_egg(ctx, x + jx, y, ES * p * pop, sh, glint=gl)

    def draw_strap(self, ctx, x, y, d, side):
        sag = 0.0 if d < 0 else 70.0 * ease_out(clamp(d / 0.5), 2) * (1 + 0.25 * math.sin(d * 7) * math.exp(-d))
        ctx.new_path()
        ctx.move_to(x, y)
        ctx.curve_to(x + side * sag, y - 300, x + side * sag * 0.6, y - 900, x + side * 10 * clamp(d * 4), y - 2400)
        ctx.set_line_width(16)
        ctx.set_source_rgb(*INK)
        ctx.stroke_preserve()
        ctx.set_line_width(10)
        ctx.set_source_rgb(1.0, 0.76, 0.10)
        ctx.stroke()

    def draw_rig(self, ctx, t, h, d, k):
        yb = -h
        for sx in (-1, 1):                                           # back straps behind the car
            self.draw_strap(ctx, sx * PLATE_BW, PLATE_BY + yb, d, sx)
        # clear plate
        ctx.new_path()
        ctx.move_to(-PLATE_FW, PLATE_FY + yb)
        ctx.line_to(PLATE_FW, PLATE_FY + yb)
        ctx.line_to(PLATE_BW, PLATE_BY + yb)
        ctx.line_to(-PLATE_BW, PLATE_BY + yb)
        ctx.close_path()
        ctx.set_source_rgba(0.75, 0.92, 1.0, 0.26)
        ctx.fill_preserve()
        ctx.set_line_width(4)
        ctx.set_source_rgba(0.92, 0.98, 1.0, 0.85)
        ctx.stroke()
        rounded_rect(ctx, -PLATE_FW, PLATE_FY + yb, 2 * PLATE_FW, 16, 4)
        vgrad(ctx, PLATE_FY + yb, PLATE_FY + 16 + yb, (0, (0.85, 0.96, 1.0)), (1, (0.42, 0.62, 0.72)))
        ctx.fill_preserve()
        ctx.set_line_width(3)
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        ctx.save()                                                   # car shadow on the plate
        ctx.translate(0, CAR_BASE + yb + 4)
        ctx.scale(1.0, 0.16)
        ctx.arc(0, 0, 380, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.fill()
        ctx.save()
        ctx.translate(0, CAR_BASE + yb)
        sway = 0.004 * math.sin(t * 2.1) if d < 0 else 0.0
        ctx.rotate(sway)
        draw_car(ctx, t, 0.35 + 0.65 * k)
        ctx.restore()
        for sx in (-1, 1):                                           # front straps
            self.draw_strap(ctx, sx * PLATE_FW, PLATE_FY + yb, d, sx)
            rounded_rect(ctx, sx * PLATE_FW - 14, PLATE_FY - 10 + yb, 28, 30, 6)
            ctx.set_source_rgb(0.25, 0.27, 0.30)
            ctx.fill()

    def draw_particles(self, ctx, t):
        for i, c in enumerate(TC):
            u = t - c
            if u < 0 or u > 1.1:
                continue
            k = c / self.T_REV
            spots = layout(FAILS[i])
            n = int(10 + 70 * k + min(40, 0.25 * FAILS[i]))
            for j in range(n):
                h1, h2, h3, h4 = hash1(i, j), hash1(j, i + 7), hash1(i + 3, j + 11), hash1(j + 5, i)
                x0, y0, p = spots[int(h4 * len(spots)) % len(spots)][:3]
                side = -1.0 if x0 < 0 else 1.0
                vx = side * (250 + 650 * h1) * (0.8 + 0.7 * k) + 120 * (h3 - 0.5)
                vy = -(90 + 420 * h2) * (0.8 + 0.5 * k)
                x = x0 + vx * u
                y = y0 - 20 * p + vy * u + 0.5 * 2600 * u * u
                if y > 10:
                    y = 10
                a = clamp(1.0 - (u - 0.6) / 0.5)
                if j % 3 == 0:
                    r = 5 + 6 * h3
                    ctx.arc(x, y, r, 0, TAU)
                    ctx.set_source_rgba(1.0, 0.70 + 0.2 * h3, 0.08, a)
                    ctx.fill()
                    ctx.arc(x - r * 0.3, y - r * 0.3, r * 0.35, 0, TAU)
                    ctx.set_source_rgba(1, 1, 0.85, 0.8 * a)
                    ctx.fill()
                else:
                    ctx.save()
                    ctx.translate(x, y)
                    ctx.rotate(h3 * 6 + u * (8 + 10 * h1))
                    sz = 5 + 7 * h2
                    ctx.move_to(-sz, -sz * 0.4)
                    ctx.line_to(sz, -sz * 0.7)
                    ctx.line_to(sz * 0.3, sz * 0.8)
                    ctx.close_path()
                    ctx.set_source_rgba(0.99, 0.93, 0.82, a)
                    ctx.fill_preserve()
                    ctx.set_line_width(1.6)
                    ctx.set_source_rgba(0.3, 0.17, 0.08, a)
                    ctx.stroke()
                    ctx.restore()

    def draw_fx(self, ctx, t, d, z):
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        for c in TC:                                                 # splat burst
            u = t - c
            if 0 <= u < 0.4:
                k = c / self.T_REV
                glow(ctx, CX, GY - 60 * z, 260 + 260 * k, (1.0, 0.8, 0.35), (0.12 + 0.30 * k) * math.exp(-u / 0.08))
        if d >= 0:
            a = math.exp(-d / 0.13)
            glow(ctx, CX, GY - 300 * z, 1150, (1.0, 0.95, 0.80), 0.85 * a)
            ctx.set_source_rgba(1.0, 0.97, 0.90, 0.32 * math.exp(-d / 0.06))
            ctx.paint()
            for j in range(26):                                      # golden sparkles over the eggs
                h1, h2 = hash1(j, 77), hash1(j, 91)
                u = (d * (0.5 + 0.4 * h2) + h1) % 1.0
                x = CX + (h1 - 0.5) * 820 * z
                y = GY - 40 * z - 300 * z * u
                glow(ctx, x, y, 22, (1.0, 0.85, 0.45), 0.7 * math.sin(math.pi * u) * ramp(d, 0.05, 0.3))
        ctx.restore()

    # ------------------------------------------------------------ text: question (then why), counter, end card
    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 860.0, 98.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 255, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 255 + sz * 1.08, sz, hex_rgb("#FFC83D"), anchor="c", alpha=aq,
                      stroke=INK, stroke_w=14, shadow=7)
        if d > 0.25:
            a = ramp(d, 0.25, 0.45)
            sz = self._fit(font, (self.WHY,), 900.0, 70.0)
            kk = 0.9 + 0.1 * ease_out_back(ramp(d, 0.25, 0.55))
            ctx.save()
            ctx.translate(self.HX, 320)
            ctx.scale(kk, kk)
            font.draw(ctx, self.WHY, 0, 0, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()
        if d > 1.0:
            a = ramp(d, 1.0, 1.25)
            sz = self._fit(font, (self.END,), 880.0, 54.0)
            font.draw(ctx, self.END, self.HX, 1650, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=10, shadow=5)

    def draw_counter2(self, ctx, font, t, d):
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.07 + 0.10 * k) * math.exp(-age / 0.08)
        if d < 0:                                                    # heartbeat that speeds up toward the end
            f = 0.8 + 3.2 * k * k
            pop += 0.05 * k * max(0.0, math.sin(TAU * f * t)) ** 6
        col = mix(CREAM, hex_rgb("#FFB23D"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.22 * ease_out_back(clamp(d / 0.35)) - 0.06 * ramp(d, 0.35, 0.8)
            col = GOLD
        ctx.save()
        ctx.translate(self.HX, 500)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, 320, (1.0, 0.75, 0.3), 0.5 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 58, 160, col, anchor="c", stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 122, 52, CREAM, anchor="c", stroke=INK,
                  stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def crunch(self, rng, k, n_eggs):
        sr = au.SR
        out = []
        m = 5 + int(18 * k)
        up = 2 ** (0.9 * k)
        for j in range(m):                                           # shell crackle
            out.append((au.tick(rng.uniform(1700, 4800) * up, 0.035), rng.uniform(0.15, 0.32) * (0.8 + 0.5 * k),
                        rng.uniform(-0.6, 0.6), rng.uniform(0.0, 0.035 + 0.06 * k)))
        nb = au.noise(rng, 0.14, 1400, 7500) * np.exp(-np.arange(int(0.14 * sr)) / sr / (0.025 + 0.02 * k))
        nb /= max(1e-9, np.abs(nb).max())
        out.append((nb, 0.30 + 0.25 * k, 0.0, 0.0))
        sq = au.glide(420 * up, 150 * up, 0.2, decay=0.07, harm=0.7)     # wet splat
        out.append((sq, 0.22 + 0.15 * k, 0.1, 0.02))
        out.append((au.glide(150, 70, 0.22, decay=0.07, harm=0.3), 0.20 + 0.15 * k, 0.0, 0.0))
        return out

    def audio(self):
        rng = np.random.default_rng(self.seed + 777)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=self.seed % 97 + 3, gain=0.5)
        steps = (0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24, 26, 28, 31, 33, 36, 38, 40, 43)
        for i, c in enumerate(TC):
            k = c / self.T_REV
            for x, g, pan, dt in self.crunch(rng, k, FAILS[i]):
                au.place(fx, x, c + dt, g, pan)
            dd = (TC[i + 1] - c) if i < len(TC) - 1 else 1.6
            # winch whine as the car goes back up
            au.place(fx, au.glide(260 * 2 ** k, 420 * 2 ** k, 0.22 * dd, decay=0.3, harm=0.5), c + 0.2 * dd,
                     0.06 + 0.05 * k, -0.3)
            # eggs set down: a quick run of wooden plinks, one note higher every tray
            t0 = REBUILD[i] if i < len(TC) - 1 else TF + 0.55
            for j in range(3 + int(3 * k)):
                f = au.hz(self.ROOT + 24 + steps[min(i, len(steps) - 1)] + (0, 7, 12, 7, 12, 19)[j % 6])
                au.place(fx, au.marimba(f, 0.3), t0 + j * 0.035 * min(1.0, dd), 0.10 + 0.06 * k,
                         0.5 * (hash1(i, j) - 0.5))
        au.place(fx, au.bell(au.hz(self.ROOT + 36 + 7), 0.8), T_HERO, 0.12)       # the one extra egg
        T = self.T_REV
        for j, off in enumerate((0, 7, 12, 16, 19, 24)):                          # reveal: the car holds
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.6), T + 0.02 * j, 0.24, 0.25 * (j - 2.5) / 2.5)
        au.place(fx, au.boom(rng, 1.2, 100.0, 40.0), T, 0.35)
        wh = au.swept_noise(rng, 1.2, 400, 4000) * np.exp(-np.arange(int(1.2 * sr)) / sr / 0.4)
        au.place(fx, wh, T + 0.02, 0.35)
        for j, m_ in enumerate((72, 76, 79, 84)):
            au.place(fx, au.bell(au.hz(m_), 1.4), T + 0.28 + 0.08 * j, 0.10)
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.4), self.T_TOTAL - 0.62 + 0.13 * j, 0.12)
        mix_ = au.reverb(fx, rng, decay=0.9, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.04 * sr)] *= np.linspace(0, 1, int(0.04 * sr))[:, None]
        out[-int(0.25 * sr):] *= np.linspace(1, 0, int(0.25 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (self.DRIVE / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Eggs to Hold Up a Car Without a Single Crack?"
        assert len(title) <= 60 and str(ANSWER) not in title
        desc = (
            "Over or under 1,000 eggs? Lock in your number before the car comes down \U0001F447\n"
            "A compact car hangs from a crane on a stiff clear plate. Under it, a steel pan of eggs, every one "
            "standing on its end. The crane lowers the car: too few eggs and they crack and splat. Each time the tray "
            "is rebuilt bigger and the car comes down again, until the eggs finally hold it.\n"
            "The physics: an egg standing on end carries its load through the curved dome, which spreads the push "
            "around the whole shell. Assumptions: a 1,360 kg (about 3,000 lb) compact car, about 47 N (10.6 lb) per "
            "egg before it cracks (tests on eggs loaded on their ends land around 40 to 50 N), the plate shares the "
            "weight equally between the eggs (plate weight not counted), a slow, steady lowering and no safety "
            "margin. Real eggs vary a lot, so a real stunt would need extra eggs. The eggs are drawn larger than "
            "life.\n"
            "Made by Predixel: I picked the compact car, the eggs standing on their ends and the 47 N crack load. "
            "A coded 2D animation of a physics calculation with synthesized sound. No footage, samples or stock media.\n"
            "#physics #simulation #satisfying")
        assert str(ANSWER) not in desc
        return dict(
            title=title,
            description=desc,
            tags=["eggs", "egg strength", "how many eggs", "car on eggs", "egg dome", "egg experiment", "crane",
                  "physics", "physics simulation", "prediction", "satisfying", "made with code", "simulation",
                  "engineering"],
            pinned_comment="Over or under 1,000 eggs? \U0001F447 And what should the eggs try to hold up next?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon car, crane straps and eggs; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
