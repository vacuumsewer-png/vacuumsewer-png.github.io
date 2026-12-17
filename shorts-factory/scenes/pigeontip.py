"""PIGEON TIP (SCALE family): how many pigeons until a portable basketball hoop tips over?

A portable basketball hoop (a water-filled base on wheels, a slanted pole and a backboard with the rim hanging out
past the front of the base) stands on an outdoor court at dusk. City pigeons fly in and land on the rim, then on
each other, in bigger and bigger flocks. Every big landing rocks the hoop forward: the back of the base lifts, the
water sloshes, the pole creaks and it thuds back down. It tips for real only when the pigeons' turning effect
about the front edge of the base beats the base's (the reveal). The pigeons scatter and the hoop slams back.

Physics (moments about the front bottom edge of the base, the tipping edge; constants stated here and in the
description, the answer is computed from them, nothing is tuned):
  * ballast: the base holds 35 US gallons of water = 132.49 kg, its center of mass 0.55 m behind the edge;
  * the empty hoop (base shell, pole, arms, backboard, rim): 55 kg, center of mass 0.15 m behind the edge (the
    board and rim hang out in front, the pole and base shell sit behind);
  * one city pigeon: 0.35 kg (feral rock pigeons weigh about 240 to 380 g), every pigeon counted at the rim,
    0.85 m in front of the edge;
  * holding moment = 132.49 x 0.55 + 55 x 0.15 = 81.12 kg m, each pigeon adds 0.35 x 0.85 = 0.2975 kg m;
  * ANSWER = ceil(81.12 / 0.2975) = 273 pigeons.
Ideal case: a rigid hoop on a flat court, no wind, pigeons sitting still (the landing rocks are drawn as the
dynamic kick of each flock and never tip it). The flock on screen is thinned out (1:1 up to 25, then
log-scaled) while the counter shows every pigeon. The seed only changes cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, \
    ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
GAL_L = 3.785411784
WATER_KG = 35 * GAL_L               # fresh water, 1 kg per litre
WATER_ARM = 0.55
HOOP_KG = 55.0
HOOP_ARM = 0.15
PIGEON_KG = 0.35
RIM_ARM = 0.85
HOLD = WATER_KG * WATER_ARM + HOOP_KG * HOOP_ARM
PER = PIGEON_KG * RIM_ARM
EXACT = HOLD / PER
ANSWER = int(math.ceil(EXACT))
assert (ANSWER - 1) * PER < HOLD <= ANSWER * PER

T_REVEAL = 22.6
T_TOTAL = 24.04

# ---------------------------------------------------------------------- layout
HX = 480.0
CX = 300.0                          # counter centre, left of the backboard
S = 220.0                           # px per metre
XE, GY = 520.0, 1478.0              # tipping edge on screen
HORIZON = 1150.0
M_SLOTS = 110
ONE_TO_ONE = 25
WOBBLES = (2.3, 4.4, 6.0, 8.1, 9.6, 11.6, 12.9, 14.8, 16.4, 17.9, 19.4, 20.7)
BODY = 0.38                         # drawn pigeon length, m


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m=M_SLOTS):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (m - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def wob_shape(u):
    """Forward rock (0..1) u seconds after a flock lands: up fast, hang, thud back, small rebound."""
    if u <= 0 or u >= 1.4:
        return 0.0
    if u < 0.14:
        return ease_out(u / 0.14, 2)
    if u < 0.34:
        return 1.0 - 0.08 * (u - 0.14) / 0.2
    if u < 0.52:
        return 0.92 * (1.0 - ease_in((u - 0.34) / 0.18, 2))
    return 0.14 * math.exp(-(u - 0.52) / 0.2) * abs(math.sin((u - 0.52) * 14.0))


def vgrad(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def L(x, y):
    """Hoop-local metres (x forward from the tipping edge, y up) -> unrotated screen px."""
    return XE + x * S, GY - y * S


# ---------------------------------------------------------------------- pigeon
P_BODY = hex_rgb("#9AA4B8")
P_DARK = hex_rgb("#5E6678")
P_HEAD = hex_rgb("#7C8598")


def draw_pigeon(ctx, x, y, s, face, flap=None, bob=0.0, alpha=1.0):
    """Side-view pigeon with its feet at (x, y). s = body length px. flap: None = perched, else wing phase."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(face, 1.0)
    u = s / 100.0
    ctx.scale(u, u)
    if alpha < 1.0:
        ctx.push_group()
    # legs
    if flap is None:
        ctx.set_source_rgb(*hex_rgb("#E87A8C"))
        ctx.set_line_width(4)
        for lx in (-4, 8):
            ctx.move_to(lx, -16)
            ctx.line_to(lx, 0)
            ctx.move_to(lx - 5, 0)
            ctx.line_to(lx + 7, 0)
        ctx.stroke()
    # tail
    ctx.move_to(-28, -30)
    ctx.line_to(-62, -26 if flap is None else -36)
    ctx.line_to(-60, -16 if flap is None else -28)
    ctx.line_to(-22, -20)
    ctx.close_path()
    ctx.set_source_rgb(*P_DARK)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.move_to(-56, -26 if flap is None else -35)
    ctx.line_to(-55, -18 if flap is None else -29)
    ctx.set_source_rgb(0.12, 0.12, 0.16)
    ctx.set_line_width(5)
    ctx.stroke()
    # far wing when flying
    if flap is not None:
        a = math.sin(flap)
        ctx.move_to(-6, -38)
        ctx.curve_to(-20, -60 - 40 * a, -50, -70 - 50 * a, -62, -60 - 60 * a)
        ctx.curve_to(-36, -48 - 10 * a, -20, -40, -6, -34)
        ctx.close_path()
        ctx.set_source_rgb(*mix(P_DARK, INK, 0.3))
        ctx.fill()
    # body
    ctx.save()
    ctx.translate(-2, -30)
    ctx.scale(36, 20)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source(vgrad(0, -50, 0, -10, ((0, mix(P_BODY, (1, 1, 1), 0.35)), (0.5, P_BODY), (1, P_DARK))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3.5)
    ctx.stroke()
    # neck with sheen
    hy = -58 + bob
    ctx.move_to(14, -42)
    ctx.curve_to(18, -52, 22, hy + 6, 26, hy + 2)
    ctx.line_to(36, hy + 8)
    ctx.curve_to(36, -40, 32, -26, 26, -20)
    ctx.close_path()
    ctx.set_source(vgrad(14, -50, 36, -24, ((0, hex_rgb("#5BC08A")), (0.5, hex_rgb("#8A5CC0")),
                                            (1, P_BODY))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3)
    ctx.stroke()
    # head
    ctx.arc(30, hy, 11, 0, TAU)
    ctx.set_source(vgrad(20, hy - 10, 40, hy + 10, ((0, mix(P_HEAD, (1, 1, 1), 0.3)), (1, P_HEAD))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.move_to(39, hy - 2)                                  # beak
    ctx.line_to(51, hy + 2)
    ctx.line_to(39, hy + 4)
    ctx.close_path()
    ctx.set_source_rgb(0.20, 0.18, 0.20)
    ctx.fill()
    ctx.arc(39, hy - 3, 3, 0, TAU)
    ctx.set_source_rgb(0.95, 0.95, 0.92)
    ctx.fill()
    ctx.arc(32, hy - 3, 3.6, 0, TAU)                         # eye
    ctx.set_source_rgb(*hex_rgb("#FF8A1F"))
    ctx.fill()
    ctx.arc(32.6, hy - 3, 1.6, 0, TAU)
    ctx.set_source_rgb(0, 0, 0)
    ctx.fill()
    # near wing
    if flap is None:
        ctx.move_to(14, -40)
        ctx.curve_to(0, -48, -30, -44, -40, -30)
        ctx.curve_to(-20, -22, 4, -24, 14, -40)
        ctx.close_path()
        ctx.set_source(vgrad(0, -48, 0, -24, ((0, mix(P_BODY, (1, 1, 1), 0.2)), (1, P_DARK))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.set_source_rgb(0.12, 0.12, 0.16)                 # two black wing bars
        ctx.set_line_width(4)
        for bx in (-8, -20):
            ctx.move_to(bx, -40)
            ctx.line_to(bx - 6, -30)
        ctx.stroke()
    else:
        a = math.sin(flap)
        ctx.move_to(6, -36)
        ctx.curve_to(-6, -62 - 44 * a, -36, -80 - 56 * a, -50, -70 - 66 * a)
        ctx.curve_to(-26, -52 - 14 * a, -14, -36, 6, -30)
        ctx.close_path()
        ctx.set_source(vgrad(0, -100, 0, -30, ((0, mix(P_BODY, (1, 1, 1), 0.3)), (1, P_DARK))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.5)
        ctx.stroke()
    if alpha < 1.0:
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(alpha)
    ctx.restore()


# ---------------------------------------------------------------------- backdrop
def make_backdrop():
    """Court, fence and a city skyline at dusk without the sky (transparent above the skyline)."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    rng = np.random.default_rng(9)
    # skyline: two layers of buildings with lit windows
    for layer, (col, top, wmax) in enumerate(((hex_rgb("#4A2E6E"), 820, 0.35), (hex_rgb("#2C1B48"), 930, 0.55))):
        x = -30.0
        while x < W + 30:
            bw = rng.uniform(70, 150)
            bh = rng.uniform(0.4, 1.0) * (HORIZON - top)
            y0 = HORIZON - bh
            ctx.rectangle(x, y0, bw - 6, bh + 2)
            ctx.set_source_rgb(*col)
            ctx.fill()
            for wy in np.arange(y0 + 16, HORIZON - 14, 26):
                for wx in np.arange(x + 10, x + bw - 18, 20):
                    if rng.random() < wmax:
                        ctx.rectangle(wx, wy, 8, 12)
                        ctx.set_source_rgba(1.0, 0.85, 0.5, 0.35 + 0.4 * rng.random())
                        ctx.fill()
            x += bw
    # court
    ctx.set_source(vgrad(0, HORIZON, 0, H, ((0, hex_rgb("#3E8A86")), (0.5, hex_rgb("#2C6E6E")),
                                            (1, hex_rgb("#163F46")))))
    ctx.rectangle(0, HORIZON, W, H - HORIZON)
    ctx.fill()
    for _ in range(1800):                                     # asphalt grain
        x, y = rng.uniform(0, W), rng.uniform(HORIZON, H)
        ctx.rectangle(x, y, 2, 2)
        ctx.set_source_rgba(1, 1, 1, 0.05 * rng.random())
        ctx.fill()
    vx, vy = 360.0, HORIZON - 140                             # painted lines in perspective
    ctx.set_source_rgba(1.0, 0.97, 0.9, 0.75)
    ctx.set_line_width(7)
    for bx in (-900, 1700):
        ctx.move_to(vx + (bx - vx) * 0.18, HORIZON + 26)
        ctx.line_to(bx, H)
    ctx.stroke()
    ctx.save()
    ctx.translate(XE + 190, 1600)
    ctx.scale(1.0, 0.22)
    ctx.arc(0, 0, 560, math.pi * 0.95, math.pi * 2.05)
    ctx.restore()
    ctx.set_line_width(7)
    ctx.stroke()
    ctx.move_to(-10, 1250)
    ctx.line_to(W + 10, 1262)
    ctx.set_source_rgba(1.0, 0.85, 0.25, 0.7)
    ctx.stroke()
    # chain-link fence along the back of the court
    ft, fb = 905.0, HORIZON + 34
    ctx.set_source_rgba(0.85, 0.85, 0.95, 0.22)
    ctx.set_line_width(2)
    step = 26.0
    for i in range(-40, 80):
        x = i * step
        ctx.move_to(x, ft)
        ctx.line_to(x + (fb - ft), fb)
        ctx.move_to(x, ft)
        ctx.line_to(x - (fb - ft), fb)
    ctx.stroke()
    ctx.set_source_rgba(0.12, 0.10, 0.18, 0.9)
    ctx.set_line_width(7)
    ctx.move_to(0, ft)
    ctx.line_to(W, ft)
    ctx.stroke()
    for x in range(60, W, 240):
        ctx.move_to(x, ft - 6)
        ctx.line_to(x, fb)
    ctx.set_line_width(9)
    ctx.stroke()
    # street lamp on the left (the light itself is drawn live)
    ctx.move_to(92, GY - 30)
    ctx.line_to(92, 980)
    ctx.curve_to(92, 940, 120, 930, 150, 930)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(16)
    ctx.stroke_preserve()
    ctx.set_source_rgb(0.30, 0.30, 0.38)
    ctx.set_line_width(8)
    ctx.stroke()
    surf.flush()
    return surf


def make_base():
    """Water-filled base shell with wheels, local surface origin at the tipping edge (front bottom)."""
    sw, sh = 360, 190
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, sw, sh)
    ctx = cairo.Context(surf)
    ox, oy = 310.0, 170.0                                     # tipping edge inside the surface
    ctx.translate(ox, oy)
    l_ = -1.15 * S
    hgt = 0.36 * S
    dx, dy = 22.0, -26.0
    # top face (depth)
    ctx.move_to(l_ + 10, -hgt)
    ctx.line_to(l_ + 10 + dx, -hgt + dy)
    ctx.line_to(-6 + dx, -hgt * 0.78 + dy)
    ctx.line_to(-6, -hgt * 0.78)
    ctx.close_path()
    ctx.set_source(vgrad(0, -hgt + dy, 0, -hgt, ((0, hex_rgb("#5A5F6E")), (1, hex_rgb("#2E323C")))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(4)
    ctx.stroke()
    # front face (a wedge, lower at the front)
    ctx.move_to(l_, 0)
    ctx.line_to(l_ + 10, -hgt)
    ctx.line_to(-6, -hgt * 0.78)
    ctx.curve_to(2, -hgt * 0.5, 2, -10, 0, 0)
    ctx.close_path()
    ctx.set_source(vgrad(0, -hgt, 0, 0, ((0, hex_rgb("#4A4F5C")), (0.6, hex_rgb("#262A33")),
                                         (1, hex_rgb("#15171D")))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(5)
    ctx.stroke()
    # water window
    rounded_rect(ctx, l_ + 50, -hgt * 0.72, 120, 34, 10)
    ctx.set_source_rgba(0.1, 0.12, 0.16, 1)
    ctx.fill()
    ctx.move_to(l_ + 60, -hgt * 0.43)
    ctx.line_to(l_ + 162, -hgt * 0.53)
    ctx.set_source_rgba(1, 1, 1, 0.15)
    ctx.set_line_width(3)
    ctx.stroke()
    # wheel at the back
    ctx.arc(l_ + 22, -4, 20, 0, TAU)
    ctx.set_source_rgb(0.08, 0.08, 0.1)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.arc(l_ + 22, -4, 7, 0, TAU)
    ctx.set_source_rgb(0.6, 0.6, 0.65)
    ctx.fill()
    # rim light
    ctx.move_to(l_ + 14, -hgt + 4)
    ctx.line_to(-10, -hgt * 0.78 + 4)
    ctx.set_source_rgba(1, 0.7, 0.8, 0.35)
    ctx.set_line_width(3)
    ctx.stroke()
    surf.flush()
    return surf, ox, oy


# ---------------------------------------------------------------------- scene
class Scene(ScaleScene):
    QUESTION = ("HOW MANY PIGEONS", "UNTIL THE HOOP TIPS?")
    UNIT = ("PIGEON", "PIGEONS")
    WHY = ("LIGHT BIRDS ON A LONG LEVER", "BEAT HEAVY WATER ON A SHORT ONE")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.44, 0.06)
    HX = HX
    ROOT = 43
    EQ = ((50, -14.0), (120, -9.0), (300, -2.0), (900, 0.0), (3000, 1.5), (8000, 0.0), (14000, -8.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(4)
        cand = []
        for _ in range(20000):
            x = rng.uniform(0.28, 1.42)
            y = rng.uniform(2.62, 4.15)
            ex = ((x - 0.85) / 0.56) ** 2 + ((y - 3.05) / (1.05 if y > 3.05 else 0.45)) ** 2
            if ex > 1.0:
                continue
            cand.append((ex + 0.04 * rng.random(), x, y))
        cand.sort()
        slots = []
        for e, x, y in cand:
            if all((x - o["x"]) ** 2 / 0.17 ** 2 + (y - o["y"]) ** 2 / 0.09 ** 2 > 1.0 for o in slots):
                slots.append(dict(x=x, y=y, face=1.0 if rng.random() < 0.5 else -1.0, ph=TAU * rng.random(),
                                  side=-1.0 if rng.random() < 0.55 else 1.0, fx=rng.uniform(-1, 1),
                                  fy=rng.uniform(0.3, 1.0)))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.03 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.order = sorted(range(self.m), key=lambda i: -slots[i]["y"])
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            water_gal=35, water_kg=round(WATER_KG, 2), water_arm_m=WATER_ARM, hoop_kg=HOOP_KG, hoop_arm_m=HOOP_ARM,
            pigeon_kg=PIGEON_KG, rim_arm_m=RIM_ARM, holding_moment_kgm=round(HOLD, 3),
            moment_per_pigeon_kgm=round(PER, 4), exact_pigeons=round(EXACT, 3),
            moment_one_fewer_kgm=round((ANSWER - 1) * PER, 3), moment_answer_kgm=round(ANSWER * PER, 3),
            moment_before_reveal_pct=round(100 * pre[-1] * PER / HOLD, 1), pigeons_drawn_max=self.m,
            landing_rocks_s=list(WOBBLES), hoop_tips_s=T_REVEAL,
            note="answer = ceil((water x 0.55 m + hoop x 0.15 m) / (pigeon x 0.85 m)), moments about the front "
                 "edge of the base; the flock on screen is thinned out (1:1 up to 25, then log-scaled), the counter "
                 "is exact")

    # ------------------------------------------------------------ state
    def kick(self, t):
        age, e = self.since_event(t)
        if e <= 0 or t >= self.T_REV:
            return 0.0
        return math.exp(-age / 0.10)

    def tilt(self, t):
        """Forward tip angle (rad) about the front edge of the base."""
        d = t - self.T_REV
        if d >= 0:
            if d < 0.36:
                return math.radians(15.0) * ease_out(d / 0.36, 2)
            if d < 0.52:
                return math.radians(15.0) * (1.0 - 0.06 * (d - 0.36) / 0.16)
            if d < 0.72:
                return math.radians(14.1) * (1.0 - ease_in((d - 0.52) / 0.2, 2))
            return math.radians(2.2) * math.exp(-(d - 0.72) / 0.12) * abs(math.sin((d - 0.72) * 16.0))
        a = 0.0
        for i, t0 in enumerate(WOBBLES):
            if t0 - 0.01 < t < t0 + 1.4:
                a += math.radians(0.10 + 0.30 * (i / (len(WOBBLES) - 1)) ** 1.2) * wob_shape(t - t0)
        k = self.progress(t)
        a += math.radians(0.03 + 0.05 * k) * self.kick(t)
        return min(a, math.radians(0.5))                    # the base stays flat on the court until the reveal

    def flex(self, t):
        """Springy pole: horizontal offset (m) at the top of the backboard."""
        k = self.progress(t)
        d = t - self.T_REV
        f = (0.012 + 0.03 * k ** 1.5) * math.sin(TAU * t / 1.1 + 0.7)
        for i, t0 in enumerate(WOBBLES):                    # pole, backboard and rim shudder (grows each landing)
            u = t - t0
            if 0 < u < 2.5:
                f += (0.06 + 0.12 * i / (len(WOBBLES) - 1)) * math.sin(TAU * u / 0.55) * math.exp(-u / 0.6)
        if d > 0:
            f = 0.10 * math.sin(TAU * d / 0.5) * math.exp(-d / 0.5)
        return f

    def P(self, x, y, th, fl):
        """Hoop-local metres -> screen px, with the pole flex (grows with height) and the tip rotation."""
        if y > 0.4:
            x += fl * ((y - 0.4) / 3.6) ** 2
        sx, sy = x * S, -y * S
        c, s = math.cos(th), math.sin(th)
        return XE + c * sx - s * sy, GY + s * sx + c * sy

    # ------------------------------------------------------------ frame
    def episode_resources(self, res):
        res["back"] = make_backdrop()
        res["base"] = make_base()

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        th = self.tilt(t)
        fl = self.flex(t)
        zoom = 1.0 + 0.12 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.05 * k ** 1.5
        shake = 0.4 + 2.0 * k ** 2 + 60.0 * th * (0.3 + k) + 40.0 * abs(fl) * (0.3 + k) * (d < 0) + (12.0 * math.exp(-(d - 0.72) / 0.15) if d > 0.72 else 0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 61.0), 1100.0 + shake * math.cos(t * 47.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -1100.0)
        self.draw_sky(ctx, t, k)
        ctx.set_source_surface(res["back"], 0, 0)
        ctx.paint()
        self.draw_lamp(ctx, t, k)
        # shadow on the court
        ctx.save()
        ctx.translate(XE - 60 + 60 * th, GY + 10)
        ctx.scale(1.0, 0.12)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 330)
        g.add_color_stop_rgba(0, 0, 0, 0.05, 0.55)
        g.add_color_stop_rgba(1, 0, 0, 0.05, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 330, 0, TAU)
        ctx.fill()
        ctx.restore()
        self.draw_hoop(ctx, t, d, th, fl, res)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.12)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, XE + 190, 820, 1000, (1.0, 0.9, 0.75), 0.7 * a)
                ctx.set_source_rgba(1.0, 0.96, 0.92, 0.25 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t, k):
        w = self.warmth(t)
        g = cairo.LinearGradient(0, 0, 0, HORIZON)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#2E2A78"), hex_rgb("#1E1548"), w))
        g.add_color_stop_rgb(0.55, *mix(hex_rgb("#7C4FB0"), hex_rgb("#B8407E"), w))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#F59BB0"), hex_rgb("#FF8A4C"), w))
        ctx.set_source(g)
        ctx.rectangle(0, 0, W, HORIZON + 2)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, HORIZON - 60 + 80 * w, 620, (1.0, 0.55, 0.35), 0.25 + 0.25 * w)
        ctx.restore()
        for i in range(5):                                    # thin dusk clouds
            h1 = (i * 0.618034) % 1.0
            cx = (h1 * 1500 + 12 * t * (0.6 + 0.5 * h1)) % 1500 - 220
            cy = 700 + 300 * ((i * 0.381966 + 0.3) % 1.0)
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(1.0, 0.16)
            gg = cairo.RadialGradient(0, 0, 0, 0, 0, 220)
            gg.add_color_stop_rgba(0, 1.0, 0.75, 0.85, 0.30)
            gg.add_color_stop_rgba(1, 1.0, 0.75, 0.85, 0.0)
            ctx.set_source(gg)
            ctx.arc(0, 0, 220, 0, TAU)
            ctx.fill()
            ctx.restore()

    def draw_lamp(self, ctx, t, k):
        on = clamp((k - 0.3) / 0.15)
        if on > 0 and 0.42 < k < 0.47:
            on *= 0.3 + 0.7 * (math.sin(t * 70.0) > 0)       # flickers on
        rounded_rect(ctx, 128, 922, 56, 20, 8)
        ctx.set_source_rgb(*mix((0.35, 0.35, 0.42), (1.0, 0.92, 0.65), on))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        if on > 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 156, 950, 420, (1.0, 0.80, 0.45), 0.35 * on)
            ctx.move_to(136, 940)
            ctx.line_to(176, 940)
            ctx.line_to(420, GY + 40)
            ctx.line_to(-110, GY + 40)
            ctx.close_path()
            ctx.set_source(vgrad(0, 940, 0, GY + 40, ((0, (1.0, 0.85, 0.5, 0.20 * on)), (1, (1.0, 0.85, 0.5, 0.0)))))
            ctx.fill()
            ctx.restore()

    def draw_hoop(self, ctx, t, d, th, fl, res):
        P = lambda x, y: self.P(x, y, th, fl)
        # base (rigid, drawn as a rotated sprite around the tipping edge)
        surf, ox, oy = res["base"]
        ctx.save()
        ctx.translate(XE, GY)
        ctx.rotate(th)
        ctx.set_source_surface(surf, -ox, -oy)
        ctx.paint()
        # water sloshing behind the window
        sl = 10.0 * math.sin(t * 9.0) * clamp(th * 25) + 6.0 * th * S / 10
        wx0 = -1.15 * S + 50
        ctx.save()
        rounded_rect(ctx, wx0, -0.36 * S * 0.72, 120, 34, 10)
        ctx.clip()
        ctx.move_to(wx0, -0.36 * S * 0.72 + 14 - sl)
        ctx.line_to(wx0 + 120, -0.36 * S * 0.72 + 14 + sl)
        ctx.line_to(wx0 + 120, 0)
        ctx.line_to(wx0, 0)
        ctx.close_path()
        ctx.set_source(vgrad(0, -60, 0, -20, ((0, hex_rgb("#7FD6FF")), (1, hex_rgb("#2A7FC4")))))
        ctx.fill()
        ctx.restore()
        ctx.restore()
        # pole: three telescoping sections, slanted forward
        pts = [P(-0.62, 0.28), P(-0.48, 1.5), P(-0.36, 2.6), P(-0.28, 3.35)]
        for i, w_ in enumerate((30, 26, 22)):
            ctx.move_to(*pts[i])
            ctx.line_to(*pts[i + 1])
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(w_ + 8)
            ctx.stroke()
            ctx.move_to(*pts[i])
            ctx.line_to(*pts[i + 1])
            ctx.set_source(vgrad(pts[i][0] - 15, 0, pts[i][0] + 15, 0, ((0, (0.18, 0.19, 0.24)), (0.35, (0.55, 0.57, 0.66)),
                                                                         (1, (0.14, 0.15, 0.19)))))
            ctx.set_line_width(w_)
            ctx.stroke()
        # extension arms to the board
        for y0, y1 in ((3.05, 3.12), (3.35, 3.52)):
            a, b = P(-0.32, y0), P(0.26, y1)
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(16)
            ctx.stroke()
            ctx.move_to(*a)
            ctx.line_to(*b)
            ctx.set_source_rgb(0.38, 0.40, 0.48)
            ctx.set_line_width(8)
            ctx.stroke()
        # backboard (3/4 view), acrylic with an orange border and shooter square
        q = [P(0.20, 2.88), P(0.80, 3.02), P(0.80, 4.06), P(0.20, 3.92)]
        ctx.move_to(*q[0])
        for p in q[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source(vgrad(q[0][0], q[3][1], q[2][0], q[1][1], ((0, (0.92, 0.96, 1.0, 0.92)),
                                                                   (1, (0.70, 0.80, 0.92, 0.92)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        qi = [P(0.24, 2.93), P(0.76, 3.05), P(0.76, 4.01), P(0.24, 3.89)]
        ctx.move_to(*qi[0])
        for p in qi[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#FF5A2E"))
        ctx.set_line_width(6)
        ctx.stroke()
        sq = [P(0.38, 3.08), P(0.66, 3.15), P(0.66, 3.47), P(0.38, 3.40)]
        ctx.move_to(*sq[0])
        for p in sq[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.move_to(*P(0.30, 3.85))                           # glare
        ctx.line_to(*P(0.44, 3.93))
        ctx.set_source_rgba(1, 1, 1, 0.8)
        ctx.set_line_width(5)
        ctx.stroke()
        # rim: back half, pigeons, front half, net
        cx, cy = P(RIM_ARM, 3.05)
        rx, ry = 0.25 * S, 0.075 * S
        self.rim_arc(ctx, cx, cy, rx, ry, th, math.pi, TAU)
        ctx.move_to(*P(0.62, 3.03))                           # bracket
        ctx.line_to(*P(0.70, 3.05))
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(12)
        ctx.stroke()
        self.draw_net(ctx, t, d, cx, cy, rx, ry, th)
        self.rim_arc(ctx, cx, cy, rx, ry, th, 0.0, math.pi)
        self.draw_flock(ctx, t, d, th, fl)

    def rim_arc(self, ctx, cx, cy, rx, ry, th, a0, a1):
        for col, lw in ((INK, 15), (hex_rgb("#FF6A1F"), 8), ((1.0, 0.75, 0.5), 2.5)):
            ctx.save()
            ctx.translate(cx, cy)
            ctx.rotate(th)
            ctx.scale(rx, ry)
            ctx.new_path()
            ctx.arc(0, 0, 1, a0, a1)
            ctx.restore()
            ctx.set_source_rgb(*col)
            ctx.set_line_width(lw)
            ctx.stroke()

    def draw_net(self, ctx, t, d, cx, cy, rx, ry, th):
        sw = 6.0 * math.sin(t * 3.1) + 40.0 * th
        n = 10
        ctx.set_source_rgba(0.97, 0.97, 1.0, 0.85)
        ctx.set_line_width(2.5)
        tops = [(cx + rx * math.cos(TAU * i / n), cy + ry * math.sin(TAU * i / n)) for i in range(n)]
        bots = [(cx + 0.55 * rx * math.cos(TAU * i / n) + sw, cy + 0.42 * S + 0.5 * ry * math.sin(TAU * i / n))
                for i in range(n)]
        for i in range(n):
            j = (i + 1) % n
            for (a, b) in ((tops[i], bots[j]), (tops[j], bots[i])):
                ctx.move_to(*a)
                ctx.line_to(*b)
        ctx.stroke()

    def draw_flock(self, ctx, t, d, th, fl):
        s = BODY * S
        for i in self.order:
            sl = self.slots[i]
            ta = sl["ta"]
            if t < ta - 0.6:
                continue
            px, py = self.P(sl["x"], sl["y"], th, fl)
            if d > 0.12:                                      # everyone bolts when it tips, right and low,
                u = d - 0.12 - 0.002 * i                      # away from the answer text
                if u > 0:
                    vx = 900 + 900 * abs(sl["fx"])
                    x = px + vx * u
                    y = py + (80 * sl["fy"] - 40) * u + 60 * u * u
                    draw_pigeon(ctx, x, y, s, 1 if vx > 0 else -1, flap=d * 38 + sl["ph"])
                    continue
            u = (t - (ta - 0.6)) / 0.6
            if u < 1.0 and d < 0:                             # flying in
                x0 = -120.0 if sl["side"] < 0 else W + 120.0
                y0 = py - 420 - 200 * sl["fy"]
                q = ease_out(u, 1.6)
                x = lerp(x0, px, q)
                y = lerp(y0, py, q) - 120 * math.sin(math.pi * q) * (1 - q)
                draw_pigeon(ctx, x, y, s, 1 if sl["side"] < 0 else -1, flap=t * 40 + sl["ph"])
                continue
            bob = 0.0
            hb = math.sin(t * 2.3 + sl["ph"] * 3)
            if hb > 0.92:
                bob = 6.0 * (hb - 0.92) / 0.08
            age = t - ta
            if 0 <= age < 0.25:                               # landing flare
                draw_pigeon(ctx, px, py, s, sl["face"], flap=1.4 + age * 8)
                continue
            ctx.save()
            ctx.translate(px, py)
            ctx.rotate(th * 0.7)
            draw_pigeon(ctx, 0, 0, s, sl["face"], bob=bob)
            ctx.restore()

    # ------------------------------------------------------------ text
    QY = 376.0                                              # two-line question, counter lower in the sky (CY)
    CY = 630.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.62, self.T_TOTAL - 0.42)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 840.0, 84.0)
            font.draw(ctx, self.QUESTION[0], self.HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, self.QY + sz * 1.08, sz, hex_rgb("#FF9EC4"), anchor="c",
                      alpha=aq, stroke=INK, stroke_w=13, shadow=7)
        if d > 0.10:                                        # the why slides in from the left, two lines
            a = ramp(d, 0.10, 0.24) * self.tail(t)
            sz = self._fit(font, self.WHY, 840.0, 70.0)
            dx = -25.0 * (1.0 - ease_out(ramp(d, 0.10, 0.40), 2))
            for j, line in enumerate(self.WHY):
                font.draw(ctx, line, self.HX + dx, self.QY + j * sz * 1.12, sz, GOLD if j == 0 else CREAM,
                          anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)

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
        col = mix(CREAM, hex_rgb("#FF9EC4"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.16 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(CX, self.CY)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 300, (1.0, 0.78, 0.3), ta * 0.45 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        txt = f"{n:,}"
        w = font.width(txt, 118)
        unit = self.UNIT[0] if n == 1 else self.UNIT[1]
        wu = font.width(unit, 54, 3.0)
        x0 = -(w + 22 + wu) / 2
        font.draw(ctx, txt, x0, 0, 118, col, anchor="l", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, unit, x0 + w + 22, 0, 54, CREAM, anchor="l", alpha=ta, stroke=INK, stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def flaps(self, rng, n, rate=0.055):
        out = np.zeros(int((n * rate + 0.1) * au.SR))
        for j in range(n):
            b = au.noise(rng, 0.05, 700, 3200) * np.exp(-np.arange(int(0.05 * au.SR)) / au.SR / 0.015)
            i = int(j * rate * au.SR)
            out[i:i + len(b)] += b
        return out

    def event_sound(self, i, t, k, rng):
        """Each flock: wing flutter as it lands (busier as the flocks grow), a soft coo and a marimba step."""
        out = [(self.flaps(rng, 3 + int(4 * k)), 0.12 + 0.10 * k, rng.uniform(-0.5, 0.5), -0.25),
               (au.clap(rng, 0.10), 0.25 + 0.55 * k, -0.2 if i % 2 else 0.2, -0.01)]
        if i % 3 == 0:
            f = 380 + 60 * rng.random()
            out.append((au.glide(f, f * 0.82, 0.22, decay=0.12, harm=0.6), 0.05 + 0.04 * k, rng.uniform(-0.3, 0.3),
                        0.02))
        scale = (0, 2, 5, 7, 9)
        step = scale[i % 5] + 12 * ((i // 5) % 3)
        out.append((au.marimba(au.hz(self.ROOT + 12 + step + int(5 * k)), 0.25), 0.07 + 0.07 * k,
                    -0.3 if i % 2 else 0.3, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        sr = au.SR
        for i, t0 in enumerate(WOBBLES):                       # each landing: groan, slosh, rattle
            k = (i + 1) / len(WOBBLES)
            au.place(fx, au.glide(190 - 40 * k, 140 - 40 * k, 0.40, decay=0.2, harm=0.9), t0 + 0.02,
                     0.14 + 0.20 * k, 0.1)
            sl = au.swept_noise(rng, 0.45, 300, 900) * np.exp(-np.arange(int(0.45 * sr)) / sr / 0.2)
            au.place(fx, sl, t0 + 0.08, 0.10 + 0.12 * k, -0.3)
            for j in range(3 + int(4 * k)):                    # backboard and rim rattle at the shudder peaks
                au.place(fx, au.tick(1400 + 900 * rng.random(), 0.05), t0 + 0.10 + 0.07 * j, 0.10 + 0.25 * k, 0.35)
            au.place(fx, au.bell(au.hz(64 + int(4 * k)), 0.5), t0 + 0.12, 0.05 + 0.08 * k, 0.4)
        T = self.T_REV
        au.place(fx, au.glide(170, 95, 0.5, decay=0.25, harm=0.9), T, 0.30)
        au.place(fx, self.flaps(rng, 18, 0.03), T + 0.12, 0.32, 0.0)
        au.place(fx, self.flaps(rng, 10, 0.04), T + 0.16, 0.20, 0.6)
        au.place(fx, self.flaps(rng, 10, 0.04), T + 0.14, 0.20, -0.6)
        au.place(fx, au.boom(rng, 1.0, 120.0, 40.0), T + 0.72, 0.45)
        au.place(fx, au.tick(900, 0.08), T + 0.72, 0.25)
        for j, off in enumerate((0, 4, 7, 12, 16, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.3), T + 0.03 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((79, 83, 86, 91)):
            au.place(fx, au.bell(au.hz(m_), 1.0), T + 0.25 + 0.07 * j, 0.08)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Pigeons Keep Landing... When Will the Basketball Hoop Tip?"
        assert len(title) <= 60
        desc = (
            "Under or over 400 birds before it tips? \U0001F447\n"
            "City pigeons of 0.35 kg each pile onto the rim of a portable basketball hoop and onto each other. The rim sits "
            "0.85 m out past the front edge of the base, which is held down by 35 gallons of water (132 kg, 0.55 m behind that edge) "
            "plus the 55 kg hoop itself (0.15 m behind). "
            "It tips once the pigeons' weight times their reach beats the base's, assuming every bird "
            "sits still.\n"
            "Made by Predixel: I filled the base to the usual 35 gallons and counted every bird right at the rim, "
            "then wrote the birds, the hoop and every coo and thud myself in code, no clips or stock sounds.\n"
            "New How Many? every day. Tomorrow: a new giant thing against a crowd of small ones.\n"
            "#simulation #satisfying #pigeons")
        pinned = ("Under or over 400 birds? Lock it in before the base lifts \U0001F426 "
                  "Then tell us what the pigeons should try to tip over next.")
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt
        return dict(
            title=title,
            description=desc,
            tags=["pigeons", "basketball hoop", "portable basketball hoop", "how many pigeons", "torque",
                  "center of mass", "tipping point", "physics", "physics simulation", "prediction", "satisfying",
                  "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of cartoon pigeons, a basketball hoop "
                                              "and a court, nothing realistic that could be mistaken for real "
                                              "people, places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
