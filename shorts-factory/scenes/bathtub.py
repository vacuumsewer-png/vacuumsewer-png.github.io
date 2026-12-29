"""BATHTUB OVERFLOW (SCALE family): how many bowling balls until a filled bathtub spills over?

A classic white clawfoot tub, shown in cut-away, is already filled with water. Bowling balls drop in one at a time,
then in pairs; every ball splashes in, sinks to the pile and the water line rises by exactly the volume the ball
pushes out. The water reaches the rim and spills only when the honest displacement says so (the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * ball: regulation bowling ball, 8.5 in (21.6 cm) across -> volume pi/6 x 0.216^3 = 5.28 L;
    a 16 lb (7.26 kg) ball has density 1.38 kg/L, so it sinks and pushes out its whole submerged volume;
  * tub: classic 60 x 30 in clawfoot; inside 1.10 x 0.46 m at the floor widening to 1.37 x 0.61 m at the rim,
    0.40 m deep, 72% of that box after the rounded ends and curved sides -> 191 L up to the rim;
  * start: filled 11 in (27.9 cm) deep -> 123 L of water, 67.8 L of room left;
  * the balls pile honestly: 10 slots on the floor (5 along x 2 across), 4 nested in the hollows on top; the water
    level each frame is solved from V_tub(h) - (submerged volume of every ball at its current position) = V_water;
  * answer = the first ball count whose settled pile lifts the water to the rim (= ceil(67.8 / 5.28)).
The seed only changes cosmetics (ball colors, landing order, splash droplets). Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lighten, mix, ramp
from engine.scale import H, W, ScaleScene

# ---------------------------------------------------------------------- physics
D_BALL = 0.216                       # m (8.5 in)
R_BALL = D_BALL / 2
V_BALL = math.pi / 6 * D_BALL ** 3   # m^3
BALL_KG = 7.26                       # 16 lb
L_BOT, L_TOP, W_BOT, W_TOP = 1.10, 1.37, 0.46, 0.61
DEPTH = 0.40                         # interior floor to rim
ROUND = 0.72                         # share of the tapered box the rounded tub really holds
FILL_H = 11 * 0.0254                 # 11 in of water to start


def tub_vol(h):
    """Interior volume (m^3) up to height h above the interior floor (continues the taper above the rim)."""
    a, b = L_BOT, (L_TOP - L_BOT) / DEPTH
    c, d = W_BOT, (W_TOP - W_BOT) / DEPTH
    return ROUND * (a * c * h + (a * d + b * c) * h * h / 2 + b * d * h ** 3 / 3)


def cap(depth):
    """Submerged volume of a ball whose bottom is `depth` below the water line."""
    q = min(max(depth, 0.0), D_BALL)
    return math.pi * q * q * (3 * R_BALL - q) / 3


V_RIM = tub_vol(DEPTH)
V_WATER = tub_vol(FILL_H)

# pile slots (x along the tub, y = ball center above the interior floor, z = across; + is toward the camera)
SLOTS = [(x, R_BALL, z) for z in (-0.108, 0.108) for x in (-0.432, -0.216, 0.0, 0.216, 0.432)]
SLOTS += [(x, R_BALL + D_BALL / math.sqrt(2), 0.0) for x in (-0.324, -0.108, 0.108, 0.324)]


def solve_level(ys):
    """Water height above the interior floor, given the centers (above the floor) of all balls in the tub."""
    lo, hi = 0.0, DEPTH + 0.3
    for _ in range(40):
        h = 0.5 * (lo + hi)
        v = tub_vol(h) - sum(cap(h - (y - R_BALL)) for y in ys)
        if v > V_WATER:
            hi = h
        else:
            lo = h
    return 0.5 * (lo + hi)


def _answer():
    for n in range(1, len(SLOTS) + 1):
        if solve_level([s[1] for s in SLOTS[:n]]) >= DEPTH:
            return n
    raise ValueError("pile does not fit")


ANSWER = _answer()
assert ANSWER == math.ceil((V_RIM - V_WATER) / V_BALL)          # every ball fully submerged at the rim

# ---------------------------------------------------------------------- layout (world metres, y up, floor = 0)
YF = 0.38                    # interior floor
YR = YF + DEPTH              # rim (inner edge) = overflow level
LIP = YR + 0.025             # top of the rolled rim
HL0, HL1 = L_BOT / 2, L_TOP / 2
RC = 0.10                    # interior bottom corner radius
Y_REL = 1.06                 # where balls are let go
G = 9.81
# landing times (ball hits the water); pairs land 0.12 s apart; the last one is the reveal
LAND = [0.22, 2.5, 4.6, 6.6, 8.5, 10.3, 12.0, 13.8, 13.92, 15.7, 15.82, 18.0, 22.2]
COLS = [hex_rgb(c) for c in ("#C8102E", "#1F4FD8", "#7B2FBE", "#0E9F6E", "#F26B1D", "#13A3B5", "#D6338A",
                             "#2A2D3A", "#E0A21B")]
WHITE = (0.97, 0.97, 0.96)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def half_len(y):
    return HL0 + (HL1 - HL0) * (y - YF) / DEPTH


def norm(x):
    return x / max(1e-9, np.abs(x).max())


def interior_path(ctx, top=YR):
    k = (HL1 - HL0) / DEPTH
    ctx.new_path()
    ctx.move_to(-HL0 + RC, YF)
    ctx.line_to(HL0 - RC, YF)
    ctx.curve_to(HL0 - 0.3 * RC, YF, HL0 + k * 0.4 * RC, YF + 0.45 * RC, HL0 + k * RC, YF + RC)
    ctx.line_to(half_len(top), top)
    ctx.line_to(-half_len(top), top)
    ctx.line_to(-HL0 - k * RC, YF + RC)
    ctx.curve_to(-HL0 - k * 0.4 * RC, YF + 0.45 * RC, -HL0 + 0.3 * RC, YF, -HL0 + RC, YF)
    ctx.close_path()


def outer_path(ctx):
    ctx.new_path()
    ctx.move_to(0.755, YR - 0.01)
    ctx.curve_to(0.745, 0.52, 0.68, 0.29, 0.44, 0.262)
    ctx.line_to(-0.44, 0.262)
    ctx.curve_to(-0.68, 0.29, -0.745, 0.52, -0.755, YR - 0.01)
    ctx.close_path()


def draw_foot(ctx, x, shade):
    s = 1 if x > 0 else -1
    g = cairo.LinearGradient(x - 0.06, 0, x + 0.06, 0)
    g.add_color_stop_rgb(0, *darken((0.86, 0.66, 0.28), 0.35 + shade))
    g.add_color_stop_rgb(0.45, *lighten((0.86, 0.66, 0.28), 0.35 - shade))
    g.add_color_stop_rgb(1, *darken((0.86, 0.66, 0.28), 0.45 + shade))
    ctx.new_path()
    ctx.move_to(x - 0.07 * s, 0.33)
    ctx.curve_to(x - 0.05 * s, 0.22, x - 0.01 * s, 0.14, x + 0.025 * s, 0.07)
    ctx.line_to(x + 0.075 * s, 0.07)
    ctx.curve_to(x + 0.05 * s, 0.15, x + 0.06 * s, 0.24, x + 0.09 * s, 0.33)
    ctx.close_path()
    ctx.set_source(g)
    ctx.fill()
    for j, ox in enumerate((-0.035, 0.0, 0.035)):                  # ball and claw
        ctx.arc(x + 0.05 * s + ox, 0.032, 0.032 if j == 1 else 0.026, 0, TAU)
        ctx.set_source(g)
        ctx.fill()


def draw_ball(ctx, x, y, r, col, ang, alpha=1.0):
    """Glossy bowling ball in screen px."""
    ctx.save()
    ctx.translate(x, y)
    ctx.push_group()
    g = cairo.RadialGradient(-0.35 * r, -0.4 * r, 0.05 * r, 0, 0, 1.05 * r)
    g.add_color_stop_rgb(0, *lighten(col, 0.55))
    g.add_color_stop_rgb(0.45, *col)
    g.add_color_stop_rgb(1, *darken(col, 0.62))
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source(g)
    ctx.fill()
    ctx.save()                                                    # marbled swirl
    ctx.arc(0, 0, r, 0, TAU)
    ctx.clip()
    ctx.rotate(ang * 0.7)
    ctx.set_line_width(0.09 * r)
    ctx.set_source_rgba(*lighten(col, 0.4), 0.22)
    ctx.arc(0.25 * r, 0.1 * r, 0.75 * r, 2.2, 4.4)
    ctx.stroke()
    ctx.arc(-0.3 * r, 0.3 * r, 0.6 * r, 5.0, 7.0)
    ctx.stroke()
    ctx.restore()
    ctx.save()                                                    # finger holes
    ctx.rotate(ang)
    for hx, hy, hr in ((0.0, -0.36, 0.13), (-0.17, 0.08, 0.11), (0.17, 0.08, 0.11)):
        hg = cairo.RadialGradient(hx * r, (hy - 0.03) * r, 0, hx * r, hy * r, hr * r)
        hg.add_color_stop_rgb(0, 0.02, 0.02, 0.03)
        hg.add_color_stop_rgb(0.75, 0.06, 0.06, 0.08)
        hg.add_color_stop_rgb(1, *darken(col, 0.3))
        ctx.save()
        ctx.translate(hx * r, hy * r)
        ctx.scale(1.0, 0.9)
        ctx.arc(0, 0, hr * r, 0, TAU)
        ctx.restore()
        ctx.set_source(hg)
        ctx.fill()
    ctx.restore()
    ctx.save()                                                    # specular highlights
    ctx.translate(-0.38 * r, -0.45 * r)
    ctx.rotate(-0.6)
    ctx.scale(0.30 * r, 0.15 * r)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source_rgba(1, 1, 1, 0.75)
    ctx.fill()
    ctx.arc(0, 0, 0.92 * r, 0.25, 1.35)
    ctx.set_line_width(0.06 * r)
    ctx.set_source_rgba(1, 1, 1, 0.22)
    ctx.stroke()
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_line_width(max(1.0, 0.025 * r))
    ctx.set_source_rgba(0, 0, 0, 0.45)
    ctx.stroke()
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(alpha)
    ctx.restore()


def draw_duck(ctx, x, y, sc, tilt):
    """Rubber duck in screen px, (x, y) = waterline center, sc = px per metre."""
    u = 0.17 * sc
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(tilt)
    yel = (1.0, 0.82, 0.12)
    g = cairo.RadialGradient(-0.2 * u, -0.45 * u, 0.05 * u, 0, -0.2 * u, 0.8 * u)
    g.add_color_stop_rgb(0, *lighten(yel, 0.5))
    g.add_color_stop_rgb(1, *darken(yel, 0.3))
    ctx.save()
    ctx.translate(0, -0.15 * u)
    ctx.scale(0.62 * u, 0.36 * u)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.move_to(0.55 * u, -0.25 * u)
    ctx.line_to(0.78 * u, -0.48 * u)
    ctx.line_to(0.45 * u, -0.40 * u)
    ctx.close_path()
    ctx.set_source(g)
    ctx.fill()
    ctx.arc(-0.30 * u, -0.62 * u, 0.27 * u, 0, TAU)
    ctx.set_source(g)
    ctx.fill()
    ctx.move_to(-0.52 * u, -0.66 * u)
    ctx.curve_to(-0.75 * u, -0.66 * u, -0.80 * u, -0.56 * u, -0.70 * u, -0.52 * u)
    ctx.line_to(-0.50 * u, -0.56 * u)
    ctx.close_path()
    ctx.set_source_rgb(1.0, 0.45, 0.10)
    ctx.fill()
    ctx.arc(-0.37 * u, -0.70 * u, 0.045 * u, 0, TAU)
    ctx.set_source_rgb(0.05, 0.05, 0.08)
    ctx.fill()
    ctx.restore()


# ---------------------------------------------------------------------- the scene
class Scene(ScaleScene):
    QUESTION = ("HOW MANY BOWLING BALLS", "UNTIL IT OVERFLOWS?")
    UNIT = ("BOWLING BALL", "BOWLING BALLS")
    WHY = ("Each ball pushes out", "1.4 gallons of water")
    T_TOTAL = 25.0
    T_REV = LAND[-1]
    GY = 1420.0
    AX = 505.0
    S0 = 600.0
    ROOT = 43
    EQ = ((50, -12.0), (120, -6.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        assert len(LAND) == ANSWER
        rng = np.random.default_rng(seed * 13 + 7)
        order = list(rng.permutation(10)) + list(10 + rng.permutation(4))
        self.slot = [SLOTS[i] for i in order[:ANSWER]]
        cidx = rng.permutation(len(COLS))
        self.col = [COLS[cidx[i % len(COLS)]] for i in range(ANSWER)]
        self.spin = rng.uniform(-1, 1, ANSWER) * 2.5
        self.ang0 = rng.uniform(0, TAU, ANSWER)
        # counter events: frame 0 shows 0; pairs count as one event of +2
        ev_t, ev_c = [0.0], [0]
        for i, tl in enumerate(LAND):
            if i > 0 and tl - LAND[i - 1] < 0.2:
                ev_c[-1] += 1
            else:
                ev_t.append(tl)
                ev_c.append(ev_c[-1] + 1)
        self.ev_t, self.ev_c = ev_t, ev_c
        # release / appear times from the water level just before each ball
        self.rel, self.app, self.lev_before = [], [], []
        for i, tl in enumerate(LAND):
            h = solve_level([s[1] for s in self.slot[:i]])
            self.lev_before.append(h)
            fall = math.sqrt(2 * max(0.02, Y_REL - R_BALL - (YF + h)) / G)
            self.rel.append(tl - fall)
            self.app.append(self.rel[-1] - (1.9 if i == ANSWER - 1 else 0.5))
        self.splash = []          # per ball: droplets (vx, vy, size)
        for i in range(ANSWER):
            n = 12 if i < ANSWER - 1 else 46
            big = 1.0 if i < ANSWER - 1 else 2.2
            self.splash.append([(rng.normal(0, 0.55 * big), rng.uniform(0.9, 2.1) * big, rng.uniform(0.6, 1.4))
                                for _ in range(n)])
        settled = [solve_level([s[1] for s in self.slot[:n]]) for n in range(ANSWER + 1)]
        self.stats = self.base_drama(
            ball_d_in=8.5, ball_l=round(V_BALL * 1000, 2), ball_kg=BALL_KG, tub_rim_l=round(V_RIM * 1000, 1),
            fill_in=11, water_l=round(V_WATER * 1000, 1), room_l=round((V_RIM - V_WATER) * 1000, 1),
            gap_below_rim_mm_before_last=round((DEPTH - settled[ANSWER - 1]) * 1000, 1),
            levels_cm=[round(100 * x, 1) for x in settled],
            note="answer = ceil((V_rim - V_water) / V_ball), checked with the honest pile and submerged-cap solver")

    def count_f(self, t):
        e = self.event_index(t)
        if e <= 0:
            return 0.0
        return super().count_f(t)

    # ------------------------------------------------------------ state
    def world_height(self, t):
        return 1.2

    def scale(self, t):
        k = ease_in_out(clamp(t / 18.0))
        k2 = ease_in_out(ramp(t, 18.0, self.T_REV))
        intro = 0.03 * (1.0 - ease_out(clamp(t / 0.9), 2))
        return self.S0 * (1.0 + 0.022 * k + 0.018 * k2 + intro)

    def ball_pos(self, i, t):
        """(x, y_center, z, angle, alpha, size) in world units, or None if not visible yet."""
        if t < self.app[i]:
            return None
        x, sy, z = self.slot[i]
        ang = self.ang0[i]
        if t < self.rel[i]:
            a = ease_out_back(clamp((t - self.app[i]) / 0.3), 2.0)
            hov = t - self.app[i]
            trem = 0.0
            if i == ANSWER - 1:
                trem = 0.006 * ramp(hov, 0.3, 1.9) * math.sin(hov * 40.0)
            return x + trem, Y_REL + 0.01 * math.sin(hov * 6.0), z, ang + 0.3 * math.sin(hov * 3.0), clamp(a * 3), a
        tf = t - self.rel[i]
        tl = LAND[i] - self.rel[i]
        if tf < tl:
            return x, Y_REL - 0.5 * G * tf * tf, z, ang + self.spin[i] * tf, 1.0, 1.0
        y_e = Y_REL - 0.5 * G * tl * tl
        u = clamp((t - LAND[i]) / 0.6)
        y = y_e + (YF + sy - y_e) * ease_out(u, 2.2)
        settle = 0.012 * math.sin(clamp((t - LAND[i] - 0.6) / 0.25) * math.pi) if u >= 1 else 0.0
        return x, y + settle, z, ang + self.spin[i] * (tl + 0.4 * ease_out(u, 2)), 1.0, 1.0

    def level(self, t):
        ys = []
        for i in range(ANSWER):
            p = self.ball_pos(i, t)
            if p is not None:
                ys.append(p[1] - YF)
        return solve_level(ys)

    def surface(self, t, xs, h):
        """Surface heights (world y) at xs, given the mean level h above the interior floor."""
        y = np.full(len(xs), YF + h)
        for i in range(ANSWER):
            age = t - LAND[i]
            if age < 0 or age > 3.0:
                continue
            a = (0.030 if i < ANSWER - 1 else 0.06) * math.exp(-age / 0.7)
            dx = np.abs(xs - self.slot[i][0])
            front = 0.75 * age
            y += a * np.cos(22 * dx - 15 * age) * np.exp(-((dx - front) / 0.22) ** 2)
        k = self.progress(t)
        y += 0.004 * np.sin(3.1 * xs + 2.3 * t) + 0.003 * k * np.sin(9.0 * xs - 11.0 * t)
        if t < self.T_REV:
            y = np.minimum(y, YR - 0.0035)                               # no spill before the reveal
        else:
            d = t - self.T_REV
            bulge = 0.05 * math.sin(math.pi * clamp(d / 0.9)) + 0.01 * (1 - ramp(d, 0.9, 2.0))
            y = np.maximum(y, YR + bulge * np.exp(-((xs / 0.9) ** 2)) * 0.3) + bulge * 0.4
        return y

    # ------------------------------------------------------------ backdrop: bathroom, cool -> warm
    def draw_sky(self, ctx, t, s):
        k = self.warmth(t)
        z = (s / self.S0) ** 0.6
        paint_top = mix(hex_rgb("#5E86A3"), hex_rgb("#C77B52"), k)
        paint_bot = mix(hex_rgb("#8FB2C8"), hex_rgb("#E8AE7E"), k)
        g = cairo.LinearGradient(0, 0, 0, self.GY)
        g.add_color_stop_rgb(0, *paint_top)
        g.add_color_stop_rgb(1, *paint_bot)
        ctx.set_source(g)
        ctx.rectangle(0, 0, W, self.GY + 1)
        ctx.fill()
        # subway tile wainscot up to 1.25 m
        ty = self.GY - 1.25 * s
        tile = mix(hex_rgb("#E3EEF3"), hex_rgb("#F6E2CB"), k)
        g = cairo.LinearGradient(0, ty, 0, self.GY)
        g.add_color_stop_rgb(0, *tile)
        g.add_color_stop_rgb(1, *darken(tile, 0.12))
        ctx.set_source(g)
        ctx.rectangle(0, ty, W, self.GY - ty)
        ctx.fill()
        th, tw = 0.075 * s, 0.15 * s
        ctx.set_source_rgba(*darken(tile, 0.25), 0.8)
        ctx.set_line_width(max(1.0, 0.004 * s))
        y = self.GY
        row = 0
        while y > ty:
            ctx.move_to(0, y)
            ctx.line_to(W, y)
            off = (row % 2) * tw / 2
            x = self.AX - (self.AX // tw + 1) * tw + off
            while x < W:
                ctx.move_to(x, y)
                ctx.line_to(x, max(ty, y - th))
                x += tw
            y -= th
            row += 1
        ctx.stroke()
        ctx.rectangle(0, ty - 0.03 * s, W, 0.03 * s)                 # cap rail
        ctx.set_source_rgb(*mix(tile, (1, 1, 1), 0.4))
        ctx.fill()
        ctx.rectangle(0, ty, W, 0.006 * s)
        ctx.set_source_rgba(0, 0, 0, 0.15)
        ctx.fill()
        # warm lamp glow grows with the build
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 900, 380 + 120 * (1 - z), 820, mix((0.75, 0.85, 1.0), (1.0, 0.70, 0.35), k), 0.10 + 0.26 * k)
        ctx.restore()

    def draw_ground(self, ctx, t, s):
        k = self.warmth(t)
        gy = self.GY
        a = mix(hex_rgb("#D9DEE3"), hex_rgb("#EAD9C3"), k)
        b = mix(hex_rgb("#5A6573"), hex_rgb("#6B5646"), k)
        ctx.rectangle(0, gy, W, H - gy)
        ctx.set_source_rgb(*a)
        ctx.fill()
        # checker floor in simple perspective
        rows = []
        y, dy = gy, 0.05 * s
        while y < H:
            rows.append((y, dy))
            y += dy
            dy *= 1.35
        for r, (y0, h) in enumerate(rows):
            wtile = 0.16 * s
            x0 = self.AX - (self.AX // wtile + 1) * wtile
            j = 0
            x = x0
            while x < W:
                if (j + r) % 2 == 0:
                    ctx.rectangle(x, y0, wtile, h)
                x += wtile
                j += 1
        ctx.set_source_rgb(*b)
        ctx.fill()
        g = cairo.LinearGradient(0, gy, 0, H)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.25)
        g.add_color_stop_rgba(0.2, 0, 0, 0, 0.0)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.35)
        ctx.set_source(g)
        ctx.rectangle(0, gy, W, H - gy)
        ctx.fill()
        ctx.rectangle(0, gy - 0.07 * s, W, 0.07 * s)                 # baseboard
        ctx.set_source_rgb(*mix((0.93, 0.94, 0.95), (0.96, 0.90, 0.82), k))
        ctx.fill()
        ctx.rectangle(0, gy - 2, W, 3)
        ctx.set_source_rgba(0, 0, 0, 0.3)
        ctx.fill()

    def draw_flash(self, ctx, t, s, d):
        a = math.exp(-d / 0.12)
        if a < 0.01:
            return
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        x, y = self.to_screen(0.0, 0.85, s)
        glow(ctx, x, y, 1100, (0.85, 0.95, 1.0), 0.85 * a)
        ctx.set_source_rgba(0.92, 0.97, 1.0, 0.30 * math.exp(-d / 0.06))
        ctx.paint()
        ctx.restore()

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        amp = 0.0
        if 0 <= d < 0.9:
            amp = 16.0 * math.exp(-d / 0.2)
        elif d < 0 and t > 18.3:
            amp = 1.0 + 2.5 * ramp(t, 18.3, self.T_REV)
        if amp > 0.05:
            ctx.save()
            ctx.translate(W / 2, H / 2)
            ctx.scale(1.02, 1.02)
            ctx.translate(-W / 2 + amp * math.sin(t * 93.0), -H / 2 + amp * math.cos(t * 71.0))
            super().draw(ctx, t, res)
            ctx.restore()
        else:
            super().draw(ctx, t, res)

    def draw_counter(self, ctx, font, t, d):
        if d < 0 and t > 9.0:                                        # heartbeat, faster toward the end
            k = ramp(t, 9.0, self.T_REV)
            f = 1.2 + 3.0 * k
            ph = (t * f) % 1.0
            p = 1.0 + (0.015 + 0.05 * k) * math.exp(-ph / 0.12)
            ctx.save()
            ctx.translate(self.HX, 600)
            ctx.scale(p, p)
            ctx.translate(-self.HX, -600)
            super().draw_counter(ctx, font, t, d)
            ctx.restore()
        else:
            super().draw_counter(ctx, font, t, d)

    def draw_world(self, ctx, t, s, res):
        d = t - self.T_REV
        h = self.level(t)
        xs = np.linspace(-HL1 - 0.05, HL1 + 0.05, 90)
        ys = self.surface(t, xs, min(h, DEPTH))
        balls = [(i, self.ball_pos(i, t)) for i in range(ANSWER)]
        balls = [(i, p) for i, p in balls if p is not None]
        # floor shadow
        ctx.save()
        self.world_ctx(ctx, s)
        g = cairo.RadialGradient(0, 0, 0.1, 0, 0, 0.95)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.45)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.save()
        ctx.scale(1.0, 0.10)
        ctx.arc(0, 0, 0.95, 0, TAU)
        ctx.restore()
        ctx.set_source(g)
        ctx.fill()
        # back feet, shell, front feet
        draw_foot(ctx, -0.47, 0.2)
        draw_foot(ctx, 0.47, 0.2)
        outer_path(ctx)
        g = cairo.LinearGradient(0, 0.26, 0, YR)
        g.add_color_stop_rgb(0, 0.70, 0.73, 0.76)
        g.add_color_stop_rgb(0.35, 0.93, 0.94, 0.95)
        g.add_color_stop_rgb(0.8, 1.0, 1.0, 1.0)
        g.add_color_stop_rgb(1, 0.90, 0.91, 0.93)
        ctx.set_source(g)
        ctx.fill()
        draw_foot(ctx, -0.53, 0.0)
        draw_foot(ctx, 0.53, 0.0)
        # interior far wall (cut-away)
        interior_path(ctx)
        g = cairo.LinearGradient(0, YF, 0, YR)
        g.add_color_stop_rgb(0, 0.66, 0.71, 0.76)
        g.add_color_stop_rgb(0.6, 0.86, 0.89, 0.92)
        g.add_color_stop_rgb(1, 0.95, 0.96, 0.97)
        ctx.set_source(g)
        ctx.fill()
        ctx.restore()
        # balls: back row, nested layer, front row, then the falling ones
        def depth_key(ip):
            i, p = ip
            return (p[1] > YR + 0.02, p[2], -p[1])
        for i, p in sorted(balls, key=depth_key):
            x, y, z, ang, al, sz = p
            yy = y - 0.22 * z                                          # elevated camera: back row sits higher
            sx, sy = self.to_screen(x + 0.06 * z, yy, s)
            shade = 0.10 if z < 0 else 0.0
            draw_ball(ctx, sx, sy, R_BALL * s * sz, darken(self.col[i], shade), ang, al)
        # water body over the balls (tints what is submerged)
        ctx.save()
        self.world_ctx(ctx, s)
        interior_path(ctx, top=YR + 0.2)
        ctx.clip()
        ctx.new_path()
        ctx.move_to(xs[0], YF - 0.05)
        for x, y in zip(xs, ys):
            ctx.line_to(x, y)
        ctx.line_to(xs[-1], YF - 0.05)
        ctx.close_path()
        k = self.warmth(t)
        g = cairo.LinearGradient(0, YF, 0, YR)
        g.add_color_stop_rgba(0, *mix((0.10, 0.40, 0.72), (0.12, 0.42, 0.62), k), 0.36)
        g.add_color_stop_rgba(1, *mix((0.35, 0.72, 0.95), (0.42, 0.76, 0.90), k), 0.30)
        ctx.set_source(g)
        ctx.fill()
        ctx.new_path()                                                 # surface sheen (seen slightly from above)
        for j, (x, y) in enumerate(zip(xs, ys)):
            (ctx.move_to if j == 0 else ctx.line_to)(x, y)
        for x, y in zip(xs[::-1], ys[::-1]):
            ctx.line_to(x, y - 0.022)
        ctx.close_path()
        ctx.set_source_rgba(0.75, 0.92, 1.0, 0.55)
        ctx.fill()
        ctx.new_path()
        for j, (x, y) in enumerate(zip(xs, ys)):
            (ctx.move_to if j == 0 else ctx.line_to)(x, y)
        ctx.set_line_width(0.006)
        ctx.set_source_rgba(1, 1, 1, 0.85)
        ctx.stroke()
        ctx.restore()
        # cut section band (porcelain thickness) and the rolled rim
        ctx.save()
        self.world_ctx(ctx, s)
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        outer_path(ctx)
        ctx.new_sub_path()
        kk = (HL1 - HL0) / DEPTH
        ctx.move_to(-HL0 + RC, YF)
        ctx.line_to(HL0 - RC, YF)
        ctx.curve_to(HL0 - 0.3 * RC, YF, HL0 + kk * 0.4 * RC, YF + 0.45 * RC, HL0 + kk * RC, YF + RC)
        ctx.line_to(HL1, YR - 0.01)
        ctx.line_to(-HL1, YR - 0.01)
        ctx.line_to(-HL0 - kk * RC, YF + RC)
        ctx.curve_to(-HL0 - kk * 0.4 * RC, YF + 0.45 * RC, -HL0 + 0.3 * RC, YF, -HL0 + RC, YF)
        ctx.close_path()
        g = cairo.LinearGradient(0, 0.26, 0, YR)
        g.add_color_stop_rgb(0, 0.78, 0.80, 0.83)
        g.add_color_stop_rgb(0.5, 0.97, 0.97, 0.98)
        g.add_color_stop_rgb(1, 1.0, 1.0, 1.0)
        ctx.set_source(g)
        ctx.fill()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        interior_path(ctx)
        ctx.set_line_width(0.006)
        ctx.set_source_rgba(0.45, 0.50, 0.56, 0.6)
        ctx.stroke()
        ctx.new_path()                                                 # rolled rim
        rr = (LIP - (YR - 0.012)) / 2
        cy = YR - 0.012 + rr
        ctx.arc(0.775 - rr, cy, rr, -math.pi / 2, math.pi / 2)
        ctx.arc(-0.775 + rr, cy, rr, math.pi / 2, 3 * math.pi / 2)
        ctx.close_path()
        g = cairo.LinearGradient(0, YR - 0.012, 0, LIP)
        g.add_color_stop_rgb(0, 0.80, 0.82, 0.85)
        g.add_color_stop_rgb(0.6, 1.0, 1.0, 1.0)
        g.add_color_stop_rgb(1, 0.90, 0.91, 0.93)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(0.004)
        ctx.set_source_rgba(0.4, 0.45, 0.5, 0.5)
        ctx.stroke()
        # rim marker: the water's gap to the rim reads as a thin dark line
        ctx.restore()
        self.draw_duck_at(ctx, t, s, xs, ys)
        self.draw_splashes(ctx, t, s, ys, xs)
        if d >= 0:
            self.draw_spill(ctx, t, s, d)

    def draw_duck_at(self, ctx, t, s, xs, ys):
        d = t - self.T_REV
        x0 = -0.58
        yw = float(np.interp(x0, xs, ys))
        tilt = 0.12 * math.sin(2.1 * t) + 0.25 * (yw - float(np.interp(x0 + 0.05, xs, ys))) / 0.05
        x, y = x0, yw + 0.004 * math.sin(4.0 * t)
        if d > 0.12:
            u = clamp((d - 0.12) / 0.9)
            y_top = YR + 0.25
            x = x0 + (-0.98 - x0) * u
            y = (1 - u) ** 2 * yw + 2 * u * (1 - u) * y_top + u * u * 0.015
            tilt = -2.2 * ease_out(u, 2) + (0.15 * math.sin(6 * d) if u >= 1 else 0.0)
        sx, sy = self.to_screen(x, y, s)
        draw_duck(ctx, sx, sy, s, tilt)

    def draw_splashes(self, ctx, t, s, ys, xs):
        for i in range(ANSWER):
            age = t - LAND[i]
            if age < 0 or age > 1.4:
                continue
            x0 = self.slot[i][0]
            y0 = float(np.interp(x0, xs, ys))
            big = i == ANSWER - 1
            # crown sheets
            if age < 0.4:
                hh = (0.16 if not big else 0.34) * math.sin(math.pi * age / 0.4)
                for sgn in (-1, 1):
                    ctx.new_path()
                    bx, by = self.to_screen(x0 + sgn * 0.05, y0, s)
                    tx, ty = self.to_screen(x0 + sgn * (0.12 + 0.25 * age), y0 + hh, s)
                    ex, ey = self.to_screen(x0 + sgn * 0.16, y0, s)
                    ctx.move_to(bx, by)
                    ctx.curve_to(bx, by - 0.6 * (by - ty), tx - sgn * 8, ty, tx, ty)
                    ctx.curve_to(tx + sgn * 6, ty + 10, ex, ey - 0.3 * (ey - ty), ex, ey)
                    ctx.close_path()
                    ctx.set_source_rgba(0.85, 0.95, 1.0, 0.75 * (1 - age / 0.4))
                    ctx.fill()
            for vx, vy, sz in self.splash[i]:
                px = x0 + vx * age
                py = y0 + vy * age - 0.5 * G * age * age
                if not big:
                    lim = half_len(YR) - 0.04
                    px = max(-lim, min(lim, px))
                    if py < y0 - 0.01 or py > YR + 0.35:
                        continue
                elif py < 0.01:
                    continue
                sx, sy = self.to_screen(px, py, s)
                r = (0.010 + 0.006 * big) * sz * s
                ctx.arc(sx, sy, r, 0, TAU)
                ctx.set_source_rgba(0.85, 0.95, 1.0, 0.85)
                ctx.fill()

    def draw_spill(self, ctx, t, s, d):
        """Water pours over both ends of the rim and pools on the floor."""
        w = 0.045 * ramp(d, 0.05, 0.25) * (1 - 0.7 * ramp(d, 1.0, 2.2))
        front = ease_out(clamp((d - 0.05) / 0.4), 1.5)
        ctx.save()
        self.world_ctx(ctx, s)
        for sgn in (-1, 1):
            # puddle
            pr = 0.65 * ease_out(clamp((d - 0.3) / 1.6), 2)
            if pr > 0.01:
                ctx.save()
                ctx.translate(sgn * 0.80, 0.0)
                ctx.scale(1.0, 0.09)
                g = cairo.RadialGradient(0, 0, 0.0, 0, 0, pr)
                g.add_color_stop_rgba(0, 0.55, 0.80, 0.98, 0.65)
                g.add_color_stop_rgba(1, 0.55, 0.80, 0.98, 0.0)
                ctx.arc(0, 0, pr, 0, TAU)
                ctx.set_source(g)
                ctx.fill()
                ctx.restore()
            if w <= 0.001:
                continue
            ctx.save()
            y_cut = LIP - (LIP + 0.02) * front
            ctx.rectangle(-2, y_cut, 4, 3)
            ctx.clip()
            ctx.new_path()
            ctx.move_to(sgn * 0.70, LIP + 0.02)
            ctx.curve_to(sgn * 0.84, LIP + 0.03, sgn * 0.80, 0.55, sgn * 0.80, 0.0)
            ctx.set_line_width(w)
            ctx.set_source_rgba(0.40, 0.72, 0.96, 0.85)
            ctx.stroke_preserve()
            ctx.set_line_width(w * 0.3)
            ctx.set_source_rgba(0.9, 0.97, 1.0, 0.8)
            ctx.stroke()
            ctx.restore()
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each ball: a pop when it appears, a splash and a bloop as it hits the water, a deep thunk on the pile.
        Pitch and density rise with the build."""
        out = []
        n = self.ev_c[i] - self.ev_c[i - 1]
        b0 = self.ev_c[i - 1]
        for j in range(n):
            bi = b0 + j
            dt = LAND[bi] - t
            out.append((au.marimba(au.hz(67 + 2 * bi), 0.3), 0.07, 0.2, self.app[bi] - t))
            n_s = int(0.4 * au.SR)
            sp = au.swept_noise(rng, 0.4, 3200 + 1500 * k, 600) * np.exp(-np.arange(n_s) / au.SR / (0.09 + 0.05 * k))
            out.append((norm(sp), 0.34 + 0.12 * k, 0.5 * self.slot[bi][0], dt))
            f0 = 520.0 * 2 ** (0.8 * k)
            out.append((au.glide(f0, f0 * 0.55, 0.12, decay=0.05, harm=0.3), 0.16, 0.0, dt + 0.01))
            f1 = 150.0 * 2 ** (0.7 * k)
            out.append((au.glide(f1, f1 * 0.6, 0.25, decay=0.08, harm=0.7), 0.42 + 0.1 * k, 0.0, dt + 0.5))
            out.append((au.tick(900 + 400 * k, 0.05), 0.12, 0.0, dt + 0.5))
            for q in range(int(2 + 6 * k)):                            # droplets pattering back
                out.append((au.tick(2400 + 2200 * hash1(bi, q), 0.03), 0.05 + 0.04 * k,
                            0.8 * (hash1(q, bi) - 0.5), dt + 0.15 + 0.4 * hash1(bi + 3, q)))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, au.marimba(au.hz(67 + 2 * (ANSWER - 1)), 0.3), self.app[-1], 0.07)
        for j in range(10):                                            # tremble before the last drop
            tj = self.app[-1] + 0.4 + 0.15 * j
            if tj < self.rel[-1]:
                au.place(fx, au.tick(1300 + 60 * j, 0.04), tj, 0.05 + 0.006 * j)
        n = int(2.0 * sr)
        sp = au.swept_noise(rng, 2.0, 3500, 500) * np.minimum(1.0, np.arange(n) / (0.01 * sr))
        sp *= np.exp(-np.arange(n) / sr / 0.7)
        au.place(fx, norm(sp), T, 0.55)
        au.place(fx, au.boom(rng, 1.4, 110.0, 40.0), T, 0.45)
        au.place(fx, au.glide(160.0, 90.0, 0.35, decay=0.12, harm=0.7), T + 0.45, 0.4)
        n = int(1.8 * sr)
        gush = au.noise(rng, 1.8, 300, 2400) * np.minimum(1.0, np.arange(n) / (0.15 * sr))
        gush *= np.exp(-np.arange(n) / sr / 0.9)
        au.place(fx, norm(gush), T + 0.1, 0.25, -0.3)
        au.place(fx, norm(gush[::-1][::-1]), T + 0.12, 0.25, 0.3)
        for j in range(30):
            tj = T + 0.1 + 1.6 * hash1(j, 2.0) ** 1.4
            au.place(fx, au.tick(2000 + 3000 * hash1(j, 5.0), 0.03), tj, 0.10 * (1 - 0.5 * hash1(j, 7.0)),
                     0.9 * (hash1(j, 8.0) - 0.5))
        for j, m_ in enumerate((67, 71, 74, 79)):
            au.place(fx, au.bell(au.hz(m_), 1.6), T + 0.5 + 0.05 * j, 0.10)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Bowling Balls Until the Tub Spills Over? \U0001F3B3"
        assert len(title) <= 60 and str(ANSWER) not in title
        room = (V_RIM - V_WATER) * 1000
        desc = (
            "Over or under 15? Comment your guess \U0001F447\n"
            "A classic clawfoot bathtub is already filled with water. Bowling balls drop in one at a time, then in "
            "pairs. Every ball splashes in, sinks to the pile and lifts the water line. The counter shows every "
            "ball in the tub.\n"
            f"The physics: a 60 x 30 in clawfoot tub holds about {V_RIM * 1000:.0f} L ({V_RIM * 264.17:.1f} gal) "
            f"up to the rim. It starts filled 27.9 cm (11 in) deep, which is {V_WATER * 1000:.0f} L, so "
            f"{room:.1f} L of room is left. A regulation bowling ball is 21.6 cm (8.5 in) across, so it has a "
            f"volume of {V_BALL * 1000:.2f} L. A 7.26 kg (16 lb) ball is denser than water (1.38 kg per liter), so "
            "it sinks and pushes out its full volume (Archimedes). The balls settle in two layers that stay under "
            "the water line, and the water reaches the rim only when their total volume beats the room left. "
            "The rubber duck shows the scale.\n"
            "Made by Predixel: a coded 2D physics simulation. No footage, samples or stock media.\n"
            "#simulation #satisfying #physics")
        return dict(
            title=title,
            description=desc,
            tags=["bowling balls", "bathtub", "overflow", "how many bowling balls", "water displacement",
                  "archimedes", "volume", "clawfoot tub", "scale", "physics simulation", "prediction",
                  "satisfying", "made with code", "simulation", "physics"],
            pinned_comment="Over or under 15 bowling balls before the water spills? \U0001F447 "
                           "Exact number gets a ✅",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon bathtub, bowling balls "
                                              "and a rubber duck; nothing realistic that could be mistaken for real "
                                              "people, places or events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
