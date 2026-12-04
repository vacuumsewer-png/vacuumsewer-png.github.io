"""PING PONG BUS (SCALE family, episode 4): how many ping pong balls does it take to fill a school bus?

Ping pong balls pour from a big hopper through a hatch in the roof of a classic yellow school bus, seen in side
cut-away; the counter climbs; the heap grows under the hatch, spreads to the walls and rises past the window band;
the camera pulls back a little past a kid with a basketball and a car. The bus is full to the roof only when the
ball count equals the honest packing answer.

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * ball: regulation 40 mm table tennis ball -> volume pi/6 x 0.04^3 = 33.5 cm^3;
  * bus interior (full-size school bus): 2.3 m wide x 1.9 m high x 10.5 m long = 45.9 m^3;
  * minus 10% for the bench seats, wheel wells and driver area -> 41.3 m^3 of free space;
  * randomly poured equal spheres settle at random close packing: they fill about 64% of the space;
  * balls = free volume x 0.64 / ball volume ~ 789,000 (exact value in ANSWER).
  * the heap on screen is honest too: the balls pile as a cone at a 25 degree angle of repose under the hatch,
    clipped by the walls and the roof, holding exactly count x ball volume / 0.64 (scaled for the seat allowance).
The seed only changes cosmetics (ball colors, bounce directions). Deterministic.
"""
import bisect
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_out, hex_rgb, lighten, mix, ramp
from engine.scale import H, W, ScaleScene
from scenes.balloonlift import draw_car

# ---------------------------------------------------------------------- physics
D_BALL = 0.040              # m, regulation table tennis ball
BUS_W, BUS_H, BUS_L = 2.3, 1.9, 10.5     # m, interior of a full-size school bus
SEAT_FRAC = 0.10            # share of the interior taken by seats, wheel wells and the driver area
PACK = 0.64                 # random close packing of equal spheres
V_BALL = math.pi / 6 * D_BALL ** 3
V_INT = BUS_W * BUS_H * BUS_L
V_FREE = V_INT * (1 - SEAT_FRAC)
ANSWER = int(round(V_FREE * PACK / V_BALL))
REPOSE = math.tan(math.radians(25.0))    # heap slope of poured smooth spheres

# ---------------------------------------------------------------------- layout (metres; x = 0 under the hatch)
FLOOR, CEIL = 1.0, 1.0 + BUS_H           # interior floor / ceiling height above the road
IX0, IX1 = -1.95, -1.95 + BUS_L          # interior x range
HEADER = 2.62                            # near-side wall kept above this (window tops)
ROOF = 3.05
SILL = 1.95
FRONT = -3.45                            # bumper
CAB = -2.2                               # windshield line
REAR = IX1 + 0.3
WHEELS = (-2.75, 5.6)
WR = 0.5
FG = 1.45                                # foreground lane: metres of road in front of the bus
KID_X, BB_X, CAR_X = -2.55, -1.85, 1.6
YELLOW = hex_rgb("#FFB81C")
SEAT = hex_rgb("#2E6B4F")
BALL_COLS = [hex_rgb("#FBFAF5"), hex_rgb("#FF8A1E")]


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def norm(x):
    return x / max(1e-9, np.abs(x).max())


def pock(rng, f, dur=0.07):
    """A hollow ping pong ball 'pock': a short ringing shell tone plus a click."""
    sr = au.SR
    t = np.arange(int(dur * sr)) / sr
    x = np.sin(TAU * f * t) * np.exp(-t / 0.011) + 0.45 * np.sin(TAU * 1.53 * f * t) * np.exp(-t / 0.006)
    x += 0.5 * rng.standard_normal(len(t)) * np.exp(-t / 0.0015)
    return norm(x) * np.minimum(1.0, t / 0.0006)


# ---------------------------------------------------------------------- heap model (cone at the angle of repose)
def _heap_table():
    """Peak height P of the heap (cone apex over x = 0, slope REPOSE, clipped to the box) -> volume in the box."""
    dx = 0.025
    xs = np.arange(IX0 + dx / 2, IX1, dx)
    ys = np.arange(-BUS_W / 2 + dx / 2, BUS_W / 2, dx)
    dist = np.hypot(xs[None, :], ys[:, None]).ravel()
    ps = np.linspace(0.0, BUS_H + REPOSE * dist.max() + 0.01, 700)
    vs = np.array([np.clip(p - REPOSE * dist, 0.0, BUS_H).sum() * dx * dx for p in ps])
    return ps, vs, vs[-1]


PS, VS, V_BOX = _heap_table()


def heap_peak(n):
    """Heap apex height (m above the floor) for n balls."""
    v = n * V_BALL / PACK / (1 - SEAT_FRAC) * (V_BOX / V_INT)
    if v < VS[0] + 1e-12:
        return 0.0
    p_cone = (3.0 * REPOSE ** 2 * v / math.pi) ** (1.0 / 3.0)          # free cone: V = pi h^3 / (3 k^2)
    if p_cone < 0.4:
        return p_cone
    return float(np.interp(v, VS, PS))


def heap_z(p, x):
    return np.clip(p - REPOSE * np.abs(x), 0.0, BUS_H)


# ---------------------------------------------------------------------- sprites
def make_ball(col, w):
    w = max(3, int(w))
    sw = w + 2
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, sw, sw)
    c = cairo.Context(surf)
    cx = cy = sw / 2
    r = w / 2
    g = cairo.RadialGradient(cx - 0.35 * r, cy - 0.4 * r, 0.05 * r, cx, cy, r)
    g.add_color_stop_rgb(0, *lighten(col, 0.7))
    g.add_color_stop_rgb(0.45, *col)
    g.add_color_stop_rgb(1, *darken(col, 0.42))
    c.arc(cx, cy, r, 0, TAU)
    c.set_source(g)
    c.fill_preserve()
    c.set_source_rgba(0.15, 0.10, 0.05, 0.35)
    c.set_line_width(max(0.6, 0.08 * w))
    c.stroke()
    if w >= 5:
        c.arc(cx - 0.33 * r, cy - 0.36 * r, 0.22 * r, 0, TAU)
        c.set_source_rgba(1, 1, 1, 0.9)
        c.fill()
    surf.flush()
    return surf


def make_tile(rng, d=14, nc=12, nr=14):
    """Seamless tile of hex-packed glossy balls (d px each) for filling the heap."""
    tw, th = d * nc, int(round(nr * d * 0.866))
    dy = th / nr
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, tw, th)
    c = cairo.Context(surf)
    c.set_source_rgb(0.70, 0.64, 0.55)
    c.paint()
    cols = rng.random((nr, nc))
    shade = rng.uniform(0.85, 1.05, (nr, nc))
    sprites = {}
    for r in range(nr):
        for q in range(nc):
            col = BALL_COLS[1] if cols[r, q] < 0.3 else BALL_COLS[0]
            col = tuple(min(1.0, v * shade[r, q]) for v in col)
            key = (col, d)
            sp = sprites.get(key) or sprites.setdefault(key, make_ball(col, d + 1))
            x = q * d + (d / 2 if r % 2 else 0)
            y = r * dy
            for ox in (-tw, 0, tw):
                for oy in (-th, 0, th):
                    c.set_source_surface(sp, x + ox - sp.get_width() / 2 + d / 2, y + oy - sp.get_height() / 2 + d / 2)
                    c.paint()
    surf.flush()
    return surf, d


# ---------------------------------------------------------------------- reference art (world metres, y up)
def draw_kid(ctx, x):
    ctx.save()
    ctx.translate(x, 0)
    ctx.set_source_rgb(0.18, 0.22, 0.36)
    for lx in (-0.09, 0.02):
        ctx.rectangle(lx, 0.0, 0.08, 0.62)
    ctx.fill()
    ctx.set_source_rgb(0.95, 0.95, 0.97)
    for lx in (-0.11, 0.0):
        ctx.rectangle(lx, 0.0, 0.12, 0.06)
    ctx.fill()
    g = cairo.LinearGradient(-0.17, 0, 0.17, 0)
    g.add_color_stop_rgb(0, 0.92, 0.26, 0.30)
    g.add_color_stop_rgb(1, 0.65, 0.12, 0.18)
    ctx.set_source(g)
    ctx.move_to(-0.16, 0.60)
    ctx.line_to(0.16, 0.60)
    ctx.line_to(0.17, 1.03)
    ctx.curve_to(0.08, 1.07, -0.08, 1.07, -0.17, 1.03)
    ctx.close_path()
    ctx.fill()
    ctx.set_line_width(0.07)
    ctx.set_source_rgb(0.80, 0.20, 0.24)
    ctx.move_to(-0.17, 1.00)
    ctx.line_to(-0.22, 0.66)
    ctx.move_to(0.17, 1.00)
    ctx.line_to(0.30, 0.72)
    ctx.stroke()
    ctx.set_source_rgb(0.86, 0.66, 0.50)
    ctx.arc(0.0, 1.17, 0.11, 0, TAU)
    ctx.fill()
    ctx.set_source_rgb(0.22, 0.14, 0.08)
    ctx.arc(0.0, 1.21, 0.11, 0.0, math.pi)
    ctx.fill()
    # backpack
    ctx.set_source_rgb(0.20, 0.45, 0.85)
    ctx.rectangle(-0.25, 0.68, 0.10, 0.30)
    ctx.fill()
    ctx.restore()


def draw_basketball(ctx, x, y, r=0.12):
    g = cairo.RadialGradient(x - 0.35 * r, y + 0.4 * r, 0.05 * r, x, y, r)
    g.add_color_stop_rgb(0, 1.0, 0.68, 0.38)
    g.add_color_stop_rgb(0.55, 0.90, 0.40, 0.10)
    g.add_color_stop_rgb(1, 0.50, 0.18, 0.04)
    ctx.arc(x, y, r, 0, TAU)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.18, 0.08, 0.03)
    ctx.set_line_width(0.012)
    ctx.stroke()
    ctx.move_to(x - r, y)
    ctx.line_to(x + r, y)
    ctx.move_to(x, y - r)
    ctx.line_to(x, y + r)
    ctx.stroke()
    ctx.arc(x - 1.3 * r, y, 0.9 * r, -0.75, 0.75)
    ctx.stroke()
    ctx.arc(x + 1.3 * r, y, 0.9 * r, math.pi - 0.75, math.pi + 0.75)
    ctx.stroke()


def soft_shadow(ctx, x, w, a=0.4):
    g = cairo.RadialGradient(x, 0, 0.1, x, 0, w)
    g.add_color_stop_rgba(0, 0, 0, 0, a)
    g.add_color_stop_rgba(1, 0, 0, 0, 0)
    ctx.save()
    ctx.translate(0, 0)
    ctx.scale(1.0, 0.12)
    ctx.arc(x, 0, w, 0, TAU)
    ctx.set_source(g)
    ctx.fill()
    ctx.restore()


# ---------------------------------------------------------------------- the scene
class Scene(ScaleScene):
    QUESTION = ("HOW MANY PING PONG BALLS", "FILL A SCHOOL BUS?")
    UNIT = ("BALL", "BALLS")
    WHY = ("Balls fill only 64%: the rest is gaps", "")
    T_TOTAL = 25.0
    T_REV = 22.2
    GY = 1540.0
    AX = 700.0
    TOP_PX = 760.0
    S0, DRIFT = 200.0, 0.0105
    INTRO_ZOOM, INTRO_T = 0.06, 0.9
    ROOT = 46
    SKY_COOL = (hex_rgb("#4E9BE0"), hex_rgb("#CDE8FA"))
    SKY_WARM = (hex_rgb("#DA6A40"), hex_rgb("#FFD39A"))
    EQ = ((50, -11.0), (120, -6.0), (300, -1.5), (900, 0.0), (3000, 1.5), (8000, 0.5), (16000, -4.5))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(seed * 11 + 5)
        self.peak = np.array([heap_peak(c) for c in self.ev_c])
        self.orange_share = 0.28 + 0.06 * rng.random()
        # falling balls: every event drops its batch (capped) so the balls land as the counter ticks
        self.parts = []           # (t_land, t_fall, vx, x_land, y_land, col, bounce_dir)
        for i, (te, c) in enumerate(zip(self.ev_t, self.ev_c)):
            k = self.progress(te)
            dn = 1 if i == 0 else c - self.ev_c[i - 1]
            nb = int(min(dn, 3 + 34 * k ** 1.6))
            gap = 0.45 if i == 0 else te - self.ev_t[i - 1]
            p = self.peak[max(0, i - 1)]
            for j in range(nb):
                tl = te + (0.0 if j == 0 else rng.uniform(0, min(0.18, 0.8 * gap)))
                vx = rng.normal(0, 0.25 + 0.35 * k)
                xl = 0.0
                for _ in range(3):
                    yl = FLOOR + float(heap_z(p, xl)) + D_BALL / 2
                    tf = math.sqrt(2 * max(0.0, CEIL - 0.25 - yl) / 9.81)
                    xl = vx * tf
                col = 1 if rng.random() < self.orange_share else 0
                self.parts.append((tl, tf, vx, xl, yl, col, 1.0 if xl >= 0 else -1.0))
        self.parts.sort()
        self.part_t = [q[0] for q in self.parts]
        full_vis = next(t for t, pk in zip(self.ev_t, self.peak) if pk >= BUS_H + REPOSE * 2.4)
        self.stats = self.base_drama(ball_d_mm=D_BALL * 1000, interior_m=[BUS_W, BUS_H, BUS_L],
                                     interior_m3=round(V_INT, 2), seat_allowance=SEAT_FRAC,
                                     free_m3=round(V_FREE, 2), packing=PACK, ball_cm3=round(V_BALL * 1e6, 2),
                                     visible_part_full_s=round(full_vis, 2),
                                     note="answer = round(2.3*1.9*10.5 * 0.9 * 0.64 / (pi/6 * 0.04^3))")

    def episode_resources(self, res):
        res["balls"] = {}
        res["tile"] = make_tile(np.random.default_rng(self.seed + 3))

    def ball(self, res, ci, w):
        key = (ci, int(round(w)))
        sp = res["balls"].get(key)
        if sp is None:
            sp = res["balls"][key] = make_ball(BALL_COLS[ci], key[1])
        return sp

    # ------------------------------------------------------------ state
    def world_height(self, t):
        return 3.85

    def peak_at(self, t):
        if t >= self.T_REV:
            return float(self.peak[-1])
        return heap_peak(self.count_f(t))

    def bump(self, t):
        """Suspension dip on each event (bigger late in the build)."""
        age, e = self.since_event(t)
        k = self.progress(t)
        return -(0.006 + 0.03 * k ** 2) * math.exp(-age / 0.09) * (1 if e > 0 else 0)

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        amp = 0.0
        if 0 <= d < 0.8:
            amp = 14.0 * math.exp(-d / 0.18)
        elif d < 0 and k > 0.85:
            amp = 3.0 * (k - 0.85) / 0.15
        if amp > 0.05:
            ctx.save()
            ctx.translate(W / 2, H / 2)
            ctx.scale(1.02, 1.02)
            ctx.translate(-W / 2 + amp * math.sin(t * 93.0), -H / 2 + amp * math.cos(t * 71.0))
            super().draw(ctx, t, res)
            ctx.restore()
        else:
            super().draw(ctx, t, res)

    # ------------------------------------------------------------ drawing
    def draw_world(self, ctx, t, s, res):
        by = self.bump(t)
        P = self.peak_at(t)
        ctx.save()
        self.world_ctx(ctx, s)
        soft_shadow(ctx, (FRONT + REAR) / 2, 7.5, 0.45)
        ctx.restore()
        ctx.save()
        self.world_ctx(ctx, s)
        ctx.translate(0, by)
        self.draw_interior(ctx, t)
        ctx.restore()
        self.draw_heap(ctx, t, s, res, P, by)
        self.draw_falling(ctx, t, s, res, by)
        ctx.save()
        self.world_ctx(ctx, s)
        ctx.translate(0, by)
        self.interior_shade(ctx)
        self.draw_shell(ctx, t)
        self.draw_hopper(ctx, t, s)
        ctx.restore()
        self.draw_hopper_balls(ctx, t, s, res, by)
        self.draw_foreground(ctx, t, s)

    def draw_interior(self, ctx, t):
        # far wall lower panel
        g = cairo.LinearGradient(0, FLOOR, 0, CEIL)
        g.add_color_stop_rgb(0, 0.62, 0.58, 0.48)
        g.add_color_stop_rgb(0.5, 0.86, 0.82, 0.70)
        g.add_color_stop_rgb(1, 0.95, 0.92, 0.84)
        ctx.set_source(g)
        ctx.rectangle(IX0, FLOOR, IX1 - IX0, BUS_H)
        ctx.fill()
        # far windows (the window band): sky through glass, pillars
        k = self.warmth(t)
        x = IX0 + 0.15
        while x < IX1 - 0.6:
            ctx.rectangle(x, SILL, 0.62, HEADER - SILL - 0.05)
            g = cairo.LinearGradient(0, SILL, 0, HEADER)
            g.add_color_stop_rgb(0, *mix((0.70, 0.85, 0.96), (1.0, 0.82, 0.62), k))
            g.add_color_stop_rgb(1, *mix((0.38, 0.64, 0.90), (0.88, 0.48, 0.32), k))
            ctx.set_source(g)
            ctx.fill()
            ctx.move_to(x + 0.12, HEADER - 0.12)
            ctx.line_to(x + 0.30, HEADER - 0.12)
            ctx.line_to(x + 0.18, SILL + 0.1)
            ctx.line_to(x + 0.05, SILL + 0.1)
            ctx.close_path()
            ctx.set_source_rgba(1, 1, 1, 0.22)
            ctx.fill()
            x += 0.75
        ctx.set_source_rgba(0.35, 0.33, 0.30, 0.6)
        ctx.set_line_width(0.02)
        ctx.move_to(IX0, SILL)
        ctx.line_to(IX1, SILL)
        ctx.stroke()
        # ceiling
        g = cairo.LinearGradient(0, HEADER, 0, CEIL)
        g.add_color_stop_rgb(0, 0.80, 0.78, 0.72)
        g.add_color_stop_rgb(1, 0.95, 0.94, 0.90)
        ctx.set_source(g)
        ctx.rectangle(IX0, HEADER, IX1 - IX0, CEIL - HEADER)
        ctx.fill()
        # floor strip
        ctx.set_source_rgb(0.22, 0.22, 0.24)
        ctx.rectangle(IX0, FLOOR, IX1 - IX0, 0.05)
        ctx.fill()
        # bench seats in side view: backrest + cushion, green vinyl
        x = IX0 + 0.95
        while x < IX1 - 0.3:
            g = cairo.LinearGradient(x - 0.1, 0, x + 0.1, 0)
            g.add_color_stop_rgb(0, *lighten(SEAT, 0.25))
            g.add_color_stop_rgb(1, *darken(SEAT, 0.35))
            ctx.set_source(g)
            ctx.move_to(x - 0.06, FLOOR + 0.40)
            ctx.line_to(x + 0.05, FLOOR + 0.40)
            ctx.line_to(x + 0.11, FLOOR + 1.02)
            ctx.curve_to(x + 0.10, FLOOR + 1.08, x - 0.03, FLOOR + 1.08, x - 0.04, FLOOR + 1.02)
            ctx.close_path()
            ctx.fill()
            g = cairo.LinearGradient(0, FLOOR + 0.36, 0, FLOOR + 0.48)
            g.add_color_stop_rgb(0, *darken(SEAT, 0.3))
            g.add_color_stop_rgb(1, *lighten(SEAT, 0.3))
            ctx.set_source(g)
            ctx.rectangle(x - 0.46, FLOOR + 0.36, 0.48, 0.11)
            ctx.fill()
            ctx.set_source_rgb(0.25, 0.25, 0.27)
            ctx.set_line_width(0.03)
            ctx.move_to(x - 0.22, FLOOR + 0.36)
            ctx.line_to(x - 0.22, FLOOR)
            ctx.stroke()
            x += 0.74

    def draw_heap(self, ctx, t, s, res, P, by):
        if P <= 0:
            return
        dpx = D_BALL * s
        xs = np.linspace(max(IX0, -P / REPOSE), min(IX1, P / REPOSE), 160)
        zs = heap_z(P, xs)
        ox, oy = self.to_screen(0, FLOOR + by, s)
        ctx.save()
        ctx.rectangle(ox + IX0 * s, oy - BUS_H * s, BUS_L * s, BUS_H * s)
        ctx.clip()
        if P > 1.4 * D_BALL:
            ctx.move_to(ox + xs[0] * s, oy)
            for x, z in zip(xs, zs):
                ctx.line_to(ox + x * s, oy - max(0.0, z - 0.5 * D_BALL) * s)
            ctx.line_to(ox + xs[-1] * s, oy)
            ctx.close_path()
            tile, td = res["tile"]
            pat = cairo.SurfacePattern(tile)
            pat.set_extend(cairo.EXTEND_REPEAT)
            pat.set_filter(cairo.FILTER_GOOD)
            m = cairo.Matrix()
            m.scale(td / dpx, td / dpx)
            m.translate(-ox, -oy)
            pat.set_matrix(m)
            ctx.set_source(pat)
            ctx.fill_preserve()
            # depth: darker low and toward the edges of the heap
            g = cairo.LinearGradient(0, oy - min(P, BUS_H) * s, 0, oy)
            g.add_color_stop_rgba(0, 0, 0, 0, 0.0)
            g.add_color_stop_rgba(1, 0.10, 0.06, 0.02, 0.22)
            ctx.set_source(g)
            ctx.fill()
        # bumpy rim of single balls along the surface
        if P < BUS_H + REPOSE * 4.0:
            L = 0.0
            pts = []
            for a in range(len(xs) - 1):
                x0, z0, x1, z1 = xs[a], zs[a], xs[a + 1], zs[a + 1]
                seg = math.hypot(x1 - x0, z1 - z0)
                while L <= seg:
                    q = L / seg if seg > 0 else 0
                    pts.append((x0 + q * (x1 - x0), z0 + q * (z1 - z0)))
                    L += D_BALL * 0.92
                L -= seg
            for j, (x, z) in enumerate(pts):
                if z >= BUS_H - 0.01:
                    continue
                h = hash1(j * 0.37 + round(x / D_BALL), 4.0)
                ci = 1 if h < self.orange_share else 0
                sp = self.ball(res, ci, dpx)
                px = ox + x * s - sp.get_width() / 2
                py = oy - (z - 0.5 * D_BALL + 0.15 * D_BALL * (hash1(j, 9.0) - 0.5)) * s - sp.get_height() / 2
                ctx.set_source_surface(sp, round(px), round(py))
                ctx.paint()
        ctx.restore()

    def draw_falling(self, ctx, t, s, res, by):
        i0 = bisect.bisect_left(self.part_t, t - 0.9)
        i1 = bisect.bisect_right(self.part_t, t + 0.8)
        dpx = D_BALL * s
        ox, oy = self.to_screen(0, by, s)
        ctx.save()
        ctx.rectangle(ox + IX0 * s, oy - CEIL * s, BUS_L * s, BUS_H * s)
        ctx.clip()
        for tl, tf, vx, xl, yl, col, sgn in self.parts[i0:i1]:
            tau = t - (tl - tf)
            if tau < 0:
                continue
            if tau <= tf:
                x = vx * tau
                y = (CEIL - 0.25) - 0.5 * 9.81 * tau * tau
                a = 1.0
            else:
                u = tau - tf
                vb = 0.42 * 9.81 * tf
                db = 2 * vb / 9.81
                if u > db + 0.12:
                    continue
                x = xl + sgn * (0.5 + abs(vx)) * min(u, db)
                y = yl + max(0.0, vb * u - 0.5 * 9.81 * u * u) - REPOSE * abs(x - xl) * 0.8
                a = 1.0 - ramp(u, db, db + 0.12)
            sp = self.ball(res, col, dpx)
            px = ox + x * s - sp.get_width() / 2
            py = oy - y * s - sp.get_height() / 2
            ctx.set_source_surface(sp, round(px), round(py))
            ctx.paint_with_alpha(a)
        ctx.restore()

    def interior_shade(self, ctx):
        g = cairo.LinearGradient(IX0, 0, IX0 + 1.2, 0)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.30)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.0)
        ctx.set_source(g)
        ctx.rectangle(IX0, FLOOR, 1.2, BUS_H)
        ctx.fill()
        g = cairo.LinearGradient(0, HEADER, 0, HEADER - 0.35)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.30)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.0)
        ctx.set_source(g)
        ctx.rectangle(IX0, HEADER - 0.35, BUS_L, 0.35)
        ctx.fill()

    def yellow_grad(self, y0, y1):
        g = cairo.LinearGradient(0, y0, 0, y1)
        g.add_color_stop_rgb(0, *darken(YELLOW, 0.35))
        g.add_color_stop_rgb(0.5, *YELLOW)
        g.add_color_stop_rgb(0.8, *lighten(YELLOW, 0.35))
        g.add_color_stop_rgb(1, *YELLOW)
        return g

    def draw_shell(self, ctx, t):
        ink = (0.10, 0.07, 0.03)
        lw = 0.035
        # lower skirt (near side, below the floor) with wheel arches
        ctx.new_path()
        ctx.move_to(CAB, FLOOR + 0.02)
        ctx.line_to(REAR, FLOOR + 0.02)
        ctx.line_to(REAR, 0.42)
        for wx in sorted(WHEELS, reverse=True):
            ctx.line_to(wx + 0.62, 0.42)
            ctx.arc(wx, 0.42, 0.62, 0.0, math.pi)
        ctx.line_to(CAB, 0.42)
        ctx.close_path()
        ctx.set_source(self.yellow_grad(0.42, FLOOR))
        ctx.fill_preserve()
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(lw)
        ctx.stroke()
        # black rub rails
        ctx.set_source_rgb(0.08, 0.08, 0.09)
        for ry in (0.55, 0.82):
            ctx.rectangle(CAB, ry, REAR - CAB, 0.06)
        ctx.fill()
        # cut edge along the floor (section thickness)
        ctx.set_source_rgb(*lighten(YELLOW, 0.55))
        ctx.rectangle(CAB, FLOOR - 0.03, REAR - CAB, 0.05)
        ctx.fill()
        # header band and roof (near side, above the windows)
        ctx.new_path()
        ctx.move_to(CAB + 0.05, HEADER)
        ctx.line_to(REAR, HEADER)
        ctx.line_to(REAR, ROOF - 0.15)
        ctx.curve_to(REAR, ROOF, REAR - 0.1, ROOF, REAR - 0.25, ROOF)
        ctx.line_to(CAB + 0.3, ROOF)
        ctx.curve_to(CAB + 0.1, ROOF, CAB, ROOF - 0.05, CAB, ROOF - 0.18)
        ctx.close_path()
        ctx.set_source(self.yellow_grad(HEADER, ROOF))
        ctx.fill_preserve()
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(lw)
        ctx.stroke()
        ctx.set_source_rgb(*lighten(YELLOW, 0.55))
        ctx.rectangle(CAB, HEADER - 0.02, REAR - CAB, 0.05)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.45)                       # roof highlight
        ctx.set_line_width(0.03)
        ctx.move_to(CAB + 0.35, ROOF - 0.06)
        ctx.line_to(REAR - 0.3, ROOF - 0.06)
        ctx.stroke()
        # warning lights on the roof corners
        for lx in (CAB + 0.25, CAB + 0.55):
            ctx.rectangle(lx, ROOF - 0.22, 0.16, 0.12)
        ctx.set_source_rgb(0.95, 0.22, 0.12)
        ctx.fill()
        ctx.rectangle(CAB + 0.85, ROOF - 0.22, 0.16, 0.12)
        ctx.set_source_rgb(1.0, 0.65, 0.10)
        ctx.fill()
        # cab: front wall with windshield, door, hood, grille, bumper
        ctx.new_path()
        ctx.move_to(IX0, FLOOR)
        ctx.line_to(IX0, HEADER)
        ctx.line_to(CAB, HEADER)
        ctx.line_to(CAB, 1.80)
        ctx.line_to(FRONT + 0.15, 1.72)
        ctx.curve_to(FRONT + 0.02, 1.70, FRONT, 1.6, FRONT, 1.5)
        ctx.line_to(FRONT, 0.55)
        ctx.line_to(WHEELS[0] - 0.62, 0.55)
        ctx.arc_negative(WHEELS[0], 0.42, 0.62, math.pi - 0.2, 0.0)
        ctx.line_to(CAB, 0.42)
        ctx.line_to(CAB, FLOOR)
        ctx.close_path()
        ctx.set_source(self.yellow_grad(0.42, HEADER))
        ctx.fill_preserve()
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(lw)
        ctx.stroke()
        # windshield (side view of the slanted glass) and door glass
        ctx.move_to(CAB + 0.02, 1.86)
        ctx.line_to(CAB + 0.2, HEADER - 0.05)
        ctx.line_to(IX0 - 0.02, HEADER - 0.05)
        ctx.line_to(IX0 - 0.02, 1.86)
        ctx.close_path()
        g = cairo.LinearGradient(CAB, HEADER, IX0, 1.86)
        g.add_color_stop_rgb(0, 0.20, 0.30, 0.42)
        g.add_color_stop_rgb(1, 0.50, 0.66, 0.80)
        ctx.set_source(g)
        ctx.fill()
        # hood with highlight, grille, bumper, headlight
        ctx.set_source_rgba(1, 1, 1, 0.5)
        ctx.set_line_width(0.03)
        ctx.move_to(FRONT + 0.2, 1.66)
        ctx.line_to(CAB - 0.1, 1.73)
        ctx.stroke()
        g = cairo.LinearGradient(0, 0.7, 0, 1.5)
        g.add_color_stop_rgb(0, 0.45, 0.46, 0.50)
        g.add_color_stop_rgb(0.5, 0.92, 0.93, 0.96)
        g.add_color_stop_rgb(1, 0.55, 0.56, 0.60)
        ctx.set_source(g)
        ctx.rectangle(FRONT - 0.04, 0.75, 0.12, 0.72)
        ctx.fill()
        ctx.set_source_rgb(0.06, 0.06, 0.07)
        ctx.rectangle(FRONT - 0.10, 0.42, 0.55, 0.20)
        ctx.rectangle(REAR - 0.25, 0.42, 0.33, 0.20)
        ctx.fill()
        ctx.arc(FRONT + 0.12, 1.30, 0.09, 0, TAU)
        ctx.set_source_rgb(1.0, 0.97, 0.80)
        ctx.fill()
        # stop arm (red octagon, folded against the side)
        ctx.save()
        ctx.translate(IX0 + 0.35, 1.55)
        ctx.new_path()
        for j in range(8):
            a = TAU * (j + 0.5) / 8
            ctx.line_to(0.22 * math.cos(a), 0.22 * math.sin(a))
        ctx.close_path()
        ctx.set_source_rgb(0.85, 0.08, 0.08)
        ctx.fill_preserve()
        ctx.set_source_rgb(1, 1, 1)
        ctx.set_line_width(0.03)
        ctx.stroke()
        ctx.restore()
        # wheels
        for wx in WHEELS:
            ctx.arc(wx, WR, WR, 0, TAU)
            ctx.set_source_rgb(0.07, 0.07, 0.08)
            ctx.fill()
            g = cairo.RadialGradient(wx - 0.08, WR + 0.08, 0.02, wx, WR, 0.3)
            g.add_color_stop_rgb(0, 0.96, 0.96, 0.98)
            g.add_color_stop_rgb(0.7, 0.62, 0.64, 0.68)
            g.add_color_stop_rgb(1, 0.32, 0.33, 0.37)
            ctx.arc(wx, WR, 0.29, 0, TAU)
            ctx.set_source(g)
            ctx.fill()
            ctx.arc(wx, WR, 0.08, 0, TAU)
            ctx.set_source_rgb(0.25, 0.25, 0.28)
            ctx.fill()

    def draw_hopper(self, ctx, t, s):
        k = self.progress(t)
        age, e = self.since_event(t)
        jig = 0.012 * (0.3 + k) * math.exp(-age / 0.08) * math.sin(age * 70.0)
        top = ROOF + 0.78
        ctx.save()
        ctx.translate(jig, 0)
        # clear pipe from the funnel through the roof hatch
        ctx.rectangle(-0.13, HEADER, 0.26, top - 0.5 - HEADER)
        ctx.set_source_rgba(0.75, 0.88, 0.98, 0.35)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.15, 0.2, 0.3, 0.8)
        ctx.set_line_width(0.025)
        ctx.stroke()
        # hatch collar on the roof
        ctx.rectangle(-0.24, ROOF - 0.04, 0.48, 0.12)
        ctx.set_source_rgb(0.30, 0.31, 0.34)
        ctx.fill()
        # funnel (brushed steel)
        ctx.new_path()
        ctx.move_to(-0.15, top - 0.5)
        ctx.line_to(-0.85, top)
        ctx.line_to(0.85, top)
        ctx.line_to(0.15, top - 0.5)
        ctx.close_path()
        g = cairo.LinearGradient(-0.85, 0, 0.85, 0)
        g.add_color_stop_rgb(0, 0.42, 0.45, 0.50)
        g.add_color_stop_rgb(0.3, 0.92, 0.94, 0.97)
        g.add_color_stop_rgb(0.55, 0.62, 0.65, 0.70)
        g.add_color_stop_rgb(1, 0.35, 0.37, 0.42)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.12, 0.13, 0.16)
        ctx.set_line_width(0.03)
        ctx.stroke()
        ctx.rectangle(-0.90, top - 0.03, 1.80, 0.07)
        ctx.set_source_rgb(0.75, 0.77, 0.82)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.12, 0.13, 0.16)
        ctx.stroke()
        ctx.restore()

    def draw_hopper_balls(self, ctx, t, s, res, by):
        """Balls heaped in the funnel mouth and streaming down the clear pipe (always moving)."""
        k = self.progress(t)
        dpx = D_BALL * s
        top = ROOF + 0.78
        ox, oy = self.to_screen(0, by, s)
        ctx.save()
        ctx.rectangle(ox - 0.12 * s, oy - (top - 0.5) * s, 0.24 * s, (top - 0.5 - HEADER) * s)
        ctx.clip()
        v = 1.2 + 3.0 * k
        n = 3
        for lane in range(n):
            lx = (lane - 1) * 0.07
            off = (t * v + 0.5 * lane * D_BALL) % (1.05 * D_BALL)
            y = top - 0.5 - off + 1.05 * D_BALL
            j = 0
            while y > HEADER - D_BALL:
                h = hash1(lane * 31 + j + math.floor(t * v / (1.05 * D_BALL)), 2.0)
                sp = self.ball(res, 1 if h < self.orange_share else 0, dpx)
                ctx.set_source_surface(sp, round(ox + lx * s - sp.get_width() / 2), round(oy - y * s - sp.get_height() / 2))
                ctx.paint()
                y -= 1.05 * D_BALL
                j += 1
        ctx.restore()
        # heap in the funnel mouth
        for row in range(3):
            w = 0.80 - 0.22 * row
            m = int(2 * w / D_BALL)
            for q in range(m):
                x = -w + (q + 0.5 * (row % 2)) * (2 * w / m)
                h = hash1(q, row + 1.0)
                yb = top + 0.02 + row * 0.8 * D_BALL + 0.012 * math.sin(t * 9 + q) * (row == 2)
                sp = self.ball(res, 1 if h < self.orange_share else 0, dpx)
                ctx.set_source_surface(sp, round(ox + x * s - sp.get_width() / 2), round(oy - yb * s - sp.get_height() / 2))
                ctx.paint()

    def draw_foreground(self, ctx, t, s):
        ctx.save()
        ctx.translate(self.AX, self.GY + FG * s)
        ctx.scale(s, -s)
        soft_shadow(ctx, KID_X, 0.45, 0.35)
        draw_kid(ctx, KID_X)
        ph = (t / 0.62) % 1.0
        bh = 0.12 + 0.55 * (1 - (2 * ph - 1) ** 2)
        soft_shadow(ctx, BB_X, 0.18, 0.35 * (1 - 0.4 * bh))
        draw_basketball(ctx, BB_X, bh)
        soft_shadow(ctx, CAR_X, 2.8, 0.45)
        ctx.translate(CAR_X, 0)
        draw_car(ctx, 0.0, 0.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Ping pong pocks: more, higher and denser for bigger batches; a soft thud of the bus on its springs."""
        nb = self.ev_c[i] - self.ev_c[i - 1]
        f0 = 1500.0 * 2 ** (0.9 * k) * (1 + 0.06 * (hash1(i, 3.0) - 0.5))
        m = 1 + int(min(7, 1.0 * math.log10(max(1, nb)) + 3.0 * k))
        out = []
        for j in range(m):
            f = f0 * (1.0 + 0.11 * (hash1(i, j) - 0.3))
            out.append((pock(rng, f), (0.26 + 0.10 * k) / (1 + 0.22 * j), 0.6 * (hash1(j, i) - 0.5),
                        (0.045 - 0.02 * k) * j))
        out.append((au.glide(200.0 * 2 ** (0.7 * k), 120.0, 0.08, decay=0.035, harm=0.3), 0.12 + 0.12 * k, 0.0, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, pock(rng, 1700.0), 0.0, 0.26)                       # the first ball, from frame 0
        au.place(fx, au.boom(rng, 1.5, 100.0, 36.0), T, 0.58)
        au.place(fx, au.tick(3200.0, 0.08), T, 0.28)
        n = int(1.8 * sr)
        hiss = au.swept_noise(rng, 1.8, 3000, 900) * np.minimum(1.0, np.arange(n) / (0.03 * sr))
        hiss *= np.exp(-np.arange(n) / sr / 0.6)
        au.place(fx, norm(hiss), T + 0.01, 0.25)
        for j in range(26):                                               # balls rattling down on the roof
            tj = T + 0.05 + 1.6 * hash1(j, 2.0) ** 1.6
            au.place(fx, pock(rng, 1400 + 1500 * hash1(j, 5.0)), tj, 0.17 * (1 - 0.6 * hash1(j, 7.0)),
                     0.9 * (hash1(j, 8.0) - 0.5))
        for j, m_ in enumerate((70, 74, 77, 82)):                         # bright chord as the "why" line lands
            au.place(fx, au.bell(au.hz(m_), 1.6), T + 0.5 + 0.05 * j, 0.10)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Ping Pong Balls to Fill a School Bus? \U0001F68C"
        assert len(title) <= 60 and f"{ANSWER:,}" not in title
        desc = (
            "Comment your number \U0001F447\n"
            "Ping pong balls pour from a hopper through a hatch in the roof of a school bus, one at a time at first, "
            "then in bigger and bigger batches. The counter shows every ball inside.\n"
            "The physics: a full-size school bus is about 2.3 m wide, 1.9 m high and 10.5 m long inside (45.9 m³); "
            "we take off 10% for the seats, wheel wells and driver area, leaving 41.3 m³. A regulation ball is "
            "40 mm across (33.5 cm³). Poured spheres never fill a space completely: they settle at random close "
            "packing and fill only about 64% of it, the rest is gaps. So the answer is 41.3 m³ x 0.64 / 33.5 "
            "cm³. The heap in the bus holds exactly the counted balls at every moment. The kid, the basketball "
            "and the car show the real size.\n"
            "Made by Predixel: a coded 2D physics simulation. No footage, samples or stock media.\n"
            "#simulation #satisfying #physics")
        assert f"{ANSWER:,}" not in desc
        return dict(
            title=title,
            description=desc,
            tags=["ping pong balls", "table tennis balls", "school bus", "how many balls", "fill a bus",
                  "random close packing", "sphere packing", "volume", "scale", "physics simulation",
                  "exponential growth", "prediction", "satisfying", "made with code", "simulation", "physics"],
            pinned_comment="Comment your number \U0001F447 How many ping pong balls fill a school bus?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon bus, balls, a kid and a "
                                              "car; nothing realistic that could be mistaken for real people, places "
                                              "or events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
