"""SHEEP BUS (SCALE struggle, balance on a crumbling edge): how many sheep on the back of a tour bus pull it back onto the road?

Side view. An open-top tour bus has slid over a cliff. Its frame rests on the edge and its nose leans on a pine that grows out of
the rock and bends like a spring. Sheep jump onto the back of the top deck one at a time. Every sheep pulls the back down, but it
also adds load to the edge, and the rock breaks off three times. The edge then sits farther back, so the bus tips forward again.

Physics (constants stated here and in the description, the video plays in real time):
  * bus 7,000 kg, 8 m long, turns as one stiff body on the edge, its center of mass sits 1.0 m above the frame and 0.353 m past the
    edge at the start;
  * sheep 100 kg each, 4 side by side in 3 rows, then a second and a third layer, rows 3.60, 2.85 and 2.10 m behind the middle of
    the bus. Each landing at 4 m/s gives the bus a push. The swing is damped (factor 0.3);
  * pine: a spring of 10.5 kN per meter under the nose, first touched when the nose is 0.21 m below the road;
  * the edge breaks off 15 cm at a time when the load on it reaches 66.7, 73.7 and 80.7 kN;
  * the answer is the number of sheep on board when the back wheels touch the road. They stay down, and with one sheep less
    they never get there.
Sliding along the edge, bending of the bus and the hops are left out or drawn. Deterministic, the seed changes nothing.
"""
import math
import random

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G = 9.81
M, MS, HC, HS, LH = 7000.0, 100.0, 1.0, 2.75, 0.60
COLS, LAYERS, ABREAST = (-3.60, -2.85, -2.10), 3, 4
K, NOSE, REF, TH0, REST = 10.5e3, 3.7, 3.9, 0.055, 0.05
E0, STEP = 0.353, 0.15
BREAK = (M * G - 2000, M * G + 5000, M * G + 12000)
N_ARR, LAST, PAUSE = 30, 20.2, 0.6
VLAND, ZETA = 4.0, 0.3
S0, AX, GYS = 94.0, 502.0, 1275.0
REARW, FRONTW, RW = -3.15, 2.45, 0.50
LEDGE = (-4.62, 3.05)                       # top of the rock step the sheep jump from
HOP = 0.55

RED = (hex_rgb("#FF6A4D"), hex_rgb("#E03A2F"), hex_rgb("#A31F2B"))
ROCK = (hex_rgb("#E9A56B"), hex_rgb("#B96A45"), hex_rgb("#6E3B3A"))
WOOL = (hex_rgb("#FFFDF5"), hex_rgb("#E4DED6"), hex_rgb("#BDB4BE"))
FACE, PINE = hex_rgb("#3A3040"), (hex_rgb("#3FA36B"), hex_rgb("#237A58"), hex_rgb("#14503F"))
BARK = (hex_rgb("#A9744A"), hex_rgb("#6B4228"))

SLOTS = [(u, l, j) for l in range(LAYERS) for u in COLS for j in range(ABREAST)]


def arrivals():
    o = [0.0]
    for i in range(1, N_ARR):
        o.append(o[-1] + 0.95 - 0.45 * i / N_ARR)
    o = [x * LAST / o[-1] for x in o]
    o[-1] += PAUSE
    return o


def simulate(cap=N_ARR, t_end=26.0, hz=2400):
    arr = arrivals()
    up, th, w, dt = -E0, 0.30, -0.25, 1 / hz
    i0 = M * (8 * 8 + 3.5 ** 2) / 12
    n, su, sz, sq, ci, rows, breaks = 0, 0.0, 0.0, 0.0, 0, [], []
    sd = REF * math.sin(TH0)
    for i in range(int(t_end * hz)):
        t = i * dt
        while n < cap and arr[n] <= t:
            u, l, _ = SLOTS[n]
            z = HS + LH * l
            n, su, sz, sq = n + 1, su + u, sz + z, sq + u * u + z * z
            if n > 1:
                w += MS * VLAND * (u - up) / i0
        s, c = math.sin(th), math.cos(th)
        d = (NOSE - up) * s - sd
        f = K * d if d > 0 else 0.0
        load = (M + n * MS) * G - f
        if ci < 3 and load > BREAK[ci]:
            breaks.append((t, n, math.degrees(th)))
            up -= STEP
            ci += 1
        inertia = i0 + M * (HC * HC + up * up) + MS * (sq - 2 * up * su + n * up * up)
        q = (M * G * (-up * c + HC * s) + MS * G * ((su - n * up) * c + sz * s) - f * (NOSE - up) * c
             - 2 * ZETA * math.sqrt(inertia * 200e3) * w * (1 if d > 0 else 0.15))
        if i % (hz // 240) == 0:
            rows.append((t, th, w, up, f, load))
        w += q / inertia * dt
        th += w * dt
        if th < REST:
            return t, n, breaks, np.array(rows)
    return None, n, breaks, np.array(rows)


def net_moment(n, th=REST):
    """Nose-down moment on the edge after the third break, bus at rest at tilt th with n sheep (N m). Negative = back wheels stay down."""
    up = -E0 - 3 * STEP
    s, c = math.sin(th), math.cos(th)
    f = K * max(0.0, (NOSE - up) * s - REF * math.sin(TH0))
    sheep = sum((u - up) * c + (HS + LH * l) * s for u, l, _ in SLOTS[:n])
    return M * G * (-up * c + HC * s) + MS * G * sheep - f * (NOSE - up) * c


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=30)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgb(o, *c)
    return g


def ell(ctx, x, y, rx, ry, rot=0.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    ctx.scale(rx, ry)
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def fill(ctx, c, a=1.0):
    ctx.set_source_rgba(*c, a)
    ctx.fill()


def inked(ctx, c, w=0.06):
    if isinstance(c, cairo.Pattern):
        ctx.set_source(c)
    else:
        ctx.set_source_rgb(*c)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def stroke(ctx, pts, w, c, a=1.0):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.set_source_rgba(*c, a)
    ctx.set_line_width(w)
    ctx.stroke()


def box(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -TAU / 4, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, TAU / 4)
    ctx.arc(x + r, y + h - r, r, TAU / 4, TAU / 2)
    ctx.arc(x + r, y + r, r, TAU / 2, 3 * TAU / 4)
    ctx.close_path()


def profile(i):
    """Cliff face after i breaks: the top corner steps back 15 cm each time, the bulge under it goes with it."""
    x, b = -E0 - STEP * i, (1.0, 0.68, 0.34, 0.0)[i]
    return [(x, 0.0), (x + 0.10 + 0.34 * b, -0.42), (x + 0.16 + 0.70 * b, -0.95), (x + 0.12 + 0.78 * b, -1.45),
            (-0.72 + 0.66 * b, -2.0), (-0.66, -2.55)]


class Scene(ScaleScene):
    QUESTION = ("HOW MANY SHEEP", "SAVE THE BUS?")
    WHY = ("FARTHER FROM THE EDGE", "PULLS HARDER")
    UNIT = ("SHEEP", "SHEEP")
    ROOT = 43
    CEILING_DB = -4.0
    XFADE = (0.30, 0.05)
    EQ = ((50, -13.0), (120, -9.5), (250, -4.0), (500, 0.0), (900, 0.8), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        t, n, self.breaks, self.rows = simulate()
        assert t and n == N_ARR == 30 and len(self.breaks) == 3, (t, n, self.breaks)
        less = simulate(cap=N_ARR - 1, t_end=45.0)
        assert less[0] is None, "one sheep less must not be enough"
        assert net_moment(n) < 0 < net_moment(n - 1), "the bus must stay down with n sheep and not with one less"
        self.T_REV, self.T_TOTAL = float(t), 24.1
        super().__init__(seed, n)
        self.ev_t, self.ev_c = arrivals(), list(range(1, n + 1))
        r = self.rows
        g = lambda q: round(math.degrees(float(np.interp(q, r[:, 0], r[:, 1]))), 1)
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner=f"{n} sheep", answer=n, reveal_s=round(t, 2),
            edge_breaks=[dict(t=round(a, 2), sheep=b, tilt_deg=round(c, 1)) for a, b, c in self.breaks],
            tilt_deg_every_2s=[g(q) for q in range(0, int(t) + 1, 2)],
            last_sheep_lands_s=round(self.ev_t[-1], 2), with_29_sheep_settles_at_deg=round(math.degrees(less[3][-1, 1]), 1),
            net_moment_at_rest_Nm={str(q): round(net_moment(q)) for q in (n - 1, n)},
            max_tree_force_kN=round(float(r[:, 4].max()) / 1000, 1), max_edge_load_kN=round(float(r[:, 5].max()) / 1000, 1),
            note="answer = sheep on board when the back wheels touch the road, 29 sheep never bring it down")
        rnd = random.Random(5)
        self.bits = [[(rnd.uniform(-0.4, 0.5), rnd.uniform(-1.6, 0), rnd.uniform(0.1, 1.9), rnd.uniform(0.2, 1.8), rnd.uniform(0.05, 0.17),
                       rnd.uniform(-7, 7)) for _ in range(16)] for _ in range(3)]
        self.tuft = [(rnd.uniform(-2.4, 2.2), rnd.uniform(2, 6.5), rnd.uniform(-4.0, -1.8), rnd.uniform(0, 9)) for _ in range(34)]

    # ------------------------------------------------------------ state
    def state(self, t):
        """tilt (nose down), body coordinate of the edge, world x of the edge."""
        r = self.rows
        if t < self.T_REV:
            th = float(np.interp(t, r[:, 0], r[:, 1]))
        else:
            q = t - self.T_REV
            th = REST + 0.035 * math.exp(-q / 0.16) * abs(math.sin(q * 13))
        up = -E0
        for q, _, _ in self.breaks:
            up -= STEP * ease_in_out(ramp(t, q, q + 0.16))
        return th, up

    def count(self, t):
        return max(1, sum(1 for q in self.ev_t if q <= t + 1e-9))

    def world(self, u, z, th, up):
        c, s = math.cos(th), math.sin(th)
        return up + (u - up) * c + z * s, -(u - up) * s + z * c

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        th, up = self.state(t)
        s = S0 * (1 + 0.05 * (1 - ease_out(clamp(t / 0.9), 2)) + 0.055 * k)
        shake = sum(13 * math.exp(-(t - q[0]) / 0.22) for q in self.breaks if 0 <= t - q[0] < 1.5)
        shake += sum(9 * (i / 30) ** 1.5 * math.exp(-(t - q) / 0.10) for i, q in enumerate(self.ev_t) if 0 <= t - q < 0.8)
        shake += 12 * math.exp(-d / 0.14) if d >= 0 else 0
        ox, oy = AX + shake * math.sin(t * 61), GYS + shake * math.cos(t * 47)
        self.draw_back(ctx, t, k, ox, oy, s)
        ctx.save()
        ctx.translate(ox, oy)
        ctx.scale(s, -s)                                            # world meters, y up, 0 = the road
        self.draw_tree(ctx, t, th, up, d)
        self.draw_bus(ctx, t, th, up, d, k)
        self.draw_cliff(ctx, t, k)
        self.draw_hoppers(ctx, t, th, up, d)
        self.draw_debris(ctx, t, th, up, d)
        ctx.restore()
        if 0 <= d < 0.8:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, ox - 3.0 * s, oy, 800, (1.0, 0.92, 0.7), 0.6 * math.exp(-d / 0.14))
            ctx.restore()
        self.draw_question(ctx, res["font"], t, d)
        self.draw_counter(ctx, res["font"], t, d)

    def draw_back(self, ctx, t, k, ox, oy, s):
        mid = lambda a, b: mix(hex_rgb(a), hex_rgb(b), k)
        ctx.set_source(lin(0, 0, 0, H, ((0, mid("#3E4C9A", "#1FA3D8")), (0.45, mid("#9C7FC0", "#8FDDF0")), (0.75, mid("#F2B6A8", "#FFF0C4")),
                                       (1, mid("#8E6FA8", "#E8C49A")))))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        sx, sy = 860, 1010 - 190 * k
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, sx, sy, 520, (1.0, 0.8, 0.5), 0.5)
        ctx.restore()
        ell(ctx, sx, sy, 62, 62)
        fill(ctx, hex_rgb("#FFF6D0"))
        for q in range(5):
            x, y = (q * 337 + 15 * t) % 1400 - 160, 760 + (q * 197) % 330
            for dx, r in ((-58, 28), (-16, 44), (36, 36), (76, 22)):
                ell(ctx, x + dx, y, r * 1.25, r * 0.7)
                fill(ctx, (1, 1, 1), 0.38)
        for m, (c0, c1, y0) in enumerate((("#8C78B8", "#A9CFC9", 1180), ("#6E5A9C", "#E2A97C", 1330), ("#54437F", "#C67F5C", 1530))):
            ctx.move_to(-20, H)                                      # mesas far across the canyon
            for x in range(-20, W + 41, 10):
                v = math.sin(x / (170 - 25 * m) + 1.7 * m + 0.4) + 0.5 * math.sin(x / 71 + 2.1 * m)
                ctx.line_to(x, y0 + oy - GYS - 105 * clamp(2.2 * v, -1, 1) - 10 * math.sin(x / 23))
            ctx.line_to(W + 20, H)
            ctx.close_path()
            fill(ctx, mid(c0, c1))
        g = cairo.LinearGradient(0, 1450, 0, H)                     # mist far below
        g.add_color_stop_rgba(0, 1, 1, 1, 0)
        g.add_color_stop_rgba(1, 1, 0.97, 0.95, 0.75)
        ctx.set_source(g)
        ctx.rectangle(0, 1450, W, H - 1450)
        ctx.fill()
        for q in range(3):                                           # birds
            x, y = (1150 - 42 * t - 90 * q) % 1300 - 100, 1090 + 46 * q + 10 * math.sin(t + q)
            f = 13 * math.sin(t * 9 + q)
            stroke(ctx, ((x - 20, y - f), (x, y), (x + 20, y - f)), 5, INK, 0.7)

    def draw_cliff(self, ctx, t, k):
        gone = sum(1 for q in self.breaks if t >= q[0])
        face = profile(gone)
        tail = [(-0.95, -3.3), (-0.75, -4.2), (-1.15, -5.2), (-0.95, -6.4), (-1.3, -8.5)]
        ctx.move_to(-8, 0)
        for p in face + tail:
            ctx.line_to(*p)
        ctx.line_to(-8, -8.5)
        ctx.close_path()
        inked(ctx, lin(-6, 0, 0.6, -1.5, ((0, ROCK[1]), (0.75, ROCK[1]), (1, ROCK[0]))), 0.07)
        ctx.save()
        ctx.move_to(-8, 0)
        for p in face + tail:
            ctx.line_to(*p)
        ctx.line_to(-8, -8.5)
        ctx.close_path()
        ctx.clip()
        for m, y in enumerate((-0.95, -1.75, -2.7, -3.9, -5.2)):    # layers in the rock
            pts = [(-8 + 0.4 * q, y + 0.10 * math.sin(1.9 * q + m)) for q in range(24)]
            stroke(ctx, pts, 0.16 if m % 2 else 0.30, ROCK[2] if m % 2 else ROCK[0], 0.35)
        ctx.restore()
        if gone < 3:                                                 # the crack where the next piece will break
            q1 = self.breaks[gone][0]
            q0 = self.breaks[gone - 1][0] + 0.8 if gone else 0.0
            a = ease_in(ramp(t, q0, q1), 1.6)
            nxt = profile(gone + 1)
            m = 1 + int(a * 4.99)
            pts = [(x + 0.05 * (-1) ** i, y) for i, (x, y) in enumerate(nxt[:m + 1])]
            stroke(ctx, pts, 0.03 + 0.07 * a, INK, min(1.0, 5 * a))
        # road slab, drawn on top of the rock up to the corner
        xe = face[0][0]
        poly(ctx, ((-8, 0.0), (xe, 0.0), (xe + 0.03, -0.14), (xe - 0.10, -0.24), (-8, -0.24)))
        inked(ctx, hex_rgb("#5B5F73"), 0.05)
        for q in range(6):
            x = -7.6 + 1.15 * q
            if x + 0.55 < xe - 0.15:
                stroke(ctx, ((x, -0.11), (x + 0.55, -0.11)), 0.05, GOLD, 0.9)
        # rock step on the left with grass, the flock waits here
        poly(ctx, ((-9, LEDGE[1]), (LEDGE[0], LEDGE[1]), (LEDGE[0] + 0.07, LEDGE[1] - 0.7), (LEDGE[0] - 0.05, 1.5), (LEDGE[0] + 0.10, 0.7),
                   (LEDGE[0] + 0.02, 0.0), (-9, 0)))
        inked(ctx, lin(-6, 0, LEDGE[0], 0, ((0, ROCK[2]), (1, ROCK[1]))), 0.07)
        poly(ctx, ((-9, LEDGE[1] + 0.05), (LEDGE[0] + 0.05, LEDGE[1] + 0.05), (LEDGE[0] + 0.10, LEDGE[1] - 0.12), (-4.9, LEDGE[1] - 0.24),
                   (-5.2, LEDGE[1] - 0.14), (-5.6, LEDGE[1] - 0.26), (-9, LEDGE[1] - 0.2)))
        inked(ctx, hex_rgb("#79C257"), 0.05)

    def draw_tree(self, ctx, t, th, up, d):
        """A pine out of the cliff face. The nose of the bus rests on the trunk and bends it."""
        nx, ny = self.world(NOSE, 0.0, th, up)
        free = -REF * math.sin(TH0)
        if d >= 0:
            ny = free + 0.25 * (1 - math.exp(-d / 0.1) * math.cos(d * 16)) * math.exp(-d / 1.0)
            ny = min(ny, self.world(NOSE, 0.0, th, up)[1])
        y = min(ny, free + 0.05) - 0.14
        root, x = (-0.95, -3.05), nx - 0.05
        bend = free - ny
        b = (root, (1.3, -3.25 - 0.25 * bend), (x - 1.1, y - 1.05 + 0.25 * bend), (x, y), )
        pts = []
        for q in range(25):
            u = q / 24
            w = ((1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3)
            pts.append((sum(a * p[0] for a, p in zip(w, b)), sum(a * p[1] for a, p in zip(w, b))))
        tip = (x + 0.80, y + 1.45 - 0.25 * bend)
        ext = [(lerp(x, tip[0], q / 6) + 0.10 * math.sin(q), lerp(y, tip[1], (q / 6) ** 1.1)) for q in range(1, 7)]
        full = pts + ext
        for grow, col in ((0.06, INK), (0.0, BARK[1])):
            for q, (px, py) in enumerate(full):
                ell(ctx, px, py, lerp(0.30, 0.09, q / len(full)) + grow, lerp(0.30, 0.09, q / len(full)) + grow)
            fill(ctx, col)
        stroke(ctx, [(px, py + 0.07) for px, py in full[1:24]], 0.06, BARK[0])
        sway = 0.10 * math.sin(t * 2.3) + sum(0.35 * math.exp(-(t - q[0]) / 0.5) * math.sin((t - q[0]) * 15) for q in self.breaks if t >= q[0])
        for m, (i, sd, ln) in enumerate(((7, -1, 0.95), (10, 1, 0.75), (13, -1, 1.05), (17, -1, 0.95), (20, 1, 0.45), (21, -1, 0.85), (26, -1, 0.7),
                                         (27, 1, 0.75), (29, 1, 0.6), (30, -1, 0.5))):
            px, py = full[i]
            a = (-1.15 if sd < 0 else 1.25) + 0.12 * sway * (1 + 0.1 * m)
            self.bough(ctx, px, py, a, ln, PINE[m % 3])

    def bough(self, ctx, x, y, a, ln, c):
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(a)
        pts = [(0, 0.05)]
        for q in range(1, 6):
            pts += [(ln * (q - 0.35) / 5, 0.30 * (1 - q / 6.5)), (ln * q / 5, 0.14 * (1 - q / 5.5))]
        pts.append((ln * 1.1, 0))
        poly(ctx, pts + [(p[0], -p[1]) for p in reversed(pts)])
        inked(ctx, c, 0.05)
        ctx.restore()

    def draw_wheel(self, ctx, x, spin):
        ell(ctx, x, -0.13 + RW, RW, RW)
        inked(ctx, hex_rgb("#2A2C3A"), 0.07)
        ell(ctx, x, -0.13 + RW, 0.27, 0.27)
        inked(ctx, hex_rgb("#D9DEE8"), 0.04)
        for q in range(5):
            a = spin + q * TAU / 5
            ell(ctx, x + 0.16 * math.cos(a), -0.13 + RW + 0.16 * math.sin(a), 0.04, 0.04)
            fill(ctx, INK)

    def draw_bus(self, ctx, t, th, up, d, k):
        ctx.save()
        c, s = math.cos(th), math.sin(th)
        ctx.transform(cairo.Matrix(c, -s, s, c, up - up * c, up * s))  # body (u, z) -> world
        fear = clamp(0.35 + th / 0.25) if d < 0 else 0.0
        # far rail of the open deck, then the sheep, then the near side
        stroke(ctx, ((-3.95, 2.84), (3.75, 2.84)), 0.09, INK)
        stroke(ctx, ((-3.95, 2.84), (3.75, 2.84)), 0.045, CREAM)
        ctx.rectangle(-3.95, 2.0, 7.7, 0.35)
        inked(ctx, RED[2], 0.05)
        n = self.count(t)
        for l in range(LAYERS):
            for j in range(ABREAST):
                for ci in range(len(COLS)):
                    i = l * ABREAST * len(COLS) + ci * ABREAST + j
                    if i < n:
                        self.draw_sheep(ctx, *self.slot_xy(i, t, d), i, t, age=t - self.ev_t[i], happy=d > 0)
        for q in range(3):                                           # empty seats in front
            box(ctx, -0.55 + 1.3 * q, 2.1, 0.34, 0.80, 0.1)
            inked(ctx, hex_rgb("#3FB7C4"), 0.05)
        for x in np.linspace(-3.95, 3.75, 8):
            stroke(ctx, ((x, 2.4), (x, 2.74)), 0.07, INK)
        stroke(ctx, ((-3.97, 2.74), (3.77, 2.74)), 0.12, INK)
        stroke(ctx, ((-3.97, 2.74), (3.77, 2.74)), 0.065, CREAM)
        box(ctx, -4.0, 0.0, 7.85, 2.44, 0.24)
        inked(ctx, lin(0, 2.7, 0, 0, ((0, RED[0]), (0.35, RED[1]), (1, RED[2]))), 0.08)
        ctx.rectangle(-3.96, 2.10, 7.77, 0.20)
        fill(ctx, CREAM)
        ctx.rectangle(-3.96, 0.62, 7.77, 0.10)
        fill(ctx, GOLD)
        for q in range(5):                                           # windows
            x = -3.62 + 1.17 * q
            box(ctx, x, 1.02, 1.0, 0.88, 0.14)
            inked(ctx, lin(x, 1.9, x + 0.6, 1.0, ((0, hex_rgb("#CFF3FF")), (1, hex_rgb("#5E9FC4")))), 0.06)
            stroke(ctx, ((x + 0.25, 1.15), (x + 0.50, 1.75)), 0.08, (1, 1, 1), 0.45)
        box(ctx, 2.35, 0.88, 1.36, 1.05, 0.16)                       # the driver's window
        inked(ctx, lin(0, 1.9, 0, 0.9, ((0, hex_rgb("#E4FAFF")), (1, hex_rgb("#8CC8DE")))), 0.07)
        self.draw_dog(ctx, t, d, fear)
        on = d > 0 or math.sin(t * 9) > 0                            # blinking lights
        ell(ctx, 3.72, 0.45, 0.12, 0.15)
        inked(ctx, hex_rgb("#FFF3B0") if on else hex_rgb("#C9A24A"), 0.05)
        ell(ctx, -3.86, 0.45, 0.09, 0.14)
        inked(ctx, hex_rgb("#FFC23D") if on else hex_rgb("#8A3A20"), 0.05)
        stroke(ctx, ((-3.9, 0.07), (3.75, 0.07)), 0.14, INK)
        for x in (REARW, FRONTW):
            ctx.new_sub_path()
            ctx.arc(x, 0.37, RW + 0.10, 0, math.pi)
            ctx.close_path()
            fill(ctx, INK)
        self.draw_wheel(ctx, REARW, 0.0)
        self.draw_wheel(ctx, FRONTW, 0.8 * math.sin(t * 0.9) + 0.5 * t)
        ctx.restore()

    def draw_dog(self, ctx, t, d, fear):
        x, z = 2.98, 1.33 + 0.02 * math.sin(t * 30) * fear + (0.06 * abs(math.sin(d * 9)) if d > 0 else 0)
        for sd in (-1, 1):                                           # paws on the window
            ell(ctx, x + 0.42 * sd, 1.08 + (0.12 if d > 0 else 0), 0.12, 0.10)
            inked(ctx, hex_rgb("#F3D9A8"), 0.04)
        for sd in (-1, 1):
            ell(ctx, x + 0.36 * sd, z + 0.04 + 0.10 * fear, 0.11, 0.25, sd * (0.5 + 0.5 * fear))
            inked(ctx, hex_rgb("#8A5632"), 0.045)
        ell(ctx, x, z + 0.06, 0.34, 0.33)
        inked(ctx, hex_rgb("#E0A868"), 0.05)
        ell(ctx, x + 0.04, z - 0.10, 0.19, 0.14)
        fill(ctx, hex_rgb("#FBE8C8"))
        ell(ctx, x + 0.05, z - 0.02, 0.07, 0.05)
        fill(ctx, INK)
        for sd in (-1, 1):
            r = 0.075 + 0.035 * fear
            ell(ctx, x + 0.02 + 0.14 * sd, z + 0.15, r, r)
            inked(ctx, (1, 1, 1), 0.03)
            ell(ctx, x + 0.05 + 0.14 * sd, z + 0.15 - 0.03 * fear, 0.04, 0.045)
            fill(ctx, INK)
        if d > 0:
            ell(ctx, x + 0.05, z - 0.18, 0.10, 0.08)
            inked(ctx, hex_rgb("#FF7C8C"), 0.03)
        else:
            stroke(ctx, [(x - 0.07 + 0.04 * q, z - 0.17 + 0.02 * (-1) ** q) for q in range(7)], 0.035, INK)
        ctx.move_to(x - 0.28, z + 0.33)                              # driver's cap
        ctx.curve_to(x - 0.24, z + 0.56, x + 0.24, z + 0.56, x + 0.30, z + 0.33)
        ctx.close_path()
        inked(ctx, hex_rgb("#2E4C8C"), 0.045)
        stroke(ctx, ((x + 0.05, z + 0.33), (x + 0.46, z + 0.31)), 0.07, INK)

    def slot_xy(self, i, t, d):
        u, l, j = SLOTS[i]
        h = 0.0
        if d > 0:                                                    # a small cheer after the wheels are down
            h = 0.16 * abs(math.sin(d * 8 + 1.3 * i)) * math.exp(-d / 1.6) * ramp(d, 0, 0.1)
        return u + 0.11 * (j - 1.5), HS - 0.04 + LH * l + 0.14 - 0.09 * j + h

    def draw_sheep(self, ctx, x, y, i, t, age=9.0, happy=False, air=0.0):
        sq = 0.22 * math.exp(-age / 0.09) if 0 <= age < 0.6 else 0.0
        h1 = (i * 0.618034) % 1
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(1 + 0.6 * sq, 1 - sq)
        for lx in (-0.22, -0.08, 0.12, 0.24):
            stroke(ctx, ((lx, 0.05), (lx + (0.16 * air * (1 if lx > 0 else -1)), -0.22 + 0.06 * air)), 0.075, FACE)
        puffs = [(0.36 * math.cos(a), 0.17 + 0.20 * math.sin(a), 0.17) for a in np.linspace(0, TAU, 9)[:-1]]
        for px, py, r in puffs:
            ell(ctx, px, py, r + 0.035, r + 0.035)
        fill(ctx, INK)
        for px, py, r in puffs:
            ell(ctx, px, py, r, r)
        ell(ctx, 0, 0.17, 0.38, 0.24)
        ctx.set_source(lin(0, 0.5, 0, -0.12, ((0, WOOL[0]), (0.55, WOOL[1]), (1, WOOL[2]))))
        ctx.fill()
        for q in range(3):                                           # curls
            a = 0.9 + q * 1.0 + h1
            ctx.new_sub_path()
            ctx.arc(-0.20 + 0.17 * q, 0.20 + 0.05 * math.sin(a * 5), 0.06, a, a + 3.6)
            ctx.set_source_rgba(*WOOL[2], 1)
            ctx.set_line_width(0.03)
            ctx.stroke()
        nod = 0.03 * math.sin(t * (3 + 2 * h1) + 7 * h1)
        hx, hy = 0.42, 0.30 + nod
        ell(ctx, hx - 0.12, hy + 0.09, 0.11, 0.05, 2.7)
        inked(ctx, FACE, 0.025)
        ell(ctx, hx, hy, 0.13, 0.17, 0.35)
        inked(ctx, FACE, 0.03)
        ell(ctx, hx - 0.04, hy + 0.15, 0.11, 0.075)
        fill(ctx, WOOL[0])
        ell(ctx, hx + 0.03, hy + 0.05, 0.045, 0.05)
        fill(ctx, (1, 1, 1))
        blink = math.sin(t * 1.3 + 9 * h1) > 0.985
        ell(ctx, hx + 0.045, hy + 0.045, 0.022, 0.006 if blink else 0.027)
        fill(ctx, INK)
        if happy or air > 0.1:
            ell(ctx, hx + 0.06, hy - 0.09, 0.04, 0.03)
            fill(ctx, hex_rgb("#FF8C9A"))
        ctx.restore()

    def draw_hoppers(self, ctx, t, th, up, d):
        """The flock on the rock step and the sheep that is in the air."""
        nxt = next((i for i, q in enumerate(self.ev_t) if q > t), None)
        y0 = LEDGE[1] + 0.27
        start = -4.98
        if nxt is not None:
            q = self.ev_t[nxt]
            hop = ramp(t, q - HOP, q)
            if hop > 0:
                u, z = self.slot_xy(nxt, t, d)
                x1, y1 = self.world(u, z, th, up)
                top = max(y0, y1) + 0.55
                x = lerp(start, x1, hop)
                y = (1 - hop) ** 2 * y0 + 2 * hop * (1 - hop) * (2 * top - 0.5 * (y0 + y1)) + hop * hop * y1
                self.draw_sheep(ctx, x, y, nxt, t, air=math.sin(math.pi * hop))
        first = nxt if nxt is not None else N_ARR
        q = self.ev_t[first] if first < N_ARR else 1e9
        for m in range(3):                                           # those in line walk up as places open
            i = first + m
            if m == 0 and t > q - HOP:
                continue
            walk = ramp(t, q - HOP, q) if q < 1e8 else 0.0
            x = start - 0.82 * (m - walk)
            bob = 0.05 * abs(math.sin(walk * math.pi * 2))
            crouch = 0.10 * ramp(t, q - HOP - 0.18, q - HOP) if m == 0 and q < 1e8 else 0.0
            if d > 0:
                bob = 0.14 * abs(math.sin(d * 8 + m)) * math.exp(-d / 1.6)
            self.draw_sheep(ctx, x, y0 + bob - crouch, i, t, happy=d > 0)

    def draw_debris(self, ctx, t, th, up, d):
        for m, (q, _, _) in enumerate(self.breaks):
            u = t - q
            if not 0 <= u < 2.2:
                continue
            a, b = profile(m), profile(m + 1)
            pts = a + b[::-1]
            cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            ctx.save()                                               # the piece itself
            ctx.translate(cx + 0.55 * u, cy - 0.5 * G * u * u)
            ctx.rotate(-1.1 * u)
            poly(ctx, [(p[0] - cx, p[1] - cy) for p in pts])
            inked(ctx, lin(0, 0.8, 0, -0.8, ((0, ROCK[0]), (1, ROCK[1]))), 0.06)
            ctx.restore()
            for x, y, vx, vy, r, sp in self.bits[m]:
                ctx.save()
                ctx.translate(a[0][0] + x + vx * u, y + vy * u - 0.5 * G * u * u)
                ctx.rotate(sp * u)
                poly(ctx, [(r * (1 + 0.3 * math.sin(3 * j + sp)) * math.cos(j * TAU / 5), r * math.sin(j * TAU / 5)) for j in range(5)])
                inked(ctx, ROCK[int(10 * r) % 2], 0.035)
                ctx.restore()
            for j in range(9):                                       # dust
                h1, h2 = (j * 0.618034) % 1, (j * 0.754877) % 1
                e = ease_out(clamp(u / 1.1), 2)
                ell(ctx, a[0][0] - 0.1 + (h1 - 0.25) * 1.6 * e, -0.9 + (h2 - 0.6) * 1.5 * e, 0.15 + 0.45 * e, 0.12 + 0.36 * e)
                fill(ctx, hex_rgb("#FFE3C2"), 0.45 * (1 - clamp(u / 1.1)))
        if d > 0:
            for m in range(8):                                       # dust under the back wheels
                e = ease_out(clamp(d / 0.8), 2)
                sd = 1 if m % 2 else -1
                ell(ctx, REARW + sd * (0.3 + (0.3 + 0.22 * m) * e), 0.12 + 0.05 * m * e, 0.10 + 0.3 * e, 0.08 + 0.24 * e)
                fill(ctx, (1, 0.95, 0.88), 0.7 * (1 - clamp(d / 0.8)))
            for x, vy, x0, ph in self.tuft:                          # tufts of wool
                y = 4.2 + vy * d * math.exp(-d * 0.9) - 0.9 * d * d
                px = x0 + x * (1 - math.exp(-1.4 * d)) + 0.12 * math.sin(4 * d + ph)
                for grow, c in ((0.03, INK), (0.0, WOOL[0])):
                    for q in range(4):
                        a = ph + d + q * TAU / 4
                        ell(ctx, px + 0.085 * math.cos(a), y + 0.07 * math.sin(a), 0.09 + grow, 0.085 + grow)
                    fill(ctx, c)

    def draw_question(self, ctx, font, t, d):
        tail = 1.0 - ramp(t, self.T_TOTAL - 0.48, self.T_TOTAL - 0.33)
        lines, a, sc = (self.QUESTION, 1.0 - ramp(d, 0.0, 0.08), 1.0)
        if d > 0.10:
            lines, a, sc = self.WHY, ramp(d, 0.10, 0.20) * tail, 1.06 - 0.06 * ease_out(clamp((d - 0.1) / 0.2), 2)
        for m, line in enumerate(lines):
            z = min(112.0, 112.0 * 830 / font.width(line, 112)) * sc
            font.draw(ctx, line, self.HX, 276 + 122 * m, z, (CREAM, GOLD)[m], anchor="c", alpha=a, stroke=INK, stroke_w=15, shadow=7)

    def draw_counter(self, ctx, font, t, d):
        tail = 1.0 - ramp(t, self.T_TOTAL - 0.48, self.T_TOTAL - 0.33) if d > 0 else 1.0
        if tail <= 0.003:
            return
        n = self.count(t)
        q = t - self.ev_t[n - 1]
        pop = 1 + 0.16 * math.exp(-q / 0.10) + (0.16 * ease_out_back(clamp(d / 0.3)) if d >= 0 else 0)
        ctx.save()
        ctx.translate(self.HX, 600)
        ctx.scale(pop, pop)
        font.draw(ctx, str(n), 0, 0, 150, GOLD if d >= 0 else mix((1, 1, 1), GOLD, n / 60), anchor="c", alpha=tail, stroke=INK, stroke_w=16,
                  shadow=8)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def bleat(self, f, dur, rng):
        tt = np.arange(int(dur * au.SR)) / au.SR
        ph = TAU * np.cumsum(f * (1 + 0.035 * np.sin(TAU * 11 * tt)) * (1.06 - 0.16 * tt / dur)) / au.SR
        x = sum(np.sin(h * ph) * a for h, a in ((1, 0.5), (2, 1.0), (3, 0.9), (4, 0.5), (5, 0.35), (6, 0.2), (7, 0.12)))
        return x * (0.72 + 0.28 * np.sin(TAU * 11 * tt)) * np.minimum(1, tt / 0.03) * np.minimum(1, (dur - tt) / 0.08) / 2.4

    def audio(self):
        rng = np.random.default_rng(self.seed + 21)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx, bed, hits = (np.zeros((n + tail, 2)) for _ in range(3))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=51, gain=0.5)
        env = lambda x, d: x * np.exp(-np.arange(len(x)) / sr / d)
        T = self.T_REV
        marks = []
        for i, q in enumerate(self.ev_t):
            k = i / self.answer
            if i:
                au.place(fx, au.swept_noise(rng, 0.40, 500, 1500), q - 0.45, 0.10, -0.5)
                au.place(hits, au.boom(rng, 0.30, 190, 80), q, 0.42 + 0.45 * k, -0.4)
                au.place(hits, env(au.noise(rng, 0.10, 600, 3500), 0.025), q, 0.32 + 0.55 * k, -0.4)
                au.place(fx, au.marimba(au.hz(55 + (0, 2, 4, 7, 9)[i % 5] + 12 * (i // 10)), 0.5), q, 0.20, -0.2)
            if i % 2 == 0 and i < self.answer - 1:
                au.place(fx, self.bleat(250 + 130 * ((i * 0.618) % 1), 0.34, rng), q + 0.06, 0.20, -0.5 + 0.3 * (i % 3))
        w = self.rows                                                # metal creaks while the bus turns quickly
        last = -9.0
        for a, _, om, _, _, _ in w[::12]:
            if abs(om) > 0.035 and a - last > 0.85 and a < T - 0.6:
                f0 = 320 + 1500 * abs(om)
                tt = np.arange(int(0.5 * sr)) / sr
                ph = TAU * np.cumsum(f0 * (1 + 0.25 * np.sin(TAU * 1.1 * tt)) * (1 + 0.05 * np.sin(TAU * 31 * tt))) / sr
                au.place(fx, (np.sin(ph) + 0.6 * np.sin(2.03 * ph) + 0.4 * np.sin(3.1 * ph)) * np.sin(math.pi * tt / 0.5) ** 2, a, 0.07, 0.2)
                last = a
        for m, (q, _, _) in enumerate(self.breaks):                  # rock breaks off
            marks.append(q)
            au.place(hits, env(au.noise(rng, 0.08, 1500, 8000), 0.015), q, 0.8, 0.1)
            au.place(hits, au.boom(rng, 0.9, 150, 48), q, 0.85 + 0.1 * m, 0.1)
            for j in range(12):
                au.place(hits, env(au.noise(rng, 0.14, 250, 2200 + 200 * j), 0.035), q + 0.05 + 0.07 * j + 0.03 * rng.random(),
                         0.42 * math.exp(-j / 6), 0.1 + 0.05 * j)
            au.place(fx, au.glide(780, 330, 0.5, harm=0.9), q + 0.10, 0.12, 0.3)   # the dog howls
            au.place(fx, self.bleat(420, 0.5, rng), q + 0.18, 0.18, -0.5)
        marks.append(T)
        au.place(hits, au.boom(rng, 1.0, 170, 50), T, 1.0, -0.4)
        au.place(hits, env(au.noise(rng, 0.2, 400, 4000), 0.05), T, 0.5, -0.4)
        for q, ln in ((0.22, 0.14), (0.42, 0.34)):                  # horn
            tt = np.arange(int(ln * sr)) / sr
            x = sum(np.sin(TAU * f * h * tt) / h for f in (370, 466) for h in range(1, 7))
            au.place(fx, x * np.minimum(1, tt / 0.01) * np.minimum(1, (ln - tt) / 0.03), T + q, 0.14, 0.3)
        for j in range(5):
            au.place(fx, self.bleat(240 + 45 * j, 0.42, rng), T + 0.55 + 0.13 * j, 0.15, -0.6 + 0.25 * j)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.22, 0.2 * (j - 2))
        duck = np.ones(n + tail)
        for m in marks:
            i0, i1, i2 = int((m - 0.08) * sr), int(m * sr), int((m + 0.3) * sr)
            duck[i0:i1] = np.minimum(duck[i0:i1], np.linspace(1, 0.4, i1 - i0))
            duck[i1:i2] = np.minimum(duck[i1:i2], np.linspace(0.4, 1, i2 - i1))
        dip = np.ones(n + tail)                                      # the music makes room for every landing
        for q in self.ev_t[1:]:
            i0, i1, i2 = int((q - 0.07) * sr), int(q * sr), int((q + 0.20) * sr)
            dip[i0:i1] = np.minimum(dip[i0:i1], np.linspace(1, 0.25, i1 - i0))
            dip[i1:i2] = np.minimum(dip[i1:i2], np.linspace(0.25, 1, i2 - i1))
        bed *= dip[:, None]
        out_ = (au.reverb(fx, rng, decay=0.9, wet=0.12) + 1.5 * bed) * duck[:, None] + au.reverb(hits, rng, decay=0.8, wet=0.10)
        out = out_[:n].copy()
        out[:tail] += out_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (2.6 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Every Sheep Helps the Bus… and Breaks the Cliff \U0001F411"
        desc = (
            "Lock in a flock size before the first rock falls \U0001F447\n"
            "The bus balances on the cliff edge like a ruler on a finger. Weight behind the edge pulls the back down, and the farther "
            "back a sheep stands, the harder it pulls. That is why the flock fills the last three rows first and then stacks up.\n"
            "I let the cliff fight back, because a flock that only helps was too easy. Each sheep also presses on the edge, and when "
            "the load gets too high a piece of rock breaks off. Then more of the bus hangs over the drop and it tips forward again.\n"
            "Numbers used: a 7,000 kg (15,400 lb) open-top bus, 26 ft long, with its center of mass about 35 cm (14 in) past the edge at the "
            "start. Sheep of 100 kg (220 lb) each, in rows 3.60, 2.85 and 2.10 m behind the middle of the bus. The rock loses 15 cm (6 in) at a time, at loads of 66.7, 73.7 and 80.7 kN. The pine "
            "under the nose bends like a spring of 10.5 kN per meter. The bus counts as saved when its back wheels touch the road.\n"
            "The bus never slides in this model. Each landing at 4 m/s (9 mph) gives it a push, and its swing is damped. The path of each "
            "jump, the falling rocks and the small bounce at the end are drawn for show.\n"
            "I coded the cliff, the flock and every baa myself. No footage, samples or stock media. The dog has a valid license.\n"
            "#sheep #balance #physics")
        pinned = "Who was braver, the first sheep or the last one? \U0001F411"
        for txt in (title, desc, pinned):
            assert ";" not in txt and "30" not in txt and "thirty" not in txt.lower()
        return dict(
            title=title, description=desc,
            tags=["sheep", "bus on a cliff", "cliff edge", "how many sheep", "balance", "center of mass", "lever", "physics simulation",
                  "prediction", "satisfying", "made with code"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon simulation, nothing realistic.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"bus {M:.0f} kg, 8 m, center of mass {HC} m above the frame and {E0} m past the edge at the start, rigid, no sliding",
                f"sheep {MS:.0f} kg, 4 abreast, rows at {COLS} m from the bus middle, {LAYERS} layers {LH} m apart, landing speed {VLAND} m/s",
                f"swing damping factor {ZETA} against a reference stiffness of 200 kN m/rad, 15% of that once the nose is off the pine",
                f"pine spring {K:.0f} N/m at the nose, touched {REF * math.sin(TH0):.2f} m below the road",
                f"edge breaks {STEP} m at loads {[round(b) for b in BREAK]} N",
                f"sheep land every {self.ev_t[1]:.2f} to {self.ev_t[-2] - self.ev_t[-3]:.2f} s, the last one waits {PAUSE} s longer",
                "29 sheep on board never bring the back wheels down (simulated for 45 s)",
            ])
