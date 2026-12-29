"""MELT THROUGH (TRIES family): which try gets the ice block through the round hole?

A 50 cm cube of ice slides down a steel chute at a round hole (50 cm across) in a thick wall. It is already sliding on
frame 0. A square face cannot pass a circle of the same width: the corners stick out. Every failed try the block bangs
the steel rim, the corners crush and spray chips, it rebounds, a winch drags it back up the chute and it waits in the
hot sun before the next release. The faces melt a little, the corners and edges melt much faster (an edge takes heat
from two faces, a corner from three), so each try the block is rounder and lighter. It passes on the first try whose
rounded square fits inside the circle (the reveal).

Model (all constants stated here and in the description, the try is computed from them, nothing is edited):
  * cross-section = rounded square: half-side s, corner radius r. It fits through a hole of radius R when its
    half-diagonal (s - r) * sqrt(2) + r <= R (the cradle keeps it centered), R = 25 cm;
  * start: s = 25 cm, r = 1 cm (factory edges), length 50 cm, ice 917 kg/m3 -> 114.6 kg;
  * each wait (about 66 min in hot sun, about 1.1 kW/m2) melts 1.3 cm off every face. Model simplification: a long
    edge melts twice as fast as a face (heat from two faces), so the corner radius grows 1.84 cm per wait;
  * hits only chip the front corners: about 160 J against about 1 MJ/m3 to crush ice = about 0.15 kg, no effect on fit.
Motion: real sliding on a 20 degree chute bending to level, ice on wet steel mu = 0.03, rebound with restitution 0.15.
Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- model (cm, kg)
R_HOLE = 25.0
S0, R0, L0 = 25.0, 1.0, 50.0
MELT_FACE = 1.3                    # cm off every face per hour-long wait in hot sun (about 1.1 kW/m2)
EDGE_FACTOR = 2.0                  # model simplification: a long edge melts twice as fast as a face
# edge apex recedes EDGE_FACTOR * d while faces recede d -> corner radius grows by this much per wait
MELT_EDGE = MELT_FACE * (EDGE_FACTOR - math.sqrt(2.0)) / (math.sqrt(2.0) - 1.0)
CRUSH_J_PER_M3 = 1.0e6             # energy to crush ice, about 1 MJ/m3 (compressive strength 5-25 MPa)
RHO = 0.917e-3                     # kg per cm3
G, MU, E_REST = 9.81, 0.03, 0.15


def half_diag(s, r):
    return (s - r) * math.sqrt(2.0) + r


def mass(s, r, L):
    return ((2 * s) ** 2 - (4 - math.pi) * r * r) * L * RHO


def tries():
    out = []
    s, r, L = S0, R0, L0
    for n in range(1, 9):
        e = half_diag(s, r)
        out.append(dict(n=n, s=s, r=r, L=L, e=e, m=mass(s, r, L), fits=e <= R_HOLE))
        if e <= R_HOLE:
            break
        out[-1]["after_hit"] = (s, r, L, mass(s, r, L))
        s, L, r = s - MELT_FACE, L - 2 * MELT_FACE, r + MELT_EDGE
    return out


TRIES = tries()
ANSWER = len(TRIES)
assert ANSWER == 5 and all(not t["fits"] for t in TRIES[:-1]) and TRIES[-1]["fits"]

T_REVEAL = 23.0
T_TOTAL = 24.1
HIT1 = 0.55

# ---------------------------------------------------------------------- projection (cabinet: planes facing us keep shape)
SC = 860.0                         # px per metre
KD, AD = 0.32, math.radians(40.0)  # depth axis: toward the viewer = down-left
X0, Y0 = 720.0, 900.0              # screen of the hole center
YH = 0.0                           # world height of the hole center (m)
FLOOR = -0.46
WALL_TOP = 0.40
WALL_T = 0.40
HX = 520.0
DZX, DZY = -SC * KD * math.cos(AD), SC * KD * math.sin(AD)


def P(x, y, z):
    return X0 + SC * x + DZX * z, Y0 - SC * (y - YH) + DZY * z


# chute path by arc length p (m) from the wall: level up to 0.9 m, bends to 20 degrees by 1.4 m
P_REL = 1.75
_NP = 600
_ps = np.linspace(0, 3.2, _NP)


def tilt(p):
    u = clamp((p - 0.9) / 0.5)
    return math.radians(20.0) * u * u * (3 - 2 * u)


_zs, _ys = [0.0], [0.0]
for i in range(1, _NP):
    dp = _ps[i] - _ps[i - 1]
    th = tilt(0.5 * (_ps[i] + _ps[i - 1]))
    _zs.append(_zs[-1] + dp * math.cos(th))
    _ys.append(_ys[-1] + dp * math.sin(th))
_zs, _ys = np.array(_zs), np.array(_ys)


def path(p):
    return float(np.interp(p, _ps, _zs)), float(np.interp(p, _ps, _ys))


def slide(p0, v0=0.0, dt=1 / 600):
    """Release at arc position p0 and slide toward the wall. Returns times and positions until p = 0."""
    ts, pp = [0.0], [p0]
    p, v, t = p0, v0, 0.0
    while p > 0:
        th = tilt(p)
        a = G * (math.sin(th) - MU * math.cos(th))
        v += a * dt
        p -= v * dt
        t += dt
        ts.append(t)
        pp.append(max(0.0, p))
    return np.array(ts), np.array(pp), v


SL_T, SL_P, V_HIT = slide(P_REL)
T_SLIDE = float(SL_T[-1])
V_BACK = E_REST * V_HIT
T_BACK = V_BACK / (MU * G)
D_BACK = V_BACK ** 2 / (2 * MU * G)
T_WINCH = 1.35
PERIOD = (T_REVEAL - HIT1) / (ANSWER - 1)
HITS = [HIT1 + i * PERIOD for i in range(ANSWER)]
RELEASES = [h - T_SLIDE for h in HITS]
T_HOLD = PERIOD - T_SLIDE - T_BACK - T_WINCH
CHIP_KG = [0.5 * t["m"] * V_HIT ** 2 / CRUSH_J_PER_M3 * 917.0 for t in TRIES[:-1]]  # crushed ice per hit
assert T_HOLD > 0.6, T_HOLD

SKY = (hex_rgb("#3E8FE0"), hex_rgb("#BFE6FF"))
ICE = hex_rgb("#BFEFFF")
ICE_D = hex_rgb("#4FA6CC")
TEAL = hex_rgb("#5FE0FF")
RED = hex_rgb("#FF5A4A")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def rsq(ctx, s, r):
    """Rounded square, half-side s, corner radius r (any units), centered on 0."""
    r = min(r, s)
    ctx.new_sub_path()
    ctx.arc(s - r, -s + r, r, -math.pi / 2, 0)
    ctx.arc(s - r, s - r, r, 0, math.pi / 2)
    ctx.arc(-s + r, s - r, r, math.pi / 2, math.pi)
    ctx.arc(-s + r, -s + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


class Scene(ScaleScene):
    QUESTION = ("WHICH TRY FITS THROUGH THE HOLE?",)
    WHY = ("EDGES MELT TWICE AS FAST",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.42, 0.05)
    ROOT = 44
    EQ = ((50, -14.0), (120, -7.0), (300, -1.5), (900, 0.0), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(5)
        self.shards = []
        for i, h in enumerate(HITS[:-1]):
            k = (i + 1) / ANSWER
            for c in range(4):
                sx, sy = (1 if c in (0, 3) else -1), (1 if c < 2 else -1)
                for _ in range(3 + i):
                    self.shards.append(dict(
                        t0=h, cx=sx, cy=sy, vx=sx * rng.uniform(0.4, 1.6) * (0.8 + k), vy=rng.uniform(0.3, 2.2) + 0.6 * sy,
                        vz=rng.uniform(0.3, 1.6), sz=rng.uniform(0.006, 0.014) * (1 + 0.3 * k),
                        rot=rng.uniform(0, TAU), spin=rng.uniform(-14, 14)))
        self.drops = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.uniform(0.7, 1.3)) for _ in range(26)]
        self.cracks = []
        for i in range(ANSWER - 1):
            cr = []
            for c in range(2 + i):
                a = rng.uniform(0, TAU)
                pts = [(0.85 * math.cos(a), 0.85 * math.sin(a))]
                for _ in range(4):
                    a += rng.uniform(-0.7, 0.7)
                    x, y = pts[-1]
                    pts.append((x - 0.22 * math.cos(a), y - 0.22 * math.sin(a)))
                cr.append(pts)
            self.cracks.append(cr)
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner=f"TRY {ANSWER}", answer=ANSWER, reveal_s=T_REVEAL,
            hits_s=[round(h, 2) for h in HITS[:-1]], fits_at_s=T_REVEAL,
            tries=[dict(n=t["n"], half_side_cm=round(t["s"], 2), corner_radius_cm=round(t["r"], 2),
                        length_cm=round(t["L"], 2), half_diagonal_cm=round(t["e"], 2), mass_kg=round(t["m"], 1),
                        fits=t["fits"]) for t in TRIES],
            hole_radius_cm=R_HOLE, impact_speed_ms=round(V_HIT, 2), slide_s=round(T_SLIDE, 2),
            rebound_m=round(D_BACK, 2), wait_in_sun_min=66, chip_kg_per_hit=[round(c, 3) for c in CHIP_KG],
            note="fit when (s - r) * sqrt(2) + r <= 25 cm; each hour-long wait faces - 1.3 cm, edges melt 2x faces "
                 "(corner radius + 1.84 cm); hits only chip the front corners (energy limited), no effect on fit")

    # ------------------------------------------------------------ state of the block at time t
    def phase(self, t):
        """(try index, phase name, time into phase)."""
        for i in range(ANSWER - 1, -1, -1):
            if t >= RELEASES[i]:
                break
        else:
            i = 0
        d = t - HITS[i]
        if d < 0:
            return i, "slide", t - RELEASES[i]
        if i == ANSWER - 1:
            return i, "pass", d
        if d < T_BACK:
            return i, "back", d
        if d < T_BACK + T_WINCH:
            return i, "winch", d - T_BACK
        return i, "hold", d - T_BACK - T_WINCH

    def shape(self, t):
        i, ph, u = self.phase(t)
        tr = TRIES[i]
        if ph in ("slide", "pass"):
            return tr["s"], tr["r"], tr["L"]
        s, r, L, _ = tr["after_hit"]
        if ph == "hold":
            k = ease_in_out(clamp(u / max(0.3, T_HOLD - 0.15)))
            nx = TRIES[i + 1]
            return lerp(s, nx["s"], k), lerp(r, nx["r"], k), lerp(L, nx["L"], k)
        return s, r, L

    def pos(self, t):
        """Arc position p of the far face (m; negative = inside the wall)."""
        i, ph, u = self.phase(t)
        if ph == "slide":
            return float(np.interp(u, SL_T, SL_P))
        if ph == "pass":
            return -(0.55 * V_HIT * u - 0.25 * u * u)
        if ph == "back":
            return V_BACK * u - 0.5 * MU * G * u * u
        if ph == "winch":
            return lerp(D_BACK, P_REL, ease_in_out(u / T_WINCH))
        return P_REL

    def chips_kg(self, t):
        return sum(CHIP_KG[j] for j, h in enumerate(HITS[:-1]) if t >= h)

    def mass_now(self, t):
        i, ph, u = self.phase(t)
        if ph in ("slide", "pass"):
            return TRIES[i]["m"] - self.chips_kg(t)
        s, r, L = self.shape(t)
        return mass(s, r, L) - self.chips_kg(t)

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - T_REVEAL
        k = clamp(t / T_REVEAL)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        i, ph, u = self.phase(t)
        hit_age = min([t - h for h in HITS[:-1] if t >= h] or [9.0])
        shake = 0.5 + 1.5 * k * k + (10.0 + 14.0 * k) * math.exp(-hit_age / 0.12)
        if d > 0:
            shake += 6.0 * math.exp(-d / 0.25)
        zoom = 1.0 + 0.14 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.06 * k ** 1.4
        ctx.save()
        ctx.translate(560 + shake * math.sin(t * 57.0), 1000 + shake * math.cos(t * 43.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-560, -1000)
        self.draw_sky(ctx, t, k)
        self.draw_ground(ctx, t, k)
        s, r, L = self.shape(t)
        p = self.pos(t)
        self.draw_hole_inside(ctx, t, s, r, L, p)
        self.draw_wall(ctx, t, k, hit_age)
        self.draw_chute(ctx)
        self.draw_puddle(ctx, t, k)
        self.draw_rope(ctx, t, p, s, ph)
        self.draw_block(ctx, t, s, r, L, p, front=True)
        self.draw_shards(ctx, t)
        self.draw_drips(ctx, t, s, L, p)
        if ph not in ("pass",) and hit_age < 0.7:
            self.draw_rim_ghost(ctx, hit_age)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, X0, Y0, 700, (0.85, 0.97, 1.0), 0.22 * a)
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t, k):
        g = cairo.LinearGradient(0, -100, 0, 700)
        g.add_color_stop_rgb(0, *mix(SKY[0], hex_rgb("#E0703A"), 0.55 * k))
        g.add_color_stop_rgb(1, *mix(SKY[1], hex_rgb("#FFD08A"), 0.6 * k))
        ctx.set_source(g)
        ctx.rectangle(-100, -100, W + 200, 900)
        ctx.fill()
        # hot sun sweeping across the sky: each wait in the sun is 45 minutes
        sx = 980 - 760 * clamp(t / T_REVEAL)
        sy = 250 + 60 * math.sin(math.pi * clamp(t / T_REVEAL))
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, sx, sy, 420, (1.0, 0.85, 0.5), 0.55)
        ctx.restore()
        ctx.arc(sx, sy, 58, 0, TAU)
        ctx.set_source(lin(sx, sy - 58, sx, sy + 58, ((0, (1, 1, 0.85)), (1, (1, 0.78, 0.35)))))
        ctx.fill()
        for j in range(5):                                       # heat shimmer lines
            y = 640 + 26 * j
            ctx.move_to(-40, y)
            for x in range(-40, W + 80, 40):
                ctx.line_to(x, y + 4 * math.sin(x * 0.03 + t * 5 + j))
            ctx.set_source_rgba(1, 1, 1, 0.05 + 0.04 * k)
            ctx.set_line_width(3)
            ctx.stroke()

    def draw_ground(self, ctx, t, k):
        x0, y0 = P(-3, FLOOR, 0)
        ctx.set_source(lin(0, y0, 0, H, ((0, mix(hex_rgb("#C9B48A"), hex_rgb("#D8B27A"), k)),
                                         (1, hex_rgb("#6E5A3A")))))
        ctx.rectangle(-100, y0, W + 200, H - y0 + 100)
        ctx.fill()
        ctx.set_source_rgba(0.3, 0.22, 0.12, 0.25)               # paving joints running toward us
        ctx.set_line_width(3)
        for j in range(-8, 9):
            a = P(j * 0.35, FLOOR, 0)
            b = P(j * 0.35, FLOOR, 3.5)
            ctx.move_to(*a)
            ctx.line_to(*b)
        for j in range(1, 8):
            a = P(-3, FLOOR, j * 0.45)
            b = P(3, FLOOR, j * 0.45)
            ctx.move_to(*a)
            ctx.line_to(*b)
        ctx.stroke()

    def hole_path(self, ctx, z=0.0, rad=R_HOLE / 100):
        cx, cy = P(0, YH, z)
        ctx.new_sub_path()
        ctx.arc(cx, cy, rad * SC, 0, TAU)

    def draw_hole_inside(self, ctx, t, s, r, L, p):
        ctx.save()
        self.hole_path(ctx)
        ctx.clip()
        cx, cy = P(0, YH, 0)
        ctx.set_source(lin(cx - 220, cy - 220, cx + 220, cy + 220, ((0, (0.18, 0.18, 0.2)), (1, (0.45, 0.43, 0.42)))))
        ctx.paint()
        self.hole_path(ctx, -WALL_T)                              # far opening: bright field beyond
        ctx.set_source(lin(0, cy - 300, 0, cy + 200, ((0, (0.75, 0.92, 1.0)), (1, (0.55, 0.85, 0.45)))))
        ctx.fill()
        if p < 0.6:
            self.draw_block(ctx, t, s, r, L, p, front=False)
        ctx.restore()

    def draw_wall(self, ctx, t, k, hit_age):
        tl, tr_ = P(-3, WALL_TOP, 0), P(3, WALL_TOP, 0)
        bl, br = P(-3, FLOOR, 0), P(3, FLOOR, 0)
        tl2, tr2 = P(-3, WALL_TOP, -WALL_T), P(3, WALL_TOP, -WALL_T)
        ctx.move_to(*tl)                                          # top of the wall (we see its thickness)
        ctx.line_to(*tr_)
        ctx.line_to(*tr2)
        ctx.line_to(*tl2)
        ctx.close_path()
        ctx.set_source(lin(0, tl2[1], 0, tl[1], ((0, hex_rgb("#C9C2B8")), (1, hex_rgb("#EDE6DA")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        ctx.rectangle(tl[0], tl[1], tr_[0] - tl[0], bl[1] - tl[1])
        self.hole_path(ctx)
        ctx.set_source(lin(0, tl[1], 0, bl[1], ((0, hex_rgb("#B9AE9E")), (1, hex_rgb("#8C8072")))))
        ctx.fill()
        ctx.save()                                                # concrete blocks, cut around the hole
        ctx.rectangle(tl[0], tl[1], tr_[0] - tl[0], bl[1] - tl[1])
        self.hole_path(ctx, 0, R_HOLE / 100 + 0.035)
        ctx.clip()
        ctx.set_source_rgba(0.25, 0.2, 0.16, 0.35)
        ctx.set_line_width(4)
        rows = 6
        for j in range(rows + 1):
            y = lerp(tl[1], bl[1], j / rows)
            ctx.move_to(tl[0], y)
            ctx.line_to(tr_[0], y)
            off = 0 if j % 2 else 110
            for x in np.arange(tl[0] + off, tr_[0], 220):
                if j < rows:
                    ctx.move_to(x, y)
                    ctx.line_to(x, lerp(tl[1], bl[1], (j + 1) / rows))
        ctx.stroke()
        ctx.restore()
        ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.move_to(*tl)
        ctx.line_to(*tr_)
        ctx.stroke()
        # steel rim around the hole, it rings on every hit
        cx, cy = P(0, YH, 0)
        ring = (R_HOLE / 100) * SC
        ctx.arc(cx, cy, ring + 16, 0, TAU)
        ctx.arc_negative(cx, cy, ring, TAU, 0)
        ctx.set_source(lin(cx - ring, cy - ring, cx + ring, cy + ring,
                           ((0, (0.95, 0.97, 1.0)), (0.5, (0.55, 0.6, 0.66)), (1, (0.25, 0.28, 0.32)))))
        ctx.fill()
        ctx.arc(cx, cy, ring + 16, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.arc(cx, cy, ring, 0, TAU)
        ctx.set_line_width(3)
        ctx.stroke()
        if hit_age < 0.5:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            ctx.arc(cx, cy, ring + 8, 0, TAU)
            ctx.set_source_rgba(1.0, 0.8, 0.5, 0.7 * math.exp(-hit_age / 0.12))
            ctx.set_line_width(14)
            ctx.stroke()
            ctx.restore()

    def draw_chute(self, ctx):
        """Steel chute from the hole toward us, bending up into the 20 degree ramp; two rails and legs."""
        pts = np.linspace(0, 3.2, 60)
        half = 0.30
        bot = -0.25
        for side in (-1, 1):
            if side == 1:
                continue
        top_l = [P(-half, bot + path(p)[1], path(p)[0]) for p in pts]
        top_r = [P(half, bot + path(p)[1], path(p)[0]) for p in pts]
        for p_ in (0.6, 1.6, 2.5):                                # legs
            z, y = path(p_)
            for xx in (-half, half):
                a = P(xx, bot + y - 0.02, z)
                b = P(xx, FLOOR, z)
                ctx.move_to(*a)
                ctx.line_to(*b)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(16)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.45, 0.5, 0.56)
        ctx.set_line_width(9)
        ctx.stroke()
        ctx.move_to(*top_l[0])
        for q in top_l[1:]:
            ctx.line_to(*q)
        for q in reversed(top_r):
            ctx.line_to(*q)
        ctx.close_path()
        ctx.set_source(lin(top_l[0][0], top_l[0][1], top_l[-1][0], top_l[-1][1],
                           ((0, (0.55, 0.6, 0.66)), (1, (0.78, 0.82, 0.86)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        for side_pts in (top_l, top_r):                           # rails with a highlight
            ctx.move_to(*side_pts[0])
            for q in side_pts[1:]:
                ctx.line_to(*q)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(14)
            ctx.stroke_preserve()
            ctx.set_source_rgb(0.85, 0.88, 0.92)
            ctx.set_line_width(6)
            ctx.stroke()

    def block_matrix(self, p, w):
        """Cairo matrix mapping local (u, v) metres of the slice at depth w (m from the far face) to the screen."""
        z, y = path(max(0.0, p + w)) if p + w > 0 else (p + w, 0.0)
        th = tilt(max(0.0, p + w))
        sx, sy = P(0, YH + y, z)
        # local u -> +x, local v (up from the chute) -> world (0, cos th, -sin th)
        ux = (SC, 0.0)
        vv = (DZX * -math.sin(th), -SC * math.cos(th) + DZY * -math.sin(th))
        return cairo.Matrix(ux[0], ux[1], vv[0], vv[1], sx, sy)

    def draw_block(self, ctx, t, s, r, L, p, front):
        """Ice block as stacked slices from the far face to the near face. front=False draws only the part inside
        the wall (caller clips to the hole); front=True only the part in front of the wall."""
        s_m, r_m, L_m = s / 100, r / 100, L / 100
        hit_age = min([t - h for h in HITS[:-1] if t >= h] or [9.0])
        wob = math.radians(2.2) * math.exp(-hit_age / 0.25) * math.sin(hit_age * 38) if hit_age < 1.5 else 0.0
        n = 18
        ws = [L_m * j / (n - 1) for j in range(n)]
        if front:
            ws = [w for w in ws if p + w >= 0]
            if not ws:
                return
            if p < 0:
                ws = [-p] + [w for w in ws if w > -p + 1e-4]
        else:
            ws = [w for w in ws if p + w < 0]
            if not ws:
                return
        ws = sorted(ws)
        for pas in (0, 1):
            for j, w in enumerate(ws):
                ctx.save()
                ctx.transform(self.block_matrix(p, w))
                ctx.rotate(wob)
                rsq(ctx, s_m, r_m)
                ctx.restore()
                if pas == 0:
                    ctx.set_source_rgb(*INK)
                    ctx.set_line_width(9)
                    ctx.stroke()
                else:
                    f = j / max(1, len(ws) - 1)
                    ctx.set_source_rgba(*mix(ICE_D, ICE, 0.25 + 0.55 * f), 0.96)
                    ctx.fill()
        if not front:
            return
        # near face: frosty gradient, highlight, cracks, outline
        w = max(ws)
        ctx.save()
        ctx.transform(self.block_matrix(p, w))
        ctx.rotate(wob)
        rsq(ctx, s_m, r_m)
        g = cairo.RadialGradient(-0.3 * s_m, 0.35 * s_m, 0.02, 0, 0, 1.5 * s_m)
        g.add_color_stop_rgba(0, 0.98, 1.0, 1.0, 0.98)
        g.add_color_stop_rgba(0.55, *ICE, 0.95)
        g.add_color_stop_rgba(1, *mix(ICE_D, ICE, 0.4), 0.95)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        ctx.set_source_rgba(1, 1, 1, 0.5)                         # glossy streak
        ctx.move_to(-s_m * 0.9, s_m * 0.2)
        ctx.line_to(-s_m * 0.2, s_m * 0.95)
        ctx.line_to(-s_m * 0.02, s_m * 0.95)
        ctx.line_to(-s_m * 0.72, s_m * 0.2)
        ctx.close_path()
        ctx.fill()
        ctx.set_source_rgba(0.75, 0.95, 1.0, 0.35)                # frosted rim inside the edge
        rsq(ctx, s_m * 0.92, max(0.001, r_m * 0.92))
        ctx.set_line_width(0.03)
        ctx.stroke()
        nc = sum(1 for h in HITS[:-1] if t >= h)
        ctx.set_line_width(0.006)
        for ci in range(min(nc, len(self.cracks))):
            for cr in self.cracks[ci]:
                ctx.move_to(cr[0][0] * s_m, cr[0][1] * s_m)
                for x, y in cr[1:]:
                    ctx.line_to(x * s_m, y * s_m)
                ctx.set_source_rgba(1, 1, 1, 0.85)
                ctx.stroke()
        ctx.restore()
        rsq(ctx, s_m, r_m)
        ctx.restore()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()

    def draw_rim_ghost(self, ctx, age):
        """Right after a failed hit the hole outline flashes over the block, so the corners sticking out read."""
        a = 0.9 * (1.0 - ramp(age, 0.35, 0.7))
        cx, cy = P(0, YH, 0)
        ctx.save()
        ctx.arc(cx, cy, R_HOLE / 100 * SC, 0, TAU)
        ctx.set_source_rgba(*RED, a)
        ctx.set_line_width(7)
        ctx.set_dash([22, 14])
        ctx.stroke()
        ctx.restore()

    def draw_rope(self, ctx, t, p, s, ph):
        """Winch cable from the near face up the chute (it drags the block back after every miss)."""
        if p < 0.0 or (ph == "slide" and self.phase(t)[0] == ANSWER - 1):
            return                                                # last try: the cable is unhooked
        z, y = path(max(0.0, p + 0.5))
        a = P(0, YH + y, z)
        b = P(0, YH + path(3.2)[1] + 0.3, path(3.2)[0] + 0.6)
        sag = 0.0 if ph == "winch" else 40.0
        ctx.move_to(*a)
        ctx.curve_to(a[0] + (b[0] - a[0]) * 0.3, a[1] + sag, a[0] + (b[0] - a[0]) * 0.7, b[1] + sag, *b)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(8)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.62, 0.52, 0.32)
        ctx.set_line_width(4)
        ctx.stroke()

    def draw_shards(self, ctx, t):
        g = 9.81
        for sh in self.shards:
            u = t - sh["t0"]
            if u < 0 or u > 1.4:
                continue
            x = sh["cx"] * 0.22 + sh["vx"] * u
            y = YH + sh["cy"] * 0.22 + sh["vy"] * u - 0.5 * g * u * u
            z = 0.02 + sh["vz"] * u
            if y < FLOOR:
                continue
            sx, sy = P(x, y, z)
            rr = sh["sz"] * SC
            ctx.save()
            ctx.translate(sx, sy)
            ctx.rotate(sh["rot"] + sh["spin"] * u)
            ctx.move_to(-rr, -0.4 * rr)
            ctx.line_to(0.2 * rr, -rr)
            ctx.line_to(rr, 0.5 * rr)
            ctx.line_to(-0.3 * rr, rr)
            ctx.close_path()
            ctx.set_source_rgba(0.95, 1.0, 1.0, 1.0 - ramp(u, 0.9, 1.4))
            ctx.fill_preserve()
            ctx.set_source_rgba(0.1, 0.35, 0.5, 0.8 * (1.0 - ramp(u, 0.9, 1.4)))
            ctx.set_line_width(2)
            ctx.stroke()
            ctx.restore()

    def draw_drips(self, ctx, t, s, L, p):
        if p < 0:
            return
        s_m, L_m = s / 100, L / 100
        k = clamp(t / T_REVEAL)
        for j, (fx, ph, sp) in enumerate(self.drops):
            u = (t * 0.9 * sp + ph) % 1.0
            w = (j / len(self.drops)) * L_m
            z, y = path(max(0.0, p + w))
            x = fx * s_m * 0.8
            y0 = YH + y - s_m
            yy = y0 - 0.25 * u * u
            sx, sy = P(x, yy, z)
            a = (0.6 + 0.4 * k) * (1.0 - u)
            ctx.arc(sx, sy, 5 + 2 * k, 0, TAU)
            ctx.set_source_rgba(0.55, 0.85, 1.0, a)
            ctx.fill()

    def draw_puddle(self, ctx, t, k):
        m0 = TRIES[0]["m"]
        melted = clamp((m0 - self.mass_now(t)) / 45.0)
        for z, sc_ in ((0.5, 1.0), (2.3, 0.8)):
            cx, cy = P(0, FLOOR, z)
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(1.0, 0.35)
            rr = (90 + 260 * melted) * sc_
            ctx.arc(0, 0, rr, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(0.45, 0.7, 0.9, 0.35 + 0.2 * melted)
            ctx.fill()

    # ------------------------------------------------------------ text
    QY = 392.0
    CY = 1440.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 82.0)
            font.draw(ctx, self.QUESTION[0], HX + 20, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 820.0, 74.0)
            ctx.save()
            ctx.translate(HX + 20, self.QY)
            ctx.scale(sc, sc)
            font.draw(ctx, self.WHY[0], 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        i, ph, u = self.phase(t)
        n = i + 1
        age = t - RELEASES[i]
        pop = 1.0 + 0.10 * math.exp(-max(0.0, age) / 0.08) if age >= 0 else 1.0
        col = CREAM
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        txt = f"TRY {n}"
        m = self.mass_now(t)
        sub = f"{m:.1f} KG OF ICE"
        ctx.save()
        ctx.translate(700, self.CY)
        ctx.scale(pop, pop)
        w = max(font.width(txt, 120), font.width(sub, 50, 2.0))
        rounded_rect(ctx, -w / 2 - 36, -118, w + 72, 196, 40)
        ctx.set_source_rgba(0.03, 0.08, 0.14, 0.55 * ta)
        ctx.fill()
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 300, (1.0, 0.85, 0.4), ta * 0.45)
            ctx.restore()
        font.draw(ctx, txt, 0, 0, 120, col, anchor="c", alpha=ta, stroke=INK, stroke_w=14, shadow=7)
        font.draw(ctx, sub, 0, 62, 50, TEAL if d < 0 else CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=9,
                  tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 31)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=11, gain=0.5)
        env = np.ones(n + tail)
        for h in HITS[1:-1]:                                       # duck the bed just before each hit
            i0, i1, i2 = int((h - 0.2) * sr), int((h - 0.15) * sr), int(h * sr)
            env[i0:i1] = np.minimum(env[i0:i1], np.linspace(1.0, 0.25, i1 - i0))
            env[i1:i2] = np.minimum(env[i1:i2], 0.25)
        bed *= env[:, None]
        for j, (rel, h) in enumerate(zip(RELEASES, HITS)):
            k = (j + 1) / ANSWER
            if rel >= 0:
                au.place(fx, au.tick(900, 0.06), rel, 0.35, -0.3)          # latch lets go
                au.place(fx, au.clap(rng, 0.06), rel, 0.2, -0.3)
            st = max(0.0, rel)
            sw = au.swept_noise(rng, h - st, 300, 1800 + 1200 * k)        # ice hissing down the steel chute
            sw *= np.linspace(0.2, 1.0, len(sw)) ** 1.5
            au.place(fx, sw, st, 0.10 + 0.06 * k, -0.2)
            if j == ANSWER - 1:
                continue
            au.place(fx, au.boom(rng, 0.9, 120.0, 45.0), h, 0.55 + 0.35 * k)  # bang on the steel rim
            au.place(fx, au.clap(rng, 0.12), h, 0.45 + 0.3 * k)
            au.place(fx, au.bell(310 + 20 * j, 1.2), h, 0.10 + 0.05 * k, 0.15)  # the rim rings
            for c in range(8 + 3 * j):                                   # ice chips tinkling
                au.place(fx, au.bell(2400 + 2600 * rng.random(), 0.25), h + 0.03 + 0.6 * rng.random() ** 1.6,
                          0.03 + 0.03 * k, rng.uniform(-0.8, 0.8))
            scr = au.swept_noise(rng, T_BACK, 1200, 500) * np.exp(-np.arange(int(T_BACK * sr)) / sr / 0.5)
            au.place(fx, scr, h + 0.05, 0.10, 0.1)
            wt = h + T_BACK                                              # winch ratchet
            for q in range(int(T_WINCH / 0.09)):
                au.place(fx, au.tick(620 + 80 * (q % 2), 0.04), wt + q * 0.09, 0.10 + 0.04 * k, -0.4)
            ht = wt + T_WINCH
            for q in range(6):                                           # drips while it waits in the sun
                f0 = 1500 + 700 * rng.random()
                au.place(fx, au.glide(f0, f0 * 1.6, 0.06, decay=0.03), ht + q * T_HOLD / 6 + 0.05,
                          0.06 + 0.03 * k, rng.uniform(-0.5, 0.5))
            au.place(fx, au.glide(140, 95, 0.5, decay=0.3, harm=0.9), h + 0.1, 0.12 + 0.1 * k)  # creak of the block
        T = T_REVEAL
        scr = au.swept_noise(rng, 0.5, 2500, 5000) * np.exp(-np.arange(int(0.5 * sr)) / sr / 0.25)
        au.place(fx, scr, T, 0.22, 0.2)                                   # corners kiss the rim and it slides through
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.05 + 0.05 * j, 0.20, 0.2 * (j - 2))
        for j, m_ in enumerate((81, 86, 88, 93)):
            au.place(fx, au.bell(au.hz(m_), 0.9), T + 0.3 + 0.06 * j, 0.08)
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=0.9, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "The Ice Block Keeps Missing the Hole… Which Try Fits?"
        assert len(title) <= 60
        desc = (
            "Which try slides through the round hole? Pick 2, 3, 4, 5 or 6 \U0001F447\n"
            "A 50 cm (20-inch) cube of ice, 114.6 kg (253 lb), slides down a steel chute at a round hole exactly "
            "50 cm across. A square that wide cannot pass: its corners stick out. After every miss a winch pulls it "
            "back and it sits about an hour in hot sun. In this model the flat faces melt about 1.3 cm per wait and "
            "the long edges twice as fast, because an edge takes heat from two faces at once. So the block shrinks "
            "and its edges round off. The hits only knock small chips off the front corners. The kilograms on "
            "screen are the ice that is left.\n"
            "Made by Predixel: I like that the hole never changes, only the ice does. Every slide, bang and drip "
            "is computed in code, no camera, samples or stock clips.\n"
            "New physics question every day. Tomorrow: How many tennis balls to stop a rolling boulder?\n"
            "#simulation #satisfying #ice")
        pinned = "Pick a try before the first bang: 2, 3, 4, 5 or 6? \U0001F9CA"
        for txt in (title, desc, pinned):
            assert ";" not in txt and "TRY 5" not in txt.upper() and "try 5 " not in txt
        return dict(
            title=title,
            description=desc,
            tags=["ice block", "melting ice", "square peg round hole", "which try", "ice", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "melt"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of an ice block, a chute and a wall, "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
            assumptions=[
                "hole 50 cm across (radius 25 cm), block starts as a 50 cm cube with 1 cm factory edges",
                "fits when the half-diagonal of the rounded square (s - r) x 1.414 + r is 25 cm or less, a cradle keeps it centered",
                "ice 917 kg/m3, so 114.6 kg at the start",
                "each wait is about 66 min in hot sun and warm air, about 1.1 kW/m2, which melts 1.3 cm off every face "
                "(1.1 kW/m2 x 3,960 s / (917 kg/m3 x 334 kJ/kg) = 1.4 cm)",
                "model simplification: a long edge melts twice as fast as a face (it takes heat from two faces), so the "
                "edge apex recedes 2.6 cm per wait and the corner radius grows by 1.84 cm",
                "hits at 1.7 m/s carry about 160 J, crushing ice takes about 1 MJ/m3, so each hit chips only about "
                "0.15 kg off the 4 front corners, which does not change the fit",
                "chute 20 degrees bending to level, ice on wet steel friction 0.03, rebound restitution 0.15",
                "half-diagonals by try: " + ", ".join(f"{t['e']:.2f}" for t in TRIES) + " cm",
            ],
        )
