"""SNOW ROOF (SCALE family, struggle): how many snowflakes until an old barn roof caves in?

Gable view of an old red barn at dusk in a growing snowstorm. The roof already sags under half a meter of snow on frame
0. Rafters bow and spring back, slabs of snow slide off and the roof rebounds, icicles drop, knots in the rafters crack
with a puff of dust and the barn door jolts open. The roof caves in only when the rafter's bending stress reaches the
strength of the old wood (the reveal).

Physics (simulated step by step, the collapse is not placed by hand):
  * rafters are 2x6 boards (38 x 140 mm) every 0.61 m (24 in), 4.3 m long between wall and ridge, 8/12 pitch;
  * old weathered timber: stiffness 9 GPa, breaks at 30 MPa bending stress, roof boards and shingles 350 Pa;
  * snow 180 kg/m3 (settled), one snowflake 3 mg, the leeward (right) side gets 10% more snow, the windward 10% less;
  * each rafter is a simply supported beam: M = w L^2 / 8, stress = M / (b h^2 / 6), sag = 5 w L^4 / (384 E I),
    the rafter is a spring with mass, so it overshoots and rings when load comes on or off;
  * a slab slides when the snow's downhill pull rho g d (sin a - mu cos a), mu = 0.5, beats its grip on the roof.
    A slide carries off 38% of that side's snow, and the icy edge it leaves makes the grip 1.3x stronger;
  * when the stress passes 55%, 68% and 82% of the strength a knot cracks: the rafter loses 5% of its section.
ANSWER = every flake that landed on the roof (both sides, 12 m long barn, slid snow included) when a rafter breaks.
Time-lapse: the snowfall speeds up so the storm fits in 23 s. The answer does not depend on the speed.
Sag is drawn 6x. Drawn flakes are a sample. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G = 9.81
THETA = math.atan(8 / 12)
SN, CS = math.sin(THETA), math.cos(THETA)
MU, RHO, FLAKE = 0.5, 180.0, 3e-6
B, HR, SPACING, L = 0.038, 0.140, 0.61, 4.3
E_WOOD, MOR, DEAD = 9.0e9, 30e6, 350.0
LENGTH = 12.0
AREA = L * LENGTH                           # roof surface per side (m2)
D0 = 0.50                                   # snow already on the roof on frame 0 (m)
DRIFT = (0.9, 1.1)                          # left (windward), right (leeward)
C0 = (141.0, 200.0)                         # grip of the snow on each side at the start (Pa)
C_GROW, SLIDE_F, SLIDE_T = 1.3, 0.38, 0.45
CRACKS = (0.55, 0.68, 0.82)
F_NAT, ZETA = 2.2, 0.10                     # rafter ringing (video clock)
T_FAIL = 23.0
SAG_X = 6.0
HB, HW = L * CS, 3.7                        # half width of the barn, wall height (m)
RIDGE = HW + L * SN
GUST_T = (1.0, 4.6, 7.9, 11.0, 13.9, 16.6, 19.1, 21.3)


def rate_shape(t):
    return 1.0 + 1.6 * clamp(t / T_FAIL) ** 1.4


def gust(t):
    g = 0.0
    for i, t0 in enumerate(GUST_T):
        u = (t - t0) / 1.6
        if 0 < u < 1:
            g = max(g, (0.5 + 0.5 * i / len(GUST_T)) * math.sin(math.pi * u) ** 2)
    return g


def simulate(r0, t_end=T_FAIL + 3.0, dt=1 / 600):
    """Rows (t, dL, dR, sagL, sagR, stressL, stressR, landed kg) and events, failure time."""
    d = [D0, D0]
    sag, vel = [0.0, 0.0], [0.0, 0.0]
    grip = list(C0)
    inertia = B * HR ** 3 / 12
    sect = [1.0, 1.0]                       # section left after cracks
    slide = [None, None]
    landed = 2 * AREA * RHO * D0
    om = TAU * F_NAT
    ev, cracked = [], [0, 0]
    rows, fail = [], None

    def load(i):
        return (RHO * G * d[i] + DEAD) * CS * SPACING            # N per m of rafter, across the rafter

    for i in range(2):
        sag[i] = 5 * load(i) * L ** 4 / (384 * E_WOOD * inertia * sect[i] ** 1.5)
    t, n = 0.0, 0
    while t < t_end:
        r = r0 * rate_shape(t)
        landed += sum(r * DRIFT[i] * AREA * dt for i in range(2)) if fail is None else 0.0
        st = [0.0, 0.0]
        for i in range(2):
            if fail is None:
                d[i] += r * DRIFT[i] / RHO * dt
            if slide[i] is not None:
                t0, d_from = slide[i]
                k = clamp((t - t0) / SLIDE_T)
                d[i] = d_from * (1 - SLIDE_F * ease_in(k, 2)) + (d[i] - d[i])
                if k >= 1:
                    slide[i] = None
            elif fail is None and RHO * G * d[i] * (SN - MU * CS) > grip[i]:
                slide[i] = (t, d[i])
                grip[i] *= C_GROW
                ev.append(("slide", round(t, 3), i, round(d[i], 3)))
            ei = E_WOOD * inertia * sect[i] ** 1.5
            s_static = 5 * load(i) * L ** 4 / (384 * ei)
            vel[i] += dt * (om * om * (s_static - sag[i]) - 2 * ZETA * om * vel[i])
            sag[i] += dt * vel[i]
            moment = sag[i] * 384 * ei / (5 * L ** 4) * L * L / 8
            st[i] = moment / (B * HR * HR / 6 * sect[i]) / MOR
            if fail is None and cracked[i] < len(CRACKS) and st[i] > CRACKS[cracked[i]]:
                cracked[i] += 1
                sect[i] *= 0.95
                ev.append(("crack", round(t, 3), i, round(st[i], 3)))
            if fail is None and st[i] >= 1.0:
                fail = (t, i, landed)
        if n % 10 == 0:
            rows.append((t, d[0], d[1], sag[0], sag[1], st[0], st[1], landed))
        t += dt
        n += 1
        if fail is not None and t > fail[0] + 0.02:
            break
    return np.array(rows), ev, fail


def calibrate():
    lo, hi = 2.0, 60.0                      # kg per m2 of roof per video second
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        _, _, f = simulate(mid, t_end=40.0)
        if f is None or f[0] > T_FAIL:
            lo = mid
        else:
            hi = mid
    return hi


def score_seed(seed):
    return dict(seed=seed, score=1.0)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        (g.add_color_stop_rgba if len(c) == 4 else g.add_color_stop_rgb)(o, *c)
    return g


RED, RED_D, RED_L = hex_rgb("#B3262A"), hex_rgb("#5E1216"), hex_rgb("#D9483C")
TRIM = hex_rgb("#F2E8D8")
ROOFC, ROOF_D = hex_rgb("#4A3A36"), hex_rgb("#241A1A")
SNOW, SNOW_S, SNOW_D = hex_rgb("#FFFFFF"), hex_rgb("#BFD3F2"), hex_rgb("#7E96C8")
SNOW_INK = hex_rgb("#1B2747")
WARM = hex_rgb("#FFC46B")
GYS = 1540.0


class Scene(ScaleScene):
    QUESTION = ("HOW MANY SNOWFLAKES", "UNTIL THIS ROOF CAVES IN?")
    UNIT = ("SNOWFLAKE", "SNOWFLAKES")
    XFADE = (0.36, 0.05)
    ROOT = 40
    EQ = ((50, -14.0), (120, -10.0), (250, -6.0), (500, 1.0), (900, 2.0), (3000, 2.0), (8000, -1.5), (14000, -12.0))
    CEILING_DB = -5.0
    CX = 478.0

    def __init__(self, seed):
        self.r0 = calibrate()
        rows, ev, fail = simulate(self.r0)
        self.rows, self.ev = rows, ev
        self.fail_t, self.fail_side, landed = fail
        self.T_REV = round(self.fail_t * 30) / 30.0
        self.T_TOTAL = round((self.T_REV + 1.1) * 30) / 30.0
        answer = int(landed / FLAKE)
        super().__init__(seed, answer)
        self.slides = [(t, i) for k, t, i, _ in ev if k == "slide"]
        self.cracks = [(t, i) for k, t, i, _ in ev if k == "crack"]
        w_f = (RHO * G * float(rows[-1, 1 + self.fail_side]) + DEAD) * SPACING        # full weight on one rafter
        self.rafter_lb = int(round(w_f * L / G * 2.20462 / 50.0) * 50)
        self.WHY = (f"EACH RAFTER HELD {self.rafter_lb:,} LB",)
        rng = np.random.default_rng(11)
        self.flakes = rng.uniform(0, 1, (620, 5))
        self.stars = rng.uniform(0, 1, (70, 3))
        self.pines = [(x, rng.uniform(0.7, 1.25), rng.uniform(0, 1)) for x in np.arange(-9.5, 10.5, 1.15)]
        self.ice = [[(rng.uniform(-0.38, 0.38), rng.uniform(0.25, 0.75), rng.uniform(0, 1)) for _ in range(7)]
                    for _ in range(2)]
        # which icicles fall at which slide or crack
        self.ice_drop = {}
        for t, i in self.slides + self.cracks:
            if t < self.T_REV:
                for j in range(7):
                    if (i, j) not in self.ice_drop and rng.random() < 0.45:
                        self.ice_drop[(i, j)] = t + 0.15 + 0.12 * rng.random()
        self.debris = rng.uniform(0, 1, (60, 5))
        self.powder = rng.uniform(0, 1, (40, 4))
        self.stats = self.base_drama(
            rafter="2x6 (38 x 140 mm) every 0.61 m, 4.3 m span, 8/12 pitch", mor_mpa=30, snow_density=RHO,
            flake_mg=3, calibrated_rate_kg_m2_s=round(self.r0, 3),
            slides=[(round(t, 2), "LR"[i]) for t, i in self.slides],
            cracks=[(round(t, 2), "LR"[i]) for t, i in self.cracks],
            fail_side="LR"[self.fail_side], depth_at_fail_m=[round(float(rows[-1, 1]), 3), round(float(rows[-1, 2]), 3)],
            sag_at_fail_mm=round(1000 * float(rows[-1, 3 + self.fail_side]), 1), rafter_load_lb=self.rafter_lb,
            reveal_s=self.T_REV,
            note="answer = every 3 mg flake that landed on the roof (slid snow included) when a rafter breaks")
        self.stats["last_count_before_reveal"] = self.count(self.T_REV - 1 / 30)

    # ------------------------------------------------------------ state
    def state(self, t):
        r = self.rows
        i = int(np.clip(np.searchsorted(r[:, 0], t), 1, len(r) - 1))
        k = clamp((t - r[i - 1, 0]) / (r[i, 0] - r[i - 1, 0]))
        return r[i - 1] + (r[i] - r[i - 1]) * k

    def count(self, t):
        if t >= self.T_REV:
            return self.answer
        return min(self.answer - 1, int(self.state(t)[7] / FLAKE))

    def stress(self, t):
        v = self.state(min(t, self.T_REV - 0.01))
        return max(v[5], v[6])

    def kick(self, t, lst, tau=0.25):
        a = 0.0
        for te, _ in lst:
            if 0 <= t - te < 6 * tau:
                a = max(a, math.exp(-(t - te) / tau))
        return a

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = clamp(t / self.T_REV)
        st = self.stress(t)
        s = 110.0 + 8.0 * ease_in_out(k)
        x0 = 480.0
        sh = 2.0 * st ** 4 + 9 * self.kick(t, self.cracks, 0.15) + 4 * self.kick(t, self.slides, 0.2)
        if d > 0:
            sh = 30 * math.exp(-d / 0.3)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.save()
        ctx.translate(sh * math.sin(t * 91), sh * 0.7 * math.cos(t * 77))

        def P(x, z):
            return x0 + x * s, GYS - z * s
        self.draw_back(ctx, t, k, s, x0)
        self.draw_flakes(ctx, t, k, 0)
        self.draw_barn(ctx, P, s, t, d, k)
        self.draw_flakes(ctx, t, k, 1)
        self.draw_fx(ctx, P, s, t, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.12)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            ctx.set_source_rgba(1.0, 0.97, 0.92, 0.35 * a)
            ctx.paint()
            ctx.restore()
        self.draw_text(ctx, res["font"], t, d, k)

    # ------------------------------------------------------------ backdrop
    def draw_back(self, ctx, t, k, s, x0):
        w = ease_in_out(k)
        ctx.set_source(lin(0, 0, 0, GYS, ((0, mix(hex_rgb("#0A1230"), hex_rgb("#1A1236"), w)),
                                          (0.55, mix(hex_rgb("#23356A"), hex_rgb("#4A2E62"), w)),
                                          (1, mix(hex_rgb("#5B78B0"), hex_rgb("#D07A62"), w)))))
        ctx.rectangle(-60, -60, W + 120, GYS + 80)
        ctx.fill()
        for x, y, b in self.stars:
            ctx.arc(x * W, y * 700 + 120, 1.5 + 2 * b, 0, TAU)
            ctx.set_source_rgba(1, 1, 1, (0.25 + 0.4 * b) * (1 - 0.8 * k) * (0.7 + 0.3 * math.sin(t * 3 + 9 * b)))
            ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, GYS - 120, 900, mix((0.4, 0.5, 0.9), (1.0, 0.55, 0.3), w), 0.10 + 0.22 * w)
        ctx.restore()
        z = (s / 101.0) ** 0.5
        for j, (c0, c1, h) in enumerate((("#3E5590", "#4A3360", 2.4), ("#2A3C6E", "#33244A", 1.2))):
            ctx.move_to(-60, GYS + 5)
            for x in range(-60, W + 80, 24):
                q = (x - x0) / z / 260
                y = h * 101 * z * (0.75 + 0.2 * math.sin(q * 1.3 + j) + 0.1 * math.sin(q * 3.7 + 2 * j))
                ctx.line_to(x, GYS - y)
            ctx.line_to(W + 80, GYS + 5)
            ctx.close_path()
            ctx.set_source_rgb(*mix(hex_rgb(c0), hex_rgb(c1), w))
            ctx.fill()
        for x, sc, ph in self.pines:                                      # snowy pines on the far ridge
            if abs(x) < HB + 1.3:
                continue
            px, py = x0 + x * s * 0.62, GYS - 60
            hgt = 300 * sc * z
            for lvl in range(4):
                yy = py - hgt * (0.18 + 0.24 * lvl)
                ww = hgt * (0.36 - 0.07 * lvl)
                ctx.move_to(px - ww, yy)
                ctx.line_to(px, yy - hgt * 0.36)
                ctx.line_to(px + ww, yy)
                ctx.close_path()
                ctx.set_source_rgb(*mix(hex_rgb("#16283C"), hex_rgb("#22182E"), w))
                ctx.fill()
                ctx.move_to(px - ww * 0.55, yy - hgt * 0.15)
                ctx.line_to(px, yy - hgt * 0.36)
                ctx.line_to(px + ww * 0.55, yy - hgt * 0.15)
                ctx.close_path()
                ctx.set_source_rgba(*mix(SNOW_S, hex_rgb("#E8C8D8"), w), 0.75)
                ctx.fill()
        ctx.set_source(lin(0, GYS, 0, H, ((0, mix(hex_rgb("#DCE7FA"), hex_rgb("#F4DCD8"), w)),
                                          (1, mix(hex_rgb("#7F95C6"), hex_rgb("#8A79A8"), w)))))
        ctx.rectangle(-60, GYS - 2, W + 120, H - GYS + 60)
        ctx.fill()
        ctx.set_source_rgba(*SNOW_D, 0.25)
        for i in range(9):
            y = GYS + 30 + i * i * 6.5
            ctx.move_to(-60, y)
            for x in range(-60, W + 80, 40):
                ctx.line_to(x, y + 8 * math.sin(x / 90 + i * 1.7))
            ctx.set_line_width(4)
            ctx.stroke()

    # ------------------------------------------------------------ snowfall
    def draw_flakes(self, ctx, t, k, layer):
        r = rate_shape(t) / rate_shape(T_FAIL)
        n = int(len(self.flakes) * (0.30 + 0.70 * r))
        wnd = 0.35 + 1.4 * gust(t) + 0.4 * k
        for i in range(n):
            a, b, c, e, f = self.flakes[i]
            near = (e > 0.62) == bool(layer)
            if not near:
                continue
            sp = (0.10 + 0.10 * c) * (1.6 if layer else 1.0) * (1 + 0.9 * k)
            y = ((b + t * sp) % 1.0) * 1700 + 80
            x = (a * 1400 - 160 + wnd * (y - 900) * 0.35 + 25 * math.sin(t * (1 + 2 * f) + 7 * a)) % 1400 - 160
            rr = (2.0 + 3.5 * c) * (1.8 if layer else 1.0)
            ctx.arc(x, y, rr, 0, TAU)
            ctx.set_source_rgba(1, 1, 1, 0.55 + 0.35 * c)
            ctx.fill()

    # ------------------------------------------------------------ barn
    def side(self, side, t, d):
        """Rafter of one side: returns f(u, off) -> world (x, z). u = 0 at the wall, 1 at the ridge, off up from the
        roof boards."""
        v = self.state(min(t, self.T_REV))
        sag = float(v[3 + side]) * SAG_X * (1 + 0.35 * math.exp(-t / 0.35) * math.sin(t * 15))   # opening creak
        sd = -1 if side == 0 else 1
        drop = 0.0
        if d > 0:
            q = ease_in(clamp(d / 0.55), 2)
            drop = (2.6 if side == self.fail_side else 0.9) * q
        nx, nz = sd * SN, CS

        def f(u, off):
            bow = sag * math.sin(math.pi * u)
            if drop:
                tri = max(0.0, 1 - abs(u - 0.5) / 0.5)
                bow += drop * (tri ** 0.8 if side == self.fail_side else math.sin(math.pi * clamp(u)))
            x = sd * HB - sd * u * L * CS
            z = HW + u * L * SN
            return x + nx * (off - bow), z + nz * (off - bow)
        return f

    def snow_depth(self, side, t, d):
        v = self.state(min(t, self.T_REV))
        return float(v[1 + side])

    def draw_barn(self, ctx, P, s, t, d, k):
        sides = [self.side(i, t, d) for i in range(2)]
        U = np.linspace(0, 1, 28)
        # soft shadow on the snow
        ctx.save()
        ctx.translate(*P(0.25, -0.05))
        ctx.scale(1, 0.12)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, (HB + 1.6) * s)
        g.add_color_stop_rgba(0, *SNOW_INK, 0.45)
        g.add_color_stop_rgba(1, *SNOW_INK, 0.0)
        ctx.set_source(g)
        ctx.arc(0, 0, (HB + 1.6) * s, 0, TAU)
        ctx.fill()
        ctx.restore()
        # wall + gable, boards follow the bowed roof line
        outline = [P(-HB, 0), P(-HB, HW - 0.25)]
        outline += [P(*sides[0](u, -0.27)) for u in U]
        outline += [P(*sides[1](u, -0.27)) for u in U[::-1]]
        outline += [P(HB, HW - 0.25), P(HB, 0)]
        ctx.move_to(*outline[0])
        for p in outline[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        lx, rx = P(-HB, 0)[0], P(HB, 0)[0]
        ctx.set_source(lin(lx, 0, rx, 0, ((0, RED_D), (0.3, RED_L), (0.55, RED), (1, mix(RED_D, RED, 0.4)))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip_preserve()
        ctx.new_path()
        ctx.set_line_width(3)
        ctx.set_source_rgba(0.18, 0.02, 0.04, 0.55)
        x = -HB + 0.3
        while x < HB:
            ctx.move_to(*P(x, 0))
            ctx.line_to(*P(x, RIDGE + 1))
            x += 0.3
        ctx.stroke()
        top = P(0, RIDGE)[1]
        ctx.set_source(lin(0, top, 0, top + 1.6 * s, ((0, (0, 0, 0, 0.55)), (1, (0, 0, 0, 0)))))
        ctx.paint()                                                       # shade under the eaves
        ctx.restore()
        ctx.new_path()
        ctx.move_to(*outline[0])
        for p in outline[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        self.draw_doors(ctx, P, s, t, d, k)
        ctx.save()
        if d > 0:                                                         # the caved-in roof stays behind the door face
            ctx.rectangle(-200, -200, W + 400, H + 400)
            xa, ya = P(-1.35, 3.3)
            xb, yb = P(1.35, -0.2)
            ctx.rectangle(xa, ya, xb - xa, yb - ya)
            ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
            ctx.clip()
            ctx.set_fill_rule(cairo.FILL_RULE_WINDING)
        # roof boards (the rafter we watch) and snow
        for i in (0, 1):
            f = sides[i]
            Uo = np.linspace(-0.1, 1.0, 34)
            pts = [P(*f(u, 0)) for u in Uo] + [P(*f(u, -0.27)) for u in Uo[::-1]]
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            ctx.close_path()
            ctx.set_source(lin(0, P(0, RIDGE)[1], 0, P(0, HW)[1], ((0, mix(ROOFC, TRIM, 0.15)), (1, ROOFC))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.set_source_rgba(*TRIM, 0.9)                               # white trim board under the roof
            ctx.set_line_width(0.11 * s)
            for j, u in enumerate(Uo):
                (ctx.line_to if j else ctx.move_to)(*P(*f(u, -0.33)))
            ctx.stroke()
            for c_t, c_i in self.cracks:                                  # crack scars stay on the trim
                if c_i == i and t >= c_t:
                    cu = 0.47 + 0.08 * (self.cracks.index((c_t, c_i)) % 2)
                    ctx.set_source_rgb(*INK)
                    ctx.set_line_width(5)
                    for m in range(5):
                        (ctx.line_to if m else ctx.move_to)(*P(*f(cu + 0.025 * (m % 2) - 0.01 * m, -0.05 - 0.06 * m)))
                    ctx.stroke()
        for i in (0, 1):
            self.draw_snow(ctx, P, s, t, d, sides[i], i)
        for i in (0, 1):
            self.draw_icicles(ctx, P, s, t, d, sides[i], i)
        ctx.restore()
        self.draw_slabs(ctx, P, s, t)

    def draw_doors(self, ctx, P, s, t, d, k):
        win = 0.25 + 0.75 * ease_in(k, 2)
        # hayloft door with a warm lit window
        x0, x1, z0, z1 = -0.65, 0.65, 4.3, 5.35
        ctx.rectangle(*P(x0, z1), (x1 - x0) * s, (z1 - z0) * s)
        ctx.set_source(lin(0, P(0, z1)[1], 0, P(0, z0)[1], ((0, mix(WARM, (1, 1, 0.85), 0.3)), (1, hex_rgb("#E0802F")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, *P(0, 4.8), 2.6 * s, WARM, 0.10 + 0.25 * win)
        ctx.restore()
        ctx.set_source_rgb(*TRIM)
        ctx.set_line_width(0.1 * s)
        ctx.rectangle(*P(x0, z1), (x1 - x0) * s, (z1 - z0) * s)
        ctx.move_to(*P(0, z0))
        ctx.line_to(*P(0, z1))
        ctx.move_to(*P(x0, (z0 + z1) / 2))
        ctx.line_to(*P(x1, (z0 + z1) / 2))
        ctx.stroke()
        # big double door, the right leaf jolts open at the first crack
        dw, dh = 1.25, 2.9
        open_ = 0.0
        if self.cracks:
            tc = self.cracks[0][0]
            if t >= tc:
                u = t - tc
                open_ = 0.30 + 0.25 * math.exp(-u / 0.35) * math.cos(u * 14)
            if d > 0:
                open_ = max(open_, min(0.85, 0.30 + 1.4 * d))
        ctx.rectangle(*P(-dw, dh), 2 * dw * s, dh * s)
        ctx.set_source(lin(0, P(0, dh)[1], 0, P(0, 0)[1], ((0, hex_rgb("#2A1408")), (1, mix(WARM, RED_D, 0.55)))))
        ctx.fill()
        if open_ > 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, *P(0.6, 1.0), 1.8 * s, WARM, 0.35 * open_)
            ctx.restore()
        for sd, ang in ((-1, 0.0), (1, open_)):
            wd = dw * math.cos(ang * 1.4)
            xa = 0.0 if sd < 0 else dw - wd
            xs = (-dw, 0.0) if sd < 0 else (xa + 0.0, xa + wd)
            skew = 0.25 * math.sin(ang * 1.4) if sd > 0 else 0.0
            q = [P(xs[0], 0), P(xs[0], dh), P(xs[1], dh + skew), P(xs[1], -skew)]
            ctx.move_to(*q[0])
            for p in q[1:]:
                ctx.line_to(*p)
            ctx.close_path()
            ctx.set_source(lin(q[0][0], 0, q[2][0], 0, ((0, RED_D), (0.5, RED), (1, mix(RED, RED_D, 0.5 + 0.4 * ang)))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.set_source_rgb(*mix(TRIM, RED_D, 0.25 * ang))
            ctx.set_line_width(0.13 * s * max(0.3, math.cos(ang * 1.4)))
            for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
                ctx.move_to(*lerp_pt(q[a_], q[b_], 0.0))
                ctx.line_to(*q[b_])
            ctx.stroke()

    def draw_snow(self, ctx, P, s, t, d, f, i):
        dep = self.snow_depth(i, t, d)
        sl = [te for te, si in self.slides if si == i and 0 <= t - te < SLIDE_T + 0.3]
        Uo = np.linspace(-0.16, 1.0, 40)

        def top(u):
            corn = math.sqrt(clamp((u + 0.17) / 0.09))
            lump = 1 + 0.05 * math.sin(u * 11 + 2 * i) + 0.03 * math.sin(u * 23 + i)
            return dep * corn * lump
        pts = [P(*f(u, top(u))) for u in Uo] + [P(*f(u, 0.0)) for u in Uo[::-1]]
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        x_a, y_a = P(*f(0.4, 0))
        nx = (-1 if i == 0 else 1) * SN
        ctx.set_source(lin(x_a, y_a, x_a + nx * dep * s, y_a - CS * dep * s,
                           ((0, SNOW_D), (0.35, SNOW_S), (0.85, SNOW), (1, (1, 1, 1)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*SNOW_INK)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.set_source_rgba(1, 1, 1, 0.9)                                 # rim light
        ctx.set_line_width(7)
        for j, u in enumerate(Uo[4:-2]):
            (ctx.line_to if j else ctx.move_to)(*P(*f(u, top(u) - 0.06)))
        ctx.stroke()
        if sl:                                                            # the slab breaks loose: a crack line
            ctx.set_source_rgb(*SNOW_INK)
            ctx.set_line_width(6)
            for m in range(6):
                (ctx.line_to if m else ctx.move_to)(*P(*f(0.55 + 0.03 * (m % 2), top(0.55) * (1 - m / 5))))
            ctx.stroke()

    def draw_slabs(self, ctx, P, s, t):
        for te, i in self.slides:
            u = t - te
            if u < 0 or u > 1.6 or te > self.T_REV:
                continue
            v = self.state(te)
            dep = float(v[1 + i]) * SLIDE_F * 1.6
            sd = -1 if i == 0 else 1
            # slides along the slope, then free falls from the eave
            ta = 0.38
            if u < ta:
                q = (u / ta) ** 2
                x = sd * (HB - 1.2 * CS + q * 1.6 * CS)
                z = HW + 1.2 * SN - q * 1.6 * SN + 0.25
                rot = sd * THETA
            else:
                w = u - ta
                x = sd * (HB + 0.4 * CS + 1.4 * w)
                z = HW + 0.3 - 4.9 * w * w - 2.0 * w
                rot = sd * (THETA + 2.2 * w)
            if z < 0.15:
                continue
            ctx.save()
            ctx.translate(*P(x, z))
            ctx.rotate(-rot)
            ww, hh = 1.4 * s, max(10, dep * s)
            ctx.rectangle(-ww / 2, -hh, ww, hh)
            ctx.set_source(lin(0, -hh, 0, 0, ((0, SNOW), (1, SNOW_S))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*SNOW_INK)
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.restore()

    def draw_icicles(self, ctx, P, s, t, d, f, i):
        base = P(*f(-0.1, -0.3))
        grow = 0.75 + 0.55 * clamp(t / self.T_REV)
        for j, (dx, ln, ph) in enumerate(self.ice[i]):
            td = self.ice_drop.get((i, j))
            if d > 0.05:
                td = self.T_REV + 0.05 + 0.04 * j if td is None or td > t else td
            ox, oy = base[0] + dx * s, base[1]
            ln_ = ln * grow * s
            if td is not None and t >= td:
                w = t - td
                oy += 0.5 * 9.81 * s * w * w * 0.7
                if oy > GYS + 30:
                    continue
            ctx.move_to(ox - 0.07 * s, oy)
            ctx.line_to(ox + 0.07 * s, oy)
            ctx.line_to(ox + 0.01 * s * math.sin(ph * 6), oy + ln_)
            ctx.close_path()
            ctx.set_source(lin(ox - 0.07 * s, 0, ox + 0.07 * s, 0,
                               ((0, (0.75, 0.88, 1.0, 0.9)), (0.4, (1, 1, 1, 0.95)), (1, (0.55, 0.7, 0.95, 0.9)))))
            ctx.fill_preserve()
            ctx.set_source_rgba(*SNOW_INK, 0.8)
            ctx.set_line_width(2.5)
            ctx.stroke()

    # ------------------------------------------------------------ dust, powder and debris
    def draw_fx(self, ctx, P, s, t, d):
        for n, (tc, i) in enumerate(self.cracks):                         # dust out of the cracked knot
            u = t - tc
            if 0 <= u < 1.2 and tc < self.T_REV:
                f = self.side(i, tc, -1)
                cx, cz = f(0.5, -0.2)
                for m in range(14):
                    a_ = TAU * m / 14 + n
                    r = (0.15 + 0.9 * ease_out(u / 1.2)) * (0.6 + 0.5 * ((m * 0.618) % 1))
                    px, py = P(cx + r * math.cos(a_), cz - 0.3 * u + r * 0.6 * math.sin(a_))
                    ctx.arc(px, py, (0.12 + 0.25 * u) * s, 0, TAU)
                    ctx.set_source_rgba(0.85, 0.72, 0.55, 0.45 * (1 - u / 1.2))
                    ctx.fill()
        for te, i in self.slides:                                         # powder puff where a slab lands
            u = t - te - 0.75
            if 0 <= u < 1.0 and te < self.T_REV:
                sd = -1 if i == 0 else 1
                for m in range(12):
                    r = 0.3 + 1.4 * ease_out(u) * (0.5 + 0.5 * ((m * 0.37) % 1))
                    px, py = P(sd * (HB + 1.0) + r * math.cos(m) * 1.3, 0.3 + r * 0.5 * abs(math.sin(m)))
                    rr = (0.35 + 0.5 * u) * s
                    g = cairo.RadialGradient(px, py, 0, px, py, rr)
                    g.add_color_stop_rgba(0, 1, 1, 1, 0.6 * (1 - u))
                    g.add_color_stop_rgba(1, 1, 1, 1, 0.0)
                    ctx.set_source(g)
                    ctx.arc(px, py, rr, 0, TAU)
                    ctx.fill()
        if d > 0:                                                         # the cave-in
            sd = -1 if self.fail_side == 0 else 1
            cx, cz = sd * HB * 0.45, HW + 1.0
            for a, b, c, e, g in self.debris:
                w = d * 1.3
                x = cx + (a - 0.5) * 2.5 + (a - 0.5) * 5 * w
                z = cz + 0.5 + b * 1.5 + (2 + 4 * c) * w - 4.9 * w * w
                if z < 0.1:
                    continue
                ctx.save()
                ctx.translate(*P(x, z))
                ctx.rotate(g * TAU + 8 * w * (e - 0.5))
                if e > 0.45:
                    ctx.rectangle(-0.35 * s, -0.05 * s, 0.7 * s, 0.1 * s)
                    ctx.set_source_rgb(*mix(ROOFC, RED, e))
                    ctx.fill_preserve()
                    ctx.set_source_rgb(*INK)
                    ctx.set_line_width(3)
                    ctx.stroke()
                else:
                    ctx.arc(0, 0, (0.06 + 0.1 * c) * s, 0, TAU)
                    ctx.set_source_rgba(*SNOW_S, 0.9)
                    ctx.fill()
                ctx.restore()
            q = ease_out(clamp(d / 0.9))
            for a, b, c, e in self.powder:
                r = (0.5 + 2.8 * q) * (0.5 + 0.6 * a)
                px, py = P(cx + (b - 0.5) * 6 * q + r * 0.4 * math.cos(c * TAU), cz + 1.2 * q * e + r * 0.3 * math.sin(c * TAU))
                rr = r * s * 0.5
                g = cairo.RadialGradient(px, py, 0, px, py, rr)
                g.add_color_stop_rgba(0, 0.96, 0.97, 1.0, 0.40 * (1 - 0.6 * q))
                g.add_color_stop_rgba(1, 0.96, 0.97, 1.0, 0.0)
                ctx.set_source(g)
                ctx.arc(px, py, rr, 0, TAU)
                ctx.fill()

    # ------------------------------------------------------------ text
    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.46, self.T_TOTAL - 0.35)

    def draw_text(self, ctx, font, t, d, k):
        aq = 1.0 - ramp(d, 0.0, 0.10) if d > 0 else 1.0
        sz = self._fit(font, self.QUESTION, 880.0, 86.0)
        if aq > 0.01:
            font.draw(ctx, self.QUESTION[0], self.CX, 290, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.CX, 290 + sz * 1.1, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=14, shadow=7)
        if d > 0:
            font.draw(ctx, self.WHY[0], self.CX, 330, self._fit(font, self.WHY, 880.0, 92.0), GOLD, anchor="c",
                      alpha=ramp(d, 0.11, 0.21) * self.tail(t), stroke=INK, stroke_w=13, shadow=7)
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        tt = min(t, self.T_REV)                                           # the counter pulses faster and faster
        ph = math.sin(TAU * (1.2 * tt + 5.0 * self.T_REV * clamp(tt / self.T_REV) ** 3 / 3))
        pop, col = 1.0 + (0.01 + 0.05 * k * k) * max(0.0, ph) ** 4, mix(CREAM, GOLD, ease_out(k, 2))
        if d >= 0:
            pop, col = 1.0 + 0.18 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7), GOLD
        txt = f"{self.count(t):,}"
        csz = min(140.0, 700.0 / font.width(f"{self.answer:,}", 1.0, 0.0))
        ctx.save()
        ctx.translate(self.CX, 530)
        ctx.scale(pop, pop)
        font.draw(ctx, txt, 0, 0, csz, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[1], 0, 62, 48, CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        T = self.T_REV
        bed[:n] = au.tension_bed(self.dur, T, root=self.ROOT, seed=31, gain=0.5)
        grid = np.arange(0, self.dur, 0.02)
        env = np.interp(np.arange(n) / sr, grid, [(0.35 + 0.65 * clamp(x / T)) * (0.5 + 0.9 * gust(x)) if x < T
                                                   else 0.3 for x in grid])
        for lo, hi, g, p in ((250, 900, 0.14, -0.4), (900, 2600, 0.08, 0.4)):
            w = au.noise(rng, n / sr + 0.01, lo, hi)[:n]
            au.place(fx, w * env, 0.0, g, p)
        t = 0.3                                                           # creaks: denser and louder with the stress
        while t < T - 0.3:
            st = self.stress(t)
            f = 120 + 90 * rng.random() - 30 * st
            au.place(fx, au.glide(f, f * rng.uniform(0.7, 1.25), 0.22, decay=0.09, harm=0.95), t,
                     0.06 + 0.32 * st ** 2, rng.uniform(-0.5, 0.5))
            t += (1.5 - 1.25 * st) * rng.uniform(0.7, 1.3)

        def crack(dur, lo, hi, dec):
            x = au.noise(rng, dur, lo, hi)
            return x * np.exp(-np.arange(len(x)) / sr / dec)
        for te, i in self.slides:
            if te > T:
                continue
            pan = -0.5 if i == 0 else 0.5
            wh = au.swept_noise(rng, 0.6, 1800, 400)
            au.place(fx, wh * np.hanning(len(wh)), te, 0.35, pan)
            au.place(fx, au.boom(rng, 0.5, 110.0, 50.0), te + 0.75, 0.40, pan)
            au.place(fx, crack(0.3, 300, 2500, 0.08), te + 0.75, 0.25, pan)
            for j in range(3):                                            # the rafter springs back: a groan
                f = 95 + 25 * j
                au.place(fx, au.glide(f, f * 1.3, 0.25, decay=0.12, harm=0.95), te + 0.1 + 0.2 * j, 0.22, pan * 0.5)
        for (i, j), td in self.ice_drop.items():
            if td < T:
                au.place(fx, au.bell(au.hz(88 + 3 * j % 9), 0.5) * 0.6, td + 0.5, 0.10, -0.6 if i == 0 else 0.6)
        for tc, i in self.cracks:
            if tc < T:
                au.place(fx, crack(0.18, 600, 4500, 0.03), tc, 0.85, 0.0)
                au.place(fx, au.kick(0.25), tc + 0.02, 0.45, 0.2)
        if self.cracks and self.cracks[0][0] < T:
            au.place(fx, au.clap(rng, 0.2), self.cracks[0][0] + 0.06, 0.30, 0.1)   # the door bangs open
        for j in range(10):                                               # the cave-in
            au.place(fx, crack(0.22, 400, 4200, 0.04), T + 0.045 * j * (1 + 0.25 * j), 0.40 / (1 + 0.12 * j),
                     rng.uniform(-0.4, 0.4))
        au.place(fx, au.boom(rng, 1.3, 85.0, 36.0), T + 0.35, 0.70, 0.0)
        au.place(fx, au.swept_noise(rng, 1.0, 3000, 300) * np.linspace(1, 0, int(1.0 * sr)) ** 1.5, T + 0.3, 0.35, 0)
        for j, off in enumerate((0, 5, 9, 12, 17)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + off), 1.0), T + 0.10 + 0.05 * j, 0.12, 0.2 * (j - 2))
        hits = [te for te, _ in self.slides] + [te + 0.75 for te, _ in self.slides] + [te for te, _ in self.cracks]
        duck = np.ones(n + tail)                                          # the bed ducks under every hit so it lands
        for te in hits:
            if 0.5 < te < T - 0.3:
                a, b = int((te - 0.10) * sr), int((te + 0.30) * sr)
                env_ = np.ones(b - a)
                k0 = int(0.10 * sr)
                env_[:k0] = np.linspace(1.0, 0.3, k0)
                env_[k0:] = np.linspace(0.3, 1.0, b - a - k0)
                duck[a:b] = np.minimum(duck[a:b], env_)
        bed *= duck[:, None]
        mix_ = au.reverb(fx, rng, decay=1.1, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (3.0 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Snowflakes Until the Barn Roof Caves In?"
        desc = (
            "How many snowflakes does it take? Comment your number \U0001F447\n"
            "This old barn roof stands on 2x6 rafters (38 x 140 mm) set 24 inches (0.61 m) apart, each 4.3 m (14 ft) "
            "long at an 8/12 pitch. Each rafter is a simply supported beam: the snow on it makes a bending moment "
            "M = w L\u00b2 / 8, and the roof caves in when the bending stress reaches 30 MPa, the strength of old, "
            "weathered wood. Settled snow weighs 180 kg per cubic meter and one snowflake weighs about 3 mg. The wind "
            "drops 10% more snow on the leeward side. A slab of snow slides off when its downhill pull beats its grip "
            "on the roof, and in this model, each slide leaves an icy edge that grips 1.3 times harder next time. When the stress "
            "passes 55%, 68% and 82% of the strength, a knot cracks and the rafter loses 5% of its section. The rafters are "
            "springs with mass, so they bounce when a slab lets go. The counter counts every flake that landed on the "
            "12 m (40 ft) roof, slid snow included. The drawn flakes are only a sample, the snowfall is a time-lapse "
            "and the sag is drawn 6 times larger.\n"
            "Made by Predixel: my favorite part is the roof bouncing back after each slide, it looks like it is "
            "catching its breath. I wrote the physics and drew everything in code, no footage, samples or stock "
            "media. The barn is empty, nobody was inside.\n"
            "New How Many? every day.\n"
            "#physics #simulation #snow #barn #howmany")
        pinned = "Over or under 10 billion snowflakes? \u2744\ufe0f Comment your guess \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(self.answer) not in txt and f"{self.answer:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["snow", "snowflakes", "barn", "roof collapse", "snow load", "how many", "winter", "physics",
                  "physics simulation", "prediction", "satisfying", "simulation", "made with code"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon, nothing that could be mistaken for real "
                                              "people, places or events.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "rafters 2x6 (38 x 140 mm) every 0.61 m, 4.3 m between wall and ridge, 8/12 pitch, simply supported",
                "old weathered timber: E 9 GPa, bending strength 30 MPa, roof boards and shingles 350 Pa (assumed)",
                "settled snow 180 kg/m3, one snowflake 3 mg, leeward side +10% snow, windward -10%",
                "0.5 m of snow already on the roof at the start (counted)",
                "a slab slides when rho g d (sin a - mu cos a) > grip, mu 0.5, grip 141 / 200 Pa, x1.3 after each slide",
                "a slide carries off 38% of that side's snow",
                "knot cracks at 55%, 68% and 82% of the strength remove 5% of the section each",
                "answer = flakes landed on both roof sides (12 m barn, slid snow included) when a rafter breaks",
                "time-lapse snowfall, rafter ringing at 2.2 Hz (video clock), sag drawn 6x",
            ],
        )


def lerp_pt(a, b, k):
    return a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
