"""BEAVER OAK (SCALE family, felling): how many beaver bites until a giant oak falls in a rising storm?

Beavers gnaw a ring around an oak trunk 3.4 m thick while storm gusts get stronger. The trunk is squeezed to a thin
neck, the crown heels over further in every gust, wood fibers start to snap, and then the neck gives way.

Physics (simulated step by step, the fall is not placed by hand):
  * one bite removes 5 mL of wood (one teaspoon), so bites = volume of the gnawed ring / 5 mL;
  * the neck is a round section cut into 120 strips of green oak: stiffness 8.3 GPa, crushes at 24.5 MPa, a strip
    snaps for good at 80 MPa in tension;
  * the tree above the cut is two coupled swinging masses: trunk 34 t and crown 25 t (crown natural sway 0.22 Hz);
  * wind drag on a 200 m2 crown, gusts 12 to 30 m/s (27 to 67 mph).
ANSWER = whole bites made when half of the neck's strips have snapped (from there the tree cannot recover).
The gnawing is a time-lapse, the swaying and the fall run at 2x speed. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G = 9.81
D0 = 3.4                                   # trunk diameter at the cut (m)
ZC = 1.15                                  # height of the cut above the ground (m)
E_WOOD, S_CRUSH, S_SNAP = 8.3e9, 24.5e6, 80e6
M1, Z1, K1 = 34e3, 2.8, 2.0                # trunk above the cut: kg, centre of mass, radius of gyration (m)
M2, Z2, K2 = 25e3, 11.0, 4.0               # limbs and leaves
F_SWAY, ZETA = 0.22, 0.10
RHO, CD, AREA = 1.2, 0.35, 200.0
BITE = 5e-6                                # m3
SPEED = 2.0                                # sway clock against video time
GUST_T = (-0.6, 2.6, 5.8, 9.0, 12.2, 15.4, 18.4, 21.2)
GUST_V = (12.0, 16.0, 20.0, 23.0, 25.0, 27.0, 28.0, 30.0)
GUST_L = 2.3
NECK = ((0.0, 2.6, 5.8, 9.0, 12.2, 15.4, 18.4, 21.2, 23.5),     # neck diameter reached by the start of each gust
        (3.395, 2.95, 2.50, 2.02, 1.52, 1.02, 0.70, 0.56, 0.55))
FREEZE = (0.30, 0.42, 0.88, 1.0)           # part of each gust in which the beavers stop chewing and look up
FPS_SIM, SAVE = 1200, 8


def half(d):
    """Half-height of the gnawed ring (m): it opens up as the cut gets deeper."""
    return 0.25 + 0.75 * (D0 - d) / 2.9


def diam(d, z):
    return np.minimum(D0, d + (D0 - d) * (z / half(d)) ** 2)


_U = np.linspace(-1, 1, 401)


def volume(d):
    h = half(d)
    return float(np.trapezoid(np.pi / 4 * (D0 ** 2 - diam(d, _U * h) ** 2), _U * h))


def hinge_length(d):
    h = half(d)
    return float(np.trapezoid((d / diam(d, _U * h)) ** 4, _U * h))


def wind(t):
    v = 3.0
    for g, vg in zip(GUST_T, GUST_V):
        u = (t - g) / GUST_L
        if 0 < u < 1:
            v = max(v, 3.0 + (vg - 3.0) * math.sin(math.pi * u) ** 2)
    return v


def freeze(t):
    """0 = chewing, 1 = stopped and looking up (every gust after the opening one)."""
    for g in GUST_T[1:]:
        u = (t - g) / GUST_L
        if FREEZE[0] < u < FREEZE[3]:
            return min(1.0, (u - FREEZE[0]) / (FREEZE[1] - FREEZE[0]), (FREEZE[3] - u) / (FREEZE[3] - FREEZE[2]))
    return 0.0


_CT = np.arange(0, 30, 0.01)
_CHEW = np.concatenate([[0.0], np.cumsum([0.01 * (1 - freeze(x)) for x in _CT[:-1]])])   # time spent chewing


def neck_at(t):
    """No wood is removed while the beavers are frozen."""
    ch = np.interp(NECK[0], _CT, _CHEW)
    return float(np.interp(np.interp(t, _CT, _CHEW), ch, NECK[1]))


def simulate(t_end=27.0):
    """Rows of (video t, neck diameter, trunk lean, crown lean, snapped share, wind) and the time the neck gives way."""
    n = 120
    Y = (np.arange(n) + 0.5) / n * 2 - 1
    WA = np.sqrt(1 - Y ** 2) / n            # strip area / d^2
    WA *= (math.pi / 4) / WA.sum()
    i1, i2 = M1 * (Z1 ** 2 + K1 ** 2), M2 * (Z2 ** 2 + K2 ** 2)
    kc = (TAU * F_SWAY) ** 2 * i2
    cc = 2 * ZETA * math.sqrt(kc * i2)
    a = b = wa = wb = eps0 = 0.0
    snap, plast = np.zeros(n, bool), np.zeros(n)
    rows, brk = [], None
    dt = SPEED / FPS_SIM
    t0 = -1.2                               # run in, so the crown already sways on frame 0
    for i in range(int((t_end - t0) * FPS_SIM)):
        t = t0 + i / FPS_SIM
        if i % SAVE == 0 and brk is None:
            d = neck_at(max(0.0, t))
            hl = hinge_length(d)
            y, ar = Y * d / 2, WA * d * d
            c1 = 2 * 0.05 * math.sqrt(E_WOOD * math.pi * d ** 4 / 64 / hl * i1)
        v = wind(t)
        drag = 0.5 * RHO * CD * AREA * v * v
        kap = a / hl
        for _ in range(8):                  # axial balance: the strips must carry the weight
            s = E_WOOD * (eps0 + kap * y - plast)
            tan = np.full(n, E_WOOD)
            lo = s < -S_CRUSH
            s[lo], tan[lo] = -S_CRUSH, E_WOOD * 0.02
            sn = snap & (s > 0)
            s[sn], tan[sn] = 0.0, 0.0
            de = -((s * ar).sum() + (M1 + M2) * G) / max(1e7 * d * d, (tan * ar).sum())
            eps0 += de
            if abs(de) < 1e-8:
                break
        e = eps0 + kap * y
        plast = np.where(E_WOOD * (e - plast) < -S_CRUSH, e + S_CRUSH / E_WOOD, plast)
        snap |= s > S_SNAP
        m = float((s * ar * y).sum()) if a < 0.35 else 0.0
        c = kc * (b - a) + cc * (wb - wa)
        wa += dt * (c - m + M1 * G * Z1 * math.sin(a) - (c1 * wa if brk is None else 0.0)) / i1
        wb += dt * (-c + drag * Z2 * math.cos(b) ** 2 + M2 * G * Z2 * math.sin(b)) / i2
        a += dt * wa
        b += dt * wb
        if brk is None and snap.mean() >= 0.5:
            brk = t
        if i % SAVE == 0:
            rows.append((t, d, a, b, snap.mean(), v))
        if a > math.radians(83):
            break
    return np.array(rows), brk


def score_seed(seed):
    return dict(seed=seed, score=1.0)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        (g.add_color_stop_rgba if len(c) == 4 else g.add_color_stop_rgb)(o, *c)
    return g


BARK, BARK_D = hex_rgb("#6B4630"), hex_rgb("#3B241A")
WOOD, WOOD_D = hex_rgb("#FFDDA0"), hex_rgb("#D9974E")
FUR, FUR_D = hex_rgb("#9A5A2E"), hex_rgb("#6E3B1D")
LEAF = [hex_rgb(c) for c in ("#A63A12", "#CC5414", "#E8751A", "#F79A28", "#FFBE45")]
GYS = 1500.0                                                             # ground line on screen


class Scene(ScaleScene):
    QUESTION = ("HOW MANY BITES UNTIL THIS OAK FALLS?",)
    UNIT = ("BITE", "BITES")
    WHY = ("HALF AS THICK IS 8 TIMES WEAKER",)
    XFADE = (0.36, 0.05)
    ROOT = 38
    EQ = ((50, -14.0), (120, -11.0), (250, -7.5), (500, 1.0), (900, 2.0), (3000, 2.0), (8000, -2.0), (14000, -14.0))
    CEILING_DB = -5.0

    def __init__(self, seed):
        rows, brk = simulate()
        self.rows = rows
        self.T_REV = round(brk * 30) / 30.0
        self.T_LAND = float(rows[-1, 0])
        self.T_TOTAL = round(max(24.1, self.T_LAND + 0.95) * 30) / 30.0
        self.neck_end = neck_at(brk)
        super().__init__(seed, int(volume(self.neck_end) / BITE))
        self.cnt_t = np.append(np.arange(0, brk, 0.02), brk)
        self.cnt_v = np.array([volume(neck_at(t)) / BITE for t in self.cnt_t])
        rng = np.random.default_rng(8)
        bl = []                                                           # leaf clumps, back ones first
        while len(bl) < 150:
            x, z = rng.uniform(-1, 1, 2)
            if x * x + z * z < 1 and not (z < -0.55 and abs(x) < 0.25):
                r = rng.uniform(1.0, 1.75) * (1.15 - 0.35 * math.hypot(x, z))
                bl.append((x * 8.6, 11.6 + z * 5.9, r, len(bl) / 150, rng.uniform(0, TAU), int(rng.integers(0, 2))))
        for x in (-2.7, 2.6, -1.7, 1.6, -0.6, 0.6):                        # a low skirt hides where the limbs fork
            bl.append((x, 7.5 + 0.16 * abs(x), 1.15, 0.55 + 0.05 * abs(x), x * 2.1, 0))
        self.blobs = bl
        self.limbs = ((-6.2, 10.0), (-4.2, 13.6), (-1.2, 15.2), (2.2, 15.0), (4.8, 13.0), (6.4, 9.6), (-3.2, 8.6),
                      (3.4, 8.8))
        arr = (-9, -9, -9, -9, 1.0, 2.0, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2, 9.4, 10.4, 11.6, 12.6, 13.8, 14.8, 16, 17)
        self.bv = [dict(side=-1 if i % 2 == 0 else 1, ta=ta, q=i // 2, ph=rng.uniform(0, TAU), k=rng.uniform(0.92, 1.1),
                        f=rng.uniform(5.2, 7.0)) for i, ta in enumerate(arr)]
        gp = np.array(GUST_V) ** 1.5
        self.leaves = []
        for _ in range(420):
            g = int(rng.choice(len(GUST_T), p=gp / gp.sum()))
            self.leaves.append((GUST_T[g] + GUST_L * rng.uniform(0.15, 0.95), rng.uniform(-8, 9), rng.uniform(6, 17),
                                GUST_V[g] * rng.uniform(0.45, 0.8), rng.uniform(0.8, 2.6), rng.uniform(0, TAU),
                                int(rng.integers(0, 5)), rng.uniform(0.16, 0.30)))
        self.burst = [(rng.uniform(-19, -3), rng.uniform(0.2, 3), rng.uniform(-5, 5), rng.uniform(2, 11),
                       rng.uniform(0, TAU), int(rng.integers(0, 5))) for _ in range(170)]
        self.chips = [(rng.uniform(0, 0.5), int(rng.choice((-1, 1))), rng.uniform(1.2, 4.0), rng.uniform(1.0, 3.6),
                       rng.uniform(0, TAU)) for _ in range(44)]
        self.rain = rng.uniform(0, 1, (170, 3))
        self.tufts = [(rng.uniform(-26, 16), rng.uniform(0, 1), rng.uniform(0.2, 0.45)) for _ in range(120)]
        self.hills = [rng.uniform(0, TAU) for _ in range(6)]

        def peaks(col):
            out = []
            for g in GUST_T:
                m = (rows[:, 0] >= g) & (rows[:, 0] < min(g + 3.0, brk))
                if g < brk and m.any():
                    out.append(round(math.degrees(rows[m, col].max()), 2))
            return out
        self.stats = self.base_drama(
            trunk_diameter_m=D0, bite_ml=5, wood_removed_m3=round(volume(self.neck_end), 2),
            neck_at_break_m=round(self.neck_end, 3), gusts_ms=list(GUST_V), crown_lean_peak_deg=peaks(3),
            neck_lean_peak_deg=peaks(2), first_strip_snaps_s=round(float(rows[int(np.argmax(rows[:, 4] > 0)), 0]), 2),
            break_s=round(brk, 3), lean_at_break_deg=round(math.degrees(self.state(brk)[1]), 2),
            lands_s=round(self.T_LAND, 2),
            note="answer = whole 5 mL bites made when half of the neck's strips have snapped")
        self.stats["last_count_before_reveal"] = self.count(self.T_REV - 1 / 30)

    # ------------------------------------------------------------ state
    def state(self, t):
        """neck diameter, trunk lean, crown lean, snapped share, wind."""
        r = self.rows
        i = int(np.clip(np.searchsorted(r[:, 0], t), 1, len(r) - 1))
        k = clamp((t - r[i - 1, 0]) / (r[i, 0] - r[i - 1, 0]))
        v = r[i - 1] + (r[i] - r[i - 1]) * k
        return v[1], v[2], v[3], v[4], (v[5] if t <= r[-1, 0] else wind(t))

    def count(self, t):
        if t >= self.T_REV:
            return self.answer
        return int(np.interp(t, self.cnt_t, self.cnt_v))

    # ------------------------------------------------------------ camera
    def camera(self, t):
        # the whole crown stays in view for the first gusts, then the push-in goes to the thin neck
        s, x0 = lerp(46.0, 52.0, clamp(t / 14.6)) + 54.0 * ease_in_out(clamp((t - 14.6) / 4.2)), 500.0
        d = t - self.T_REV
        if d > 0:
            q = ease_in_out(clamp(d / 1.15))
            s, x0 = lerp(s, 41.0, q), lerp(x0, 815.0, q)
        return s, x0

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        neck, a, b, snap, v = self.state(t)
        storm = ease_in_out(clamp(t / 20.0))
        s, x0 = self.camera(t)
        dl = t - self.T_LAND
        shake = 24 * math.exp(-dl / 0.2) if dl > 0 else (9 * math.exp(-d / 0.15) if d > 0 else 0.0)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.save()
        ctx.translate(shake * math.sin(t * 97), shake * math.cos(t * 83))
        self.draw_back(ctx, t, storm, s, x0, v)

        def P(x, z):
            return x0 + x * s, GYS - z * s
        self.draw_heap(ctx, P, t)
        ctx.save()
        if d > 0:                                                         # nothing sinks through the grass
            ctx.rectangle(-60, -60, W + 120, GYS + 66)
            ctx.clip()
        self.draw_tree(ctx, P, s, t, d, neck, a, b, snap, v, storm)
        ctx.restore()
        self.draw_beavers(ctx, P, s, t, d, neck, b, v)
        self.draw_particles(ctx, P, s, t, d, neck, v, storm)
        ctx.restore()
        self.draw_text(ctx, res["font"], t, d)

    # ------------------------------------------------------------ world
    def draw_back(self, ctx, t, k, s, x0, v):
        ctx.set_source(lin(0, 0, 0, GYS, ((0, mix(hex_rgb("#2C8C96"), hex_rgb("#10222F"), k)),
                                          (0.6, mix(hex_rgb("#8ED8CC"), hex_rgb("#2F5560"), k)),
                                          (1, mix(hex_rgb("#FFF0C8"), hex_rgb("#8FA79A"), k)))))
        ctx.rectangle(-60, -60, W + 120, GYS + 80)
        ctx.fill()
        for i in range(11):                                               # storm clouds roll in
            sp = 30 + 90 * ((i * 0.618) % 1)
            cx = 1500 - ((i * 233 + sp * t * (1 + 1.2 * k)) % 2000)
            cy = 90 + 620 * ((i * 0.382 + 0.1) % 1) ** 1.3
            r = 150 + 90 * ((i * 0.77) % 1)
            c = mix((1, 1, 1), hex_rgb("#20333F"), k)
            for ox, oy, rr in ((-0.9, 0.12, 0.6), (-0.25, -0.12, 0.8), (0.5, 0, 0.7), (1.1, 0.16, 0.45)):
                ctx.save()
                ctx.translate(cx + ox * r, cy + oy * r)
                ctx.scale(1, 0.55)
                ctx.arc(0, 0, rr * r, 0, TAU)
                ctx.restore()
                ctx.set_source_rgba(*c, 0.16 + 0.22 * k)
                ctx.fill()
        z = (s / 48.0) ** 0.35
        for j, (c0, c1, h) in enumerate((("#7DBBA8", "#2D5058", 250), ("#4F9480", "#1F3D42", 150))):
            ctx.move_to(-60, GYS + 5)
            for x in range(-60, W + 80, 20):
                q = (x - x0) / z / 300
                y = h * z * (0.75 + 0.22 * math.sin(q * 1.7 + self.hills[j]) + 0.12 * math.sin(q * 4.1 + self.hills[j + 2]))
                ctx.line_to(x, GYS - y)
            ctx.line_to(W + 80, GYS + 5)
            ctx.close_path()
            ctx.set_source_rgb(*mix(hex_rgb(c0), hex_rgb(c1), k))
            ctx.fill()
        ctx.set_source(lin(0, GYS, 0, H, ((0, mix(hex_rgb("#7FB04A"), hex_rgb("#3F6238"), k)),
                                          (1, mix(hex_rgb("#2F5526"), hex_rgb("#12241A"), k)))))
        ctx.rectangle(-60, GYS, W + 120, H - GYS + 60)
        ctx.fill()
        ctx.set_source_rgba(*mix(hex_rgb("#B9DD6A"), hex_rgb("#6E9452"), k), 0.9)
        ctx.set_line_width(5)
        for x, q, h in self.tufts:
            px, py = x0 + x * s * (1 + 0.3 * q), GYS + 8 + 400 * q * q
            if -50 < px < W + 50:
                bend = -(0.15 + 0.035 * v) * (1 + 0.25 * math.sin(t * 17 + x * 3)) * h
                for o in (-0.35, 0, 0.35):
                    ctx.move_to(px + o * h * 70, py)
                    ctx.line_to(px + (o * h + bend) * 90, py - h * 95)
        ctx.stroke()

    def heap_h(self, x, t):
        k = clamp(self.count(t) / self.answer)
        u = (abs(x) - 4.1) / (0.3 + 2.3 * k ** 0.4)
        return 1.0 * k ** 0.7 * max(0.0, 1 - u * u)

    def draw_heap(self, ctx, P, t):
        w_ = 0.3 + 2.3 * clamp(self.count(t) / self.answer) ** 0.4
        for sd in (-1, 1):
            if self.heap_h(4.1, t) < 0.03:
                continue
            ctx.move_to(*P(sd * (4.1 - w_), -0.12))
            for i in range(27):
                x = 4.1 + w_ * (i / 13 - 1)
                ctx.line_to(*P(sd * x, self.heap_h(x, t) * (1 + 0.07 * math.sin(i * 5.1)) - 0.02))
            ctx.line_to(*P(sd * (4.1 + w_), -0.12))
            ctx.close_path()
            ctx.set_source_rgb(*mix(WOOD, WOOD_D, 0.35))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5)
            ctx.stroke()
            ctx.set_source_rgba(*WOOD_D, 0.9)                              # loose chips on the pile
            ctx.set_line_width(6)
            for i in range(46):
                x = 1.6 + 5.0 * ((i * 0.618) % 1)
                h = self.heap_h(x, t)
                if h > 0.12:
                    px, py = P(sd * x, h * ((i * 0.377) % 0.9))
                    ctx.move_to(px, py)
                    ctx.line_to(px + 13 * math.cos(i), py + 7 * math.sin(i))
            ctx.stroke()

    # ------------------------------------------------------------ tree
    def draw_tree(self, ctx, P, s, t, d, neck, a, b, snap, v, storm):
        h = half(neck)
        # once it is down, the thick butt of the trunk rests on the grass instead of sinking into it
        lift = max(0.0, -0.10 - ZC + D0 / 2 * math.sin(a) - h * math.cos(a)) if d > 0 else 0.0

        def up(x, z):
            """Point of the tree above the cut: the trunk leans by a, higher parts bend on toward the crown's lean b."""
            q = a + (b - a) * clamp(z / Z2, 0, 1.5) ** 1.2
            return x * math.cos(q) - z * math.sin(q), ZC + lift + x * math.sin(q) + z * math.cos(q)

        def poly(pts, col, lw=7):
            ctx.move_to(*P(*pts[0]))
            for p in pts[1:]:
                ctx.line_to(*P(*p))
            ctx.close_path()
            ctx.set_source(col)
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(lw)
            ctx.stroke()

        lx, rx = P(-D0 / 2, 0)[0], P(D0 / 2, 0)[0]
        bark = lin(lx, 0, rx, 0, ((0, BARK_D), (0.35, mix(BARK, (1, 1, 1), 0.10)), (0.6, BARK), (1, BARK_D)))
        wood = lin(lx, 0, rx, 0, ((0, WOOD_D), (0.42, WOOD), (0.6, WOOD), (1, WOOD_D)))
        broken = d >= 0
        # stump: roots and bark skirt, gnawed cone
        low = ZC - h
        root = [(-D0 / 2 - 1.0, -0.12), (-D0 / 2 - 0.35, min(0.14, low)), (-D0 / 2, min(0.5, low)), (-D0 / 2, low)]
        poly(root + [(-x, z) for x, z in root[::-1]], bark)
        side = [(-diam(neck, z) / 2, max(0.0, ZC + z)) for z in np.linspace(-h, 0, 16)]
        tip, tipu = [], []
        if broken:                                                        # splinters where the neck tore
            tip = [(-neck / 2 + neck * i / 8, ZC + 0.05 + 0.34 * (i % 2) * (0.5 + i / 16)) for i in range(9)]
            tipu = [up(neck / 2 - neck * i / 8, -0.28 * (i % 2)) for i in range(9)]
        poly(side + tip + [(-x, z) for x, z in side[::-1]], wood)
        for x, z in self.limbs:                                           # limbs behind the leaves
            x3, z3 = up(x, z)
            for lw, c in ((0.75 * s + 12, INK), (0.75 * s, BARK_D)):
                ctx.move_to(*P(*up(x * 0.18, 5.2)))
                q = P(*up(x * 0.6, 5.2 + (z - 5.2) * 0.45))
                ctx.curve_to(*q, *q, *P(x3, max(0.2, z3)))
                ctx.set_source_rgb(*c)
                ctx.set_line_width(lw)
                ctx.stroke()
        self.draw_crown(ctx, P, s, t, up, v, storm, 0)

        def wr(z):
            return D0 / 2 * (1 - 0.34 * clamp((z - h) / 5.5)) + 0.5 * max(0, (z - 5.2) / 1.6)
        zz = np.linspace(h, 6.8, 12)
        poly([up(-wr(z), z) for z in zz] + [up(wr(z), z) for z in zz[::-1]], bark)
        ctx.set_source_rgba(*INK, 0.45)                                   # bark furrows
        ctx.set_line_width(max(3, 0.07 * s))
        for j in range(-3, 4):
            for q in range(5):
                zA = h + 0.35 + q * 1.15 + 0.4 * (j % 2)
                if zA < 5.6:
                    for m in range(5):
                        z = zA + 0.17 * m
                        p = P(*up(wr(z) * (j / 3.8) + 0.06 * math.sin(m * 1.9 + j), z))
                        (ctx.line_to if m else ctx.move_to)(*p)
        ctx.stroke()
        zt = np.linspace(0, h, 16)
        poly([up(-diam(neck, z) / 2, z) for z in zt] + [up(diam(neck, z) / 2, z) for z in zt[::-1]] + tipu, wood)
        ctx.set_source_rgba(*WOOD_D, 0.85)                                # tooth marks
        ctx.set_line_width(max(3, 0.045 * s))
        for j in range(1, 9):
            z = h * j / 9
            r = float(diam(neck, z)) / 2 * 0.86
            for m in range(7):
                x = r * (m / 3 - 1) * 0.95
                for f in (lambda q, zq: (q, max(0.05, ZC - zq)), up):
                    ctx.move_to(*P(*f(x - 0.1 * r, z)))
                    ctx.line_to(*P(*f(x + 0.1 * r, z * 0.93)))
        ctx.stroke()
        if not broken:                                                    # no outline across the uncut neck
            ctx.move_to(*P(-neck * 0.44, ZC - 0.07))
            ctx.line_to(*P(neck * 0.44, ZC - 0.07))
            ctx.line_to(*P(*up(neck * 0.44, 0.07)))
            ctx.line_to(*P(*up(-neck * 0.44, 0.07)))
            ctx.close_path()
            ctx.set_source(wood)
            ctx.fill()
        if snap > 0 and not broken:                                       # the crack opens from the stretched side
            ctx.move_to(*P(neck / 2 + 0.02, ZC + 0.02))
            for i in range(1, 8):
                ctx.line_to(*P(neck / 2 - neck * (0.15 + snap) * i / 7, ZC + 0.05 * (-1) ** i))
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5 + 22 * snap)
            ctx.stroke()
        self.draw_crown(ctx, P, s, t, up, v, storm, 1)

    def draw_crown(self, ctx, P, s, t, up, v, storm, layer):
        for x, z, r, o, ph, pick in self.blobs:
            if (o > 0.42) != bool(layer) or (layer and z < 8.2 and abs(x) < 2.4 and r != 1.15):
                continue
            fl = 0.010 * v * math.sin(t * 9 + ph) + 0.004 * v * math.sin(t * 15 + 2 * ph)
            X, Z = up(x - fl, z + 0.4 * fl)
            sq = 1.0
            if Z < r * 0.55:                                              # branches flatten on the ground
                sq, Z = 0.75, r * 0.5 + 0.25 * math.sin(ph)
            px, py = P(X, Z)
            if px < -2.2 * r * s or px > W + 2.2 * r * s or py < -2.2 * r * s:
                continue
            light = clamp(0.25 + 0.45 * o + 0.035 * (z - 11) + 0.03 * x + 0.1 * pick, 0, 1) * 4
            i = min(3, int(light))
            c = mix(LEAF[i], LEAF[i + 1], light - i)
            c = mix(c, hex_rgb("#3A1A22"), 0.30 * storm + (0.0 if layer else 0.30))
            ctx.save()
            ctx.translate(px, py)
            ctx.scale(s * r, s * r * sq)
            ctx.rotate(0.15 * math.sin(t * 6 + ph))
            for dx, dy, ring, rr, core, n, col in ((0, 0, 0.62, 0.40, 0.7, 9, mix(c, (0.12, 0.02, 0.05), 0.42)),
                                                   (0.07, -0.10, 0.48, 0.36, 0.55, 8, c)):
                for j in range(n):
                    an = TAU * j / n + ph
                    ctx.new_sub_path()
                    ctx.arc(dx + ring * math.cos(an), dy + ring * math.sin(an), rr, 0, TAU)
                ctx.new_sub_path()
                ctx.arc(dx, dy, core, 0, TAU)
                ctx.set_source_rgb(*col)
                ctx.fill()
            for j in range(4):
                an = 4.0 + 0.6 * j + 0.3 * math.sin(ph)
                ctx.new_sub_path()
                ctx.arc(0.1 + 0.42 * math.cos(an), -0.12 + 0.42 * math.sin(an), 0.13, 0, TAU)
            ctx.set_source_rgba(*mix(c, (1, 0.95, 0.7), 0.45), 0.8)
            ctx.fill()
            ctx.restore()

    # ------------------------------------------------------------ beavers
    def draw_beavers(self, ctx, P, s, t, d, neck, b, v):
        for q in sorted(self.bv, key=lambda q: (q["q"] % 2 if q["q"] > 1 else -1, -q["q"])):
            if t < q["ta"]:
                continue
            sd, n = q["side"], q["q"]
            biting = n < 2
            row = 0.0 if biting else (1.0 if n % 2 else 0.35)
            x = neck / 2 + (0.42, 1.12)[n] if biting else 2.6 + 0.62 * (n - 2)
            come = ease_out(clamp((t - q["ta"]) / 1.5), 2)
            x += (1 - come) * 9.0
            zf = 0.0
            if biting and x < D0 / 2 + 0.05:                              # they stand on the stump's ledge
                u = clamp((x - neck / 2) / max(1e-6, D0 / 2 - neck / 2))
                zf = max(0.0, ZC - half(neck) * math.sqrt(u))
            elif row == 0.35:
                zf = self.heap_h(x, t) * 0.8
            X, face = sd * x, -sd
            run = 1.0 if come < 0.98 else 0.0
            scare = freeze(t) if d < 0 else 1.0
            if d >= 0:
                go = max(0.0, d - 0.12 - 0.03 * n)
                run = min(1.0, go * 8)
                X += 13.0 * go + 1.5 * go * go
                zf = max(0.0, zf - 4 * go)
                face = 1
            bob = math.sin(t * q["f"] * TAU * 0.5 + q["ph"])
            hgt = clamp(ZC - zf + 0.06, 0.62, 1.0) if biting else 0.92
            if not biting and run == 0:
                zf += 0.10 * max(0.0, bob) * (1 - scare)
            if run:
                zf += 0.16 * abs(math.sin(t * 16 + q["ph"]))
            lean = (0.16 + 0.12 * bob) * (1 - scare) if biting and not run else 0.0
            px, py = P(X, zf)
            if -200 < px < W + 200:
                self.beaver(ctx, px, py + row * 58, s * hgt * q["k"], s * 0.95 * q["k"], face, lean,
                            scare if not run else 0.7, run, t, q["ph"], biting and d < 0 and scare < 0.5)

    def beaver(self, ctx, px, py, sy, sx, face, lean, scare, run, t, ph, gnaw):
        """Upright cartoon beaver, 1 unit tall, drawn facing +x."""
        ctx.save()
        ctx.translate(px, py)
        ctx.scale(sx * face, -sy)
        if run:
            ctx.rotate(-0.28)

        def blob(x, y, rx, ry, col, rot=0.0, line=True):
            ctx.save()
            ctx.translate(x, y)
            ctx.rotate(rot)
            ctx.scale(rx, ry)
            ctx.new_sub_path()
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.set_source_rgb(*col)
            if line:
                ctx.fill_preserve()
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(0.055)
                ctx.stroke()
            else:
                ctx.fill()
        wag = 0.15 * math.sin(t * 8 + ph)
        blob(-0.52, 0.10 + 0.05 * wag, 0.30, 0.10, hex_rgb("#4B3A3A"), 0.25 + wag)
        st = 0.14 * math.sin(t * 22 + ph) if run else 0.0
        blob(-0.10 + st, 0.05, 0.15, 0.06, hex_rgb("#3A2A28"))
        blob(0.12 - st, 0.05, 0.15, 0.06, hex_rgb("#3A2A28"))
        ctx.rotate(-lean)
        blob(-0.04, 0.36, 0.30, 0.33, FUR)
        blob(0.08, 0.33, 0.17, 0.24, mix(FUR, (1, 0.9, 0.7), 0.35), line=False)
        for w_, c in ((0.15, INK), (0.085, FUR_D)):
            ctx.move_to(0.05, 0.48)
            ctx.line_to(0.34, 0.46 + (0.0 if gnaw else 0.25 * scare))
            ctx.set_source_rgb(*c)
            ctx.set_line_width(w_)
            ctx.stroke()
        ctx.translate(0.07, 0.76)
        ctx.rotate(0.55 * scare)                                          # look up at the crown
        blob(-0.15, 0.17, 0.06, 0.06, FUR_D)
        blob(0, 0, 0.23, 0.20, FUR)
        blob(0.16, -0.05, 0.13, 0.10, mix(FUR, (1, 0.9, 0.7), 0.45))
        blob(0.27, 0.0, 0.045, 0.04, INK, line=False)
        op = 0.035 * (1 + math.sin(t * 34 + ph)) if gnaw else 0.04 * scare
        ctx.rectangle(0.20, -0.20 - op, 0.085, 0.10)
        ctx.set_source_rgb(1.0, 0.72, 0.25)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.03)
        ctx.stroke()
        er = 0.05 + 0.03 * scare
        blob(0.06, 0.07, er, er, (1, 1, 1), line=False)
        blob(0.075, 0.07 + 0.02 * scare, 0.034, 0.034, INK, line=False)
        ctx.restore()

    # ------------------------------------------------------------ chips, leaves, rain, dust
    def draw_particles(self, ctx, P, s, t, d, neck, v, storm):
        if d < 0:
            for ph, sd, vx, vz, an in self.chips:
                u = (t + ph) % 0.5
                if freeze(t - u) > 0.5:                                    # thrown off only while they chew
                    continue
                z = ZC + vz * u - 4.9 * u * u
                if z < 0.02:
                    continue
                w_ = 0.13 * s
                ctx.save()
                ctx.translate(*P(sd * (neck / 2 + 0.1 + vx * u), z))
                ctx.rotate(an + 14 * u)
                ctx.rectangle(-w_ / 2, -w_ / 4, w_, w_ / 2)
                ctx.restore()
                ctx.set_source_rgb(*WOOD)
                ctx.fill_preserve()
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(2.5)
                ctx.stroke()

        def leaf(px, py, an, r, c):
            if not (-40 < px < W + 40 and -40 < py < H + 40):
                return
            ctx.save()
            ctx.translate(px, py)
            ctx.rotate(an)
            ctx.scale(r, r * 0.55)
            ctx.new_sub_path()
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.set_source_rgb(*c)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.2, 0.05, 0.05, 0.7)
            ctx.set_line_width(2)
            ctx.stroke()
        for t0, x, z, vx, vz, ph, c, r in self.leaves:
            u = (t - t0) * 1.6
            zz = z - vz * u + 0.4 * math.sin(5 * u + ph)
            if u >= 0 and d <= 0.4 and zz > 0:
                leaf(*P(x - vx * u, zz), ph + 6 * u, max(7, r * s * 0.8), LEAF[c])
        dl = t - self.T_LAND
        if dl > 0:
            for x, z, vx, vz, ph, c in self.burst:
                u = dl * 1.5
                zz = z + vz * u - 2.9 * u * u
                if zz > 0:
                    leaf(*P(x + vx * u, zz), ph + 5 * u, 12, LEAF[c])
            e = ease_out(clamp(dl / 0.8))
            for i in range(26):                                           # dust
                r = (0.8 + 2.4 * e) * (0.6 + 0.6 * ((i * 0.37) % 1))
                px, py = P(-20 + 21 * ((i * 0.618) % 1), 0.2 + 1.1 * e * ((i * 0.77) % 1))
                ctx.new_sub_path()
                ctx.arc(px, py, r * s, 0, TAU)
                ctx.set_source_rgba(0.86, 0.78, 0.62, 0.30 * math.exp(-dl / 0.55))
                ctx.fill()
        q = clamp((storm - 0.35) / 0.5)
        if q > 0:                                                         # rain
            ctx.set_source_rgba(0.85, 0.95, 1.0, 0.30 * q)
            ctx.set_line_width(3)
            sl = 0.25 + 0.03 * v
            for i in range(int(170 * q)):
                a0, b0, c0 = self.rain[i]
                y = ((b0 + t * (1.6 + c0)) % 1) * 1750 - 100
                x = a0 * 1700 - sl * (y - 600) * 0.6 - 200
                ctx.move_to(x, y)
                ctx.line_to(x - sl * 55, y + 75)
            ctx.stroke()

    # ------------------------------------------------------------ text
    CX = 478.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.46, self.T_TOTAL - 0.35)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            font.draw(ctx, self.QUESTION[0], self.CX, 290, self._fit(font, self.QUESTION, 880.0, 92.0), CREAM,
                      anchor="c", alpha=aq, stroke=INK, stroke_w=14, shadow=7)
        if d > 0:
            font.draw(ctx, self.WHY[0], self.CX, 290, self._fit(font, self.WHY, 880.0, 88.0), GOLD, anchor="c",
                      alpha=ramp(d, 0.0, 0.10) * self.tail(t), stroke=INK, stroke_w=13, shadow=7)
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        pop, col = 1.0 + 0.012 * math.sin(t * 30), mix(CREAM, GOLD, ease_out(self.progress(t), 2))
        if d >= 0:
            pop, col = 1.0 + 0.18 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7), GOLD
        ctx.save()
        ctx.translate(self.CX, 480)
        ctx.scale(pop, pop)
        font.draw(ctx, f"{self.count(t):,}", 0, 0, 150, col, anchor="c", alpha=ta, stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[1], 0, 66, 50, CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        T = self.T_REV
        bed[:n] = au.tension_bed(self.dur, T, root=self.ROOT, seed=23, gain=0.5)
        grid = np.arange(0, self.dur, 0.02)
        vv = np.interp(np.arange(n) / sr, grid, [wind(x) for x in grid])  # the wind follows the simulated gusts
        for lo, hi, g, p in ((250, 900, 0.12, -0.4), (700, 2200, 0.08, 0.4)):
            w = au.noise(rng, n / sr + 0.01, lo, hi)[:n]
            au.place(fx, w * (vv / 30.0) ** 1.8, 0.0, g, p)
        t, i = 0.02, 0
        while t < T - 0.05:                                              # gnawing: woody ticks, busier with more beavers
            k = t / T
            calm = 1.0 if freeze(t) < 0.5 else 0.0
            if calm:
                au.place(fx, au.tick(520 + 500 * rng.random(), 0.05) + 0.6 * au._click(int(0.05 * sr), 1500, 5000, 0.006, i),
                         t, (0.13 + 0.13 * k), rng.uniform(-0.6, 0.6))
            t += (0.17 - 0.09 * k) * rng.uniform(0.7, 1.3)
            i += 1
        for g, vg in zip(GUST_T, GUST_V):                                # trunk groans near each gust's peak
            tg = g + 0.5 * GUST_L
            if 0 < tg < T - 0.3:
                k = vg / 30
                for j in range(int(3 + 7 * k)):
                    f = 150 + 60 * rng.random() - 40 * k
                    au.place(fx, au.glide(f, f * rng.uniform(0.75, 1.2), 0.16, decay=0.07, harm=0.95), tg + 0.075 * j,
                             0.10 + 0.20 * k ** 2, 0.1)

        def crack(dur, lo, hi, dec):
            x = au.noise(rng, dur, lo, hi)
            return x * np.exp(-np.arange(len(x)) / sr / dec)
        last = -1.0                                                      # strips that snap before the break
        for j in np.nonzero(np.diff(self.rows[:, 4]) > 0)[0]:
            tj = float(self.rows[j, 0])
            if 0 < tj < T and tj - last > 0.05:
                au.place(fx, crack(0.12, 700, 3800, 0.022), tj, 0.28, 0.2)
                last = tj
        for j in range(9):                                               # the neck tears
            au.place(fx, crack(0.2, 500, 3800, 0.035), T + 0.05 * j * (1 + 0.2 * j), 0.38 / (1 + 0.15 * j),
                     rng.uniform(-0.3, 0.3))
        wh = au.swept_noise(rng, self.T_LAND - T, 250, 1500)
        au.place(fx, wh * np.linspace(0, 1, len(wh)) ** 2, T, 0.5, -0.3)
        au.place(fx, au.boom(rng, 1.3, 90.0, 38.0), self.T_LAND, 0.75, -0.2)
        au.place(fx, crack(0.9, 700, 7000, 0.22), self.T_LAND, 0.40, -0.3)
        for j, off in enumerate((0, 5, 9, 12, 17)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + off), 1.0), T + 0.10 + 0.05 * j, 0.12, 0.2 * (j - 2))
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.10) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (3.0 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Beavers vs a Giant Oak… How Many Bites Until It Falls?"
        desc = (
            "How many bites would you give it? \U0001F447\n"
            "This oak is 3.4 m (11 ft) thick where the beavers chew, and each bite takes out one teaspoon of wood "
            "(5 mL). For a long time the trunk hardly cares. Then it does, because the bending "
            "strength of a round trunk depends on its thickness cubed: half as thick is 8 times weaker. A storm is "
            "building too, with gusts growing from 12 to 30 m/s (27 to 67 mph). The simulation splits the last neck of "
            "wood into 120 strips of green oak, and the tree is lost once half of them have snapped. The chewing is a "
            "time-lapse that slows down near the end, the swaying and the fall run at 2x speed.\n"
            "Made by Predixel: I like that the beavers stop chewing and look up in every big gust. I wrote the tree "
            "physics and the artwork in code, nothing was filmed and no tree was harmed.\n"
            "New How Many? every day.\n"
            "#physics #simulation #beaver")
        pinned = "Is one million bites enough? \U0001F9AB Yes, no, or your own number \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(self.answer) not in txt and f"{self.answer:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["beaver", "giant tree", "oak tree", "tree falling", "how many bites", "storm", "physics",
                  "physics simulation", "prediction", "satisfying", "simulation", "made with code"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon, nothing that could be mistaken for real "
                                              "people, places or events.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "one bite removes 5 mL of wood (assumed), bites = volume of the gnawed ring / 5 mL",
                f"trunk {D0} m thick at the cut, ring with a parabolic profile that opens as it gets deeper",
                "green oak: stiffness 8.3 GPa, crushing strength 24.5 MPa, a strip snaps at 80 MPa tension (assumed)",
                "above the cut: trunk 34 t, crown 25 t, crown sway 0.22 Hz with 10% damping (assumed)",
                "wind drag on a 200 m2 crown with Cd 0.35, eight gusts from 12 to 30 m/s",
                "answer = bites made when half of the neck's strips have snapped",
                "no bites during the peak of a gust (the beavers stop)",
                "chewing shown as a time-lapse that slows near the end, swaying and fall at 2x speed",
            ],
        )
