"""SPAGHETTI TANK (reverse SCALE, Euler buckling): how little dry spaghetti can hold a full fish tank?

A full fish tank stands on eight clumps of loose, upright dry spaghetti. Tongs keep pulling handfuls out, big ones first,
then small ones, then single strands. The counter runs DOWN: it shows the strands still standing. As fewer strands
share the load they bow, the clumps bulge, the weakest ones snap, the tank sinks a little, and at some count the pull of
one more strand brings it all down (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * tank 1.15 x 0.45 m with 0.58 m of water (300 kg), 60 kg of glass, 10 kg steel plate: 370 kg;
  * dry spaghetti: 250 mm long, 1.8 mm thick (scatter 0.04 mm), E = 3.8 GPa. A straight strand buckles at
    Pcr = pi^2 E I / L^2 = 0.31 N (about 32 g, 1.1 oz), ends free to tilt;
  * no strand is perfectly straight: it starts with a bow a0 (median 2 mm). With bow a it carries
    P = Pcr (1 - a0/a)(1 + pi^2 a^2 / 8 L^2) and is shorter by P L / E A + pi^2 (a^2 - a0^2) / 4 L;
  * it snaps when the bending stress E pi^2 a d / 2 L^2 passes 35 MPa (scatter 4 MPa);
  * strands in a clump are loose (no glue, no friction between them). The plate is rigid, it can sink and tilt, the water
    shifts to the low side. After every pull the balance of forces and moments is solved again, snapped strands stay
    snapped;
  * the largest total pull that still has a balance is found by bisection. ANSWER = strands standing at that
    last balance. One more strand out and no balance exists.
The rocking and sloshing at each pull, the camera and the splash are for show. Deterministic.
"""
import functools
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G = 9.81
TANK_W, TANK_D, WATER_H, GLASS_H = 1.15, 0.45, 0.58, 0.66
M_WATER = 1000.0 * TANK_W * TANK_D * WATER_H
M_GLASS, M_PLATE = 60.0, 10.0
MASS = M_WATER + M_GLASS + M_PLATE
LOAD = MASS * G
L, D0, D_SD, E = 0.250, 1.8e-3, 0.04e-3, 3.8e9
SIG, SIG_SD = 35e6, 4e6
BOW0, BOW_SPREAD = 2.0e-3, 0.5
NC = 8
XCOL = (np.arange(NC) - (NC - 1) / 2) * (1.04 / (NC - 1))      # clump centers under the plate (m)
SURF = 1000.0 * G * TANK_D * TANK_W ** 3 / 12.0               # water shifting to the low side, N m per rad
START = 40000
PCR = math.pi ** 2 * E * (math.pi * D0 ** 4 / 64) / L ** 2

T_REVEAL, T_TOTAL_S = 22.7, 24.0


# ---------------------------------------------------------------- one average strand, from 3,000 sampled ones
@functools.lru_cache(None)
def strand_table():
    """G[i, j] = mean force per strand at shortening DZ[i] when the clump has already been down to DZ[j]
    (strands that snapped by DZ[j] carry nothing), S[j] = share not snapped, B[i] = mean bow."""
    rng = np.random.default_rng(5)
    m = 3000
    d = rng.normal(D0, D_SD, m)
    a0 = BOW0 * np.exp(BOW_SPREAD * rng.normal(0, 1, m))
    sg = rng.normal(SIG, SIG_SD, m)
    pcr = np.pi ** 2 * E * (np.pi * d ** 4 / 64) / L ** 2
    ea = E * np.pi * d ** 2 / 4
    asnap = 2 * L * L * sg / (E * np.pi ** 2 * d)
    dz = np.concatenate([np.linspace(0, 0.002, 81)[:-1], np.linspace(0.002, 0.07, 341)])

    def force(a):
        return pcr * (1 - a0 / a) * (1 + np.pi ** 2 * a * a / (8 * L * L))

    P = np.zeros((len(dz), m))
    A = np.zeros((len(dz), m))
    for i, z in enumerate(dz):
        lo, hi = a0.copy(), np.full(m, 0.14)
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            short = force(mid) * L / ea + np.pi ** 2 * (mid * mid - a0 * a0) / (4 * L)
            up = short < z
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        A[i] = 0.5 * (lo + hi)
        P[i] = force(A[i])
    alive = A < asnap                                          # [j, strand]
    g = P @ alive.T.astype(float) / m
    return dz, g, alive.mean(1), (A * alive).sum(1) / np.maximum(1, alive.sum(1))


def strand_force(z, zmax):
    dz, g, _, _ = strand_table()
    n = len(dz) - 1
    fi, fj = np.interp(z, dz, np.arange(n + 1)), np.interp(zmax, dz, np.arange(n + 1))
    i, j = np.minimum(fi.astype(int), n - 1), np.minimum(fj.astype(int), n - 1)
    u, v = fi - i, fj - j
    return ((1 - u) * (1 - v) * g[i, j] + u * (1 - v) * g[i + 1, j] + (1 - u) * v * g[i, j + 1] + u * v * g[i + 1, j + 1])


def settle(n, st):
    """Balance of the plate on n[c] strands per clump, starting from st = (sink, tilt, deepest sink per clump).
    Damped motion until force and moment vanish; None when it never stops sinking."""
    z, th, zm = st[0], st[1], st[2].copy()
    for _ in range(60000):
        dc = np.maximum(0.0, z + th * XCOL)
        if dc.max() > 0.066:
            return None
        zm = np.maximum(zm, dc)
        f = n * strand_force(dc, zm)
        rf = LOAD - f.sum()
        rm = SURF * th - (f * XCOL).sum()
        if abs(rf) < 0.02 and abs(rm) < 0.01:
            return z, th, zm
        # step scaled by the local stiffness, so it neither overshoots nor crawls
        eps = 2e-5
        k = n * (strand_force(dc + eps, np.maximum(zm, dc + eps)) - strand_force(dc, zm)) / eps
        kz, kt = max(k.sum(), 3e3), max((k * XCOL ** 2).sum() - SURF, 6e2)
        z += float(np.clip(0.5 * rf / kz, -2e-4, 2e-4))
        th += float(np.clip(0.5 * rm / kt, -2e-4, 2e-4))
    return None


def pull_times():
    ts, t = [], 0.12
    while t < T_REVEAL - 0.2:
        ts.append(t)
        t += lerp(0.46, 0.25, t / T_REVEAL)
    return ts


ORDER = (1, 6, 3, 4, 0, 7, 2, 5)


def run(total):
    """Pull `total` strands on the schedule. Returns the state after every pull, or None if it falls early."""
    ts = pull_times()
    share = [1 - (1 - t / T_REVEAL) ** 3.6 for t in ts]
    share = [s / share[-1] for s in share]
    cum = [int(round(total * s)) for s in share]
    for i in range(len(cum) - 2, -1, -1):                       # every pull takes at least one strand
        cum[i] = min(cum[i], cum[i + 1] - 1)
    n = np.full(NC, START / NC)
    st = settle(n, (0.0002, 0.0, np.zeros(NC)))
    out = [(0.0, n.copy(), st, 0, -1)]
    s_of = lambda zm: np.interp(zm, strand_table()[0], strand_table()[2])
    prev = 0
    for i, (t, c) in enumerate(zip(ts, cum)):
        h, k = c - prev, ORDER[i % NC]
        prev = c
        n = n.copy()
        n[k] -= h / max(1e-6, float(s_of(st[2][k])))            # the tongs take h unbroken strands
        st = settle(n, st)
        if st is None:
            return None
        out.append((t, n.copy(), st, h, k))
    return out


@functools.lru_cache(None)
def solve():
    lo, hi = START // 2, START - 2000                          # lo stands, hi falls
    assert run(lo) is not None and run(hi) is None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if run(mid) is None:
            hi = mid
        else:
            lo = mid
    out = run(lo)
    s = lambda zm: np.interp(zm, strand_table()[0], strand_table()[2])
    left = [int(round(float((o[1] * s(o[2][2])).sum()))) for o in out]
    return lo, out, left


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=solve()[2][-1])


# ---------------------------------------------------------------- look
S = 720.0
XC = 475.0
BASE = 1500.0                     # counter top the spaghetti stands on
PAD = 0.045                       # foam pads that catch the tank
WALL, WALL2 = hex_rgb("#4A1F5C"), hex_rgb("#2A1038")
PASTA, PASTA_HI, PASTA_LO = hex_rgb("#F6C445"), hex_rgb("#FFE79A"), hex_rgb("#A86A14")
AQUA, AQUA_HI, AQUA_LO = hex_rgb("#29C5E6"), hex_rgb("#A9F3FF"), hex_rgb("#0A5E93")
STEEL, STEEL_HI, STEEL_LO = hex_rgb("#A3ADB8"), hex_rgb("#EEF3F7"), hex_rgb("#4D5762")
FOAM, FOAM_LO = hex_rgb("#FF6FA3"), hex_rgb("#A82C60")
ORANGE, ORANGE_HI, ORANGE_LO = hex_rgb("#FF7A1F"), hex_rgb("#FFC36B"), hex_rgb("#C23E06")


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        (g.add_color_stop_rgba if len(c) == 4 else g.add_color_stop_rgb)(o, *c)
    return g


def ell(ctx, x, y, rx, ry, rot=0.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(rot)
    ctx.scale(max(rx, 0.01), max(ry, 0.01))
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def rrect(ctx, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def ink(ctx, w, a=1.0):
    ctx.set_source_rgba(*INK, a)
    ctx.set_line_width(w)
    ctx.stroke()


class Scene(ScaleScene):
    QUESTION = ("HOW LITTLE SPAGHETTI", "CAN HOLD A FISH TANK?")
    UNIT = ("STRAND LEFT", "STRANDS LEFT")
    WHY = ("ONE STRAND HOLDS ABOUT 1 OUNCE", f"TOGETHER THEY HELD {int(round(MASS * 2.20462)):,} POUNDS")
    T_TOTAL = T_TOTAL_S
    T_REV = T_REVEAL
    XFADE = (0.34, 0.05)
    ROOT = 43
    HX = 475.0
    EQ = ((50, -16.0), (120, -9.0), (250, -4.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.0), (14000, -6.0))

    def __init__(self, seed):
        pulled, out, left = solve()
        super().__init__(seed, left[-1])
        self.st = out
        self.ev_t = [o[0] for o in out] + [self.T_REV]
        self.ev_c = left + [left[-1]]
        dz, _, share, bow = strand_table()
        self.sink = np.array([o[2][0] for o in out])
        self.tilt = np.array([o[2][1] for o in out])
        self.nleft = np.array([o[1] * np.interp(o[2][2], dz, share) for o in out])
        self.bow = np.array([np.interp(np.maximum(0, o[2][0] + o[2][1] * XCOL), dz, bow) for o in out])
        self.snapped = np.array([int(round(float((o[1] * (1 - np.interp(o[2][2], dz, share))).sum()))) for o in out])
        self.hand = [o[3] for o in out]
        self.col = [o[4] for o in out]
        rng = np.random.default_rng(17)
        self.sv = rng.uniform(-1, 1, (NC, 3, 34, 3))           # look of each drawn strand
        self.fly = rng.uniform(0, 1, (420, 6))
        self.drops = rng.uniform(0, 1, (170, 5))
        i10 = int(np.argmax(self.bow.max(1) > 0.010))
        self.stats = self.base_drama(
            mass_kg=round(MASS, 1), mass_lb=round(MASS * 2.20462), strands_start=START, strands_pulled=pulled,
            strands_snapped_before_fall=int(self.snapped[-1]), buckling_load_n=round(PCR, 4),
            buckling_load_g=round(PCR / G * 1000, 1), load_per_strand_at_answer_n=round(LOAD / left[-1], 4),
            sink_mm_at_answer=round(1000 * self.sink[-1], 1), mean_bow_mm_at_answer=round(1000 * self.bow[-1].mean(), 1),
            max_tilt_deg=round(float(np.degrees(np.abs(self.tilt)).max()), 2),
            first_1cm_bow_s=round(self.ev_t[i10], 2), sink_mm=[round(1000 * float(x), 1) for x in self.sink[::6]],
            left=left[::6], last_pulls=self.hand[-10:],
            note="answer = unbroken strands at the last balance, one more strand pulled and no balance exists")

    # ------------------------------------------------------------ motion
    def pose(self, t):
        """sink (m, real), tilt (rad), clump strands, clump bow (m), slosh."""
        d = t - self.T_REV
        e = min(self.event_index(t), len(self.st) - 1)
        u = 1.0 if e <= 0 else ease_out(clamp((t - self.ev_t[e]) / 0.2), 2)
        p = max(0, e - 1)
        z = lerp(self.sink[p], self.sink[e], u)
        th = lerp(self.tilt[p], self.tilt[e], u)
        n = lerp(self.nleft[p], self.nleft[e], u)
        a = lerp(self.bow[p], self.bow[e], u)
        k = self.progress(t)
        rock = slosh = 0.0
        for i in range(max(0, e - 9), e + 1):                   # small kick at each pull (for show)
            v = t - self.ev_t[i]
            if self.col[i] < 0 or v <= 0:
                continue
            sg = -1.0 if self.col[i] < NC / 2 else 1.0
            amp = 0.85 + 0.35 * clamp(self.ev_t[i] / T_REVEAL)
            rock += sg * amp * 0.010 * math.exp(-v / 0.30) * math.sin(TAU * v / 0.42)
            slosh += sg * amp * 15.0 * math.exp(-v / 0.9) * math.sin(TAU * v / 1.05)
        slosh += 13.0 * math.sin(TAU * t / 2.42)                # 2.42 s x 10 = the loop length, never still
        if d > 0:
            top = L - PAD
            tf = math.sqrt(2 * (top - z) / G)
            if d < tf:
                z = z + 0.5 * G * d * d
            else:
                q = d - tf
                z = top + 0.014 * math.exp(-q / 0.16) * math.sin(TAU * q / 0.26)
            th = th * math.exp(-d / 0.1) + 0.012 * math.exp(-d / 0.3) * math.sin(TAU * d / 0.34)
            rock = 0.0
            slosh = 62.0 * math.exp(-d / 0.55) * math.sin(TAU * d / 0.62)
        else:
            th += 0.0016 * k ** 4 * math.sin(t * 41.0)
        return z, th + rock, n, a, slosh

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        z, th, n, a, slosh = self.pose(t)
        zoom = 1.0 + 0.075 * ease_out(clamp(t / self.T_REV), 1.3)
        shake = 1.6 * k ** 5 + (13.0 * math.exp(-(d - 0.19) / 0.2) if d > 0.19 else 0.0)
        cx, cy = XC, 1430.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_bg(ctx, t, k)
        self.draw_pasta(ctx, t, d, z, th, n, a)
        self.draw_tank(ctx, t, d, z, th, slosh, k)
        self.draw_tongs(ctx, t, d)
        self.draw_bits(ctx, t, d)
        ctx.restore()
        if d >= 0:
            f = math.exp(-d / 0.12)
            if f > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, XC, 1350, 900, (1.0, 0.93, 0.75), 0.34 * f)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_bg(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, BASE, ((0, WALL2), (0.75, mix(WALL, hex_rgb("#7A2440"), 0.7 * k)), (1, WALL2))))
        ctx.rectangle(-150, -200, W + 300, BASE + 260)
        ctx.fill()
        ctx.set_line_width(3)                                   # wall tiles
        ctx.set_source_rgba(1, 1, 1, 0.055)
        for j in range(17):
            y = -40 + j * 92
            ctx.move_to(-150, y)
            ctx.line_to(W + 150, y)
            for i in range(9):
                x = -120 + i * 150 + (75 if j % 2 else 0)
                ctx.move_to(x, y)
                ctx.line_to(x, y + 92)
        ctx.stroke()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, XC, 1020, 640, (0.25, 0.75, 1.0), 0.26)
        ctx.restore()
        ctx.set_source(lin(0, BASE, 0, H, ((0, hex_rgb("#F1E9E4")), (0.10, hex_rgb("#CDBFC2")), (0.11, hex_rgb("#7C6A78")),
                                           (0.14, hex_rgb("#3B2B45")), (1, hex_rgb("#1A0F24")))))
        ctx.rectangle(-150, BASE - 4, W + 300, H - BASE + 200)
        ctx.fill()
        ctx.set_source_rgba(*INK, 0.8)
        ctx.rectangle(-150, BASE + 44, W + 300, 5)
        ctx.fill()

    def plate_y(self, x, z, th):
        return BASE - (L - z) * S + th * (x - XC)

    def draw_pasta(self, ctx, t, d, z, th, n, a):
        ctx.set_source_rgba(0.1, 0.04, 0.1, 0.35)
        ell(ctx, XC, BASE + 8, 470, 16)
        ctx.fill()
        for c in range(NC - 1):                                 # foam pads between the clumps
            x = XC + 0.5 * (XCOL[c] + XCOL[c + 1]) * S
            sq = min(PAD * S, (L - z) * S)
            rrect(ctx, x - 17, BASE - sq, 34, sq, 6)
            ctx.set_source(lin(0, BASE - sq, 0, BASE, ((0, FOAM), (1, FOAM_LO))))
            ctx.fill_preserve()
            ink(ctx, 3)
        if d > 0.03:
            return                                              # all gone, see draw_bits
        for r in (2, 1, 0):
            for c in range(NC):
                xc = XC + XCOL[c] * S + (r - 1) * 9.0
                rad = S * math.sqrt(4 * (n[c] / 3) * (math.pi * D0 ** 2 / 4) / (0.62 * math.pi)) / 2
                y0 = BASE - 5.0 * r
                y1 = self.plate_y(xc, z, th) - 1.0
                bow = a[c] * S
                shade = 0.0 if r == 0 else 0.24 * r
                ctx.new_path()                                  # the dense middle of the clump
                for sd, seq in ((-1, range(0, 11)), (1, range(10, -1, -1))):
                    for q in seq:
                        v = q / 10
                        x = xc + sd * (rad * 0.93 + 0.50 * bow * math.sin(math.pi * v))
                        ctx.line_to(x, lerp(y0, y1, v))
                ctx.close_path()
                ctx.set_source(lin(xc - rad, 0, xc + rad, 0, ((0, mix(PASTA_LO, INK, shade)), (0.35, mix(PASTA, INK, 0.18 + shade)),
                                                              (1, mix(PASTA_LO, INK, 0.25 + shade)))))
                ctx.fill()
                m = 34 if r == 0 else 16
                for j in range(m):
                    u, bdir, tone = self.sv[c, r, j]
                    u = (j + 0.5) / m * 2 - 1
                    out = u + 0.55 * bdir
                    col = mix(mix(PASTA, PASTA_HI, 0.5 + 0.5 * tone), PASTA_LO, 0.35 * abs(u))
                    ctx.set_source_rgb(*mix(col, INK, shade))
                    ctx.set_line_width(2.1)
                    ctx.move_to(xc + u * rad, y0)
                    for q in range(1, 9):
                        v = q / 8
                        ctx.line_to(xc + u * rad + out * bow * math.sin(math.pi * v), lerp(y0, y1, v))
                    ctx.stroke()

    # ------------------------------------------------------------ tank
    def draw_tank(self, ctx, t, d, z, th, slosh, k):
        yb = BASE - (L - z) * S
        w, h, hw = TANK_W * S, GLASS_H * S, WATER_H * S
        x0 = XC - w / 2
        ctx.save()
        ctx.translate(XC, yb)
        ctx.rotate(th)
        ctx.translate(-XC, -yb)
        ctx.set_source(lin(0, yb - 11, 0, yb, ((0, STEEL_HI), (1, STEEL_LO))))
        rrect(ctx, x0 - 8, yb - 11, w + 16, 11, 3)
        ctx.fill_preserve()
        ink(ctx, 4)
        fl = yb - 13
        ctx.set_source_rgba(0.75, 0.93, 1.0, 0.13)
        ctx.rectangle(x0, fl - h, w, h)
        ctx.fill()
        ctx.save()                                              # water with a live surface
        ctx.rectangle(x0, fl - h - 260, w, h + 260)
        ctx.clip()
        tl = -math.tan(th) * w / 2

        def surf(x):
            q = (x - XC) / (w / 2)
            y = fl - hw + slosh * math.sin(q * math.pi / 2) + tl * q
            y += 5.0 * math.sin(q * 7.0 + TAU * t / 1.21) + 3.0 * math.sin(q * 13.0 - TAU * t / 0.806)
            if d > 0.19:
                y -= 95.0 * math.exp(-(d - 0.19) / 0.22) * math.sin(min(1.0, (d - 0.19) / 0.10) * math.pi / 2) * (0.35 + q * q)
            return max(fl - h + 6, y) if d < 0.19 else y

        xs = np.linspace(x0, x0 + w, 44)
        ys = [surf(x) for x in xs]
        ctx.move_to(x0, fl)
        for x, y in zip(xs, ys):
            ctx.line_to(x, y)
        ctx.line_to(x0 + w, fl)
        ctx.close_path()
        ctx.set_source(lin(0, fl - hw, 0, fl, ((0, AQUA), (0.6, mix(AQUA, AQUA_LO, 0.6)), (1, AQUA_LO))))
        ctx.fill()
        self.draw_inside(ctx, t, d, x0, fl, w, hw, slosh)
        for ww, al in ((13, 0.30), (5, 0.95)):
            ctx.move_to(xs[0], ys[0])
            for x, y in zip(xs, ys):
                ctx.line_to(x, y)
            ctx.set_source_rgba(*AQUA_HI, al)
            ctx.set_line_width(ww)
            ctx.stroke()
        ctx.restore()
        # glass
        ctx.set_source_rgba(1, 1, 1, 0.20)
        ctx.move_to(x0 + 50, fl - h + 18)
        ctx.line_to(x0 + 118, fl - h + 18)
        ctx.line_to(x0 + 60, fl - 60)
        ctx.line_to(x0 + 26, fl - 60)
        ctx.close_path()
        ctx.fill()
        ctx.rectangle(x0, fl - h, w, h)
        ink(ctx, 12)
        ctx.rectangle(x0, fl - h, w, h)
        ctx.set_source_rgba(0.84, 0.97, 1.0, 0.95)
        ctx.set_line_width(5)
        ctx.stroke()
        for yy in (fl - h - 10, fl - 14):                       # black trim
            rrect(ctx, x0 - 8, yy, w + 16, 18, 5)
            ctx.set_source(lin(0, yy, 0, yy + 18, ((0, hex_rgb("#4A4F63")), (1, hex_rgb("#15182A")))))
            ctx.fill_preserve()
            ink(ctx, 3)
        ctx.restore()

    def draw_inside(self, ctx, t, d, x0, fl, w, hw, slosh):
        ctx.set_source(lin(0, fl - 46, 0, fl, ((0, hex_rgb("#FFD9A0")), (1, hex_rgb("#B9803E")))))
        ctx.move_to(x0, fl)
        for i in range(25):
            x = x0 + w * i / 24
            ctx.line_to(x, fl - 32 - 8 * math.sin(i * 0.9))
        ctx.line_to(x0 + w, fl)
        ctx.close_path()
        ctx.fill()
        for j, (px, ph, col) in enumerate(((0.07, 250, "#2FD07A"), (0.12, 180, "#1E9E68"), (0.90, 280, "#2FD07A"),
                                           (0.95, 200, "#57E08F"), (0.85, 150, "#1E9E68"))):
            x = x0 + px * w
            sway = 0.5 * slosh + 12 * math.sin(TAU * t / 2.42 + j)
            for sgn in (-1, 1):
                ctx.move_to(x - 7, fl - 26)
                ctx.curve_to(x - 26 * sgn, fl - 0.4 * ph, x + 22 * sgn + sway * 0.5, fl - 0.7 * ph, x + sway + 9 * sgn, fl - ph)
                ctx.curve_to(x + 26 * sgn + sway * 0.5, fl - 0.65 * ph, x, fl - 0.4 * ph, x + 9, fl - 26)
                ctx.close_path()
                ctx.set_source_rgb(*mix(hex_rgb(col), AQUA_LO, 0.15))
                ctx.fill()
        cx = x0 + 0.66 * w                                      # little castle
        ctx.set_source(lin(0, fl - 190, 0, fl, ((0, hex_rgb("#C9A7F2")), (1, hex_rgb("#6B4A9E")))))
        for tx, tw_, th_ in ((-58, 40, 130), (18, 44, 170), (-30, 62, 100)):
            ctx.rectangle(cx + tx, fl - 28 - th_, tw_, th_)
            for q in range(3):
                ctx.rectangle(cx + tx + q * tw_ / 2.6, fl - 28 - th_ - 12, tw_ / 4.4, 13)
        ctx.fill()
        ell(ctx, cx + 1, fl - 48, 17, 28)
        ctx.set_source_rgb(*hex_rgb("#2C1B4A"))
        ctx.fill()
        for j in range(12):                                     # bubbles
            q = (t / 2.42 * (1 + j % 2) + j * 0.37) % 1.0
            x = x0 + w * (0.30 if j % 3 else 0.78) + 13 * math.sin(q * 9 + j) + 9 * (j % 4)
            y = fl - 50 - q * (hw - 80)
            ell(ctx, x, y, 4 + 4 * q, 4 + 4 * q)
            ctx.set_source_rgba(1, 1, 1, 0.55)
            ctx.set_line_width(2.5)
            ctx.stroke()
        k = self.progress(t)
        panic = clamp((k - 0.35) / 0.6)
        jolt = -90 * math.exp(-d / 0.35) * math.sin(min(1.0, d / 0.3) * math.pi) if d > 0 else 0.0
        a1, a2, a3 = TAU * t / 8.0667, TAU * t / 4.84, TAU * t / 6.05     # whole laps per loop
        self.fish(ctx, x0 + w * (0.42 + 0.17 * math.sin(a1)), fl - hw * 0.52 + 20 * math.sin(2 * a1) + jolt, 1.0,
                  1 if math.cos(a1) > 0 else -1, t, panic, (ORANGE_HI, ORANGE, ORANGE_LO))
        self.fish(ctx, x0 + w * (0.68 - 0.15 * math.sin(a2)), fl - hw * 0.70 + 14 * math.sin(a2 + 1) + jolt * 0.2, 0.52,
                  -1 if math.cos(a2) > 0 else 1, t + 0.7, panic, (hex_rgb("#FFF3B0"), hex_rgb("#FFD21F"), hex_rgb("#C78A00")))
        self.fish(ctx, x0 + w * (0.24 + 0.10 * math.sin(a3)), fl - hw * 0.24 + 10 * math.sin(a3 * 2) + jolt * 0.8, 0.48,
                  1 if math.cos(a3) > 0 else -1, t + 1.3, panic, (hex_rgb("#FFC1DA"), hex_rgb("#FF4F93"), hex_rgb("#A81C58")))

    def fish(self, ctx, x, y, sc, face, t, panic, cols):
        hi, md, lo = cols
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(sc * face, sc)
        wag = 0.35 * math.sin(TAU * t / (0.605 if panic < 0.5 else 0.3025))
        ctx.save()
        ctx.translate(-78, 0)
        ctx.rotate(wag)
        ctx.move_to(12, 0)
        ctx.curve_to(-30, -20, -60, -70, -92, -58)
        ctx.curve_to(-72, -20, -72, 20, -92, 58)
        ctx.curve_to(-60, 70, -30, 20, 12, 0)
        ctx.close_path()
        ctx.set_source_rgb(*mix(md, hi, 0.4))
        ctx.fill_preserve()
        ink(ctx, 5)
        ctx.restore()
        ctx.move_to(-46, -44)
        ctx.curve_to(-20, -96, 30, -84, 38, -44)
        ctx.close_path()
        ctx.set_source_rgb(*mix(md, lo, 0.3))
        ctx.fill_preserve()
        ink(ctx, 5)
        ell(ctx, 0, 0, 92, 60)
        ctx.set_source(lin(0, -60, 0, 60, ((0, hi), (0.45, md), (1, lo))))
        ctx.fill_preserve()
        ink(ctx, 6)
        ctx.move_to(-8, 12)
        ctx.curve_to(-40, 26, -52, 50, -34, 58 + 12 * math.sin(t * 9))
        ctx.curve_to(-10, 50, 6, 32, -8, 12)
        ctx.set_source_rgb(*mix(md, hi, 0.5))
        ctx.fill_preserve()
        ink(ctx, 4)
        r = 21 + 8 * panic                                      # eyes grow and look down at the spaghetti
        ell(ctx, 46, -14, r, r)
        ctx.set_source_rgb(1, 1, 1)
        ctx.fill_preserve()
        ink(ctx, 4)
        ell(ctx, 49, -14 + 0.38 * r, 9.5, 9.5)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        ell(ctx, 46, -17 + 0.38 * r, 3, 3)
        ctx.set_source_rgb(1, 1, 1)
        ctx.fill()
        ell(ctx, 82, 16, 6 + 4 * panic, 4 + 9 * panic)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        ctx.restore()

    # ------------------------------------------------------------ tongs taking strands out
    def draw_tongs(self, ctx, t, d):
        for i in range(1, len(self.st) + 1):
            last = i == len(self.st)
            te = self.ev_t[i]
            u = (t - te + (0.30 if i == 1 else 0.13)) / 0.52    # closes on the clump, then pulls out sideways
            if not 0 <= u <= 1:
                continue
            c = ORDER[(i - 1) % NC]
            side = -1.0 if c < NC / 2 else 1.0
            z0 = self.sink[min(i, len(self.sink) - 1)]
            x = XC + XCOL[c] * S
            g = 0.25                                            # grab until u = 0.25
            out = ease_in(clamp((u - g) / (1 - g)), 1.7)
            inn = 1.0 - ease_out(clamp(u / g), 2)
            x += side * (980.0 * out + 260.0 * inn)
            y = BASE - 0.5 * (L - z0) * S - 34 * math.sin(math.pi * clamp((u - g) / (1 - g))) + 14
            h = 1 if last else self.hand[i]
            m = 1 if h <= 2 else int(clamp(1.1 * math.sqrt(h), 2, 40))
            if u > g * 0.8:
                half = 0.5 * L * S * 0.98
                ctx.save()
                ctx.translate(x, y)
                ctx.rotate(side * 0.55 * out)
                for j in range(m):
                    ox = (j - (m - 1) / 2) * min(2.3, 60.0 / m)
                    ctx.move_to(ox, -half + 5 * math.sin(j * 2.1))
                    ctx.curve_to(ox + side * -26 * out, -half / 2, ox + side * -26 * out, half / 2, ox, half + 5 * math.cos(j * 1.7))
                    ctx.set_source_rgb(*mix(PASTA, PASTA_HI, 0.5 + 0.5 * math.sin(j * 5.3)))
                    ctx.set_line_width(4.0 if m == 1 else 2.5)
                    ctx.stroke()
                ctx.restore()
            gap = 8 + 0.5 * m * min(2.3, 60.0 / m) + 26 * inn
            for sg in (-1, 1):
                for wid, col in ((22, INK), (13, STEEL)):
                    ctx.move_to(x + side * -14, y + sg * gap * 0.55)
                    ctx.curve_to(x + side * 60, y + sg * (gap + 16), x + side * 160, y + sg * 30, x + side * 420, y + sg * 7)
                    ctx.set_source_rgb(*col)
                    ctx.set_line_width(wid)
                    ctx.stroke()
                ctx.move_to(x + side * 40, y + sg * (gap * 0.8 + 10) - 3)
                ctx.line_to(x + side * 330, y + sg * 12 - 3)
                ctx.set_source_rgba(1, 1, 1, 0.55)
                ctx.set_line_width(3)
                ctx.stroke()

    # ------------------------------------------------------------ snapped pieces, splash
    def bits_at(self):
        """(time, clump, number drawn) for strands that snapped on their own before the fall."""
        out = []
        for i in range(1, len(self.st)):
            ds = int(self.snapped[i] - self.snapped[i - 1])
            if ds > 0:
                out.append((self.ev_t[i] + 0.05, int(np.argmax(self.bow[i])), min(12, ds)))
        return out

    def draw_bits(self, ctx, t, d):
        def piece(x, y, rot, ln, a=1.0, w=3.2):
            ctx.move_to(x - ln * math.cos(rot), y - ln * math.sin(rot))
            ctx.line_to(x + ln * math.cos(rot), y + ln * math.sin(rot))
            ctx.set_source_rgba(*INK, 0.55 * a)
            ctx.set_line_width(w + 2.4)
            ctx.stroke_preserve()
            ctx.set_source_rgba(*PASTA_HI, a)
            ctx.set_line_width(w)
            ctx.stroke()

        if d < 0:
            q = 0
            for te, c, m in self.bits_at():
                u = t - te
                for j in range(m):
                    f = self.fly[(q + j) % len(self.fly)]
                    if 0 < u < 0.7:
                        vx = (f[0] - 0.5) * 900
                        x = XC + XCOL[int(f[5] * NC) % NC] * S + vx * u
                        y = BASE - 90 - (120 + 420 * f[1]) * u + 1500 * u * u
                        if y < BASE + 20:
                            piece(x, y, f[2] * 6 + 14 * (f[3] - 0.5) * u, 11 + 18 * f[4])
                q += m
            return
        for j, f in enumerate(self.fly):                       # the whole forest shatters
            sd = f[0] - 0.5
            vx, vy = 1500 * sd + 260 * (1 if sd > 0 else -1), 180 + 900 * f[1] ** 1.6
            x0 = XC + 2 * sd * 0.5 * TANK_W * S * (0.35 + 0.65 * f[3])
            y0 = BASE - 20 - 130 * f[4]
            land = (vy + math.sqrt(vy * vy + 2 * 2600 * (BASE - y0 + 26 * f[5]))) / 2600
            u = min(d, land)
            piece(x0 + vx * u, y0 - vy * u + 1300 * u * u, f[2] * 6 + 16 * (f[3] - 0.5) * u, 9 + 20 * f[4])
        q = d - 0.19
        if q > 0:                                               # splash over the rim
            top = BASE - PAD * S - 13 - GLASS_H * S
            for f in self.drops:
                sd = 2 * f[0] - 1
                vx, vy = 420 * sd * abs(sd) + 60 * sd, 320 + 620 * f[1]
                x, y = XC + sd * 0.5 * TANK_W * S * 0.96 + vx * q, top + 30 - vy * q + 1100 * q * q
                inside = abs(x - XC) < 0.5 * TANK_W * S
                if y > BASE + 30 or (inside and q > 0.2 and y > top + 60):     # drops over the tank land back in the water
                    continue
                r = 4 + 10 * f[2] ** 2
                ell(ctx, x, y, r, r * 1.25)
                ctx.set_source_rgba(*mix(AQUA, AQUA_HI, f[3]), 0.92)
                ctx.fill()
                ell(ctx, x - 0.3 * r, y - 0.35 * r, 0.3 * r, 0.3 * r)
                ctx.set_source_rgba(1, 1, 1, 0.8)
                ctx.fill()

    # ------------------------------------------------------------ text
    QY = 300.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.44, self.T_TOTAL - 0.34)

    def draw_text(self, ctx, font, t, d):
        aq = 0.0 if d >= 0 else 1.0                              # question off, then the why line (no overlap)
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 800.0, 80.0)
            for j, (line, col) in enumerate(zip(self.QUESTION, (CREAM, hex_rgb("#FFD75A")))):
                font.draw(ctx, line, self.HX, self.QY + j * sz * 1.08, sz, col, anchor="c", alpha=aq, stroke=INK,
                          stroke_w=13, shadow=7)
        if d > 0.0:
            a = ramp(d, 0.03, 0.12) * self.tail(t)
            sz = self._fit(font, self.WHY, 800.0, 66.0)
            for j, line in enumerate(self.WHY):
                font.draw(ctx, line, self.HX, self.QY + j * sz * 1.1, sz, GOLD if j else CREAM, anchor="c", alpha=a,
                          stroke=INK, stroke_w=12, shadow=6)

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = START if t < self.ev_t[1] else self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0 + ((0.03 + 0.05 * k) * math.exp(-age / 0.07) if e > 0 and d < 0 else 0.0)
        col = mix(CREAM, hex_rgb("#FF8A5A"), ease_in(k, 2))
        unit = self.UNIT[1]
        if d >= 0:
            pop = 1.0 + 0.14 * ease_out_back(clamp(d / 0.3)) - 0.04 * ramp(d, 0.3, 0.7)
            col, unit = GOLD, "WAS THE LEAST THAT HELD"
        ctx.save()
        ctx.translate(self.HX, 526)
        ctx.scale(pop, pop)
        font.draw(ctx, f"{n:,}", 0, 0, 122, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, unit, 0, 62, 40, CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    @staticmethod
    def snap(rng, f, dur=0.05):
        n = int(dur * au.SR)
        tt = np.arange(n) / au.SR
        x = rng.normal(0, 1, n) * np.exp(-tt / 0.0035) + 0.8 * np.sin(TAU * f * tt) * np.exp(-tt / 0.008)
        return x / np.abs(x).max()

    @staticmethod
    def wash(rng, dur, lo, hi):
        n = int(dur * au.SR)
        tt = np.arange(n) / au.SR
        x = au.noise(rng, dur, lo, hi)[:n]
        x = x * np.sin(np.pi * np.clip(tt / dur, 0, 1)) ** 1.6
        return x / max(1e-9, np.abs(x).max())

    def audio(self):
        rng = np.random.default_rng(self.seed + 21)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=43, gain=0.17)
        for i in range(1, len(self.st)):
            te, h, c = self.ev_t[i], self.hand[i], self.col[i]
            pan = clamp(XCOL[c] * 1.3, -0.7, 0.7)
            k = self.progress(te)
            sz = clamp(math.log10(h + 1) / 3.4)
            au.place(fx, au.tick(2300 + 500 * k, 0.05), max(0, te - 0.06), 0.10 + 0.05 * k, pan)      # tongs close
            for _ in range(int(3 + 26 * sz)):                                       # dry strands rattling out
                au.place(fx, self.snap(rng, rng.uniform(2200, 5200), 0.03), te + rng.uniform(0, 0.20), 0.05 + 0.05 * sz, pan)
            au.place(fx, self.wash(rng, 0.24, 2500, 9000), te, 0.04 + 0.08 * sz, pan)
            au.place(fx, self.wash(rng, 0.75, 220, 900), te + 0.08, 0.05 + 0.02 * k, -pan)            # slosh
            au.place(fx, au.boom(rng, 0.16, 720.0, 330.0), te, 0.42 + 0.13 * k, pan)                    # plate knock
            au.place(fx, au.marimba(au.hz(self.ROOT + 36 - int(12 * k)), 0.35), te, 0.20 + 0.10 * k, 0.1)
        for te, c, m in self.bits_at():
            for _ in range(m):
                au.place(fx, self.snap(rng, rng.uniform(1300, 3000), 0.06), te + rng.uniform(0, 0.22),
                         rng.uniform(0.22, 0.42), rng.uniform(-0.6, 0.6))
        T = T_REVEAL
        for _ in range(150):
            au.place(fx, self.snap(rng, rng.uniform(900, 4200), 0.06), T + abs(rng.normal(0, 0.12)), rng.uniform(0.08, 0.30),
                     rng.uniform(-0.8, 0.8))
        au.place(fx, au.boom(rng, 0.9, 120.0, 45.0), T + 0.19, 0.42)
        au.place(fx, self.wash(rng, 0.9, 350, 3500), T + 0.12, 0.45, 0.0)
        for j in range(10):
            au.place(fx, au.glide(rng.uniform(500, 900), rng.uniform(1100, 1900), 0.07), T + 0.45 + 0.07 * j, 0.06,
                     rng.uniform(-0.6, 0.6))
        for j, off in enumerate((0, 4, 7, 12)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 1.2), T + 0.24 + 0.05 * j, 0.10, 0.2 * (j - 1.5))
        mix_ = au.reverb(fx, rng, decay=0.7, wet=0.10) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (2.2 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "I Kept Pulling Spaghetti Out From Under a Fish Tank \U0001F41F"
        st = self.stats
        desc = (
            "Comment your number before the tank drops \U0001F447\n"
            f"A fish tank with {M_WATER:.0f} kg of water, {M_GLASS:.0f} kg of glass and a {M_PLATE:.0f} kg steel plate under it, "
            f"{MASS:.0f} kg ({MASS * 2.20462:.0f} lb) in all, stands on {START:,} loose strands of dry spaghetti. Tongs pull "
            "out handfuls, then a few at a time, then single strands. The counter shows the strands still standing.\n"
            "Why it falls so suddenly: a thin upright strand does not get crushed, it bows. A 25 cm (10 in) strand, 1.8 mm "
            f"thick, holds about {PCR / G * 1000:.0f} g (1.1 oz) before it bends away. With fewer strands each one carries "
            "more, bows more, and the most crooked ones snap first.\n"
            "The model: stiffness 3.8 GPa, every strand starts slightly crooked (2 mm is typical) and snaps at about 35 MPa "
            "of bending stress. All three are my assumptions for ordinary pasta, a different brand would change the number. The "
            "tongs do not pull evenly, so the tank tilts and falls sooner than it would on eight equal clumps. After "
            "each pull the balance of the whole tank is solved again, and the video ends at the first strand that leaves no "
            "balance.\n"
            "Made by Predixel: I put the fish in because a plain weight gave me nobody to worry about. The rocking and "
            "sloshing at each pull and the splash are for show. The fish are fine. Drawn and scored in code, with no footage, samples or stock "
            "media.\n"
            "#physics #spaghetti #simulation")
        pinned = "What did you guess when it still had 40,000 strands? \U0001F35D"
        assert len(" ".join(self.QUESTION).split()) <= 8
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(self.answer) not in txt.replace(",", "")
        return dict(
            title=title, description=desc,
            tags=["spaghetti", "fish tank", "aquarium", "buckling", "physics", "physics simulation", "how strong is spaghetti",
                  "engineering", "prediction", "simulation", "made with code"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a fish tank on spaghetti, nothing realistic that "
                                              "could be mistaken for a real person, place or event.",
            answer=self.answer, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=st,
            assumptions=[
                f"load {MASS:.1f} kg: water 1.15 x 0.45 x 0.58 m, glass 60 kg, steel plate 10 kg",
                "strand 250 mm x 1.8 mm (sd 0.04 mm), E 3.8 GPa (assumed), ends free to tilt",
                f"Euler load {PCR:.3f} N ({PCR / G * 1000:.1f} g) for a straight strand",
                "starting bow lognormal, median 2 mm, spread 0.5, snap at 35 MPa bending stress (sd 4 MPa), both assumed",
                "loose strands, no glue, no friction between strands, rigid plate that can sink and tilt, water shifts to the low "
                "side",
                "force and moment balance solved after every pull, snapped strands stay snapped, largest stable total pull by "
                "bisection",
                "eight clumps shown three rows deep, a sample of the strands is drawn, clump width follows the real count",
                "rocking, sloshing, splash, flying pieces, camera moves are for show",
            ],
        )
