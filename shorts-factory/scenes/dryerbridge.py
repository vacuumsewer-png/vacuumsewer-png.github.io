"""DRYER BRIDGE (SCALE family, thermal expansion): how many hair dryers stretch a steel bridge shut?

Side view of the end of a 60 m all-steel box girder road span on a frozen winter morning. Between the girder end and
the abutment there is a 2 cm expansion joint gap (shown with a ruler, drawn magnified). Rows of 1,800 W hair dryers on
a scaffold blow on the steel for a fixed 1 hour. Each batch of dryers makes the girder creak and lurch toward the joint,
frost melts off in patches and bolts ping, but it cools back. Only at the answer does the girder grow enough to close
the gap with a clank (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * linear thermal expansion dL = alpha L dT, steel alpha = 12e-6 per K, span L = 60 m, gap 2 cm
    -> dT = 0.02 / (12e-6 x 60) = 27.8 K;
  * heat into the steel Q = m c dT, m = 180,000 kg (180 t of steel, orthotropic steel deck), c = 490 J/(kg K)
    -> Q = 2.45 GJ;
  * one dryer for 1 hour delivers 1,800 W x 50% (share of the heat that ends up in the steel) x 3,600 s = 3.24 MJ;
  * dryers = ceil(Q / 3.24 MJ) = ceil(756.2) = 757 -> ANSWER = 757.
Stated simplifications: once heat is in the steel none leaks back to the air, the whole span warms evenly, the girder end slides freely on its
bearing. The lurches before the end are for show and always cool back, the gap closes only at the answer. Dryers on
screen are thinned (1:1 up to 8, then log-scaled), the counter shows every dryer. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

ALPHA = 12e-6                    # steel, per K
SPAN = 60.0                      # m
GAP = 0.02                       # m
M_STEEL = 180000.0               # kg
C_STEEL = 490.0                  # J/(kg K)
P_DRYER, EFF, HOURS = 1800.0, 0.50, 1.0
DT_NEED = GAP / (ALPHA * SPAN)
Q_NEED = M_STEEL * C_STEEL * DT_NEED
E_DRYER = P_DRYER * EFF * 3600.0 * HOURS
EXACT = Q_NEED / E_DRYER
ANSWER = int(math.ceil(EXACT))
assert ANSWER == 757 and abs(DT_NEED - 27.78) < 0.01

T_REVEAL = 23.0
T_TOTAL = 24.03

HX = 500.0                       # text center
DECK = 862.0                     # road surface y
GT, GB = 888.0, 1300.0           # girder web top / bottom
XE0 = 742.0                      # girder end x at rest
GAP_PX = 74.0                    # the 2 cm gap, drawn magnified
XA = XE0 + GAP_PX                # abutment face
ONE_TO_ONE = 8
LURCHES = (1.2, 3.3, 5.2, 7.0, 8.7, 10.3, 11.8, 13.2, 14.5, 15.7, 16.8, 17.8, 18.7, 19.5, 20.3, 21.0, 21.6, 22.2)
PINGS = (6.1, 9.6, 12.4, 14.9, 17.3, 19.9, 21.9)
STEEL = (hex_rgb("#C8D6E6"), hex_rgb("#7F97B3"), hex_rgb("#3E5370"))
HOTC = (hex_rgb("#FFE3A0"), hex_rgb("#FF8A3D"), hex_rgb("#B8381C"))
CONC = (hex_rgb("#D9D6CF"), hex_rgb("#A9A59C"), hex_rgb("#6F6B64"))
BODIES = ((hex_rgb("#FF6F7D"), hex_rgb("#FFC2C8"), hex_rgb("#A8323F")),    # coral
          (hex_rgb("#2EC4B6"), hex_rgb("#A8F0E8"), hex_rgb("#147A71")),    # teal
          (hex_rgb("#B48CF2"), hex_rgb("#E6D8FF"), hex_rgb("#6A44A8")),    # lilac
          (hex_rgb("#F4F1EA"), hex_rgb("#FFFFFF"), hex_rgb("#A9A398")),    # white
          (hex_rgb("#32343C"), hex_rgb("#7A7E8C"), hex_rgb("#15161B")))    # black


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (m - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgb(o, *c)
    return g


def rad(x, y, r, stops, fx=0.0, fy=0.0):
    g = cairo.RadialGradient(x + fx, y + fy, 0, x, y, r)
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


def rect(ctx, x0, y0, x1, y1):
    ctx.rectangle(x0, y0, x1 - x0, y1 - y0)


def rrect(ctx, x0, y0, x1, y1, r):
    ctx.new_sub_path()
    ctx.arc(x1 - r, y0 + r, r, -math.pi / 2, 0)
    ctx.arc(x1 - r, y1 - r, r, 0, math.pi / 2)
    ctx.arc(x0 + r, y1 - r, r, math.pi / 2, math.pi)
    ctx.arc(x0 + r, y0 + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def surge_shape(u):
    """0 -> 1 quick lurch toward the joint, hold with a shiver, then slow cool back to 0."""
    if u <= 0 or u >= 1.6:
        return 0.0
    if u < 0.20:
        return ease_out(u / 0.20, 2)
    if u < 0.50:
        return 1.0 - 0.06 * math.sin((u - 0.20) * 60.0) ** 2
    return 1.0 - ease_in_out((u - 0.50) / 1.10)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY HAIR DRYERS CLOSE THE GAP?",)
    UNIT = ("1,800 W DRYER FOR 1 HOUR", "1,800 W DRYERS FOR 1 HOUR")
    WHY = ("10 M OF STEEL GROWS 1 MM PER 8°C",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 43
    EQ = ((50, -16.0), (120, -10.0), (250, -5.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.18)
        rng = np.random.default_rng(57)
        # dryer slots: 4 rows on the scaffold, back row smallest; front of each row filled first (near the joint)
        slots = []
        rows = ((1336.0, 0.62, 12), (1382.0, 0.74, 11), (1432.0, 0.87, 10), (1484.0, 1.0, 9))
        for r, (y, sc, cnt) in enumerate(rows):
            for j in range(cnt):
                x = 655.0 - j * (620.0 / (cnt - 1)) + (18 if r % 2 else 0) + rng.uniform(-6, 6)
                slots.append(dict(x=x, y=y, sc=sc, row=r, j=j, ph=TAU * rng.random(),
                                  body=int(rng.integers(0, 5)), tilt=rng.uniform(-0.10, 0.06)))
        # fill order: the first few big and close in the front rows, then spread out
        slots.sort(key=lambda o: o["j"] * 1.0 + (3 - o["row"]) * 0.55 + 0.4 * rng.random())
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.025 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        slots[0]["ta"] = -1.0                       # the first dryer is already running on frame 0
        self.slots = slots
        self.order = sorted(range(self.m), key=lambda i: (slots[i]["row"], -slots[i]["x"]))
        self.f = [0.22 + 0.68 * (i / (len(LURCHES) - 1)) ** 0.85 for i in range(len(LURCHES))]
        # frost patches on the web, each melts at its own time
        fr = np.random.default_rng(11)
        self.frost = []
        for i in range(22):
            self.frost.append(dict(x=fr.uniform(-40, 720), y=fr.uniform(GT + 30, GB - 30), r=fr.uniform(35, 75),
                                   tm=3.6 + 17.0 * (i / 21) ** 1.1 + fr.uniform(-0.6, 0.6), sd=int(fr.integers(0, 999))))
        self.icicles = [dict(x=30 + 48 * i + fr.uniform(-10, 10), l=fr.uniform(18, 46),
                             tm=4.5 + 15.0 * fr.random()) for i in range(15)]
        reac = []
        for t0 in LURCHES:
            if 5.0 <= t0 <= 15.0:
                ts = np.linspace(t0, t0 + 1.4, 90)
                xs = [self.end_x(t) for t in ts]
                reac.append(round(max(xs) - min(xs), 1))
        self.reactions = reac
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            span_m=SPAN, gap_m=GAP, alpha_per_K=ALPHA, steel_kg=M_STEEL, c_J_per_kgK=C_STEEL,
            dT_needed_K=round(DT_NEED, 3), Q_needed_J=round(Q_NEED), dryer_W=P_DRYER, heat_share=EFF, hours=HOURS,
            J_per_dryer_hour=round(E_DRYER), exact_dryers=round(EXACT, 2),
            gap_closed_before_reveal_pct=round(100 * pre[-1] / EXACT, 1), dryers_drawn_max=self.m,
            surges_s=list(LURCHES), surge_fraction=[round(v, 2) for v in self.f], bolt_pings_s=list(PINGS),
            frost_melt_s=sorted(round(p["tm"], 1) for p in self.frost), girder_reaction_px_5_to_15s=reac,
            note="answer = ceil(m c (gap / (alpha L)) / (P eff 3600)); dryers thinned on screen, counter exact")

    # ------------------------------------------------------------ motion
    def honest(self, t):
        """Share of the gap that the dryers so far would really close in their hour."""
        return min(1.0, self.count_f(t) / EXACT)

    def surge(self, t):
        """(surge value 0..1, surge index, time since its cool-back started or -1)"""
        if t >= self.T_REV:
            return 0.0, len(LURCHES) - 1, -1.0
        v, idx, cool = 0.0, -1, -1.0
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                sp = max(1.0, 1.6 / max(0.45, nxt - t0))
                u = (t - t0) * sp
                v = surge_shape(u)
                idx = i
                cool = (u - 0.5) / sp if u > 0.5 else -1.0
        return v, idx, cool

    def closure(self, t):
        d = t - self.T_REV
        h = self.honest(min(t, self.T_REV - 1e-3))
        if d < 0:
            v, idx, _ = self.surge(t)
            f = self.f[idx] if idx >= 0 else 0.0
            return min(0.93, h + (1.0 - h) * f * v)
        return 1.0

    def end_x(self, t):
        d = t - self.T_REV
        c = self.closure(t)
        if 0 <= d < 0.12:                           # last lunge into the abutment
            c0 = self.closure(self.T_REV - 1e-3)
            c = lerp(c0, 1.0, ease_in(d / 0.12, 2))
        bounce = 0.0
        if d >= 0.12:
            bounce = -3.0 * math.exp(-(d - 0.12) / 0.12) * abs(math.sin((d - 0.12) * 40.0))
        return XE0 + c * GAP_PX + bounce

    def heat(self, t):
        """0..1 glow on the steel: rises with the count, flares with each surge."""
        k = self.progress(t)
        v, idx, _ = self.surge(t)
        base = 0.85 * ease_in(k, 2) + 0.05
        if t >= self.T_REV:
            return 1.0
        return clamp(base + 0.35 * v * (0.4 + 0.6 * k))

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        v, idx, cool = self.surge(t)
        zoom = (1.0 + 0.09 * (1.0 - ease_out(clamp(t / 5.0), 2)) + 0.08 * k ** 2
                + 0.05 * (1 - ease_out(clamp(t / 0.6), 2)))
        shake = 1.0 * k * k + 5.0 * v * (0.3 + 0.7 * k) + (14.0 * math.exp(-d / 0.22) if d > 0 else 0.0)
        for tp in PINGS:
            if 0 <= t - tp < 0.3:
                shake += 4.0 * math.exp(-(t - tp) / 0.08)
        cx = 470.0 + 110.0 * ease_in_out(k)
        cy = 1100.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_sky(ctx, t, k)
        self.draw_land(ctx, t, k)
        self.draw_abutment(ctx, t, k)
        self.draw_girder(ctx, t, k, res["font"], d)
        self.draw_ruler(ctx, t, res["font"], d)
        self.draw_steam(ctx, t, k)
        self.draw_scaffold(ctx, t, k)
        self.draw_dryers(ctx, t, k, d)
        if d >= 0:
            self.draw_impact(ctx, t, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, XA, 1000, 950, (1.0, 0.92, 0.75), 0.40 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        w = ease_out(k, 1.5) ** 1.4
        ctx.set_source(lin(0, 0, 0, 1650, ((0, mix(hex_rgb("#1B2F63"), hex_rgb("#3A1F5C"), w)),
                                           (0.55, mix(hex_rgb("#6F9FD8"), hex_rgb("#E36A5A"), w)),
                                           (1, mix(hex_rgb("#DCEBFA"), hex_rgb("#FFC07A"), w)))))
        ctx.rectangle(-200, -200, W + 400, H + 400)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, 760 - 120 * w, 560, mix((0.8, 0.9, 1.0), (1.0, 0.55, 0.25), w), 0.20 + 0.25 * w)
        ctx.restore()
        # snowy mountains
        for layer, (base, amp, col) in enumerate(((1080, 330, hex_rgb("#8EA6C8")), (1180, 230, hex_rgb("#5D7499")))):
            ctx.move_to(-200, base + 200)
            for i in range(0, 15):
                x = -200 + i * 110
                hgt = amp * (0.45 + 0.55 * ((i * 0.618034 + 0.37 * layer) % 1.0))
                ctx.line_to(x + 55, base - hgt)
                ctx.line_to(x + 110, base - hgt * 0.55)
            ctx.line_to(W + 200, base + 200)
            ctx.close_path()
            ctx.set_source_rgb(*mix(col, mix(hex_rgb("#6A3E6E"), hex_rgb("#4A2850"), layer), 0.7 * w))
            ctx.fill()
            if layer == 0:                                              # snow caps
                for i in range(0, 15):
                    x = -200 + i * 110
                    hgt = amp * (0.45 + 0.55 * ((i * 0.618034) % 1.0))
                    ctx.move_to(x + 55, base - hgt)
                    ctx.line_to(x + 30, base - hgt + 50)
                    ctx.line_to(x + 55, base - hgt + 36)
                    ctx.line_to(x + 80, base - hgt + 48)
                    ctx.close_path()
                ctx.set_source_rgba(1, 1, 1, 0.75 - 0.35 * w)
                ctx.fill()
        # falling snow flakes, thinning as it warms
        for j in range(46):
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            y = (h2 * 1700 + t * (60 + 50 * h1)) % 1700
            x = h1 * 1200 - 60 + 18 * math.sin(t * 1.3 + j)
            ell(ctx, x, y, 3 + 3 * h1, 3 + 3 * h1)
            ctx.set_source_rgba(1, 1, 1, (0.55 + 0.3 * h2) * (1 - 0.85 * w))
            ctx.fill()

    def draw_land(self, ctx, t, k):
        # frozen river under the bridge and a snowy bank
        ctx.set_source(lin(0, 1560, 0, H, ((0, mix(hex_rgb("#BFD9EE"), hex_rgb("#E9B79A"), k)),
                                           (1, mix(hex_rgb("#6E8FB0"), hex_rgb("#8A5A5A"), k)))))
        rect(ctx, -200, 1560, W + 200, H + 200)
        ctx.fill()
        for j in range(14):
            h1 = (j * 0.618034) % 1.0
            ctx.move_to(-100 + 1300 * h1, 1600 + 300 * ((j * 0.754877) % 1.0))
            ctx.rel_line_to(60 + 80 * h1, 10)
            ctx.set_source_rgba(1, 1, 1, 0.35)
            ctx.set_line_width(3)
            ctx.stroke()
        # pier under the girder
        px0, px1 = 90.0, 210.0
        rect(ctx, px0, GB + 10, px1, 1640)
        ctx.set_source(lin(px0, 0, px1, 0, ((0, CONC[1]), (0.35, CONC[0]), (1, CONC[2]))))
        ctx.fill_preserve()
        ink(ctx, 4)
        rect(ctx, px0 - 24, GB + 2, px1 + 24, GB + 30)
        ctx.set_source(lin(0, GB, 0, GB + 30, ((0, CONC[0]), (1, CONC[2]))))
        ctx.fill_preserve()
        ink(ctx, 4)

    def draw_abutment(self, ctx, t, k):
        # back wall (joint face at XA) and the bearing seat under the girder end
        ctx.move_to(XA, DECK - 30)
        ctx.line_to(W + 200, DECK - 30)
        ctx.line_to(W + 200, 1700)
        ctx.line_to(610, 1700)
        ctx.line_to(610, GB + 22)
        ctx.line_to(XA, GB + 22)
        ctx.close_path()
        ctx.set_source(lin(XA, 0, W, 0, ((0, CONC[0]), (0.25, CONC[1]), (1, CONC[2]))))
        ctx.fill_preserve()
        ink(ctx, 5)
        rect(ctx, 610, GB + 22, XA, GB + 40)
        ctx.set_source_rgba(1, 1, 1, 0.25)
        ctx.fill()
        for j in range(7):                                             # form-work lines
            y = DECK + 40 + j * 110
            ctx.move_to(XA + 8, y)
            ctx.line_to(W + 100, y)
        ctx.set_source_rgba(0, 0, 0, 0.12)
        ctx.set_line_width(3)
        ctx.stroke()
        # road surface on the abutment side, with snow
        rect(ctx, XA, DECK - 30, W + 200, DECK)
        ctx.set_source(lin(0, DECK - 30, 0, DECK, ((0, hex_rgb("#4A4E5A")), (1, hex_rgb("#2A2D35")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        ell(ctx, XA + 160, DECK - 33, 150, 9)
        ctx.set_source_rgba(1, 1, 1, 0.8 * (1 - ramp(t, 9.0, 16.0)))
        ctx.fill()
        # steel angle on the joint face
        rect(ctx, XA, DECK - 30, XA + 12, GT + 60)
        ctx.set_source(lin(XA, 0, XA + 12, 0, ((0, STEEL[0]), (1, STEEL[2]))))
        ctx.fill_preserve()
        ink(ctx, 3)

    # ------------------------------------------------------------ girder
    def draw_girder(self, ctx, t, k, font, d):
        xe = self.end_x(t)
        dx = xe - XE0
        ht = self.heat(t)
        v, idx, cool = self.surge(t)
        bob = 2.0 * v * math.sin(t * 34.0)
        ctx.save()
        ctx.translate(dx, bob)
        x0 = -260.0
        # bearing under the end (top plate moves with the girder)
        rect(ctx, XE0 - 92, GB, XE0 - 22, GB + 22)
        ctx.set_source(lin(0, GB, 0, GB + 22, ((0, STEEL[0]), (1, STEEL[2]))))
        ctx.fill_preserve()
        ink(ctx, 3)
        # top deck plate + road + parapet
        rect(ctx, x0, DECK - 30, XE0, GT)
        ctx.set_source(lin(0, DECK - 30, 0, GT, ((0, hex_rgb("#4A4E5A")), (0.55, hex_rgb("#2A2D35")),
                                                 (0.56, STEEL[1]), (1, STEEL[2]))))
        ctx.fill_preserve()
        ink(ctx, 4)
        ell(ctx, 330, DECK - 33, 360, 10)
        ctx.set_source_rgba(1, 1, 1, 0.85 * (1 - ramp(t, 6.0, 15.0)))
        ctx.fill()
        for j in range(12):                                            # railing posts
            x = x0 + 20 + j * 82
            rect(ctx, x, DECK - 98, x + 9, DECK - 30)
        rect(ctx, x0, DECK - 104, XE0 - 4, DECK - 92)
        rect(ctx, x0, DECK - 70, XE0 - 4, DECK - 62)
        ctx.set_source(lin(0, DECK - 104, 0, DECK - 30, ((0, STEEL[0]), (1, STEEL[2]))))
        ctx.fill_preserve()
        ink(ctx, 2.5)
        # web face with gradient, heat overlay
        rect(ctx, x0, GT, XE0, GB)
        ctx.set_source(lin(0, GT, 0, GB, ((0, STEEL[0]), (0.18, STEEL[1]), (0.8, STEEL[1]), (1, STEEL[2]))))
        ctx.fill()
        if ht > 0.02:
            rect(ctx, x0, GT, XE0, GB)
            g = cairo.LinearGradient(0, GB, 0, GT)
            g.add_color_stop_rgba(0, *HOTC[1], 0.75 * ht)
            g.add_color_stop_rgba(0.6, *HOTC[2], 0.45 * ht)
            g.add_color_stop_rgba(1, *HOTC[2], 0.15 * ht)
            ctx.set_source(g)
            ctx.fill()
        # stiffeners and flanges
        for j in range(12):
            x = x0 + 40 + j * 84
            if x > XE0 - 20:
                break
            rect(ctx, x, GT + 6, x + 12, GB - 6)
            ctx.set_source(lin(x, 0, x + 12, 0, ((0, mix(STEEL[0], HOTC[0], 0.6 * ht)),
                                                 (1, mix(STEEL[2], HOTC[2], 0.6 * ht)))))
            ctx.fill()
        for y0, y1 in ((GT, GT + 18), (GB - 22, GB)):
            rect(ctx, x0, y0, XE0, y1)
            ctx.set_source(lin(0, y0, 0, y1, ((0, mix(STEEL[0], HOTC[0], 0.7 * ht)),
                                              (1, mix(STEEL[2], HOTC[2], 0.7 * ht)))))
            ctx.fill_preserve()
            ink(ctx, 3)
        rect(ctx, x0, GT, XE0, GB)
        ink(ctx, 5)
        # end diaphragm plate
        rect(ctx, XE0 - 20, GT, XE0, GB)
        ctx.set_source(lin(XE0 - 20, 0, XE0, 0, ((0, mix(STEEL[1], HOTC[1], 0.6 * ht)),
                                                 (1, mix(STEEL[2], HOTC[2], 0.6 * ht)))))
        ctx.fill_preserve()
        ink(ctx, 3)
        # bolted splice plate with bolts
        sx0, sx1 = 400.0, 520.0
        rect(ctx, sx0, GT + 40, sx1, GB - 40)
        ctx.set_source(lin(sx0, 0, sx1, 0, ((0, mix(STEEL[0], HOTC[0], 0.5 * ht)),
                                            (1, mix(STEEL[2], HOTC[2], 0.5 * ht)))))
        ctx.fill_preserve()
        ink(ctx, 3)
        self.bolts = []
        for r_ in range(9):
            for c_ in range(3):
                bx, by = sx0 + 22 + c_ * 38, GT + 70 + r_ * 38
                ell(ctx, bx, by, 8, 8)
                ctx.set_source(rad(bx, by, 9, ((0, (1, 1, 1)), (0.5, STEEL[1]), (1, STEEL[2])), -3, -3))
                ctx.fill_preserve()
                ink(ctx, 1.5)
        for i, tp in enumerate(PINGS):                                 # bolt pings: spark and ring on one bolt
            a = t - tp
            if 0 <= a < 0.5:
                r_, c_ = (i * 4 + 1) % 9, (i * 2) % 3
                bx, by = sx0 + 22 + c_ * 38, GT + 70 + r_ * 38
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, bx, by, 70, (1.0, 0.9, 0.6), 0.9 * (1 - a / 0.5))
                ctx.restore()
                ctx.new_sub_path()
                ctx.arc(bx, by, 12 + 90 * a, 0, TAU)
                ctx.set_source_rgba(1, 1, 0.85, 0.8 * (1 - a / 0.5))
                ctx.set_line_width(4)
                ctx.stroke()
                for s in range(6):
                    an = s * TAU / 6 + i
                    ctx.move_to(bx + (14 + 60 * a) * math.cos(an), by + (14 + 60 * a) * math.sin(an))
                    ctx.rel_line_to(14 * math.cos(an), 14 * math.sin(an))
                ctx.set_source_rgba(1, 0.95, 0.6, 1 - a / 0.5)
                ctx.set_line_width(3)
                ctx.stroke()
        # frost patches melt one by one
        for p in self.frost:
            a = 1.0 - ramp(t, p["tm"], p["tm"] + 1.0)
            if a <= 0.01:
                continue
            r = p["r"] * (0.6 + 0.4 * a)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_OVER)
            g = cairo.RadialGradient(p["x"], p["y"], 0, p["x"], p["y"], r)
            g.add_color_stop_rgba(0, 0.95, 0.98, 1.0, 0.42 * a)
            g.add_color_stop_rgba(0.6, 0.88, 0.95, 1.0, 0.25 * a)
            g.add_color_stop_rgba(1, 0.85, 0.93, 1.0, 0.0)
            ctx.set_source(g)
            ell(ctx, p["x"], p["y"], r, r * 0.7)
            ctx.fill()
            rs = np.random.default_rng(p["sd"])
            for _ in range(14):
                fx, fy = p["x"] + rs.uniform(-0.75, 0.75) * r, p["y"] + rs.uniform(-0.5, 0.5) * r
                sz = rs.uniform(4, 11)
                for q in range(3):
                    an = q * math.pi / 3
                    ctx.move_to(fx - sz * math.cos(an), fy - sz * math.sin(an))
                    ctx.line_to(fx + sz * math.cos(an), fy + sz * math.sin(an))
            ctx.set_source_rgba(1, 1, 1, 0.9 * a)
            ctx.set_line_width(2)
            ctx.stroke()
            ctx.restore()
            if t > p["tm"]:                                            # drips while melting
                for q in range(3):
                    u = (t - p["tm"] - 0.25 * q) / 0.9
                    if 0 <= u < 1:
                        ell(ctx, p["x"] + (q - 1) * 18, p["y"] + 20 + 260 * u * u, 4, 7)
                        ctx.set_source_rgba(0.75, 0.9, 1.0, 0.8 * (1 - u))
                        ctx.fill()
        # icicles on the bottom flange
        for ic in self.icicles:
            a = 1.0 - ramp(t, ic["tm"], ic["tm"] + 1.5)
            if a <= 0.01:
                continue
            l = ic["l"] * a
            ctx.move_to(ic["x"] - 7, GB)
            ctx.line_to(ic["x"] + 7, GB)
            ctx.line_to(ic["x"], GB + l)
            ctx.close_path()
            ctx.set_source_rgba(0.88, 0.96, 1.0, 0.9)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.4, 0.6, 0.8, 0.8)
            ctx.set_line_width(1.5)
            ctx.stroke()
        # span plate
        rrect(ctx, 110, 1040, 380, 1112, 10)
        ctx.set_source(lin(0, 1040, 0, 1112, ((0, hex_rgb("#F5F1E6")), (1, hex_rgb("#C9C2B0")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        font.draw(ctx, "60 M STEEL SPAN", 245, 1074, 38, INK, anchor="c")
        font.draw(ctx, "180 T", 245, 1105, 26, hex_rgb("#5A5446"), anchor="c")
        # surge glow at the end plate as the steel heats
        if v > 0.02:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, XE0 - 40, (GT + GB) / 2, 260, (1.0, 0.55, 0.2), 0.25 * v * (0.4 + 0.6 * k))
            ctx.restore()
        ctx.restore()

    def draw_ruler(self, ctx, t, font, d):
        """A yellow steel ruler over the joint: shows the 2 cm gap (magnified) and the girder end creeping in."""
        xe = self.end_x(t)
        y = DECK - 140
        a = 1.0
        rx0, rx1 = XE0 - 46, XA + 46
        rect(ctx, rx0, y, rx1, y + 30)
        ctx.set_source(lin(0, y, 0, y + 30, ((0, hex_rgb("#FFE36B")), (1, hex_rgb("#D9A912")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        for i in range(0, 21):
            x = XE0 + GAP_PX * i / 20
            ctx.move_to(x, y)
            ctx.line_to(x, y + (16 if i % 10 == 0 else (11 if i % 5 == 0 else 7)))
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2)
        ctx.stroke()
        for x in (XE0, XA):                                            # leader lines down to the deck
            ctx.move_to(x, y + 30)
            ctx.line_to(x, DECK - 34)
        ctx.set_dash([6, 6])
        ctx.set_source_rgba(1, 1, 1, 0.7)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.set_dash([])
        ctx.move_to(xe, y + 32)                                       # red pointer on the girder end
        ctx.line_to(xe - 10, y + 52)
        ctx.line_to(xe + 10, y + 52)
        ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#FF3B30"))
        ctx.fill_preserve()
        ink(ctx, 2.5)
        font.draw(ctx, "GAP CLOSED" if d >= 0.12 else "2 CM GAP", (XE0 + XA) / 2, y - 22, 44, GOLD if d >= 0.12 else CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=9)

    def draw_steam(self, ctx, t, k):
        """Wisps of steam off the deck and heat shimmer above the dryers, moving from frame 0."""
        for j in range(16):
            h1 = (j * 0.618034) % 1.0
            u = (t * (0.35 + 0.2 * h1) + h1) % 1.0
            x = -40 + 820 * ((j * 0.381966) % 1.0) + 30 * math.sin(t * 1.7 + j) + 30 * u
            y = DECK - 40 - 260 * u
            a = 0.30 * math.sin(math.pi * u) * (0.6 + 0.8 * k)
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(1.0, 0.6)
            g = cairo.RadialGradient(0, 0, 0, 0, 0, 40 + 70 * u)
            g.add_color_stop_rgba(0, 1, 1, 1, a)
            g.add_color_stop_rgba(1, 1, 1, 1, 0)
            ctx.set_source(g)
            ctx.arc(0, 0, 40 + 70 * u, 0, TAU)
            ctx.fill()
            ctx.restore()

    def draw_scaffold(self, ctx, t, k):
        for y in (1342.0, 1388.0, 1438.0, 1490.0):
            rect(ctx, -60, y, 730, y + 9)
            ctx.set_source(lin(0, y, 0, y + 9, ((0, hex_rgb("#C9CED8")), (1, hex_rgb("#6C7382")))))
            ctx.fill_preserve()
            ink(ctx, 2)
        for x in range(-40, 740, 110):
            ctx.move_to(x, 1320)
            ctx.line_to(x, 1540)
        ctx.set_source_rgb(*hex_rgb("#5A6070"))
        ctx.set_line_width(6)
        ctx.stroke()

    # ------------------------------------------------------------ dryers
    def draw_dryer(self, ctx, x, y, s, sl, t, on, heat):
        body, light, dark = BODIES[sl["body"]]
        ang = -1.2 + sl["tilt"] + 0.03 * math.sin(t * 9 + sl["ph"]) * on
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(s, s)
        ell(ctx, 0.0, 0.0, 0.42, 0.06)                                 # shadow on the plank
        ctx.set_source_rgba(0, 0, 0, 0.28)
        ctx.fill()
        ctx.move_to(-0.08, 0.0)                                       # clamp stand
        ctx.line_to(0.0, -0.32)
        ctx.line_to(0.08, 0.0)
        ctx.set_source_rgb(*hex_rgb("#3A3D46"))
        ctx.set_line_width(0.05)
        ctx.stroke()
        ctx.translate(0.0, -0.36)
        ctx.rotate(ang)
        lw = 0.035
        # handle
        ctx.save()
        ctx.translate(0.10, 0.0)
        ctx.rotate(1.80)
        rrect(ctx, 0.0, -0.085, 0.52, 0.085, 0.075)
        ctx.restore()
        ctx.set_source(lin(-0.1, 0, 0.2, 0, ((0, light), (0.5, body), (1, dark))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # barrel
        rrect(ctx, -0.30, -0.17, 0.62, 0.17, 0.15)
        ctx.set_source(lin(0, -0.17, 0, 0.17, ((0, light), (0.35, body), (1, dark))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-0.18, -0.10)
        ctx.line_to(0.50, -0.10)
        ctx.set_source_rgba(1, 1, 1, 0.45)
        ctx.set_line_width(0.035)
        ctx.stroke()
        # nozzle
        ctx.move_to(0.60, -0.13)
        ctx.line_to(0.86, -0.09)
        ctx.line_to(0.86, 0.09)
        ctx.line_to(0.60, 0.13)
        ctx.close_path()
        ctx.set_source(lin(0, -0.13, 0, 0.13, ((0, hex_rgb("#9AA0AC")), (1, hex_rgb("#3B3F48")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        if on:
            ell(ctx, 0.86, 0.0, 0.03, 0.08)
            ctx.set_source_rgb(*mix((1.0, 0.6, 0.25), (1.0, 0.9, 0.5), heat))
            ctx.fill()
        # rear grill with spinning fan
        ell(ctx, -0.30, 0.0, 0.07, 0.17)
        ctx.set_source_rgb(*hex_rgb("#2A2C33"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        sp = t * 40 * on + sl["ph"]
        for q in range(3):
            a = sp + q * TAU / 3
            ctx.move_to(-0.30, 0.0)
            ctx.line_to(-0.30 + 0.05 * math.cos(a), 0.13 * math.sin(a))
        ctx.set_source_rgba(0.8, 0.8, 0.85, 0.8)
        ctx.set_line_width(0.025)
        ctx.stroke()
        ctx.restore()

    def draw_dryers(self, ctx, t, k, d):
        ht = self.heat(t)
        v, idx, _ = self.surge(t)
        # hot air streams first (behind the dryers), then the dryers
        streams = []
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            s = 140.0 * sl["sc"]
            ang = -1.2 + sl["tilt"]
            nx = sl["x"] + s * (0.86 * math.cos(ang))
            ny = sl["y"] - 0.36 * s + s * (0.86 * math.sin(ang))
            streams.append((nx, ny, ang, sl, age))
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        for nx, ny, ang, sl, age in streams:
            on = clamp(age / 0.2)
            reach = (ny - GB) / max(0.3, -math.sin(ang))
            for q in range(3):
                u = (t * 2.2 + q / 3 + sl["ph"]) % 1.0
                dist = reach * u
                px = nx + dist * math.cos(ang) + 10 * math.sin(t * 7 + q + sl["ph"])
                py = ny + dist * math.sin(ang)
                ell(ctx, px, py, 10 + 22 * u, 8 + 14 * u)
                col = mix((1.0, 0.55, 0.2), (1.0, 0.85, 0.5), ht)
                ctx.set_source_rgba(*col, on * (0.10 + 0.12 * ht + 0.08 * v) * (1 - u))
                ctx.fill()
        ctx.restore()
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            pop = ease_out_back(clamp(age / 0.25)) if 0 <= age < 0.25 else 1.0
            self.draw_dryer(ctx, sl["x"], sl["y"], 140.0 * sl["sc"] * pop, sl, t, 1.0, ht)

    def draw_impact(self, ctx, t, d):
        x, y = XA, (GT + GB) / 2
        a = math.exp(-d / 0.3)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, x, y, 420, (1.0, 0.85, 0.55), 0.8 * a)
        ctx.restore()
        for j in range(22):
            h = (j * 0.618034) % 1.0
            an = -math.pi / 2 + (h - 0.5) * 2.6
            u = clamp(d / (0.5 + 0.4 * h))
            r0 = 20 + 380 * ease_out(u, 2) * (0.5 + 0.5 * h)
            px = x + r0 * math.cos(an) * (1 if j % 2 else -1)
            py = y - 200 * h + r0 * math.sin(an) + 500 * u * u
            ctx.move_to(px, py)
            ctx.rel_line_to(-12 * math.cos(an), -12 * math.sin(an))
            ctx.set_source_rgba(1.0, 0.85, 0.4, 1 - u)
            ctx.set_line_width(4)
            ctx.stroke()

    # ------------------------------------------------------------ text
    QY = 262.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 80.0)
            font.draw(ctx, self.QUESTION[0], HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=13,
                      shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 820.0, 74.0)
            ctx.save()
            ctx.translate(HX, self.QY)
            ctx.scale(sc, sc)
            font.draw(ctx, self.WHY[0], 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.05 + 0.07 * k) * math.exp(-age / 0.07)
        col = mix(hex_rgb("#BFE3FF"), hex_rgb("#FF9A3D"), ease_in(k, 1.6))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX, 415)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 130, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 58, 40, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=1.5)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 21)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, gain=0.35)
        # the running dryer hiss and motor whine, growing with the count
        tt = np.arange(n) / sr
        k_t = np.clip(tt / T_REVEAL, 0, 1)
        env = (0.008 + 0.045 * k_t ** 1.4) * (tt < T_REVEAL) + 0.05 * np.exp(-np.maximum(0, tt - T_REVEAL) / 0.15) * (tt >= T_REVEAL)
        hiss = au.noise(rng, self.dur, 1500, 6000)[:n] * env
        whine = np.sin(TAU * np.cumsum(520 + 260 * k_t) / sr) * 0.35 * env
        fx[:n, 0] += hiss + whine * 0.8
        fx[:n, 1] += hiss * 0.9 + whine
        for i, te in enumerate(self.ev_t[:-1]):                       # click on + whoosh as each batch starts
            k = self.progress(te)
            au.place(fx, au.tick(2600 + 600 * rng.random(), 0.03), te, 0.30 + 0.15 * k, rng.uniform(-0.5, 0.3))
            wh = au.swept_noise(rng, 0.32, 700, 2800) * np.minimum(1, np.arange(int(0.32 * sr)) / (0.04 * sr))
            au.place(fx, wh, te + 0.01, 0.10 + 0.20 * k, rng.uniform(-0.4, 0.2))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.06 + 0.05 * k, 0.1)
        for i, t0 in enumerate(LURCHES):                              # creak forward, groan and ticks cooling back
            k = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.6 / max(0.45, nxt - t0))
            au.place(fx, au.glide(110 + 40 * k, 210 + 90 * k, 0.40, decay=0.25, harm=0.95), t0, 0.12 + 0.16 * k, 0.3)
            au.place(fx, au.glide(260 + 60 * k, 180, 0.25, decay=0.15, harm=0.9), t0 + 0.08, 0.05 + 0.08 * k, 0.4)
            tc = t0 + 0.55 / sp
            au.place(fx, au.boom(rng, 0.35, 190.0, 90.0), tc, 0.30 + 0.30 * k, 0.3)
            au.place(fx, au.glide(240, 150, 0.6 / sp, decay=0.3 / sp, harm=0.9), tc, 0.05 + 0.07 * k, 0.3)
            for q in range(3):
                au.place(fx, au.tick(1300 + 200 * q, 0.04), tc + (0.25 + 0.2 * q) / sp, 0.05 + 0.05 * k, 0.35)
        for tp in PINGS:                                               # bolt pings
            for f, g in ((2350, 0.14), (3710, 0.07), (5120, 0.04)):
                au.place(fx, au.bell(f, 0.9), tp, g, -0.2)
        for p in self.frost:                                           # melt drips
            if p["tm"] < T_REVEAL - 0.3:
                au.place(fx, au.pluck(au.hz(84 + (p["sd"] % 5)), 0.25), p["tm"] + 0.35, 0.035, rng.uniform(-0.6, 0.0))
        T = T_REVEAL                                                   # the clank
        au.place(fx, au.boom(rng, 1.2, 90.0, 40.0), T, 0.32)
        for f, g in ((330, 0.22), (517, 0.16), (871, 0.12), (1263, 0.10), (2210, 0.06)):
            au.place(fx, au.bell(f, 1.4), T, g, 0.4)
        burst = au.noise(rng, 0.15, 1200, 7000) * np.exp(-np.arange(int(0.15 * sr)) / sr / 0.03)
        au.place(fx, burst, T, 0.25, 0.4)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.0), T + 0.05 + 0.04 * j, 0.15, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.3), self.T_TOTAL - 0.50 + 0.10 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (1.6 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Hair Dryers to Close a Steel Bridge Gap? \U0001F309"
        assert len(title) <= 60
        desc = (
            "More or less than 500 hair dryers? Comment your number \U0001F447\n"
            "Steel grows when it warms up. A 60 m (197 ft) steel bridge span sits on a frozen morning with a 2 cm "
            "(0.8 in) expansion joint gap at one end, and rows of hair dryers blow on it for exactly 1 hour. How many "
            "dryers does it take to stretch the bridge until the gap closes? "
            "The physics: the length change is alpha x length x temperature rise, with alpha = 12 millionths per "
            "degree C for steel, so closing 2 cm on 60 m needs the whole span about 27.8 C (50 F) warmer. Heating the "
            "steel takes mass x 490 J per kg per degree C. Model: an all-steel box girder span of 180 t (397,000 lb) "
            "with a steel deck, 1,800 W hair dryers, and half of each dryer's heat ending up in the steel. "
            "Simplifications: once heat is in the steel, none leaks back to the cold air, the whole span warms evenly, and the girder end slides "
            "freely on its bearing. The gap on screen is drawn larger so you can see it. The lurches before the end "
            "are for show and always cool back. The scaffold shows a sample of the dryers, the counter has every one.\n"
            "Made by Predixel: I chose a frozen steel bridge because the idea that a bridge grows on a warm day "
            "surprised me, and hair dryers make it easy to picture. It is a coded simulation, drawn and synthesized "
            "from plain math, with no footage, samples or stock media.\n"
            "New How Many? every day. Tomorrow: another giant vs tiny question.\n"
            "#physics #bridge #simulation")
        pinned = "Guess the number of hair dryers \U0001F447 Closest guess gets a \u2705"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["hair dryer", "steel bridge", "thermal expansion", "expansion joint", "how many", "bridge",
                  "physics", "physics simulation", "prediction", "engineering", "made with code", "simulation"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a bridge and hair dryers, nothing "
                                              "realistic that could be mistaken for a real event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"steel thermal expansion alpha = 12e-6 per K, span 60 m, gap 2 cm: dT = {DT_NEED:.2f} K",
                f"180,000 kg of steel (all-steel box girder with steel deck), c = 490 J/(kg K): Q = {Q_NEED / 1e9:.3f} GJ",
                "hair dryer 1,800 W, 50% of its heat ends up in the steel, runs 1 hour: 3.24 MJ each",
                f"dryers = {Q_NEED:,.0f} J / {E_DRYER:,.0f} J = {EXACT:.1f}, rounded up",
                "once heat is in the steel none leaks back to the air, span warms evenly, girder end slides freely (stated simplifications)",
                "gap drawn magnified on screen, lurches before the end are for show and cool back",
                "why line: 12e-6 x 10 m x 8 K = 0.96 mm, about 1 mm",
            ],
        )
