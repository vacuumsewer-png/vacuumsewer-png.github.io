"""SNOWBALL HILL (SCALE family, a growing load on a slope): how many kids push a giant snowball to the top of the hill?

Side view of a long snowy slope. A giant snowball sits on it and kids pile in behind and push it uphill. Twist: the ball
picks up snow as it rolls, so every meter it gets bigger and heavier and the crowd must keep growing just to hold it.
Every surge rolls it up a little, it stalls and rocks, then slips back and the kids skid. The ball's place on the hill
is always the place where the current crowd can just push it. It reaches the crest (the reveal) only when the crowd is
big enough for the full grown ball.

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * force to keep a ball rolling up a slope at steady speed: F = M g (sin(theta) + Crr cos(theta));
  * slope theta = 6 deg, rolling resistance of a snowball on packed snow Crr = 0.03 (the usual figure for a tire on
    packed snow, a stated simplification);
  * packed snow density 400 kg/m3, the ball starts 2 m wide (r0 = 1.0 m);
  * accretion rule: every meter rolled the ball picks up a layer of snow 0.10 m deep across its own width (2 r), so
    dV/ds = 2 r delta. With V = 4/3 pi r^3 this gives r(s)^2 = r0^2 + delta s / pi;
  * the slope is 330 m long (it rises 34.5 m), so at the crest r = 3.39 m (6.8 m wide), M = 65,400 kg (144,100 lb);
  * each kid (30 kg, 66 lb) stands on the same slope in winter boots that grip packed snow at 0.3. The grip
    available along the slope is 0.3 m g cos(theta), and part of it goes to holding the kid on the hill (m g sin(theta)),
    so the net push of one kid is m g (0.3 cos(theta) - sin(theta)) = 57.0 N (12.8 lbf), about a fifth of its weight;
  * kids = M (sin(theta) + Crr cos(theta)) / (m (0.3 cos(theta) - sin(theta))) = 1,510.7 -> ANSWER = 1,511.
The kids on screen are thinned (log-scaled), the counter shows every kid. The surges and slips are for show, not part
of the math, and they always slide back to where the crowd can hold the ball. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G = 9.81
TH_DEG = 6.0
TH = math.radians(TH_DEG)
SIN, COS = math.sin(TH), math.cos(TH)
CRR = 0.03
RHO = 400.0
R0 = 1.0
DELTA = 0.10
L = 330.0
M_KID, MU = 30.0, 0.3
SLOPE_F = SIN + CRR * COS
KID_PUSH = M_KID * G * (MU * COS - SIN)          # net push of a kid who also holds itself on the slope
R_F = math.sqrt(R0 ** 2 + DELTA * L / math.pi)
M_F = RHO * 4.0 / 3.0 * math.pi * R_F ** 3
PUSH = M_F * G * SLOPE_F
EXACT = PUSH / KID_PUSH
ANSWER = int(math.ceil(EXACT))
N_START = RHO * 4.0 / 3.0 * math.pi * R0 ** 3 * G * SLOPE_F / KID_PUSH
M_F_LB = M_F * 2.20462
PUSH_LBF = PUSH / 4.44822
assert ANSWER == 1511 and round(M_F_LB, -3) == 144000

T_REVEAL = 23.0
T_TOTAL = 24.0
C0 = 30                          # kids already pushing on frame 0 (fewer than the 39 the 2 m ball needs: it is stuck)

BX, BY = 600.0, 1345.0           # ball contact point on screen
HX = 520.0                       # text center
KID_H = 1.30                     # kid height, m
HAND_H = 0.85
TREE_H = 9.0                     # pine trees, m (30 ft)
M_SLOTS = 60
LURCHES = (-0.05, 1.8, 3.7, 5.3, 6.8, 8.3, 9.7, 11.0, 12.2, 13.3, 14.3, 15.3, 16.2, 17.1, 17.9, 18.7, 19.4, 20.1,
           20.8, 21.5, 22.1)
JACKETS = ((hex_rgb("#FF5A4E"), hex_rgb("#FFB0A6"), hex_rgb("#9C1E1A")),
           (hex_rgb("#2F7BFF"), hex_rgb("#9CC4FF"), hex_rgb("#163F96")),
           (hex_rgb("#FFC928"), hex_rgb("#FFF0A8"), hex_rgb("#B0820A")),
           (hex_rgb("#33C27A"), hex_rgb("#A8F0C8"), hex_rgb("#167044")),
           (hex_rgb("#B55CFF"), hex_rgb("#E2C2FF"), hex_rgb("#62249E")),
           (hex_rgb("#FF8A2E"), hex_rgb("#FFD0A0"), hex_rgb("#A44A0E")))
HATS = (hex_rgb("#FFFFFF"), hex_rgb("#E8344A"), hex_rgb("#1D2F6F"), hex_rgb("#2FB5A8"))
SKIN = (hex_rgb("#F6C9A4"), hex_rgb("#D9A07A"), hex_rgb("#9C6A48"), hex_rgb("#6E4A33"))
PANTS = hex_rgb("#2B3550")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def r_of_n(n):
    """Largest ball (radius, m) a crowd of n kids can hold on the slope."""
    return (n * KID_PUSH / (RHO * 4.0 / 3.0 * math.pi * G * SLOPE_F)) ** (1.0 / 3.0)


def s_of_n(n):
    """How far up the hill (m) a crowd of n kids can keep the growing ball: r(s)^2 = r0^2 + delta s / pi."""
    return clamp(math.pi * (r_of_n(n) ** 2 - R0 ** 2) / DELTA, 0.0, L)


def r_of_s(s):
    return math.sqrt(R0 ** 2 + DELTA * max(0.0, s) / math.pi)


def kids_schedule(answer, t_rev, c0, dt0=0.5, dt1=0.17):
    ts = [0.0]
    t = 0.0
    while True:
        t += dt0 + (dt1 - dt0) * (t / t_rev)
        if t > t_rev - 0.6 * dt1:
            break
        ts.append(t)
    cs = [c0]
    for t in ts[1:]:
        cs.append(min(answer - 1, max(cs[-1] + 1, int(round(c0 * (answer / c0) ** (t / t_rev))))))
    ts.append(t_rev)
    cs.append(answer)
    return ts, cs


def drawn(c, m=M_SLOTS):
    return int(14 + (m - 14) * math.log(max(c, C0) / C0) / math.log(ANSWER / C0))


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


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def tug_shape(u):
    """+1: the crowd surges and the ball rolls up. -1: it slips back and the kids skid."""
    if u <= 0 or u >= 1.45:
        return 0.0
    if u < 0.22:
        return ease_out(u / 0.22, 2)
    if u < 0.48:
        return 1.0 - 0.18 * math.sin((u - 0.22) * 36.0) ** 2         # stall: the ball rocks at the top of the surge
    if u < 0.78:
        return 1.0 - 2.0 * ease_in((u - 0.48) / 0.30, 2)
    return -1.0 * (1.0 - ease_out((u - 0.78) / 0.67, 2))


class Scene(ScaleScene):
    QUESTION = ("HOW MANY KIDS GET IT TO THE TOP?",)
    UNIT = ("KID", "KIDS")
    WHY = (f"IT PICKED UP SNOW: {int(round(M_F_LB, -3)):,} LB AT THE TOP",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 44
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = kids_schedule(self.answer, self.T_REV, C0)
        rng = np.random.default_rng(17)
        slots = []
        cand = []
        for _ in range(30000):
            b = rng.uniform(0.0, 7.5)
            z = rng.uniform(0.0, 1.0)
            cand.append((b + 0.9 * abs(z - 0.55) + 0.35 * rng.random(), b, z))
        cand.sort()
        for _, b, z in cand:
            if all(((b - o["b"]) / 0.40) ** 2 + ((z - o["z"]) / 0.30) ** 2 > 1.0 for o in slots):
                slots.append(dict(b=b, z=z, ph=TAU * rng.random(), jk=int(rng.integers(0, 6)),
                                  hat=int(rng.integers(0, 4)), skin=int(rng.integers(0, 4)),
                                  hgt=KID_H * rng.uniform(0.9, 1.08)))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = drawn(C0)
        for i in range(prev):
            slots[i]["ta"] = -1.0
        for te, c in zip(self.ev_t[1:], self.ev_c[1:]):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.03 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.order = sorted(range(self.m), key=lambda i: slots[i]["z"])
        self.trees = []
        u = -14.0
        i = 0
        while u < L - 6:
            h = (i * 0.618034) % 1.0
            self.trees.append((u, TREE_H * (0.85 + 0.3 * h), h))
            u += 11.0 + 9.0 * ((i * 0.754877) % 1.0)
            i += 1
        reac = []
        for t0 in LURCHES:
            if 5.0 <= t0 <= 15.0:
                ts = np.linspace(t0, t0 + 1.3, 90)
                pts = [self.ball_screen(t) for t in ts]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                reac.append(round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1))
        self.reactions = reac
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            slope_deg=TH_DEG, rolling_resistance=CRR, snow_density_kg_m3=RHO, start_radius_m=R0,
            layer_picked_up_m=DELTA, slope_length_m=L, slope_rise_m=round(L * SIN, 1),
            final_radius_m=round(R_F, 3), final_mass_kg=round(M_F, 0), final_mass_lb=round(M_F_LB, 0),
            push_needed_N=round(PUSH, 1), push_needed_lbf=round(PUSH_LBF, 0), kid_kg=M_KID, boot_grip=MU,
            kid_push_N=round(KID_PUSH, 3), kids_needed_at_start=round(N_START, 2), kids_on_frame0=C0,
            exact_kids=round(EXACT, 2), crowd_before_reveal_pct=round(100 * pre[-1] / EXACT, 1),
            ball_m_short_of_crest_before_reveal=round(L - s_of_n(pre[-1]), 2),
            kids_drawn_max=self.m, surges_s=list(LURCHES), ball_reaction_px_5_to_15s=reac,
            note="answer = ceil(rho 4/3 pi r_f^3 (sin th + Crr cos th) / (m_kid (mu cos th - sin th))), r_f^2 = r0^2 + delta L / pi, "
                 "kids thinned on screen, counter exact")

    def count_f(self, t):
        if self.event_index(t) <= 0:
            return float(self.ev_c[0])
        return super().count_f(t)

    # ------------------------------------------------------------ motion
    def tug(self, t):
        if t >= self.T_REV:
            return 0.0, -1.0, 0
        v, drop, idx = 0.0, -1.0, 0
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                sp = max(1.0, 1.45 / max(0.5, nxt - t0))
                u = (t - t0) * sp
                v = tug_shape(u)
                drop = (u - 0.78) / sp if u > 0.78 else -1.0
                idx = i
        return v, drop, idx

    def s_phys(self, t):
        return s_of_n(self.count_f(min(t, self.T_REV - 1e-3)))

    def pose(self, t):
        """camera u, ball path position p, ball radius, roll angle, tug v"""
        d = t - self.T_REV
        if d < 0:
            sp = self.s_phys(t)
            r = r_of_s(sp)
            v, _, _ = self.tug(t)
            off = 0.30 * r * v
            phi = 2 * math.pi * (r - R0) / DELTA + off / r
            return sp, sp + off, r, phi, v
        s0 = self.s_phys(self.T_REV - 1e-3)
        r = R_F
        end = L + r * TH * 0.7
        e = ease_out(clamp(d / 0.75), 2)
        p = lerp(s0, end, e)
        cam = lerp(s0, s0 + 4.2, ease_in_out(clamp(d / 0.6)))
        phi = 2 * math.pi * (r_of_s(s0) - R0) / DELTA + (p - s0) / r
        return cam, p, r, phi, 1.0

    @staticmethod
    def center(p, r):
        """Ball center and contact point in slope coordinates (x uphill, y down, ground y = 0 below the crest)."""
        if p <= L:
            return (p, -r), (p, 0.0)
        if p <= L + r * TH:
            a = (p - L) / r
            return (L + r * math.sin(a), -r * math.cos(a)), (L, 0.0)
        dd = p - L - r * TH
        return (L + r * SIN + dd * COS, -r * COS + dd * SIN), (L + dd * COS, dd * SIN)

    def px_per_m(self, t, r):
        k = (r - R0) / (R_F - R0)
        rpx = 120.0 + 118.0 * clamp(k)
        return rpx / r * (1.0 + 0.14 * (1.0 - ease_out(clamp(t / 0.9), 2)))

    def ball_screen(self, t):
        cam, p, r, phi, v = self.pose(t)
        s = self.px_per_m(t, r)
        (cx, cy), _ = self.center(p, r)
        x, y = (cx - cam) * s, cy * s
        return BX + x * COS + y * SIN, BY - x * SIN + y * COS

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        cam, p, r, phi, v = self.pose(t)
        s = self.px_per_m(t, r if d < 0 else R_F) * (1.0 - 0.24 * ease_in_out(clamp(d / 0.6)) if d > 0 else 1.0)
        shake = 1.5 * k * k + 5.0 * max(0.0, -v) * (0.3 + k) + (12.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        sx, sy = shake * math.sin(t * 53.0), shake * math.cos(t * 41.0)
        self.draw_sky(ctx, t, k, cam)
        ctx.save()
        ctx.translate(BX + sx, BY + sy)
        ctx.rotate(-TH)
        ctx.scale(s, s)
        ctx.translate(-cam, 0)
        self.draw_ground(ctx, t, k, cam, p, r, s)
        self.draw_trees(ctx, t, k, cam, s)
        self.draw_cabin(ctx, k, s)
        self.draw_ball(ctx, t, k, p, r, phi, s, v, d)
        self.draw_kids(ctx, t, k, p, r, s, v, d)
        self.draw_spray(ctx, t, k, p, r, s, v, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                bx, by = self.ball_screen(t)
                glow(ctx, bx, by, 1000, (1.0, 0.95, 0.85), 0.75 * a)
                ctx.set_source_rgba(1.0, 0.97, 0.92, 0.28 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k, cam):
        ctx.set_source(lin(0, 0, 0, 1500, ((0, mix(hex_rgb("#4C8EE0"), hex_rgb("#4A2C7E"), k)),
                                           (0.55, mix(hex_rgb("#A9D2FF"), hex_rgb("#E86E7A"), k)),
                                           (1, mix(hex_rgb("#EAF6FF"), hex_rgb("#FFC58A"), k)))))
        ctx.rectangle(-50, -50, W + 100, H + 100)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 820, 760 + 330 * k, 560, mix((0.85, 0.92, 1.0), (1.0, 0.55, 0.28), k), 0.22 + 0.25 * k)
        ctx.restore()
        # far ridge: its summit with the cabin creeps closer as the ball climbs
        q = clamp(cam / L)
        q2 = ease_in_out(ramp(t, 15.0, self.T_REV))                    # from ~18 s the summit looms close
        sc = (0.55 + 0.45 * q ** 1.5) * (1.0 + 1.3 * q2)
        px_, py_ = lerp(900.0 - 160.0 * q, 875.0, q2), lerp(1060.0 - 120.0 * q, 985.0, q2)
        for layer, (col0, col1, sh, xo) in enumerate(((hex_rgb("#CFDDF2"), hex_rgb("#E7A9B4"), 1.25, -260),
                                                       (hex_rgb("#E2ECFA"), hex_rgb("#F2B9A6"), 1.0, 0))):
            c = mix(col0, col1, k)
            ctx.move_to(-60, 1700)
            ctx.line_to(-60, py_ + 520 * sh)
            ctx.curve_to(200 + xo * 0.3, py_ + 380 * sh, px_ - 420 * sc + xo, py_ + 140 * sc, px_ + xo * 0.6, py_ + 40 * layer)
            ctx.curve_to(px_ + 120 * sc + xo * 0.6, py_ + 30 * sc, px_ + 300 * sc, py_ + 110 * sc, W + 60, py_ + 260 * sc)
            ctx.line_to(W + 60, 1700)
            ctx.close_path()
            ctx.set_source(lin(0, py_, 0, py_ + 500, ((0, mix(c, (1, 1, 1), 0.25)), (1, c))))
            ctx.fill()
        # tiny cabin and pines on the summit
        cx, cy = px_, py_ + 40
        u = 22.0 * sc
        for j in (-2.4, -1.6, 1.7, 2.6):
            tx = cx + j * u
            ctx.move_to(tx, cy - 2.6 * u)
            ctx.line_to(tx - 0.7 * u, cy + 0.2 * u)
            ctx.line_to(tx + 0.7 * u, cy + 0.2 * u)
            ctx.close_path()
            ctx.set_source_rgba(*mix(hex_rgb("#5E7FA6"), hex_rgb("#7A4F78"), k), 0.9)
            ctx.fill()
        ctx.rectangle(cx - 0.8 * u, cy - 0.9 * u, 1.6 * u, 0.9 * u)
        ctx.set_source_rgba(*mix(hex_rgb("#6E5A70"), hex_rgb("#6A3E52"), k), 0.95)
        ctx.fill()
        ctx.move_to(cx - 1.05 * u, cy - 0.85 * u)
        ctx.line_to(cx, cy - 1.7 * u)
        ctx.line_to(cx + 1.05 * u, cy - 0.85 * u)
        ctx.close_path()
        ctx.set_source_rgba(1, 1, 1, 0.9)
        ctx.fill()
        ctx.rectangle(cx - 0.25 * u, cy - 0.6 * u, 0.5 * u, 0.4 * u)
        ctx.set_source_rgba(1.0, 0.8, 0.4, 0.3 + 0.7 * k)
        ctx.fill()

    def snow_cols(self, k):
        return (mix(hex_rgb("#FFFFFF"), hex_rgb("#FFF1E4"), k), mix(hex_rgb("#DCE9FA"), hex_rgb("#F6D2C4"), k),
                mix(hex_rgb("#9DB4D6"), hex_rgb("#B98AA0"), k))

    def draw_ground(self, ctx, t, k, cam, p, r, s):
        hi, mid, lo = self.snow_cols(k)
        far = 80.0
        crest = [(L, 0.0), (L + far * COS, far * SIN)]
        # base: packed snow
        ctx.move_to(cam - far, 0.0)
        for pt in crest:
            ctx.line_to(*pt)
        ctx.line_to(L + far * COS, 40.0)
        ctx.line_to(cam - far, 40.0)
        ctx.close_path()
        ctx.set_source(lin(0, 0, 0, 900.0 / s, ((0, mid), (0.5, mix(mid, lo, 0.5)), (1, lo))))
        ctx.fill()
        # fresh snow layer ahead of the ball (the ball picks it up)
        (_, _), (cx_, cy_) = self.center(p, r)
        x0 = cx_ if p <= L else L + 1e3
        lw = 3.0 / s
        if x0 < L:
            ctx.move_to(x0, 0.0)
            ctx.line_to(x0 + 0.08, -DELTA)
            ctx.line_to(L, -DELTA)
            ctx.line_to(L + far * COS, far * SIN - DELTA)
            ctx.line_to(L + far * COS, far * SIN)
            ctx.line_to(L, 0.0)
            ctx.close_path()
        else:
            ctx.move_to(L + 0.5, 0.0 - DELTA * 0)
        ctx.set_source(lin(0, -DELTA, 0, 0.02, ((0, hi), (1, mid))))
        ctx.fill()
        # surface line and soft highlight
        ctx.move_to(cam - far, 0.0)
        ctx.line_to(min(x0, L), 0.0)
        if x0 < L:
            ctx.line_to(x0 + 0.08, -DELTA)
            ctx.line_to(L, -DELTA)
            ctx.line_to(L + far * COS, far * SIN - DELTA)
        else:
            ctx.line_to(L + far * COS, far * SIN)
        ctx.set_source_rgba(*INK, 0.55)
        ctx.set_line_width(lw)
        ctx.stroke()
        # packed track groove behind the ball
        ctx.move_to(cam - far, 0.05)
        ctx.line_to(min(x0, L), 0.05)
        ctx.set_source_rgba(*lo, 0.6)
        ctx.set_line_width(5.0 / s)
        ctx.stroke()
        # sparkles and drifts in the near snow (fixed in the world so they scroll past)
        u0 = math.floor((cam - 12) / 1.7)
        for j in range(int(u0), int(u0) + 22):
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            x = j * 1.7 + 1.2 * h1
            y = 0.35 + 3.2 * h2
            if x > L:
                y += (x - L) * math.tan(TH)
            ell(ctx, x, y, 0.5 + 0.9 * h2, 0.06 + 0.05 * h2)
            ctx.set_source_rgba(*mix(lo, mid, 0.3), 0.35)
            ctx.fill()
            ell(ctx, x + 0.3, y - 0.07, 0.05, 0.05)
            ctx.set_source_rgba(1, 1, 1, 0.5 + 0.5 * math.sin(t * 6 + j) ** 2)
            ctx.fill()

    def upright(self, ctx, x, y):
        ctx.translate(x, y)
        ctx.rotate(TH)

    def draw_trees(self, ctx, t, k, cam, s):
        hi, mid, lo = self.snow_cols(k)
        g_hi, g_mid, g_lo = (mix(hex_rgb("#3FA36A"), hex_rgb("#5E8A55"), k), mix(hex_rgb("#1F6E45"), hex_rgb("#3C5B3A"), k),
                             mix(hex_rgb("#0E3B26"), hex_rgb("#26301F"), k))
        span = (W / s) * 1.3
        for u, h, hh in self.trees:
            if not (cam - span < u < cam + span):
                continue
            ctx.save()
            self.upright(ctx, u, -0.35)
            lw = 3.0 / s
            ell(ctx, 0.3, 0.05, 1.6, 0.18)
            ctx.set_source_rgba(0, 0, 0, 0.16)
            ctx.fill()
            ctx.rectangle(-0.22, -0.9, 0.44, 1.0)
            ctx.set_source(lin(-0.22, 0, 0.22, 0, ((0, hex_rgb("#8A5A36")), (1, hex_rgb("#4A2C18")))))
            ctx.fill_preserve()
            ink(ctx, lw)
            tiers = 4
            for i in range(tiers):
                y0 = -0.7 - i * (h - 1.0) / tiers * 0.82
                w_ = (1.9 - 0.36 * i) * h / 9.0
                top = y0 - (h - 1.0) / tiers * 1.35
                ctx.move_to(0, top)
                ctx.line_to(-w_, y0)
                ctx.curve_to(-w_ * 0.4, y0 + 0.25, w_ * 0.4, y0 + 0.25, w_, y0)
                ctx.close_path()
                ctx.set_source(lin(-w_, 0, w_, 0, ((0, g_hi), (0.45, g_mid), (1, g_lo))))
                ctx.fill_preserve()
                ink(ctx, lw)
                ctx.move_to(0, top + 0.05)                                  # snow cap on each tier
                ctx.line_to(-w_ * 0.55, top + (y0 - top) * 0.55)
                ctx.curve_to(-w_ * 0.2, top + (y0 - top) * 0.45, w_ * 0.2, top + (y0 - top) * 0.62,
                             w_ * 0.55, top + (y0 - top) * 0.5)
                ctx.close_path()
                ctx.set_source(lin(0, top, 0, y0, ((0, hi), (1, mid))))
                ctx.fill()
            ctx.restore()

    def draw_cabin(self, ctx, k, s):
        dd = 4.6
        x, y = L + dd * COS, dd * SIN
        ctx.save()
        self.upright(ctx, x, y)
        lw = 4.0 / s
        hi, mid, lo = self.snow_cols(k)
        ell(ctx, 3.0, 0.1, 4.5, 0.3)
        ctx.set_source_rgba(0, 0, 0, 0.18)
        ctx.fill()
        ctx.rectangle(0, -3.0, 6.0, 3.0)
        ctx.set_source(lin(0, -3, 6, 0, ((0, hex_rgb("#B0703E")), (1, hex_rgb("#6A3A1E")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for j in range(1, 6):
            ctx.move_to(0.05, -j * 0.5)
            ctx.line_to(5.95, -j * 0.5)
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.set_line_width(lw * 0.6)
        ctx.stroke()
        ctx.rectangle(0.8, -2.2, 1.3, 1.1)
        ctx.set_source_rgb(*mix(hex_rgb("#FFE9A8"), hex_rgb("#FFB347"), k))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(3.4, -2.2, 1.0, 2.2)
        ctx.set_source_rgb(*hex_rgb("#4A2A16"))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-0.6, -2.9)
        ctx.line_to(3.0, -5.6)
        ctx.line_to(6.6, -2.9)
        ctx.close_path()
        ctx.set_source(lin(0, -5.6, 0, -2.9, ((0, hi), (1, mid))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(4.3, -5.4, 0.6, 1.4)
        ctx.set_source_rgb(*hex_rgb("#7A3E2A"))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.restore()

    # ------------------------------------------------------------ the giant snowball
    def draw_ball(self, ctx, t, k, p, r, phi, s, v, d):
        (cx, cy), (gx, gy) = self.center(p, r)
        lw = 5.0 / s
        hi, mid, lo = self.snow_cols(k)
        ell(ctx, gx + 0.1 * r, gy + 0.02, 1.05 * r, 0.12 * r + 0.05)        # soft contact shadow
        ctx.set_source_rgba(*mix(lo, INK, 0.4), 0.35)
        ctx.fill()
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(TH)                                                        # light comes from the world, not the slope
        ell(ctx, 0, 0, r, r)
        ctx.set_source(rad(0, 0, r * 1.05, ((0, hi), (0.55, mix(hi, mid, 0.5)), (0.85, mid), (1, lo)),
                           -0.38 * r, -0.42 * r))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        ctx.rotate(phi)                                                       # lumps and layer seams roll with the ball
        for j in range(26):
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            a = TAU * h1
            rr = r * (0.15 + 0.82 * math.sqrt(h2))
            ell(ctx, rr * math.cos(a), rr * math.sin(a), r * (0.07 + 0.06 * h2), r * (0.05 + 0.04 * h1), a)
            ctx.set_source_rgba(*mix(lo, INK, 0.15), 0.38)
            ctx.fill()
            ell(ctx, rr * math.cos(a) - 0.02 * r, rr * math.sin(a) - 0.02 * r, r * (0.05 + 0.04 * h2),
                r * (0.03 + 0.03 * h1), a)
            ctx.set_source_rgba(1, 1, 1, 0.35)
            ctx.fill()
        for j in range(5):
            a0 = j * TAU / 5
            ctx.new_sub_path()
            ctx.arc(0.25 * r * math.cos(a0), 0.25 * r * math.sin(a0), r * (0.55 + 0.08 * j), a0 + 0.4, a0 + 1.9)
            ctx.set_source_rgba(*mix(lo, INK, 0.15), 0.5)
            ctx.set_line_width(0.03 * r)
            ctx.stroke()
        ctx.restore()
        ctx.save()                                                            # fixed shading over the rolling texture
        ctx.set_operator(cairo.OPERATOR_OVER)
        ell(ctx, 0, 0, r, r)
        g = cairo.RadialGradient(-0.35 * r, -0.4 * r, 0.2 * r, 0, 0, r)
        g.add_color_stop_rgba(0, 1, 1, 1, 0.0)
        g.add_color_stop_rgba(0.55, *lo, 0.18)
        g.add_color_stop_rgba(0.85, *mix(lo, INK, 0.2), 0.45)
        g.add_color_stop_rgba(1, *mix(lo, INK, 0.4), 0.70)
        ctx.set_source(g)
        ctx.fill()
        ctx.restore()
        ell(ctx, -0.38 * r, -0.42 * r, 0.22 * r, 0.14 * r, -0.7)              # soft specular spot
        g = cairo.RadialGradient(-0.38 * r, -0.42 * r, 0, -0.38 * r, -0.42 * r, 0.24 * r)
        g.add_color_stop_rgba(0, 1, 1, 1, 0.85)
        g.add_color_stop_rgba(1, 1, 1, 1, 0.0)
        ctx.set_source(g)
        ctx.fill()
        ctx.new_sub_path()
        ctx.arc(0, 0, 0.9 * r, math.pi * 1.08, math.pi * 1.42)               # rim highlight
        ctx.set_source_rgba(1, 1, 1, 0.65)
        ctx.set_line_width(0.035 * r)
        ctx.stroke()
        warm = 0.15 + 0.5 * k                                                 # warm sun rim on the right
        ctx.new_sub_path()
        ctx.arc(0, 0, 0.96 * r, -0.9, 0.5)
        ctx.set_source_rgba(1.0, 0.72, 0.42, warm)
        ctx.set_line_width(0.03 * r)
        ctx.stroke()
        ell(ctx, 0, 0, r, r)
        ink(ctx, lw)
        ctx.restore()

    # ------------------------------------------------------------ kids
    def draw_kid(self, ctx, sl, t, push, skid, won, s):
        """Kid in a winter coat seen from the side, facing right (uphill), metres, feet at the origin, y down."""
        jk, jl, jd = JACKETS[sl["jk"]]
        hat = HATS[sl["hat"]]
        skin = SKIN[sl["skin"]]
        hg = sl["hgt"]
        ph = sl["ph"]
        run = math.sin(t * 11.0 + ph)
        lw = 2.4 / s
        ctx.save()
        ctx.scale(hg / KID_H, hg / KID_H)
        ell(ctx, 0.05, 0.0, 0.32, 0.05)
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.fill()
        if won:
            ctx.translate(0, -0.18 * abs(math.sin(t * 9 + ph)))
        lean = 0.55 * push - 0.30 * skid + 0.04 * run * push
        if won:
            lean = -0.05
        # legs (back leg digs in, front leg steps)
        hip = (0.0, -0.58)
        for side, ph2 in ((-1, 0.0), (1, math.pi)):
            st = 0.22 * push * (1 if side < 0 else 0.4) + 0.06 * math.sin(t * 11 + ph + ph2) * push
            fx = -side * 0.0 + (-0.30 * push if side < 0 else 0.12 * push) - 0.12 * skid * side + 0.06 * side
            ctx.move_to(hip[0] + 0.02 * side, hip[1])
            ctx.line_to(fx * 0.6 + st * 0.2, -0.28)
            ctx.line_to(fx, -0.05)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.17 + 2 * lw)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*(PANTS if side > 0 else mix(PANTS, INK, 0.3)))
            ctx.set_line_width(0.17)
            ctx.stroke()
            ell(ctx, fx + 0.05, -0.04, 0.12, 0.06)                            # boot
            ctx.set_source(lin(0, -0.1, 0, 0.02, ((0, hex_rgb("#6A4A36")), (1, hex_rgb("#2A1C14")))))
            ctx.fill_preserve()
            ink(ctx, lw)
        ctx.translate(*hip)
        ctx.rotate(lean)
        # back arm
        arm_a = -0.15 if not won else -2.6
        for side in (-1, 1):
            sh = (0.04, -0.40)
            if won:
                hx_, hy_ = 0.10 + 0.08 * side, -0.85 + 0.05 * math.sin(t * 9 + ph)
            else:
                hx_, hy_ = 0.42 - 0.04 * side - 0.12 * skid, -0.36 + 0.10 * skid * side
            if side == 1:
                continue
            ctx.move_to(*sh)
            ctx.line_to(hx_, hy_)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.13 + 2 * lw)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*jd)
            ctx.set_line_width(0.13)
            ctx.stroke()
        # puffy jacket
        ell(ctx, 0.02, -0.25, 0.23, 0.30)
        ctx.set_source(rad(0.02, -0.25, 0.33, ((0, jl), (0.45, jk), (1, jd)), -0.08, -0.10))
        ctx.fill_preserve()
        ink(ctx, lw)
        for yy in (-0.33, -0.18):                                             # quilting lines
            ctx.move_to(-0.18, yy)
            ctx.curve_to(-0.05, yy + 0.04, 0.10, yy + 0.04, 0.22, yy)
        ctx.set_source_rgba(*jd, 0.7)
        ctx.set_line_width(0.018)
        ctx.stroke()
        ctx.move_to(-0.10, -0.50)                                             # scarf
        ctx.curve_to(0.05, -0.47, 0.16, -0.49, 0.18, -0.52)
        ctx.set_source_rgb(*HATS[(sl["hat"] + 1) % 4])
        ctx.set_line_width(0.07)
        ctx.stroke()
        # head
        hx, hy = 0.07, -0.66
        ell(ctx, hx, hy, 0.13, 0.135)
        ctx.set_source(rad(hx, hy, 0.15, ((0, mix(skin, (1, 1, 1), 0.25)), (0.8, skin), (1, mix(skin, INK, 0.3))),
                           0.02, -0.04))
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, hx + 0.08, hy + 0.03, 0.03, 0.022)                           # rosy cheek
        ctx.set_source_rgba(1.0, 0.4, 0.4, 0.55)
        ctx.fill()
        if push > 0.55 and not won:                                           # eyes squeezed shut while pushing
            ctx.move_to(hx + 0.05, hy - 0.01)
            ctx.line_to(hx + 0.10, hy - 0.02)
            ink(ctx, 0.018)
        else:
            ell(ctx, hx + 0.075, hy - 0.015, 0.018, 0.022)
            ctx.set_source_rgb(*INK)
            ctx.fill()
        if won or push > 0.3:
            ell(ctx, hx + 0.10, hy + 0.06, 0.025, 0.012 + 0.012 * (1.0 if won else push))
            ctx.set_source_rgb(0.45, 0.1, 0.12)
            ctx.fill()
        # knit hat with a pompom
        ctx.new_sub_path()
        ctx.arc(hx, hy - 0.02, 0.14, math.pi * 1.0, math.pi * 2.0)
        ctx.close_path()
        ctx.set_source(lin(hx - 0.14, 0, hx + 0.14, 0, ((0, mix(hat, (1, 1, 1), 0.3)), (1, mix(hat, INK, 0.3)))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(hx - 0.15, hy - 0.05, 0.30, 0.06)
        ctx.set_source_rgb(*mix(hat, (1, 1, 1), 0.5))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ell(ctx, hx - 0.03, hy - 0.19, 0.05, 0.05)
        ctx.set_source_rgb(*mix(hat, (1, 1, 1), 0.6))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        # front arm and mitten
        sh = (0.06, -0.40)
        if won:
            hx_, hy_ = 0.22, -0.88 + 0.05 * math.sin(t * 9 + ph + 1)
        else:
            hx_, hy_ = 0.46 - 0.14 * skid, -0.38 - 0.12 * skid
        ctx.move_to(*sh)
        ctx.line_to(hx_, hy_)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.13 + 2 * lw)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*jk)
        ctx.set_line_width(0.13)
        ctx.stroke()
        ell(ctx, hx_ + 0.03, hy_, 0.065, 0.06)
        ctx.set_source_rgb(*HATS[(sl["hat"] + 2) % 4])
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.restore()

    def draw_kids(self, ctx, t, k, p, r, s, v, d):
        push = max(0.0, v)
        skid = max(0.0, -v)
        if d >= 0:
            cam, p0, r0, _, _ = self.pose(self.T_REV - 1e-3)
            p, r = p0, r0
        (cx, cy), _ = self.center(p, r)
        hh = min(HAND_H, r * 0.95)
        face = cx - math.sqrt(max(0.0, r * r - (r - hh) ** 2))
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            pop = ease_out_back(clamp(age / 0.25)) if age < 0.25 and sl["ta"] > 0 else 1.0
            z = sl["z"]
            dsc = 0.86 + 0.26 * z
            x = face - 0.42 * dsc - sl["b"] - 0.25 * skid * (0.6 + 0.4 * ((i * 0.618) % 1.0))
            y = (z - 0.45) * 0.55
            if d > 0:
                x += 2.6 * ease_out(clamp(d / 0.6), 2) * (0.6 + 0.4 * ((i * 0.618) % 1.0))
            ctx.save()
            self.upright(ctx, x, y)
            ctx.scale(dsc * pop, dsc * pop)
            self.draw_kid(ctx, sl, t, push * (0.6 + 0.4 * k) if d < 0 else 0.0, skid, d > 0, s * dsc)
            ctx.restore()

    def draw_spray(self, ctx, t, k, p, r, s, v, d):
        """Snow puffs: at the ball's front when it lurches or slips, at the boots when the kids skid."""
        hi, mid, lo = self.snow_cols(k)
        for i, t0 in enumerate(LURCHES):
            kk = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.45 / max(0.5, nxt - t0))
            for du, where, n in ((0.02, 1, 7), (0.80, -1, 9)):
                u = ((t - t0) * sp - du) / 0.6
                if not (0 <= u < 1) or t >= self.T_REV:
                    continue
                (cx, cy), (gx, gy) = self.center(p, r)
                x0 = gx + 0.6 * r if where > 0 else gx - r - 1.2
                for j in range(n):
                    h = ((i * 7 + j) * 0.618034) % 1.0
                    sx = x0 + (2 * (j + 0.5) / n - 1) * (0.8 + 0.6 * r * (where > 0)) * (1 + 0.4 * u)
                    ell(ctx, sx, -0.1 - 0.9 * u * (0.4 + h), (0.15 + 0.4 * u) * (0.7 + h), (0.1 + 0.25 * u) * (0.7 + h))
                    ctx.set_source_rgba(*hi, 0.75 * (1 - u) * (0.5 + 0.5 * kk))
                    ctx.fill()
        if d > 0:
            for j in range(18):
                h = (j * 0.618034) % 1.0
                u = clamp(d / (0.6 + 0.4 * h))
                ell(ctx, L + (2 * h - 1) * (2 + 4 * u), -0.2 - 2.0 * u * h, 0.5 + 1.2 * u, 0.3 + 0.7 * u)
                ctx.set_source_rgba(*hi, 0.7 * (1 - u))
                ctx.fill()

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
        col = mix(CREAM, hex_rgb("#FFC23D"), ease_out(k, 2))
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
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 58, 44, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    @staticmethod
    def crunch(rng, k):
        n = int(0.09 * au.SR)
        x = au.noise(rng, 0.09, 700 + 900 * k, 5200) * np.exp(-np.arange(n) / au.SR / 0.03)
        x *= 1.0 + 0.8 * (rng.random(n) > 0.92)
        return x

    def audio(self):
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, gain=0.5)
        for i, te in enumerate(self.ev_t[:-1]):                        # boots crunch and a pluck as each group joins
            k = self.progress(te)
            for j in range(1 + int(2.5 * k)):
                au.place(fx, self.crunch(rng, k), te + 0.045 * j, 0.10 + 0.12 * k, rng.uniform(-0.6, 0.2))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(7 * k)), 0.2), te,
                         0.07 + 0.06 * k, 0.1)
        hits = np.zeros((n + tail, 2))
        duck = np.ones(n + tail)
        for i, t0 in enumerate(LURCHES):                                # rumble up, creak, slip back, boots skid
            k = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.45 / max(0.5, nxt - t0))
            ts = max(0.0, t0)
            au.place(fx, au.glide(70 + 30 * k, 120 + 60 * k, 0.35, decay=0.22, harm=0.9), ts, 0.14 + 0.14 * k, 0.1)
            cr = au.glide(260 + 140 * k, 200 + 120 * k, 0.22, decay=0.12, harm=0.95)
            au.place(fx, cr, ts + 0.30 / sp, 0.04 + 0.08 * k, 0.15)
            tc = t0 + 0.78 / sp
            au.place(hits, au.boom(rng, 0.45, 130.0 + 40 * k, 55.0), tc, 0.22 + 0.40 * k, 0.1)
            au.place(hits, au.noise(rng, 0.10, 900, 5000) * np.exp(-np.arange(int(0.10 * sr)) / sr / 0.03), tc,
                     0.10 + 0.18 * k, 0.1)
            i0, i1 = int((tc - 0.12) * sr), int(tc * sr)
            if i0 > 0:
                duck[i0:i1] = np.minimum(duck[i0:i1], 0.35 + 0.65 * np.cos(np.linspace(0, np.pi, i1 - i0)) ** 2)
                duck[i1:i1 + int(0.25 * sr)] = np.minimum(duck[i1:i1 + int(0.25 * sr)],
                                                          np.linspace(0.35, 1.0, int(0.25 * sr)))
            sk = au.noise(rng, 0.34, 1200, 6000) * np.exp(-np.arange(int(0.34 * sr)) / sr / 0.12)
            au.place(fx, sk, t0 + 0.82 / sp, 0.08 + 0.14 * k, -0.35)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 80.0, 36.0), T, 0.3)
        au.place(fx, au.boom(rng, 0.6, 140.0, 55.0), T + 0.35, 0.24, 0.2)
        nn = int(0.9 * sr)
        env = np.minimum(1.0, np.arange(nn) / (0.08 * sr)) * np.exp(-np.arange(nn) / sr / 0.45)
        au.place(fx, au.noise(rng, 0.9, 500, 3500) * env, T + 0.05, 0.16, 0.0)    # crowd cheer swell
        for j in range(6):                                                         # whistles of joy
            f = 1400 * 2 ** (0.4 * rng.random())
            au.place(fx, au.glide(f, f * 1.6, 0.25, decay=0.15, harm=0.2), T + 0.10 + 0.08 * j, 0.05,
                     rng.uniform(-0.7, 0.5))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.17, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = (au.reverb(fx, rng, decay=1.0, wet=0.12) + bed) * duck[:, None] + au.reverb(hits, rng, decay=0.6, wet=0.08)
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Kids to Push a Growing Snowball to the Top?"
        assert len(title) <= 60
        desc = (
            "Over or under 1,000 kids? Comment your number \U0001F447\n"
            "A giant snowball sits on a long snowy hill and kids keep piling in behind it to push it to the top. "
            "The catch: it picks up snow as it rolls, so every meter it gets bigger and heavier and needs more kids. "
            "The ball always sits where the crowd behind it can just push it, and it reaches the top only when the "
            "crowd can push the fully grown ball.\n"
            "Model: the hill slopes at 6 degrees and is 330 m (1,083 ft) long. The ball starts 2 m (6.6 ft) wide and is "
            "packed snow at 400 kg per cubic meter. Every meter it rolls it picks up a layer of snow 10 cm (4 in) deep "
            "across its own width. Pushing a ball up a slope takes its weight times (the sine of the slope plus the "
            "rolling resistance times the cosine), with rolling resistance 0.03 on packed snow. Each kid weighs 30 kg "
            "(66 lb) and winter boots grip packed snow at 0.3, but every kid stands on the same hill, so part "
            "of each kid's grip goes to holding them on the slope. What is left is their weight times (0.3 times the "
            "cosine of the slope minus the sine), about 57 N (12.8 lbf) each, roughly a fifth of their weight. The surges and slips along the way are for "
            "show, not part of the math. The hill shows a sample of the crowd, the counter has every kid.\n"
            "New How Many? every day. Tomorrow: TOMORROW_PLACEHOLDER\n"
            "Coded simulation, no footage, samples or stock media.\n"
            "#simulation #physics #snow")
        pinned = "How many kids did you guess? \U0001F447 Closest guess gets a \u2705"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["snowball", "giant snowball", "snow", "how many kids", "winter", "physics", "physics simulation",
                  "prediction", "satisfying", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of kids and a snowball on a hill, nothing "
                                              "realistic that could be mistaken for real people or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"slope 6 deg, 330 m long (rises {L * SIN:.1f} m)",
                "rolling resistance of the snowball on packed snow Crr = 0.03 (stated simplification)",
                "packed snow 400 kg/m3, ball starts with radius 1.0 m",
                "accretion: a 0.10 m layer across the ball's width (2 r) per meter rolled, dV/ds = 2 r delta, "
                f"so r^2 = r0^2 + delta s / pi, r at the crest = {R_F:.3f} m, mass {M_F:,.0f} kg",
                f"push to keep it rolling uphill F = M g (sin + Crr cos) = {PUSH:,.0f} N ({PUSH_LBF:,.0f} lbf)",
                f"kid 30 kg on the same slope, boot grip on packed snow 0.3, net push m g (0.3 cos - sin) = "
                f"{KID_PUSH:.1f} N (the rest of the grip holds the kid on the hill)",
                f"kids = {PUSH:,.0f} N / {KID_PUSH:.2f} N = {EXACT:,.1f}, rounded up",
                "the ball's place on the hill is the place the current crowd can hold, the surges and slips are "
                "for show",
            ],
        )
