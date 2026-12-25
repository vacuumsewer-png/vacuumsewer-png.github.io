"""LAST STRAND (TRIES family): which swing snaps the rope?

A 900 kg ship anchor hangs from a harbor crane on an old 20-strand hemp rope and is already swinging on frame 0. Where
the rope leaves the crane it runs over the sharp edge of a steel bracket. Every swing the rope rubs on that edge, and
the wear stays: strand after strand is sawn through (each cut strand springs out of the rope as a frayed tuft, the
rope necks down at the edge and the anchor sags and jolts). The pull on the rope peaks at the bottom of every swing.
The rope snaps on the first swing whose peak pull is more than the strands that are left can hold (the reveal).

Model (all constants stated here and in the description, the swing is computed from them, nothing is edited):
  * pendulum: anchor 900 kg, pivot to center of mass 3.5 m, released at 32 degrees 0.35 s before the clip starts,
    air drag 0.5 x 1.225 kg/m3 x Cd 1.1 x 0.9 m2 x v^2, integrated at 2,400 steps per second;
  * rope pull T = m (g cos(theta) + L omega^2): about 8.8 kN hanging still, about 11.5 kN at the bottom of a swing;
  * 20 strands, each breaks at 1.2 kN (rope 24 kN new). The rope snaps when T > strands left x 1.2 kN;
  * edge wear: friction work on the edge = 0.4 x T x 2 cm of rope slip per radian of swing. Every 95 J of
    friction work saws through one more strand (the outer strand takes it all, one at a time).
Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- model (SI units)
G = 9.81
M = 900.0
LC = 3.5                     # pivot to center of mass (m)
RING = 0.9                   # ring (shackle) to center of mass (m)
LR = LC - RING               # rope length pivot to ring (m)
TH0 = math.radians(32.0)
T_LEAD = 0.35                # released this long before frame 0, so it is already moving
N0, S_STRAND = 20, 1200.0
MU_EDGE, SLIP = 0.4, 0.02
W_CUT = 95.0
DRAG = 0.5 * 1.225 * 1.1 * 0.9
DT = 1 / 2400


def simulate():
    th, om, t, w, n = TH0, 0.0, 0.0, 0.0, N0
    ts, ths, oms, Ts, ns = [0.0], [th], [om], [M * G * math.cos(th)], [n]
    cuts, turns, bottoms = [], [], []
    snap = None
    while t < 40.0:
        v = LC * om
        a = -G / LC * math.sin(th) - DRAG * v * abs(v) / (M * LC)
        om_new = om + a * DT
        th_new = th + om_new * DT
        t += DT
        if om != 0.0 and om * om_new < 0:
            turns.append(t)
        if th * th_new < 0:
            bottoms.append(t)
        th, om = th_new, om_new
        T = M * (G * math.cos(th) + LC * om * om)
        w += MU_EDGE * T * SLIP * abs(om) * DT
        k = int(w // W_CUT)
        if N0 - k < n:
            n = N0 - k
            cuts.append((t, n, T))
        ts.append(t)
        ths.append(th)
        oms.append(om)
        Ts.append(T)
        ns.append(n)
        if T > n * S_STRAND:
            snap = dict(t=t, th=th, om=om, T=T, n=n, work=w)
            break
    return (np.array(ts), np.array(ths), np.array(oms), np.array(Ts), np.array(ns)), cuts, turns, bottoms, snap


(SIM_T, SIM_TH, SIM_OM, SIM_TEN, SIM_N), CUTS, TURNS, BOTTOMS, SNAP = simulate()
assert SNAP is not None
T_REVEAL = SNAP["t"] - T_LEAD
SWING_STARTS = [-T_LEAD] + [x - T_LEAD for x in TURNS]       # every new swing starts at a turnaround
ANSWER = sum(1 for s in SWING_STARTS if s <= T_REVEAL)
CUT_T = [c[0] - T_LEAD for c in CUTS]
BOT_T = [b - T_LEAD for b in BOTTOMS if b - T_LEAD <= T_REVEAL]
T_TOTAL = T_REVEAL + 2.8
assert 21.0 <= T_REVEAL <= 23.5, T_REVEAL
assert all(c < T_REVEAL + 1e-6 for c in CUT_T)

# after the snap: the anchor flies off as a projectile, rope still tied on, and hits the sea
SEA = -5.82                  # sea level (m, pivot = 0, y up)
_th, _om = SNAP["th"], SNAP["om"]
P0 = np.array([LC * math.sin(_th), -LC * math.cos(_th)])
V0 = np.array([LC * _om * math.cos(_th), LC * _om * math.sin(_th)])
_a, _b, _c = -0.5 * G, V0[1], P0[1] - RING * 0.4 - SEA      # anchor crown reaches the water
T_FALL = (-_b - math.sqrt(_b * _b - 4 * _a * _c)) / (2 * _a)

# ---------------------------------------------------------------------- screen
SC = 165.0
PX, PY = 500.0, 540.0
DEAD_FIBRE = hex_rgb("#E8D2A0")
ROPE = hex_rgb("#B98A4E")
ROPE_D = hex_rgb("#6E4A22")
ANCH = hex_rgb("#C8432F")
ANCH_D = hex_rgb("#6A1E16")
CRANE = hex_rgb("#F2B134")
TEAL = hex_rgb("#5FE0D8")
SEA_C = (hex_rgb("#0F5560"), hex_rgb("#06232B"))


def P(x, y):
    return PX + SC * x, PY - SC * y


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


class Scene(ScaleScene):
    QUESTION = ("WHICH SWING SNAPS THE ROPE?",)
    WHY = ("THE PULL IS HIGHEST NEAR THE BOTTOM",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.42, 0.05)
    ROOT = 43
    EQ = ((50, -14.0), (120, -7.0), (300, -1.5), (900, 0.0), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(7)
        self.tufts = [dict(a=rng.uniform(-2.4, -0.7) if j % 2 else rng.uniform(0.7, 2.4),
                           l=rng.uniform(0.28, 0.48), curl=rng.uniform(-1.6, 1.6), ph=rng.uniform(0, TAU))
                      for j in range(N0)]
        self.fibres = []
        for j, ct in enumerate(CUT_T + [T_REVEAL]):
            big = ct >= T_REVEAL - 1e-6
            for _ in range(40 if big else 9 + j):
                self.fibres.append(dict(t0=ct, vx=rng.uniform(-2.2, 2.2) * (2 if big else 1),
                                        vy=rng.uniform(0.2, 2.6) * (1.6 if big else 1), l=rng.uniform(0.03, 0.09),
                                        rot=rng.uniform(0, TAU), spin=rng.uniform(-12, 12)))
        self.drops = [dict(vx=rng.uniform(-3.5, 3.5), vy=rng.uniform(3.0, 9.0), s=rng.uniform(0.03, 0.08))
                      for _ in range(70)]
        self.stars = [(rng.uniform(0, W), rng.uniform(0, 520), rng.uniform(1.0, 2.6)) for _ in range(40)]
        peaks = []
        for b in BOTTOMS:
            i = int(np.searchsorted(SIM_T, b))
            lo, hi = max(0, i - 240), min(len(SIM_T), i + 240)
            peaks.append(float(SIM_TEN[lo:hi].max()))
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner=f"SWING {ANSWER}", answer=ANSWER, reveal_s=round(T_REVEAL, 3),
            snap_tension_kN=round(SNAP["T"] / 1000, 2), strands_left_at_snap=int(SNAP["n"]),
            holding_capacity_at_snap_kN=round(SNAP["n"] * S_STRAND / 1000, 1),
            cut_times_s=[round(c, 2) for c in CUT_T], swing_starts_s=[round(s, 2) for s in SWING_STARTS[:ANSWER]],
            peak_pull_per_bottom_kN=[round(p / 1000, 2) for p in peaks],
            friction_work_J=round(SNAP["work"], 1), fall_to_sea_s=round(T_FALL, 2),
            note="snaps on the first swing whose pull is more than strands left x 1.2 kN; one strand sawn per 95 J "
                 "of edge friction work (0.4 x pull x 2 cm per radian)")

    # ------------------------------------------------------------ state
    def sim_at(self, t):
        st = min(t + T_LEAD, SNAP["t"])
        th = float(np.interp(st, SIM_T, SIM_TH))
        om = float(np.interp(st, SIM_T, SIM_OM))
        ten = float(np.interp(st, SIM_T, SIM_TEN))
        n = int(SIM_N[min(len(SIM_N) - 1, int(np.searchsorted(SIM_T, st)))])
        return th, om, ten, n

    def swing(self, t):
        return max(1, sum(1 for s in SWING_STARTS if s <= t))

    def strands(self, t):
        return N0 - sum(1 for c in CUT_T if c <= t)

    def last_cut_age(self, t):
        return min([t - c for c in CUT_T if c <= t] or [9.0])

    def anchor_pose(self, t):
        """Ring position (m), axis angle (rad, 0 = hanging straight down) of the anchor, and whether it is free."""
        th, om, ten, n = self.sim_at(t)
        stretch = 0.06 * LR * ten / max(1.0, n * S_STRAND)
        if t < T_REVEAL:
            r = LR + stretch
            return np.array([r * math.sin(th), -r * math.cos(th)]), th, False
        u = t - T_REVEAL
        com = P0 + V0 * u + np.array([0.0, -0.5 * G * u * u])
        ang = _th + _om * u
        if u > T_FALL:                                      # in the water: slows hard and sinks
            uu = u - T_FALL
            vf = V0 + np.array([0.0, -G * T_FALL])
            com = P0 + V0 * T_FALL + np.array([0.0, -0.5 * G * T_FALL ** 2])
            com = com + vf * 0.12 * (1 - math.exp(-uu / 0.12)) + np.array([0.0, -0.9 * uu])
            ang = _th + _om * (T_FALL + 0.12 * (1 - math.exp(-uu / 0.12)))
        ring = com + RING * np.array([-math.sin(ang), math.cos(ang)])
        return ring, ang, True

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - T_REVEAL
        k = clamp(t / T_REVEAL)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        age = self.last_cut_age(t)
        shake = 0.6 + 4.5 * k ** 3 + (8.0 + 16.0 * k) * math.exp(-age / 0.10)
        if d > 0:
            shake += 16.0 * math.exp(-d / 0.22)
            if d > T_FALL:
                shake += 12.0 * math.exp(-(d - T_FALL) / 0.2)
        zoom = 1.0 + 0.10 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.11 * k ** 1.6
        ctx.save()
        ctx.translate(540 + shake * math.sin(t * 53.0), 980 + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-540, -980)
        self.draw_sky(ctx, t, k)
        self.draw_crane(ctx, t, k)
        self.draw_sea(ctx, t, k, back=True)
        ring, ang, free = self.anchor_pose(t)
        self.draw_rope(ctx, t, ring, ang, free)
        self.draw_anchor(ctx, ring, ang)
        self.draw_sea(ctx, t, k, back=False)
        self.draw_splash(ctx, t)
        self.draw_edge(ctx, t, k)
        self.draw_fibres(ctx, t)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, PX, PY, 700, (1.0, 0.9, 0.7), 0.25 * a)
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t, k):
        g = cairo.LinearGradient(0, -100, 0, 1500)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#123B52"), hex_rgb("#0A1C33"), k))
        g.add_color_stop_rgb(0.55, *mix(hex_rgb("#2F7F8C"), hex_rgb("#3B4F7A"), k))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#F6A65A"), hex_rgb("#E2603C"), k))
        ctx.set_source(g)
        ctx.rectangle(-200, -200, W + 400, H + 400)
        ctx.fill()
        for x, y, r in self.stars:
            ctx.arc(x, y, r, 0, TAU)
            ctx.set_source_rgba(1, 1, 1, 0.12 + 0.55 * k)
            ctx.fill()
        sx, sy = 820.0, 1390.0 + 120.0 * k                    # sun going down behind the sea
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, sx, sy, 520, (1.0, 0.6, 0.3), 0.5)
        ctx.restore()
        ctx.arc(sx, sy, 90, 0, TAU)
        ctx.set_source(lin(0, sy - 90, 0, sy + 90, ((0, (1, 0.93, 0.7)), (1, (1, 0.55, 0.3)))))
        ctx.fill()
        # far harbor silhouette
        x0, y0 = P(0, SEA)
        ctx.move_to(-200, y0)
        for x, h in ((-200, 40), (60, 40), (60, 95), (150, 95), (150, 60), (260, 60), (260, 130), (300, 130),
                     (300, 70), (620, 70), (620, 110), (700, 110), (700, 55), (1300, 55)):
            ctx.line_to(x, y0 - h)
        ctx.line_to(1300, y0)
        ctx.close_path()
        ctx.set_source_rgba(*mix(hex_rgb("#1E4E5C"), hex_rgb("#141C34"), k), 0.9)
        ctx.fill()

    def draw_crane(self, ctx, t, k):
        """Yellow lattice crane: tower on the left, jib running out to the pivot over the water."""
        x_t0, x_t1 = -75.0, 12.0
        top = PY - 150
        _, ysea = P(0, SEA)
        col = mix(CRANE, hex_rgb("#C9862A"), 0.5 * k)
        # tower
        for xa in (x_t0, x_t1):
            ctx.move_to(xa, top)
            ctx.line_to(xa, ysea + 40)
        y = top
        flip = 0
        while y < ysea:
            ctx.move_to(x_t0 if flip else x_t1, y)
            ctx.line_to(x_t1 if flip else x_t0, y + 110)
            ctx.move_to(x_t0, y)
            ctx.line_to(x_t1, y)
            y += 110
            flip ^= 1
        # jib: two chords and zig-zag web out to the pivot
        jt, jb = PY - 150, PY - 55
        xe = PX + 70
        ctx.move_to(x_t0, jt)
        ctx.line_to(xe, jt)
        ctx.move_to(x_t0, jb)
        ctx.line_to(xe, jb)
        x = x_t1
        flip = 0
        while x < xe - 10:
            ctx.move_to(x, jt if flip else jb)
            ctx.line_to(min(xe, x + 95), jb if flip else jt)
            x += 95
            flip ^= 1
        ctx.move_to(xe, jt)
        ctx.line_to(xe, jb)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(20)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*col)
        ctx.set_line_width(11)
        ctx.stroke()
        # steel bracket hanging under the jib end, its sharp lower edge is where the rope saws
        bx, by = P(0, 0)
        ctx.move_to(bx - 70, jb)
        ctx.line_to(bx + 70, jb)
        ctx.line_to(bx + 34, by)
        ctx.line_to(bx - 34, by)
        ctx.close_path()
        ctx.set_source(lin(bx - 70, jb, bx + 70, by, ((0, (0.78, 0.82, 0.86)), (1, (0.36, 0.4, 0.45)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.arc(bx, jb + 28, 10, 0, TAU)                        # bolt
        ctx.set_source_rgb(*INK)
        ctx.fill()

    def draw_edge(self, ctx, t, k):
        """Bright sharp edge of the bracket plus the frayed tufts of every strand sawn so far."""
        bx, by = P(0, 0)
        th, om, ten, n = self.sim_at(t)
        d = t - T_REVEAL
        rub = clamp(abs(om) / 1.8)
        ctx.move_to(bx - 36, by)
        ctx.line_to(bx + 36, by)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(9)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.95, 0.97, 1.0)
        ctx.set_line_width(4)
        ctx.stroke()
        if d < 0 and rub > 0.3:                                  # heat and dust where the rope slides
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, bx, by + 6, 70 + 40 * k, (1.0, 0.75, 0.45), 0.12 * rub * (0.5 + k))
            ctx.restore()
        cut = N0 - self.strands(t) if d < 0 else N0
        rope_ang = th if d < 0 else 0.0
        for j in range(min(cut, len(self.tufts))):
            tf = self.tufts[j]
            if d >= 0 and j >= N0 - SNAP["n"]:
                continue                                         # the last strands went with the anchor
            ct = CUT_T[j] if j < len(CUT_T) else T_REVEAL
            spring = ease_out_back(clamp((t - ct) / 0.25))
            a0 = tf["a"] + 0.6 * math.sin(t * 3.0 + tf["ph"]) * 0.3 - 0.5 * rope_ang
            L = tf["l"] * SC * spring
            x0, y0 = bx + 0.4 * (j - 10), by + 10 + 1.2 * j
            ctx.move_to(x0, y0)
            mx, my = x0 + 0.5 * L * math.sin(a0), y0 + 0.5 * L * math.cos(a0)
            ex = mx + 0.5 * L * math.sin(a0 + tf["curl"])
            ey = my + 0.5 * L * math.cos(a0 + tf["curl"])
            ctx.curve_to(mx, my, mx, my, ex, ey)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(11)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*DEAD_FIBRE)
            ctx.set_line_width(6)
            ctx.stroke()

    def draw_rope(self, ctx, t, ring, ang, free):
        th, om, ten, n = self.sim_at(t)
        bx, by = P(0, 0)
        rx, ry = P(*ring)
        width0 = 0.12 * SC
        if not free:
            ux, uy = rx - bx, ry - by
            Lp = math.hypot(ux, uy)
            ux, uy = ux / Lp, uy / Lp
            neck = 0.55 * SC
            nx, ny = bx + ux * neck, by + uy * neck
            wn = width0 * (0.18 + 0.82 * n / N0)
            # main rope from the neck to the ring
            self.rope_seg(ctx, nx, ny, rx, ry, width0, t)
            # worn neck over the edge: thinner, pale fibres showing
            ctx.move_to(bx, by - 8)
            ctx.line_to(nx, ny)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(wn + 8)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*mix(ROPE, DEAD_FIBRE, 1.0 - n / N0))
            ctx.set_line_width(wn)
            ctx.stroke()
            ctx.move_to(bx, by - 8)                               # rope wrapped over the bracket edge
            ctx.line_to(bx - 4, by - 60)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(wn + 8)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*ROPE_D)
            ctx.set_line_width(wn)
            ctx.stroke()
        else:
            # the whole rope went with the anchor: it trails behind the ring
            u = t - T_REVEAL
            vx, vy = -V0[0], -(V0[1] - G * min(u, T_FALL))
            a1 = math.atan2(vy, vx)
            r0 = np.array([LR * math.sin(_th), -LR * math.cos(_th)])     # ring at the snap
            a0 = math.atan2(-r0[1], -r0[0])                               # from the ring back up to the bracket
            da = (a1 - a0 + math.pi) % TAU - math.pi
            a = a0 + da * ease_in_out(clamp(u / 0.3))
            ln = LR * (1.0 - 0.15 * ease_in_out(clamp(u / 0.3)))
            tail = np.array(ring) + ln * np.array([math.cos(a), math.sin(a)]) + np.array([0.0, -0.4 * min(1.0, u * 2)])
            tx, ty = P(*tail)
            self.rope_seg(ctx, rx, ry, tx, ty, width0 * 0.7, t)

    def rope_seg(self, ctx, x0, y0, x1, y1, w, t):
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(w + 9)
        ctx.stroke_preserve()
        ctx.set_source(lin(x0 - w, y0, x0 + w, y0, ((0, ROPE_D), (0.5, ROPE), (1, ROPE_D))))
        ctx.set_line_width(w)
        ctx.stroke()
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 5:
            return
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        px_, py_ = -uy, ux
        ctx.set_source_rgba(*ROPE_D, 0.8)                          # twisted lay
        ctx.set_line_width(3)
        s = 0.0
        while s < L - w:
            cx, cy = x0 + ux * s, y0 + uy * s
            ctx.move_to(cx - px_ * w * 0.45, cy - py_ * w * 0.45)
            ctx.line_to(cx + px_ * w * 0.45 + ux * w * 0.5, cy + py_ * w * 0.45 + uy * w * 0.5)
            s += w * 0.55
        ctx.stroke()

    def draw_anchor(self, ctx, ring, ang):
        rx, ry = P(*ring)
        ctx.save()
        ctx.translate(rx, ry)
        ctx.rotate(-ang)                                          # local +y points down the axis
        ctx.scale(SC, SC)
        lw = 1.0 / SC
        ctx.new_path()
        # ring
        ctx.arc(0, 0, 0.11, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.09)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*mix(ANCH, ANCH_D, 0.3))
        ctx.set_line_width(0.05)
        ctx.stroke()
        # shank
        ctx.move_to(-0.07, 0.1)
        ctx.line_to(0.07, 0.1)
        ctx.line_to(0.10, 1.55)
        ctx.line_to(-0.10, 1.55)
        ctx.close_path()
        # arms: a thick arc from fluke to fluke under the crown
        ctx.new_sub_path()
        ctx.arc(0, 0.95, 0.72, math.radians(15), math.radians(165))
        ctx.arc_negative(0, 0.95, 0.56, math.radians(165), math.radians(15))
        ctx.close_path()
        # flukes
        for s in (-1, 1):
            fx, fy = s * 0.72 * math.cos(math.radians(15)), 0.95 + 0.72 * math.sin(math.radians(15))
            ctx.move_to(fx - s * 0.10, fy + 0.06)
            ctx.line_to(fx + s * 0.18, fy - 0.32)
            ctx.line_to(fx + s * 0.20, fy + 0.10)
            ctx.close_path()
        # stock (cross bar) with ball ends
        ctx.rectangle(-0.62, 0.30, 1.24, 0.11)
        for s in (-1, 1):
            ctx.new_sub_path()
            ctx.arc(s * 0.64, 0.355, 0.085, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(14 * lw)
        ctx.stroke_preserve()
        ctx.set_source(lin(-0.6, 0, 0.6, 1.6, ((0, mix(ANCH, CREAM, 0.25)), (0.5, ANCH), (1, ANCH_D))))
        ctx.fill()
        ctx.move_to(-0.03, 0.15)                                  # highlight down the shank
        ctx.line_to(-0.045, 1.45)
        ctx.set_source_rgba(1, 0.85, 0.75, 0.45)
        ctx.set_line_width(0.035)
        ctx.stroke()
        ctx.restore()

    def draw_sea(self, ctx, t, k, back):
        _, ys = P(0, SEA)
        amp = 6 + 10 * k
        if back:
            ctx.move_to(-200, ys)
            for x in range(-200, W + 240, 40):
                ctx.line_to(x, ys + amp * math.sin(x * 0.012 + t * 1.6))
            ctx.line_to(W + 240, H + 300)
            ctx.line_to(-200, H + 300)
            ctx.close_path()
            ctx.set_source(lin(0, ys, 0, H, ((0, SEA_C[0]), (1, SEA_C[1]))))
            ctx.fill()
            ctx.set_source_rgba(1.0, 0.7, 0.45, 0.35)               # sun path on the water
            for j in range(9):
                y = ys + 30 + j * 34
                w = 160 - 12 * j
                ctx.rectangle(820 - w / 2 + 20 * math.sin(t * 2 + j), y, w, 6)
            ctx.fill()
            return
        ctx.move_to(-200, ys + 26)                                  # near wave line in front of the anchor
        for x in range(-200, W + 240, 30):
            ctx.line_to(x, ys + 26 + amp * 0.8 * math.sin(x * 0.02 - t * 2.2))
        ctx.line_to(W + 240, H + 300)
        ctx.line_to(-200, H + 300)
        ctx.close_path()
        ctx.set_source_rgba(*SEA_C[0], 0.92)
        ctx.fill()
        ctx.move_to(-200, ys + 26)
        for x in range(-200, W + 240, 30):
            ctx.line_to(x, ys + 26 + amp * 0.8 * math.sin(x * 0.02 - t * 2.2))
        ctx.set_source_rgba(0.75, 0.95, 0.95, 0.5)
        ctx.set_line_width(4)
        ctx.stroke()

    def draw_splash(self, ctx, t):
        u = t - T_REVEAL - T_FALL
        if u < 0:
            return
        com = P0 + V0 * T_FALL + np.array([0.0, -0.5 * G * T_FALL ** 2])
        sx, _ = P(com[0], 0)
        _, ys = P(0, SEA)
        for dr in self.drops:
            x = dr["vx"] * u
            y = dr["vy"] * u - 0.5 * G * u * u
            if y < -0.1:
                continue
            px, py = sx + x * SC * 0.5, ys + 10 - y * SC * 0.5
            ctx.arc(px, py, dr["s"] * SC * 0.5, 0, TAU)
            ctx.set_source_rgba(0.85, 0.97, 1.0, 0.9)
            ctx.fill()
        for j in range(3):                                          # rings on the water
            rr = (60 + 260 * u) * (1 + 0.35 * j)
            a = max(0.0, 0.7 - 0.45 * u - 0.15 * j)
            if a <= 0:
                continue
            ctx.save()
            ctx.translate(sx, ys + 24)
            ctx.scale(1.0, 0.22)
            ctx.arc(0, 0, rr, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(0.9, 1.0, 1.0, a)
            ctx.set_line_width(6)
            ctx.stroke()

    def draw_fibres(self, ctx, t):
        bx, by = P(0, 0)
        for f in self.fibres:
            u = t - f["t0"]
            if u < 0 or u > 1.3:
                continue
            x = f["vx"] * u
            y = f["vy"] * u - 0.5 * 4.0 * u * u                     # light fibres drift down slowly
            px, py = bx + x * SC, by + 12 - y * SC
            L = f["l"] * SC
            a = f["rot"] + f["spin"] * u
            ctx.move_to(px - L / 2 * math.cos(a), py - L / 2 * math.sin(a))
            ctx.line_to(px + L / 2 * math.cos(a), py + L / 2 * math.sin(a))
            ctx.set_source_rgba(*DEAD_FIBRE, 1.0 - ramp(u, 0.8, 1.3))
            ctx.set_line_width(3)
            ctx.stroke()

    # ------------------------------------------------------------ text
    QY = 250.0
    CY = 1410.0
    CX = 320.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.06) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 840.0, 84.0)
            font.draw(ctx, self.QUESTION[0], W / 2, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
        if d > 0.06:
            a = ramp(d, 0.06, 0.16) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 840.0, 76.0)
            ctx.save()
            ctx.translate(W / 2, self.QY)
            ctx.scale(sc, sc)
            font.draw(ctx, self.WHY[0], 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = min(self.swing(t), ANSWER)
        age = t - SWING_STARTS[n - 1]
        pop = 1.0 + 0.10 * math.exp(-max(0.0, age) / 0.08)
        col = CREAM
        th, om, ten, nl = self.sim_at(t)
        left = self.strands(t) if d < 0 else int(SNAP["n"])
        sub1 = f"PULL {ten / 1000:.1f} kN"
        sub2 = f"ROPE HOLDS {left * S_STRAND / 1000:.1f} kN"
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
            sub1 = f"PULL {SNAP['T'] / 1000:.1f} kN"
        txt = f"SWING {n}"
        cut_age = self.last_cut_age(t)
        ctx.save()
        ctx.translate(self.CX, self.CY)
        ctx.scale(pop, pop)
        w = max(font.width(txt, 104), font.width(sub2, 42, 2.0), font.width("ROPE HOLDS 24.0 kN", 42, 2.0))
        rounded_rect(ctx, -w / 2 - 30, -100, w + 60, 216, 36)
        ctx.set_source_rgba(0.02, 0.08, 0.10, 0.55 * ta)
        ctx.fill()
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 300, (1.0, 0.85, 0.4), ta * 0.45)
            ctx.restore()
        font.draw(ctx, txt, 0, 0, 104, col, anchor="c", alpha=ta, stroke=INK, stroke_w=13, shadow=7)
        hot = clamp((ten - 9000.0) / 3000.0) if d < 0 else 1.0
        font.draw(ctx, sub1, 0, 52, 42, mix(TEAL, hex_rgb("#FFB070"), hot), anchor="c", alpha=ta, stroke=INK,
                  stroke_w=8, tracking=2.0)
        sub_col = mix(hex_rgb("#FF6A4A"), CREAM, clamp(cut_age / 0.6)) if d < 0 else hex_rgb("#FF6A4A")
        font.draw(ctx, sub2, 0, 98, 42, sub_col, anchor="c", alpha=ta, stroke=INK, stroke_w=8, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 41)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=13, gain=0.5)
        env = np.ones(n + tail)
        for c in CUT_T[3:] + [T_REVEAL]:                             # duck the bed into the later cuts and the snap
            i0, i1, i2 = int((c - 0.2) * sr), int((c - 0.15) * sr), int(c * sr)
            env[i0:i1] = np.minimum(env[i0:i1], np.linspace(1.0, 0.3, i1 - i0))
            env[i1:i2] = np.minimum(env[i1:i2], 0.3)
        bed *= env[:, None]
        for b in BOT_T:                                              # whoosh through the bottom of each swing
            if b < 0.25:
                continue
            k = clamp(b / T_REVEAL)
            sw = au.swept_noise(rng, 0.7, 400, 1400 + 800 * k)
            sw *= np.hanning(len(sw))
            side = 1 if self.sim_at(b + 0.05)[1] > 0 else -1
            au.place(fx, sw, b - 0.35, 0.10 + 0.06 * k, 0.5 * side)
            au.place(fx, au.glide(120, 85, 0.45, decay=0.25, harm=0.9), b - 0.1, 0.10 + 0.08 * k)  # rope groans
        for s in SWING_STARTS[1:]:                                   # creak at each turnaround
            if s >= T_REVEAL:
                continue
            k = clamp(s / T_REVEAL)
            au.place(fx, au.glide(380, 300, 0.25, decay=0.12, harm=0.6), s, 0.06 + 0.05 * k, rng.uniform(-0.3, 0.3))
        for j, c in enumerate(CUT_T):                                # a strand gives: twang plus crack
            k = (j + 1) / len(CUT_T)
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + 2 * (j % 5)), 0.6), c, 0.28 + 0.15 * k)
            au.place(fx, au.clap(rng, 0.10), c, 0.40 + 0.25 * k)
            au.place(fx, au.boom(rng, 0.5, 110.0, 50.0), c, 0.25 + 0.3 * k)
        T = T_REVEAL                                                 # the snap
        au.place(fx, au.clap(rng, 0.2), T, 1.0)
        au.place(fx, au.boom(rng, 1.2, 100.0, 38.0), T, 0.9)
        au.place(fx, au.pluck(au.hz(self.ROOT + 12), 1.0), T, 0.4)
        wh = au.swept_noise(rng, T_FALL, 1800, 700)
        au.place(fx, wh, T + 0.02, 0.18)
        sp = au.swept_noise(rng, 1.2, 3000, 600) * np.exp(-np.arange(int(1.2 * sr)) / sr / 0.35)
        au.place(fx, sp, T + T_FALL, 0.55)                           # splash
        au.place(fx, au.boom(rng, 0.9, 80.0, 35.0), T + T_FALL, 0.6)
        for j, off in enumerate((0, 3, 7, 12, 15)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + T_FALL + 0.1 + 0.05 * j, 0.18,
                     0.2 * (j - 2))
        for j, m_ in enumerate((60, 63, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.6 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.14) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "A Sharp Edge Saws Through This Anchor Rope, Swing by Swing"
        assert len(title) <= 60, len(title)
        cap = SNAP["n"] * S_STRAND / 1000
        desc = (
            "Comment the swing you think snaps it \U0001F447\n"
            f"A 900 kg (1,980 lb) ship anchor swings on an old 20-strand rope from a harbor crane. Where the rope "
            "leaves the crane it rubs over the sharp edge of a steel bracket, and every swing saws through a little "
            "more of it. Each strand holds about 1.2 kN. The pull on a swinging rope is highest at the bottom of the "
            "swing, because the rope has to hold the anchor's weight and also bend its path into a circle: "
            "T = m (g + v\u00b2/L), where L is the 3.5 m from the crane to the anchor's center. Here that is about 11.5 kN at the bottom against 8.8 kN hanging still. The rope's strength on screen drops by 1.2 kN with every strand the edge cuts. The rope "
            "fails on the first swing where that peak pull is more than the strands that are left can hold.\n"
            "Made by Predixel: ropes usually fail where they rub or bend, not in the middle, so I put "
            "the fight right at the edge. Every swing, cut and splash is computed in code, no camera, samples or "
            "stock clips.\n"
            "New physics question every day.\n"
            "#simulation #physics #anchor")
        pinned = "Which swing snaps it? Lock in your number before the first strand goes \u2693"
        for txt in (title, desc, pinned):
            assert ";" not in txt and f"SWING {ANSWER}" not in txt.upper() and f"{cap:.1f} kN" not in txt
        return dict(
            title=title,
            description=desc,
            tags=["anchor", "rope", "rope snap", "which swing", "pendulum", "physics", "physics simulation",
                  "prediction", "satisfying", "made with code", "simulation", "tension"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon crane, rope and anchor, "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
            assumptions=[
                "anchor 900 kg, pivot to center of mass 3.5 m, released at 32 degrees, 0.35 s before the clip starts",
                "air drag 0.5 x 1.225 kg/m3 x Cd 1.1 x 0.9 m2 x v^2, pendulum integrated at 2,400 steps per second",
                "rope pull T = m (g cos(theta) + L omega^2), about 8.8 kN hanging still, about 11.5 kN at the bottom",
                "20 strands, each breaks at 1.2 kN, rope snaps when T > strands left x 1.2 kN",
                "edge friction work = 0.4 x T x 2 cm of rope slip per radian of swing, 95 J saws through one strand",
                f"snapped on swing {ANSWER} at {SNAP['T'] / 1000:.2f} kN with {SNAP['n']} strands left "
                f"({cap:.1f} kN)",
                "rope stretch drawn as 6% of its length at full load (display only)",
            ],
        )
