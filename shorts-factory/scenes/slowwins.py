"""SLOW WINS (PARADOX family): which track wins, the straight ramp or the deep dip?

Two identical billiard balls (the yellow 1 and the blue 2) roll onto two tracks at the same speed. Both tracks start
at the same height and finish at the same height, 50 cm further on. The straight one is the shortest path. The other
one drops steeply, dips 27.5 cm below the finish and climbs back up. The straight ball pulls ahead at first, the dip
ball overtakes it after the bottom, then the straight ball closes in on the last climb. Shown at 45x slow motion
(the clock in the readout is the real race time). The finish order and the margin are computed (the reveal).

Model (constants stated here and in the description, the motion is computed from them, nothing is edited):
  * each ball is a solid sphere rolling without slipping along its track, so along the track
    a = (5/7) (g sin(theta) - c N), with N = g cos(theta) - k v^2 (k = curvature of the track, the bowl presses harder);
  * c = 0.005 rolling resistance (a hard, smooth track);
  * both balls enter at 0.57 m/s (1.3 mph), the tracks span 0.50 m, the start is 0.12 m above the finish;
  * the dip track is two smooth cubic pieces: 1.8 down per 1 across at the start, a bottom 0.275 m below the finish
    at 46% of the way across, and a climb that ends at 1.45 up per 1 across;
  * integrated at 20,000 steps per second of real time, then played 45x slower;
  * the dip shape was picked by the author to make it close. The race is computed.
Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, polygon, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- model (SI units)
G = 9.81
INCH = 0.0254
MPH = 0.44704
L = 0.50                      # horizontal span of both tracks (m)
H0 = 0.24 * L                 # start height above the finish (m)
DEPTH = 0.55 * L              # dip bottom below the finish (m)
UB = 0.46 * L                 # where the bottom is (m from the start)
S0, S1 = -1.8, 1.45           # dip track slope at the start and at the finish (rise per run)
V0 = 0.57                     # entry speed of both balls (m/s)
CRR = 0.005                   # rolling resistance
R = 0.028575                  # billiard ball radius (2.25 in diameter)
SLOW = 45                     # playback is 45x slower than real time
DT = 1 / 20000
NGRID = 6001


def herm(x0, y0, m0, x1, y1, m1, x):
    h = x1 - x0
    u = (x - x0) / h
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * y0 + (u ** 3 - 2 * u ** 2 + u) * h * m0 + (-2 * u ** 3 + 3 * u ** 2) * y1
            + (u ** 3 - u ** 2) * h * m1)


GX = np.linspace(0.0, L, NGRID)
Y_STRAIGHT = H0 * (1.0 - GX / L)
Y_DIP = np.where(GX <= UB, herm(0.0, H0, S0, UB, -DEPTH, 0.0, GX), herm(UB, -DEPTH, 0.0, L, 0.0, S1, GX))


class Track:
    """Centre path of the ball: arc length, slope angle and curvature along it."""

    def __init__(self, x, y):
        self.x, self.y = x, y
        dx, dy = np.diff(x), np.diff(y)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(dx, dy))])
        th = np.arctan2(-dy, dx)                                         # downhill angle, + when going down
        self.th = np.concatenate([th[:1], 0.5 * (th[1:] + th[:-1]), th[-1:]])
        self.k = np.gradient(self.th, self.s)                            # + on a crest, - in a bowl
        self.sin, self.cos = np.sin(self.th), np.cos(self.th)
        self.S = float(self.s[-1])

    def at(self, s):
        return (float(np.interp(s, self.s, self.x)), float(np.interp(s, self.s, self.y)),
                float(np.interp(s, self.s, self.th)))


def simulate(tr):
    t, pos, v, nmin = 0.0, 0.0, V0, 1e9
    ts, ps, vs = [0.0], [0.0], [V0]
    while pos < tr.S:
        sn = np.interp(pos, tr.s, tr.sin)
        cs = np.interp(pos, tr.s, tr.cos)
        k = np.interp(pos, tr.s, tr.k)
        n = G * cs - k * v * v
        nmin = min(nmin, n)
        assert n > 0, "ball would leave the track"
        v += 5.0 / 7.0 * (G * sn - CRR * n) * DT
        pos += v * DT
        t += DT
        assert v > 0
        ts.append(t)
        ps.append(pos)
        vs.append(v)
    t_fin = ts[-2] + (tr.S - ps[-2]) / (ps[-1] - ps[-2]) * DT          # exact crossing inside the last step
    return np.array(ts), np.array(ps), np.array(vs), t_fin, nmin


TR_S, TR_D = Track(GX, Y_STRAIGHT), Track(GX, Y_DIP)
ST_T, ST_P, ST_V, FIN_S, NMIN_S = simulate(TR_S)
DP_T, DP_P, DP_V, FIN_D, NMIN_D = simulate(TR_D)
WINNER = "DIP" if FIN_D < FIN_S else "STRAIGHT"
MARGIN = abs(FIN_S - FIN_D)                     # real seconds
T_REVEAL = SLOW * min(FIN_S, FIN_D)
T_TOTAL = round((T_REVEAL + 1.35) * 30) / 30


def _real_x(tr, T, P, tr_):
    return np.interp(np.interp(tr_, T, P), tr.s, tr.x)


_TT = np.linspace(0.0, min(FIN_S, FIN_D), 4001)
_LEAD = _real_x(TR_S, ST_T, ST_P, _TT) - _real_x(TR_D, DP_T, DP_P, _TT)     # + straight ahead (m, horizontal)
_I0 = int(np.argmax(_LEAD))
T_CROSS = SLOW * float(_TT[_I0 + int(np.argmax(_LEAD[_I0:] < 0))])
LEAD_S_MAX, T_LEAD_S = float(_LEAD.max()), SLOW * float(_TT[_I0])
LEAD_D_MAX, T_LEAD_D = float(-_LEAD.min()), SLOW * float(_TT[int(np.argmin(_LEAD))])
GAP_AT_FINISH = float(-_LEAD[-1])               # how far the straight ball is behind when the dip ball crosses (m)
T_BOTTOM = SLOW * float(np.interp(np.interp(UB, TR_D.x, TR_D.s), DP_P, DP_T))
V_MAX = float(DP_V.max())
T_BELOW = SLOW * float(np.interp(np.interp(float(np.interp(0.0, -Y_DIP[GX <= UB], GX[GX <= UB])), TR_D.x, TR_D.s),
                                 DP_P, DP_T))                            # the dip ball drops below the finish height
assert WINNER == "DIP" and 21.8 < T_REVEAL < 23.2 and 5.0 < T_CROSS < 15.0, (WINNER, T_REVEAL, T_CROSS)
assert T_LEAD_D < T_REVEAL - 1.0 and LEAD_D_MAX > GAP_AT_FINISH * 1.5


def state(t, which):
    """(x, y, angle, speed, arc length) of one ball at video time t. The picture freezes at the instant the first
    ball crosses the line (the reveal), so the gap stays readable."""
    tr, T, P, V, fin = (TR_S, ST_T, ST_P, ST_V, FIN_S) if which == 0 else (TR_D, DP_T, DP_P, DP_V, FIN_D)
    tr_ = min(clamp(t, 0.0, T_REVEAL) / SLOW, fin)
    s = float(np.interp(tr_, T, P))
    x, y, th = tr.at(s)
    return x, y, th, float(np.interp(tr_, T, V)), s


def lead_at(t):
    tr_ = clamp(t / SLOW, 0.0, min(FIN_S, FIN_D))
    return float(np.interp(tr_, _TT, _LEAD))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=WINNER)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgba(o, *(c if len(c) == 4 else (*c, 1.0)))
    return g


# ---------------------------------------------------------------------- look
SC = 1580.0                  # px per metre
X0, Y0 = 115.0, 724.0        # screen position of the finish height at the start line
BACK = -102.0                 # the straight track stands behind the dip track: drawn this much higher
TABLE_Y = 1292.0
YEL, YEL_D = hex_rgb("#FFD23F"), hex_rgb("#C98500")
BLU, BLU_D = hex_rgb("#3B7BFF"), hex_rgb("#0F2C86")
WALL_T, WALL_B = hex_rgb("#0E2A2A"), hex_rgb("#1B4A3E")
FELT, FELT_D = hex_rgb("#1F7A4A"), hex_rgb("#0B3B24")
WOOD, WOOD_D = hex_rgb("#7A4A26"), hex_rgb("#3A200E")
BRASS = hex_rgb("#E3B862")
TEAL = hex_rgb("#5FE0D8")
COLS = ((YEL, YEL_D, "1"), (BLU, BLU_D, "2"))


class Cam:
    """Slow push toward the finish, a little kick at the bottom of the dip and at the lead change."""

    def __init__(self, t):
        k = ease_in_out(clamp((t - 4.0) / (T_REVEAL - 4.0)))
        z = 1.0 + 0.03 * k + 0.04 * (1.0 - ease_out(clamp(t / 0.9), 2))
        for a, amp in ((T_BELOW, 0.016), (T_LEAD_S, 0.016), (T_BOTTOM, 0.012), (T_CROSS, 0.018)):
            u = t - a                                                    # short push in and back (keeps both ends in frame)
            if u > 0:
                z += amp * math.sin(min(u, 0.3) / 0.3 * math.pi * 0.5) * math.exp(-max(0.0, u - 0.3) / 1.2)
        self.z = z
        self.cx, self.cy = 500.0, lerp(820.0, 760.0, k)

    def p(self, x, y, back=False):
        sx, sy = X0 + x * SC, Y0 - y * SC + (BACK if back else 0.0)
        return self.cx + (sx - self.cx) * self.z, self.cy + (sy - self.cy) * self.z


class Scene(ScaleScene):
    QUESTION = ("WHICH TRACK WINS THE RACE?",)
    WHY = ("SPEED EARLY BEATS THE SHORTER PATH",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.30, 0.05)
    ROOT = 43
    EQ = ((50, -14.0), (120, -8.0), (300, -2.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (14000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, 2)
        rng = np.random.default_rng(23)
        self.motes = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.3, 1.0), rng.uniform(0, TAU))
                      for _ in range(70)]
        self.grain = [(rng.uniform(0, W), rng.uniform(TABLE_Y + 30, H), rng.uniform(60, 260)) for _ in range(40)]
        self.stats = dict(below_finish_video_s=round(T_BELOW, 2),
            seed=seed, score=1.0, valid=True, winner=WINNER,
            answer=f"the dip track, by {MARGIN:.3f} s",
            reveal_s=round(T_REVEAL, 3), slow_motion=SLOW,
            finish_real_s=dict(straight=round(FIN_S, 4), dip=round(FIN_D, 4)), margin_real_s=round(MARGIN, 4),
            margin_percent=round(100 * MARGIN / FIN_S, 2),
            gap_at_finish_in=round(GAP_AT_FINISH / INCH, 2),
            straight_max_lead_in=round(LEAD_S_MAX / INCH, 2), straight_max_lead_video_s=round(T_LEAD_S, 2),
            lead_change_video_s=round(T_CROSS, 2), dip_bottom_video_s=round(T_BOTTOM, 2),
            dip_max_lead_in=round(LEAD_D_MAX / INCH, 2), dip_max_lead_video_s=round(T_LEAD_D, 2),
            top_speed_mph=dict(straight=round(float(ST_V.max()) / MPH, 2), dip=round(V_MAX / MPH, 2)),
            path_length_m=dict(straight=round(TR_S.S, 4), dip=round(TR_D.S, 4)),
            min_normal_g=round(min(NMIN_S, NMIN_D) / G, 2),
            note="solid spheres rolling without slipping, a = 5/7 (g sin - c N), c = 0.005, both enter at 0.57 m/s")

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - T_REVEAL
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        c = Cam(t)
        heat = ease_in_out(clamp(t / T_REVEAL)) if d < 0 else 1.0
        shake = 0.0
        if d > 0:
            shake = 9.0 * math.exp(-d / 0.18)
        ctx.save()
        ctx.translate(shake * math.sin(t * 57.0), shake * math.cos(t * 43.0))
        self.draw_back(ctx, c, t, heat)
        if d >= 0:
            self.draw_flash(ctx, c, d)
        sts = [state(t, 0), state(t, 1)]
        self.draw_gates(ctx, c, t, d, back_only=True)                   # all posts sit behind the tracks and balls
        self.draw_gates(ctx, c, t, d, back_only=False)
        self.draw_track(ctx, c, TR_S, True, t)
        self.draw_trail(ctx, c, t, 0)
        self.draw_ball(ctx, c, sts[0], 0, True, t)
        self.draw_track(ctx, c, TR_D, False, t)
        self.draw_below(ctx, c, t)
        self.draw_trail(ctx, c, t, 1)
        self.draw_ball(ctx, c, sts[1], 1, False, t)
        self.draw_pulse(ctx, c, t, sts[1], 1, T_BELOW)
        self.draw_pulse(ctx, c, t, sts[0], 0, T_LEAD_S)
        self.draw_motes(ctx, t, heat)
        if d >= 0:
            self.draw_gap(ctx, c, t, d, sts[0], res["font"])
        ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_readout(ctx, res["font"], t, d)

    def draw_back(self, ctx, c, t, heat):
        ctx.set_source(lin(0, 0, 0, TABLE_Y, ((0, mix(WALL_T, hex_rgb("#2A1A10"), 0.35 * heat)),
                                             (1, mix(WALL_B, hex_rgb("#5A3A1E"), 0.30 * heat)))))
        ctx.rectangle(-40, -40, W + 80, TABLE_Y + 60)
        ctx.fill()
        for j in range(9):                                            # wall panel seams with a lit edge
            x = -60 + j * 150 + 0.0 * t
            ctx.rectangle(x, 0, 3, TABLE_Y)
            ctx.set_source_rgba(0, 0, 0, 0.22)
            ctx.fill()
            ctx.rectangle(x + 3, 0, 2, TABLE_Y)
            ctx.set_source_rgba(1, 1, 1, 0.04)
            ctx.fill()
        ctx.save()                                                    # pendant lamp pool of light, warms with the race
        ctx.set_operator(cairo.OPERATOR_ADD)
        fl = 1.0 + 0.02 * math.sin(t * 9.0)
        glow(ctx, 520, 640, 900 * fl, mix((0.85, 0.95, 0.85), (1.0, 0.78, 0.45), heat), 0.20 + 0.16 * heat)
        glow(ctx, 520, 360, 420, (1.0, 0.92, 0.75), 0.10 + 0.08 * heat)
        ctx.restore()
        z = c.z
        ty = c.cy + (TABLE_Y - c.cy) * z
        ctx.set_source(lin(0, ty, 0, ty + 70 * z, ((0, mix(FELT, (1, 0.9, 0.6), 0.10 * heat)), (1, FELT_D))))
        ctx.rectangle(-40, ty, W + 80, 70 * z)
        ctx.fill()
        ctx.set_source(lin(0, ty + 70 * z, 0, H, ((0, WOOD), (0.25, WOOD_D), (1, hex_rgb("#1A0E06")))))
        ctx.rectangle(-40, ty + 70 * z, W + 80, H)
        ctx.fill()
        ctx.rectangle(-40, ty + 70 * z, W + 80, 5)
        ctx.set_source_rgba(1.0, 0.85, 0.6, 0.35)
        ctx.fill()
        for x, y, w in self.grain:
            ctx.move_to(x - w / 2, y)
            ctx.curve_to(x - w / 6, y - 4, x + w / 6, y + 4, x + w / 2, y)
            ctx.set_source_rgba(0, 0, 0, 0.18)
            ctx.set_line_width(2.0)
            ctx.stroke()

    # ------------------------------------------------------------ tracks
    def rail_poly(self, c, tr, back, off0, off1, i0=0, i1=None, step=20):
        """Polygon between two offsets (m) under the ball centre path, along the normal."""
        i1 = len(tr.x) if i1 is None else i1
        idx = list(range(i0, i1, step)) + [i1 - 1]
        top, bot = [], []
        for i in idx:
            nx, ny = -tr.sin[i], -tr.cos[i]                              # unit normal pointing down from the path
            top.append(c.p(tr.x[i] + nx * off0, tr.y[i] + ny * off0, back))
            bot.append(c.p(tr.x[i] + nx * off1, tr.y[i] + ny * off1, back))
        return top + bot[::-1], top

    def draw_track(self, ctx, c, tr, back, t):
        col, cold, _ = COLS[0 if back else 1]
        dim = 0.78 if back else 1.0
        # posts down to the table (brass rods), behind the rail
        for xp in (0.10, 0.45, 0.88) if back else (0.07, 0.28, 0.46, 0.66, 0.90):
            i = int(xp * (NGRID - 1))
            nx, ny = -tr.sin[i], -tr.cos[i]
            a = c.p(tr.x[i] + nx * (R + 0.01), tr.y[i] + ny * (R + 0.01), back)
            b = (a[0], c.cy + (TABLE_Y + (-18 if back else 6) - c.cy) * c.z)
            if b[1] <= a[1]:
                continue
            w = (5.0 if back else 7.0) * c.z
            ctx.rectangle(a[0] - w / 2, a[1], w, b[1] - a[1])
            ctx.set_source(lin(a[0] - w / 2, 0, a[0] + w / 2, 0, ((0, mix(BRASS, INK, 0.55)), (0.4, mix(BRASS, (1, 1, 1),
                                                                                                   0.3 * dim)),
                                                                 (1, mix(BRASS, INK, 0.7)))))
            ctx.fill()
            ctx.save()
            ctx.translate(b[0], b[1])
            ctx.scale(3.0 * w, 0.9 * w)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(0.0, 0.05, 0.02, 0.45)
            ctx.fill()
        # soft shadow of the rail on the wall
        poly, _ = self.rail_poly(c, tr, back, R + 0.002, R + 0.030)
        ctx.save()
        ctx.translate(10 * c.z, 26 * c.z)
        polygon(ctx, poly)
        ctx.set_source_rgba(0, 0, 0, 0.22 if back else 0.30)
        ctx.fill()
        ctx.restore()
        # rail body: wood core with a colored aluminium lip
        poly, top = self.rail_poly(c, tr, back, R - 0.004, R + 0.020)
        polygon(ctx, poly)
        ctx.set_source(lin(0, Y0 - 300, 0, Y0 + 500, ((0, mix(WOOD, (1, 0.85, 0.6), 0.25 * dim)), (1, WOOD_D))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.2)
        ctx.stroke()
        poly, top = self.rail_poly(c, tr, back, R - 0.0015, R + 0.0055)
        polygon(ctx, poly)
        ctx.set_source_rgb(*mix(col, INK, 0.12 if not back else 0.30))
        ctx.fill()
        ctx.move_to(*top[0])
        for p in top[1:]:
            ctx.line_to(*p)
        ctx.set_source_rgba(1, 1, 1, 0.55 * dim)
        ctx.set_line_width(2.0)
        ctx.stroke()
        # tick marks every 5 cm along the rail (shows the speed as they pass)
        for xm in np.arange(0.05, L - 0.01, 0.05):
            i = int(xm / L * (NGRID - 1))
            nx, ny = -tr.sin[i], -tr.cos[i]
            a = c.p(tr.x[i] + nx * (R + 0.008), tr.y[i] + ny * (R + 0.008), back)
            b = c.p(tr.x[i] + nx * (R + 0.017), tr.y[i] + ny * (R + 0.017), back)
            ctx.move_to(*a)
            ctx.line_to(*b)
        ctx.set_source_rgba(1.0, 0.92, 0.75, 0.40 * dim)
        ctx.set_line_width(2.0)
        ctx.stroke()
        if back:
            self.draw_label(ctx, c, tr, True, 0.55, "STRAIGHT")
        else:
            self.draw_label(ctx, c, tr, False, (UB - 0.03) / L, "DIP")

    def draw_gates(self, ctx, c, t, d, back_only):
        """Start and finish posts span both tracks (shows the same start and finish height)."""
        sx = -(R + 0.009)                                                # start posts stand fully left of the balls
        if back_only:
            for x, y in ((sx, H0), (L, 0.0)):
                a = c.p(x, y + R * 2.6, True)
                b = c.p(x, y - R - 0.02, False)
                w = 8.0 * c.z
                ctx.rectangle(a[0] - w / 2, a[1], w, b[1] - a[1])
                ctx.set_source_rgba(0.06, 0.07, 0.08, 0.85)
                ctx.fill()
            return
        # finish: checkered strip, and a flag on top
        a = c.p(L, R * 2.6, True)
        b = c.p(L, -R - 0.02, False)
        w = 16.0 * c.z
        n = 14
        hseg = (b[1] - a[1]) / n
        for j in range(n):
            for m in range(2):
                ctx.rectangle(a[0] - w / 2 + m * w / 2, a[1] + j * hseg, w / 2, hseg + 0.5)
                ctx.set_source_rgba(*(((0.96, 0.96, 0.94) if (j + m) % 2 == 0 else (0.05, 0.05, 0.07))), 0.95)
                ctx.fill()
        ctx.rectangle(a[0] - w / 2, a[1], w, b[1] - a[1])
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.5)
        ctx.stroke()
        wave = math.sin(t * 5.0) * 6.0 * c.z
        fx, fy = a[0] + w / 2, a[1]
        ctx.move_to(fx, fy)
        ctx.curve_to(fx + 30 * c.z, fy - 10 * c.z + wave, fx + 50 * c.z, fy + 6 * c.z - wave, fx + 76 * c.z,
                     fy + wave * 0.5)
        ctx.line_to(fx + 76 * c.z, fy + 46 * c.z + wave * 0.5)
        ctx.curve_to(fx + 50 * c.z, fy + 52 * c.z - wave, fx + 30 * c.z, fy + 36 * c.z + wave, fx, fy + 46 * c.z)
        ctx.close_path()
        ctx.set_source(lin(fx, fy, fx + 76 * c.z, fy + 46 * c.z, ((0, hex_rgb("#FF5A4A")), (1, hex_rgb("#B0201A")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.0)
        ctx.stroke()
        # start: a brass block that both balls rolled off
        a = c.p(sx, H0 + R * 2.4, True)
        b = c.p(sx, H0 - R - 0.02, False)
        w = 12.0 * c.z
        rounded_rect(ctx, a[0] - w, a[1], w, b[1] - a[1], 3)
        ctx.set_source(lin(a[0] - w, 0, a[0], 0, ((0, mix(BRASS, INK, 0.5)), (0.5, BRASS), (1, mix(BRASS, INK, 0.4)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.0)
        ctx.stroke()

    # ------------------------------------------------------------ balls
    def draw_trail(self, ctx, c, t, which):
        col = COLS[which][0]
        back = which == 0
        if t > T_REVEAL:
            return
        for j in range(1, 9):
            tp = t - j * 0.09
            if tp < 0:
                break
            x, y, th, v, s = state(tp, which)
            if x > L:
                continue
            k = clamp((v - 0.9) / (V_MAX - 0.9))
            if k <= 0.02:
                continue
            nx, ny = math.sin(th), math.cos(th)
            px, py = c.p(x, y, back)
            g = cairo.RadialGradient(px, py, 0, px, py, R * SC * c.z)
            g.add_color_stop_rgba(0, col[0], col[1], col[2], 0.30 * k * (1 - j / 9))
            g.add_color_stop_rgba(1, col[0], col[1], col[2], 0.0)
            ctx.set_source(g)
            ctx.arc(px, py, R * SC * c.z, 0, TAU)
            ctx.fill()

    def draw_ball(self, ctx, c, st, which, back, t):
        x, y, th, v, s = st
        col, cold, num = COLS[which]
        px, py = c.p(x, y, back)
        r = R * SC * c.z
        # contact shadow on the rail
        ctx.save()
        ctx.translate(px + math.sin(th) * r * 0.9, py + math.cos(th) * r * 0.95)
        ctx.rotate(th)
        ctx.scale(r * 0.95, r * 0.22)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0, 0, 0, 0.45)
        ctx.fill()
        # body
        g = cairo.RadialGradient(px - 0.35 * r, py - 0.40 * r, 0.05 * r, px, py, 1.05 * r)
        g.add_color_stop_rgb(0, *mix(col, (1, 1, 1), 0.45))
        g.add_color_stop_rgb(0.45, *col)
        g.add_color_stop_rgb(1, *cold)
        ctx.arc(px, py, r, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        # the number spot rolls with the ball: rolling to the right turns it clockwise by s / R
        phi = s / R
        alpha = 0.55                                                     # spot sits this far off the view axis (rad)
        dd = r * math.sin(alpha)
        cx, cy = px + dd * math.cos(phi - 2.2), py + dd * math.sin(phi - 2.2)
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(phi - 2.2)
        ctx.scale(math.cos(alpha), 1.0)
        ctx.arc(0, 0, 0.46 * r, 0, TAU)
        ctx.set_source_rgb(0.98, 0.97, 0.93)
        ctx.fill()
        ctx.rotate(math.pi / 2)
        ctx.restore()
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(phi - 2.2 + math.pi / 2)
        ctx.scale(1.0, math.cos(alpha))
        self._font.draw(ctx, num, 0, 0.30 * r, 0.62 * r, INK, anchor="c")
        ctx.restore()
        # shading over the spot, then the hard highlight from the lamp
        g = cairo.RadialGradient(px - 0.3 * r, py - 0.35 * r, 0.6 * r, px, py, 1.02 * r)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.0)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.30)
        ctx.arc(px, py, r, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        ctx.save()
        ctx.translate(px - 0.36 * r, py - 0.42 * r)
        ctx.rotate(-0.6)
        ctx.scale(0.30 * r, 0.17 * r)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(1, 1, 1, 0.85)
        ctx.fill()
        ctx.arc(px, py, r, 0, TAU)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2.4)
        ctx.stroke()

    def draw_below(self, ctx, c, t):
        """Dashed finish-height line while the dip ball drops under it (the 5.9 s moment)."""
        a = ramp(t, T_BELOW - 0.5, T_BELOW - 0.2) * (1.0 - ramp(t, T_BELOW + 1.6, T_BELOW + 2.2))
        if a <= 0.01:
            return
        p0, p1 = c.p(0.0, 0.0), c.p(L, 0.0)
        ctx.save()
        ctx.set_dash([18.0, 12.0])
        ctx.move_to(*p0)
        ctx.line_to(*p1)
        ctx.set_source_rgba(1.0, 0.95, 0.8, 0.75 * a)
        ctx.set_line_width(3.5)
        ctx.stroke()
        ctx.restore()

    def draw_pulse(self, ctx, c, t, st, which, t0):
        u = t - t0
        if not 0.0 < u < 0.7:
            return
        x, y, th, v, s = st
        px, py = c.p(x, y, which == 0)
        r = R * SC * c.z * (1.15 + 1.1 * ease_out(u / 0.7, 2))
        ctx.arc(px, py, r, 0, TAU)
        ctx.set_source_rgba(*mix(COLS[which][0], (1, 1, 1), 0.4), 0.9 * (1.0 - u / 0.7))
        ctx.set_line_width(6.0 * (1.0 - u / 0.7) + 1.0)
        ctx.stroke()

    def draw_gap(self, ctx, c, t, d, st, font):
        """Bracket from the straight ball to the finish line, frozen at the crossing instant."""
        a = ramp(d, 0.08, 0.25) * self.tail(t)
        if a <= 0.01:
            return
        x, y, th, v, s = st
        px, py = c.p(x, y, True)
        fx = c.p(L, 0.0, True)[0]
        r = R * SC * c.z
        yb = py - r - 16
        ctx.move_to(px, yb + 12)
        ctx.line_to(px, yb)
        ctx.line_to(fx, yb)
        ctx.line_to(fx, yb + 12)
        ctx.set_source_rgba(*INK, a)
        ctx.set_line_width(9.0)
        ctx.stroke_preserve()
        ctx.set_source_rgba(*GOLD, a)
        ctx.set_line_width(4.0)
        ctx.stroke()
        font.draw(ctx, f"{GAP_AT_FINISH / INCH:.1f} IN BEHIND", fx - 14, yb - 18, 54, GOLD, anchor="r", alpha=a,
                  stroke=INK, stroke_w=9, shadow=4)

    def draw_label(self, ctx, c, tr, back, xf, text):
        i = int(xf * (NGRID - 1))
        off = R + 0.009
        nx, ny = -tr.sin[i], -tr.cos[i]
        px, py = c.p(tr.x[i] + nx * off, tr.y[i] + ny * off, back)
        ctx.save()
        ctx.translate(px, py)
        ctx.rotate(tr.th[i])
        self._font.draw(ctx, text, 0, 11 * c.z, 30 * c.z, CREAM, anchor="c", stroke=INK, stroke_w=5, tracking=2.0)
        ctx.restore()

    def draw_motes(self, ctx, t, heat):
        for x, y, dpt, ph in self.motes:
            px = (x * (W + 40) + 18 * math.sin(t * 0.7 + ph)) % (W + 40) - 20
            py = (y * 1300 - 22 * dpt * t + 1300) % 1300
            ctx.arc(px, py, 1.2 + 2.4 * dpt, 0, TAU)
            ctx.set_source_rgba(1.0, 0.92, 0.75, (0.10 + 0.22 * dpt) * (0.6 + 0.4 * heat))
            ctx.fill()

    def draw_flash(self, ctx, c, d):
        a = math.exp(-d / 0.14)
        if a < 0.01:
            return
        x, y = c.p(L, 0.0)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, x, y, 520, (0.55, 0.75, 1.0), 0.45 * a)
        ctx.set_source_rgba(1.0, 0.97, 0.92, 0.12 * math.exp(-d / 0.06))
        ctx.paint()
        ctx.restore()

    # ------------------------------------------------------------ text
    QY = 240.0
    HX = 475.0
    CX, CY = 475.0, 1424.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.44, self.T_TOTAL - 0.30)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.06) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 850.0, 92.0)
            font.draw(ctx, self.QUESTION[0], self.HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=14, shadow=7)
        if d > 0.06:
            a = ramp(d, 0.06, 0.16) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 860.0, 84.0)
            ctx.save()
            ctx.translate(self.HX, self.QY)
            ctx.scale(sc, sc)
            font.draw(ctx, self.WHY[0], 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=13, shadow=6)
            ctx.restore()

    def draw_readout(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        lead = lead_at(t)
        li = abs(lead) / INCH
        pop = 1.0
        if d >= 0:
            big, sub, col, icon = "DIP WINS", f"BY {MARGIN:.3f} S", GOLD, 1
            pop = 1.0 + 0.10 * ease_out_back(clamp(d / 0.3)) - 0.06 * ramp(d, 0.3, 0.7)
        else:
            if li < 0.05:
                big, col, icon = "EVEN", CREAM, None
            elif lead > 0:
                big, col, icon = f"STRAIGHT +{li:.1f} IN", YEL, 0
            else:
                big, col, icon = f"DIP +{li:.1f} IN", mix(BLU, (1, 1, 1), 0.35), 1
            sub = f"{t / SLOW:.3f} S   {SLOW}X SLOW MOTION"
            for a, amp in ((T_CROSS, 0.16), (T_BOTTOM, 0.07), (T_LEAD_S, 0.09), (T_BELOW, 0.07)):
                if t > a:
                    pop = max(pop, 1.0 + amp * math.exp(-(t - a) / 0.14))
        ctx.save()
        ctx.translate(self.CX, self.CY)
        ctx.scale(pop, pop)
        w = 500.0
        rounded_rect(ctx, -w / 2, -92, w, 158, 32)
        ctx.set_source_rgba(0.02, 0.06, 0.05, 0.70 * ta)
        ctx.fill()
        if d >= 0 or abs(t - T_CROSS) < 0.6:
            k = 1.0 if d >= 0 else math.exp(-abs(t - T_CROSS) / 0.2)
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -25, 300, (1.0, 0.85, 0.4) if d >= 0 else (0.45, 0.65, 1.0), ta * 0.35 * k)
            ctx.restore()
        tw = font.width(big, 1.0, 0.0)
        sz = min(70.0, 380.0 / tw)
        ix = 0.0
        if icon is not None:                                             # little ball icon: color is not the only cue
            bw = tw * sz
            ix = -bw / 2 - 34
            bc, bd, bn = COLS[icon]
            gg = cairo.RadialGradient(ix - 8, -38, 2, ix, -30, 28)
            gg.add_color_stop_rgb(0, *mix(bc, (1, 1, 1), 0.4))
            gg.add_color_stop_rgb(1, *bd)
            ctx.arc(ix, -30, 26, 0, TAU)
            ctx.set_source(gg)
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(2.5)
            ctx.stroke()
            ctx.arc(ix, -30, 12, 0, TAU)
            ctx.set_source_rgb(0.98, 0.97, 0.93)
            ctx.fill()
            font.draw(ctx, bn, ix, -23, 19, INK, anchor="c")
            ix = 22.0
        font.draw(ctx, big, ix, 0, sz, col, anchor="c", alpha=ta, stroke=INK, stroke_w=12, shadow=6)
        font.draw(ctx, sub, 0, 48, 37, TEAL, anchor="c", alpha=ta, stroke=INK, stroke_w=7, tracking=1.5)
        ctx.restore()

    def episode_resources(self, res):
        self._font = res["font"]

    def __getstate__(self):
        d = super().__getstate__()
        d.pop("_font", None)
        return d

    # ------------------------------------------------------------ sound (all synthesized)
    def audio(self):
        rng = np.random.default_rng(self.seed + 57)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, bpm0=92.0, bpm1=136.0, gain=0.5)
        tt = np.arange(n) / sr
        # rolling: a low rumble per ball, louder and brighter with speed, stops at the felt pad
        for which, pan in ((0, -0.35), (1, 0.35)):
            grid = np.arange(0, self.dur + 0.02, 0.01)
            vel = np.array([state(g, which)[3] for g in grid]) / V_MAX
            xs = np.array([state(g, which)[0] for g in grid])
            vel = np.where(grid > T_REVEAL, 0.0, vel)
            v = np.interp(tt, grid, vel)
            lo = au.bandpass(rng.standard_normal(n), 220, 800)
            hi = au.bandpass(rng.standard_normal(n), 1200, 4000)
            lo /= np.abs(lo).max()
            hi /= np.abs(hi).max()
            hum = np.sin(TAU * np.cumsum(70 + 110 * v) / sr)
            mono = (0.08 * lo + 0.05 * hi * v + 0.02 * hum) * (0.15 + 0.85 * v) ** 1.5
            fx[:n, 0] += mono * (1 - pan)
            fx[:n, 1] += mono * (1 + pan)
        # tick marks: a soft click as each ball passes one (every 5 cm across)
        for which, pan, f in ((0, -0.4, 2100.0), (1, 0.4, 1600.0)):
            tr, T, P = (TR_S, ST_T, ST_P) if which == 0 else (TR_D, DP_T, DP_P)
            for xm in np.arange(0.025, L - 0.005, 0.025):
                sm = float(np.interp(xm, tr.x, tr.s))
                tc = SLOW * float(np.interp(sm, P, T))
                if tc < T_REVEAL - 0.4:
                    au.place(fx, au.tick(f, 0.05), tc, 0.55, pan)
                    au.place(fx, au.clap(rng, 0.05), tc, 0.25, pan)
        # the dip ball drops below the finish height: a low swell and a pluck
        au.place(fx, au.swept_noise(rng, 0.9, 300, 1600), T_BELOW - 0.45, 0.20, 0.3)
        au.place(fx, au.pluck(au.hz(self.ROOT + 19), 0.6), T_BELOW, 0.22, 0.3)
        au.place(fx, au.clap(rng, 0.10), T_BELOW, 0.30)
        # the straight ball's lead stops growing: two high ticks
        for j in range(2):
            au.place(fx, au.tick(2600.0 - 500 * j, 0.07), T_LEAD_S + 0.13 * j, 0.40, -0.3)
        au.place(fx, au.pluck(au.hz(self.ROOT + 22), 0.6), T_LEAD_S, 0.20, -0.3)
        # bottom of the dip: whoosh and a low thump
        au.place(fx, au.swept_noise(rng, 1.4, 500, 3800), T_BOTTOM - 0.7, 0.30, 0.3)
        au.place(fx, au.boom(rng, 0.5, 110.0, 55.0), T_BOTTOM, 0.45)
        # lead change: rising sting
        au.place(fx, au.glide(380.0, 1150.0, 0.32, decay=0.25, harm=0.3), T_CROSS - 0.05, 0.22, 0.3)
        for j, off in enumerate((0, 7, 12)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + off), 0.6), T_CROSS + 0.06 * j, 0.22, 0.2 * (j - 1))
        au.place(fx, au.clap(rng, 0.14), T_CROSS, 0.45)
        beat = T_REVEAL - 3.0                                         # heartbeat on the final climb
        while beat < T_REVEAL - 0.1:
            for dt_, g in ((0.0, 0.6), (0.17, 0.4)):
                au.place(fx, au.boom(rng, 0.3, 120.0, 60.0), beat + dt_, g)
                au.place(fx, au.tick(420.0, 0.08), beat + dt_, 0.25 * g)
            beat += 0.55
        T = T_REVEAL
        au.place(fx, au.boom(rng, 0.9, 120.0, 45.0), T, 1.0)
        au.place(fx, au.clap(rng, 0.2), T, 0.9)
        au.place(fx, au.bell(au.hz(self.ROOT + 36), 1.0), T, 0.30)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 1.2), T + 0.25 + 0.07 * j, 0.22, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 41), 0.35), self.T_TOTAL - 0.6 + 0.11 * j, 0.12)
        mix_ = au.reverb(fx, rng, decay=0.9, wet=0.14) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (2.6 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Straight Ramp or Deep Dip? Only One Ball Can Win"
        assert len(title) <= 60, len(title)
        desc = (
            "Which track wins? Comment STRAIGHT or DIP before the finish \U0001F447\n"
            f"Two identical billiard balls, the yellow 1 and the blue 2, roll onto two tracks at the same {V0:.2f} m/s "
            f"({V0 / MPH:.1f} mph). Both tracks start {100 * H0:.0f} cm ({H0 / INCH:.1f} in) above the finish and end "
            f"{100 * L:.0f} cm ({L / INCH:.1f} in) further on. One is "
            f"a straight ramp, the shortest path. The other drops steeply, dips {100 * DEPTH:.1f} cm "
            f"({DEPTH / INCH:.1f} in) below the finish and "
            f"climbs back up, so its path is {100 * (TR_D.S / TR_S.S - 1):.0f}% longer.\n"
            "The model: each ball is a solid sphere rolling without slipping, so along the track it speeds up at 5/7 "
            "of (g times the sine of the slope, minus a rolling resistance of 0.005 times the force pressing it onto "
            f"the track). The model assumes a grippy track, so neither ball ever skids. The race is computed 20,000 steps per second and shown {SLOW}x slower. The clock in the readout "
            "is the real race time. The picture freezes the moment the first ball crosses the line.\n"
            "Made by Predixel: a coded simulation. I picked the shape of the dip to make it close, the math decided "
            "the rest. Every frame and every sound is generated in code, with no footage, samples or stock media. "
            "The glow, the flag, the trails, the camera zoom and the shake are for show.\n"
            "New question every day. Tomorrow: another physics question.\n"
            "#physics #simulation #race")
        pinned = "Be honest, which track did you pick before the halfway mark? \U0001F3B1"
        for txt in (title, desc, pinned):
            low = txt.lower()
            assert ";" not in txt and "dip wins" not in low and "straight wins" not in low and "faster" not in low
            assert f"{MARGIN:.3f}" not in txt
        return dict(
            title=title, description=desc,
            tags=["race", "billiard balls", "physics", "physics simulation", "which is faster",
                  "prediction", "gravity", "rolling ball", "simulation", "slow motion", "marble race"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of two cartoon billiard balls on toy "
                                              "tracks, nothing realistic that could be mistaken for real people, "
                                              "places or events.",
            answer=f"the dip track, by {MARGIN:.3f} s (real time)", seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "billiard balls 57.15 mm (2.25 in), solid spheres rolling without slipping on the ball-centre path",
                "a = 5/7 (g sin(theta) - 0.005 N), N = g cos(theta) - curvature x v^2 (m/s2), g = 9.81",
                f"both balls enter at {V0} m/s, tracks {L} m across, start {H0:.3f} m above the finish",
                f"dip track: two cubic pieces, slope -1.8 at the start, bottom {DEPTH:.3f} m below the finish at {UB:.3f} m "
                "across (flat there), slope +1.45 at the finish",
                f"finish times {FIN_S:.4f} s (straight) and {FIN_D:.4f} s (dip), margin {MARGIN:.4f} s, "
                f"integrated at 20,000 steps per second, shown {SLOW}x slower",
                "the dip shape was chosen by the author to make it close, the race is computed",
                "flag, glow, trails, camera zoom and shake are display only, both balls freeze on screen at the "
                "instant the first one crosses the line",
            ])
