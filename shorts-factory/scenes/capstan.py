"""CAPSTAN (SCALE family): how many rope wraps until one hand holds a pickup truck?

A pickup hangs nose-up from a rope that goes around a fixed horizontal steel drum; one gloved hand holds the free end.
The rope is wound on turn by turn. The truck keeps slipping toward a birthday cake until the pull the hand must give
drops below what the hand can give. A gauge shows that needed pull (never the number of wraps) until the reveal.

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * truck 5,500 lb (2,500 kg); hand 45 lb (200 N); rope on steel friction mu = 0.30 (assumption);
  * capstan (Euler-Eytelwein) equation: T_load = T_hold x e^(mu x theta)  ->  pull needed = W / e^(mu theta);
  * theta_needed = ln(W / T_hold) / mu = 16.0 rad = 2.55 turns -> 3 full wraps (ANSWER = ceil);
  * 2 wraps still need 127 lb, 3 wraps need only 19 lb. Even counting an extra half turn where both ends hang down,
    2.5 turns need 49 lb, so 2 wraps would still not be enough.
The slipping is shown slowed down. The seed only changes cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_out, ease_out_back, glow, hex_rgb, lighten, mix, ramp, rounded_rect
from engine.scale import AMBER, CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
TRUCK_LB = 5500.0
HAND_LB = 45.0
MU = 0.30
TURNS_EXACT = math.log(TRUCK_LB / HAND_LB) / (MU * TAU)
ANSWER = int(math.ceil(TURNS_EXACT))
PER_TURN = math.exp(MU * TAU)


def need_lb(turns):
    return TRUCK_LB / math.exp(MU * TAU * turns)


T_STOP = 22.0
T_REVEAL = 22.4
KEY_T = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 20.0, T_STOP, T_REVEAL]
KEY_N = [0.25, 0.63, 0.99, 1.32, 1.63, 1.91, 2.17, 2.35, TURNS_EXACT, float(ANSWER)]
LURCH = [0.0, 1.65, 3.05, 4.45, 5.85, 7.25, 8.65, 10.0, 11.35, 12.65, 13.9, 15.15, 16.35, 17.45, 18.5, 19.5, 20.35,
         21.1, 21.75]
DROP_PX = 150.0


def turns(t):
    return float(np.interp(t, KEY_T, KEY_N))


_w = [math.log(need_lb(turns(x)) / HAND_LB) + 0.9 for x in LURCH]
_W = [DROP_PX * w / sum(_w) for w in _w]


def drop(t):
    """Truck slip (screen px) as stick-slip lurches with a small elastic rebound; fixed after the stop."""
    y = 0.0
    for tl, a in zip(LURCH, _W):
        u = t - tl
        if u <= 0:
            continue
        q = clamp(u / 0.75)
        y += a * (0.8 * ease_out(clamp(u / 0.22), 2) + 0.2 * q)
        if u < 1.2:
            y += 0.32 * a * math.exp(-u / 0.22) * math.sin(u * 19.0)
    return y


def kick_(t):
    """0..1 jolt envelope right after a lurch."""
    v = 0.0
    for tl in LURCH:
        if 0 <= t - tl < 0.8:
            v = max(v, math.exp(-(t - tl) / 0.18))
    return v


# ---------------------------------------------------------------------- layout (screen px)
DY = 730.0                 # drum axis height
DR = 62.0                  # drum radius
RR = 13.0                  # rope radius
X0 = 318.0                 # axial position where the load strand leaves the drum
PITCH = 76.0               # axial distance per wrap
TLEN = 505.0               # truck length on screen
TOP0 = 795.0               # truck nose at frame 0
CAKE_TOP = TOP0 + DROP_PX + TLEN + 85.0      # the bumper stops just above the candle flame
ROPE = hex_rgb("#E7B95C")


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def rope_path(ctx, pts, travel, r=RR):
    """A shaded twisted rope along a polyline; `travel` moves the twist marks (rope running)."""
    if len(pts) < 2:
        return

    def trace(dx=0.0, dy=0.0):
        ctx.new_path()
        ctx.move_to(pts[0][0] + dx, pts[0][1] + dy)
        for p in pts[1:]:
            ctx.line_to(p[0] + dx, p[1] + dy)

    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    trace()
    ctx.set_line_width(2 * r + 7)
    ctx.set_source_rgb(0.17, 0.10, 0.05)
    ctx.stroke()
    trace()
    ctx.set_line_width(2 * r)
    ctx.set_source_rgb(*darken(ROPE, 0.14))
    ctx.stroke()
    trace(-r * 0.25, -r * 0.2)
    ctx.set_line_width(r * 0.95)
    ctx.set_source_rgb(*lighten(ROPE, 0.18))
    ctx.stroke()
    # twist marks
    acc, step = 0.0, 21.0
    nxt = travel % step
    ctx.set_line_width(4.0)
    ctx.set_source_rgba(0.38, 0.22, 0.07, 0.85)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        while nxt <= acc + L:
            k = nxt - acc
            x, y = x0 + ux * k, y0 + uy * k
            ctx.move_to(x - uy * r * 0.85 - ux * 6, y + ux * r * 0.85 - uy * 6)
            ctx.line_to(x + uy * r * 0.85 + ux * 6, y - ux * r * 0.85 + uy * 6)
            nxt += step
        acc += L
    ctx.stroke()


def wheel(ctx, x, y, r):
    g = cairo.RadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r)
    g.add_color_stop_rgb(0, 0.30, 0.31, 0.34)
    g.add_color_stop_rgb(1, 0.03, 0.03, 0.04)
    ctx.arc(x, y, r, 0, TAU)
    ctx.set_source(g)
    ctx.fill()
    g = cairo.LinearGradient(x - r * 0.5, y - r * 0.5, x + r * 0.5, y + r * 0.5)
    g.add_color_stop_rgb(0, 0.97, 0.98, 1.0)
    g.add_color_stop_rgb(1, 0.42, 0.45, 0.52)
    ctx.arc(x, y, r * 0.55, 0, TAU)
    ctx.set_source(g)
    ctx.fill()
    ctx.set_source_rgb(0.25, 0.27, 0.32)
    for i in range(6):
        a = i * TAU / 6
        ctx.arc(x + math.cos(a) * r * 0.31, y + math.sin(a) * r * 0.31, r * 0.095, 0, TAU)
        ctx.fill()
    ctx.arc(x, y, r * 0.12, 0, TAU)
    ctx.fill()


def draw_pickup(ctx):
    """Side view pickup in local px: length 520, nose toward +x, y down, centred."""
    red = hex_rgb("#E02F2F")

    def body():
        ctx.new_path()
        ctx.move_to(-260, -18)
        ctx.line_to(-62, -18)                  # bed rail
        ctx.line_to(-58, -92)
        ctx.curve_to(-52, -108, -40, -112, -20, -112)
        ctx.line_to(58, -112)
        ctx.curve_to(76, -112, 86, -104, 94, -90)
        ctx.line_to(132, -34)
        ctx.line_to(232, -22)                  # hood
        ctx.curve_to(252, -18, 260, -8, 260, 8)
        ctx.line_to(260, 54)
        ctx.line_to(222, 54)
        ctx.arc_negative(163, 54, 59, 0, math.pi)
        ctx.line_to(-98, 54)
        ctx.arc_negative(-157, 54, 59, 0, math.pi)
        ctx.line_to(-260, 54)
        ctx.close_path()

    body()
    g = cairo.LinearGradient(0, -112, 0, 62)
    g.add_color_stop_rgb(0, *lighten(red, 0.42))
    g.add_color_stop_rgb(0.4, *red)
    g.add_color_stop_rgb(1, *darken(red, 0.45))
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(7)
    ctx.set_source_rgb(0.10, 0.03, 0.05)
    ctx.stroke()
    # windows
    for pts in (((-44, -96), (14, -96), (14, -38), (-46, -38)), ((28, -96), (66, -96), (112, -36), (28, -36))):
        ctx.new_path()
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        g = cairo.LinearGradient(-40, -96, 20, -30)
        g.add_color_stop_rgb(0, 0.80, 0.95, 1.0)
        g.add_color_stop_rgb(0.5, 0.30, 0.52, 0.68)
        g.add_color_stop_rgb(1, 0.10, 0.20, 0.32)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(0.08, 0.06, 0.09)
        ctx.stroke()
    ctx.set_source_rgba(0.12, 0.02, 0.03, 0.8)
    ctx.set_line_width(4)
    for x0, y0, x1, y1 in ((20, -26, 20, 46), (-60, -18, -60, 50), (122, -32, 108, 20)):
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
    ctx.stroke()
    ctx.set_source_rgba(1, 1, 1, 0.55)
    ctx.set_line_width(7)
    ctx.move_to(-244, -4)
    ctx.line_to(-72, -4)
    ctx.move_to(142, -19)
    ctx.line_to(226, -10)
    ctx.stroke()
    ctx.set_source_rgb(0.10, 0.08, 0.10)
    ctx.rectangle(-6, -22, 20, 7)
    ctx.fill()
    for x, y, w, h, c in ((240, -2, 18, 24, (1.0, 0.93, 0.55)), (-259, -8, 13, 28, (1.0, 0.45, 0.2))):
        rounded_rect(ctx, x, y, w, h, 5)
        ctx.set_source_rgb(*c)
        ctx.fill()
    for x, w in ((218, 54), (-272, 46)):                              # bumpers
        rounded_rect(ctx, x, 36, w, 26, 8)
        g = cairo.LinearGradient(0, 36, 0, 62)
        g.add_color_stop_rgb(0, 0.95, 0.97, 1.0)
        g.add_color_stop_rgb(1, 0.38, 0.41, 0.48)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(4)
        ctx.set_source_rgb(0.1, 0.1, 0.13)
        ctx.stroke()
    wheel(ctx, -157, 56, 50)
    wheel(ctx, 163, 56, 50)


def draw_hand(ctx, x, y, squeeze):
    """Gloved fist around the vertical rope at (x, y), forearm leaving to the lower right."""
    skin = hex_rgb("#C98B62")
    ctx.new_path()                                                    # forearm and sleeve
    ctx.move_to(x + 36, y - 34)
    ctx.curve_to(x + 120, y - 20, x + 240, y + 60, x + 420, y + 120)
    ctx.line_to(x + 420, y + 290)
    ctx.curve_to(x + 220, y + 210, x + 100, y + 110, x + 14, y + 76)
    ctx.close_path()
    g = cairo.LinearGradient(x + 100, y - 20, x + 40, y + 140)
    g.add_color_stop_rgb(0, *lighten(skin, 0.25))
    g.add_color_stop_rgb(1, *darken(skin, 0.38))
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(6)
    ctx.set_source_rgb(0.16, 0.07, 0.04)
    ctx.stroke()
    ctx.new_path()                                                    # sleeve
    ctx.move_to(x + 150, y + 6)
    ctx.line_to(x + 440, y + 105)
    ctx.line_to(x + 440, y + 320)
    ctx.line_to(x + 108, y + 140)
    ctx.close_path()
    g = cairo.LinearGradient(x + 200, y, x + 150, y + 190)
    g.add_color_stop_rgb(0, 0.36, 0.60, 0.95)
    g.add_color_stop_rgb(1, 0.08, 0.18, 0.42)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.03, 0.06, 0.16)
    ctx.stroke()
    glove = hex_rgb("#F2A81D")
    rounded_rect(ctx, x - 36, y - 62, 104, 150, 44)                   # palm
    g = cairo.RadialGradient(x - 5, y - 30, 8, x + 12, y + 10, 110)
    g.add_color_stop_rgb(0, *lighten(glove, 0.45))
    g.add_color_stop_rgb(1, *darken(glove, 0.4))
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(6)
    ctx.set_source_rgb(0.22, 0.11, 0.02)
    ctx.stroke()
    for i in range(4):                                                # curled fingers
        fy = y - 60 + i * 37
        rounded_rect(ctx, x - 55 - 3 * squeeze, fy, 88, 34, 17)
        g = cairo.LinearGradient(0, fy, 0, fy + 34)
        g.add_color_stop_rgb(0, *lighten(glove, 0.4))
        g.add_color_stop_rgb(1, *darken(glove, 0.28))
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(0.22, 0.11, 0.02)
        ctx.stroke()
    ctx.save()                                                        # thumb
    ctx.translate(x + 16, y - 60)
    ctx.rotate(0.45)
    rounded_rect(ctx, -52, -14, 88, 36, 18)
    ctx.set_source_rgb(*lighten(glove, 0.15))
    ctx.fill_preserve()
    ctx.set_source_rgb(0.22, 0.11, 0.02)
    ctx.stroke()
    ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY ROPE WRAPS", "TO HOLD THIS TRUCK?")
    WHY = ("Each full wrap multiplies", "your grip about 6.6 times")
    T_TOTAL = 24.2
    T_REV = T_REVEAL
    HX = 500.0
    ROOT = 41
    EQ = ((50, -10.0), (120, -5.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t = [0.0] + LURCH + [T_REVEAL]
        self.ev_c = [int(round(need_lb(turns(x)))) for x in self.ev_t]
        self.stats = self.base_drama(
            truck_lb=TRUCK_LB, hand_lb=HAND_LB, mu=MU, exact_turns=round(TURNS_EXACT, 3),
            grip_gain_per_turn=round(PER_TURN, 2),
            need_lb_by_wraps={str(n): round(need_lb(n), 1) for n in range(5)},
            need_lb_at_2p5_turns=round(need_lb(2.5), 1), truck_stops_s=T_STOP,
            note="capstan equation; answer = ceil(ln(W / T_hold) / (mu 2 pi)); slipping shown slowed down")

    # ------------------------------------------------------------ backdrop
    def draw_back(self, ctx, t):
        k = self.warmth(t)
        top = mix(hex_rgb("#123B4A"), hex_rgb("#3A1420"), k)
        bot = mix(hex_rgb("#2F7F86"), hex_rgb("#C45A34"), k)
        g = cairo.LinearGradient(0, 0, 0, 1700)
        g.add_color_stop_rgb(0, *top)
        g.add_color_stop_rgb(1, *bot)
        ctx.set_source(g)
        ctx.paint()
        ctx.set_source_rgba(0, 0, 0, 0.14)                             # corrugated wall
        for i in range(12):
            ctx.rectangle(i * 96 + 6, 0, 40, 1700)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.05)
        for i in range(12):
            ctx.rectangle(i * 96 + 48, 0, 8, 1700)
        ctx.fill()
        # work lamp cone, tightening and brightening with the build
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 420, 1080, 760, mix((0.75, 0.95, 1.0), (1.0, 0.72, 0.35), k), 0.12 + 0.34 * k)
        ctx.restore()
        # floor
        g = cairo.LinearGradient(0, 1660, 0, H)
        g.add_color_stop_rgb(0, 0.30, 0.31, 0.34)
        g.add_color_stop_rgb(1, 0.10, 0.10, 0.12)
        ctx.set_source(g)
        ctx.rectangle(0, 1668, W, H - 1668)
        ctx.fill()
        ctx.save()                                                     # hazard stripe
        ctx.rectangle(0, 1668, W, 30)
        ctx.clip()
        ctx.set_source_rgb(0.98, 0.78, 0.10)
        ctx.paint()
        ctx.set_source_rgb(0.08, 0.08, 0.09)
        for i in range(-1, 26):
            x = i * 48
            ctx.move_to(x, 1700)
            ctx.line_to(x + 24, 1700)
            ctx.line_to(x + 56, 1668)
            ctx.line_to(x + 32, 1668)
            ctx.close_path()
        ctx.fill()
        ctx.restore()

    def draw_frame_steel(self, ctx):
        for x in (92, 962):
            g = cairo.LinearGradient(x - 30, 0, x + 30, 0)
            g.add_color_stop_rgb(0, 0.16, 0.19, 0.24)
            g.add_color_stop_rgb(0.35, 0.55, 0.61, 0.70)
            g.add_color_stop_rgb(1, 0.10, 0.12, 0.16)
            ctx.set_source(g)
            ctx.rectangle(x - 28, DY - 40, 56, 1668 - DY + 40)
            ctx.fill()
            ctx.rectangle(x - 55, 1646, 110, 24)
            ctx.set_source_rgb(0.20, 0.23, 0.29)
            ctx.fill()

    def draw_drum(self, ctx, heat):
        g = cairo.LinearGradient(0, DY - DR, 0, DY + DR)
        g.add_color_stop_rgb(0, 0.38, 0.43, 0.50)
        g.add_color_stop_rgb(0.28, 0.93, 0.96, 1.0)
        g.add_color_stop_rgb(0.55, 0.52, 0.58, 0.67)
        g.add_color_stop_rgb(1, 0.13, 0.15, 0.20)
        ctx.set_source(g)
        ctx.rectangle(96, DY - DR, 862, 2 * DR)
        ctx.fill()
        for x in (96, 958):                                            # end flanges
            rounded_rect(ctx, x - 22, DY - DR - 22, 44, 2 * DR + 44, 16)
            ctx.set_source(g)
            ctx.fill_preserve()
            ctx.set_line_width(6)
            ctx.set_source_rgb(0.07, 0.09, 0.13)
            ctx.stroke()
            for dy in (-52, 0, 52):
                ctx.arc(x, DY + dy, 7, 0, TAU)
                ctx.set_source_rgb(0.16, 0.18, 0.23)
                ctx.fill()
        ctx.set_line_width(5)
        ctx.set_source_rgb(0.07, 0.09, 0.13)
        for dy in (-DR, DR):
            ctx.move_to(118, DY + dy)
            ctx.line_to(936, DY + dy)
        ctx.stroke()
        if heat > 0.01:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, X0 + 80, DY, 230, (1.0, 0.45, 0.10), 0.55 * heat)
            ctx.restore()

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        jolt = kick_(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        self.draw_back(ctx, t)
        amp = jolt * (5.0 + 13.0 * k) if t < T_STOP else 0.0
        amp += 16.0 * math.exp(-t / 0.3)                                # the first slip is under way on frame 0
        if 14.0 < t < T_STOP:
            amp += 4.5 * ramp(t, 14.0, T_STOP)
        if 0 <= d < 0.7:
            amp += 17.0 * math.exp(-d / 0.18)
        ctx.save()
        if amp > 0.05:
            ctx.translate(amp * math.sin(t * 91.0), amp * math.cos(t * 67.0))
        self.draw_machine(ctx, t, k, jolt, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.12)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, X0 + 120, DY, 1000, (1.0, 0.93, 0.75), 0.55 * a)
                ctx.restore()
        self.draw_question(ctx, res["font"], t, d)
        self.draw_gauge(ctx, res["font"], t, d)

    def draw_machine(self, ctx, t, k, jolt, d):
        n = turns(t)
        th = n * TAU
        dr = drop(t)
        slipping = t < T_STOP
        self.draw_frame_steel(ctx)
        # truck pose: swings from frame 0, swing grows with every jolt and settles after the stop
        sw = 0.030 * math.sin(2.6 * t + 1.2) + 0.022 * jolt * math.sin(17.0 * t)
        if t > T_STOP:
            sw *= math.exp(-(t - T_STOP) / 0.45)
        hx, hy = X0, TOP0 + dr
        # cake on a stool under the truck
        self.draw_cake(ctx, t, dr)
        # helix on the drum
        m = max(8, int(th * 22))
        us = np.linspace(0.0, th, m)
        R = DR + RR - 2
        xs = X0 + PITCH * us / TAU
        ys = DY - R * np.sin(us)
        zs = np.cos(us)
        run = dr * 1.0
        tip = (float(xs[-1]), float(ys[-1]))
        zt = float(zs[-1])
        # hand position: dragged toward the drum by every slip, then recovers
        tremble = (1.5 + 6.0 * k) * math.sin(t * 47.0) if slipping else 0.0
        hxh = 742.0 + 10.0 * math.sin(1.9 * t) + tremble
        hyh = 1120.0 - 62.0 * jolt * (1.0 if slipping else 0.0) + 8.0 * math.sin(3.1 * t) + 0.5 * tremble

        def free_pts():
            c1 = (tip[0] + 40, tip[1] + 130)
            c2 = (hxh - 14, hyh - 200)
            out = []
            for u in np.linspace(0, 1, 34):
                a, b, c, e = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
                out.append((a * tip[0] + b * c1[0] + c * c2[0] + e * hxh,
                            a * tip[1] + b * c1[1] + c * c2[1] + e * hyh))
            return out

        def segments(front):
            seg = []
            for x, y, z in zip(xs, ys, zs):
                if (z >= -0.02) == front:
                    seg.append((float(x), float(y)))
                else:
                    if len(seg) > 1:
                        yield seg
                    seg = []
            if len(seg) > 1:
                yield seg

        for seg in segments(False):
            rope_path(ctx, seg, -run, RR - 1)
        fz = clamp((zt + 0.25) / 0.5)
        if fz < 0.99:
            rope_path(ctx, free_pts(), -run)
        self.draw_drum(ctx, (jolt if slipping else 0.0) * (0.45 + 0.55 * k))
        for seg in segments(True):
            ctx.save()
            ctx.set_source_rgba(0, 0, 0, 0.28)
            ctx.set_line_width(2 * RR + 6)
            ctx.move_to(seg[0][0] + 10, seg[0][1] + 12)
            for p in seg[1:]:
                ctx.line_to(p[0] + 10, p[1] + 12)
            ctx.stroke()
            ctx.restore()
            rope_path(ctx, seg, -run)
        if fz > 0.01:
            ctx.push_group()
            rope_path(ctx, free_pts(), -run)
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(fz)
        # load strand and the truck
        ex = hx + math.sin(sw) * (hy - DY)
        rope_path(ctx, [(X0, DY), (ex, hy)], run)
        ctx.save()
        ctx.translate(ex, hy)
        ctx.rotate(sw)
        ctx.set_line_width(13)
        ctx.set_source_rgb(0.82, 0.85, 0.90)
        ctx.arc(0, 18, 21, -0.6, 4.2)                                  # hook
        ctx.stroke()
        ctx.translate(6, TLEN / 2 + 26)
        ctx.rotate(-math.pi / 2)
        ctx.scale(0.94, 1.08)
        draw_pickup(ctx)
        ctx.set_source_rgb(0.75, 0.78, 0.84)                           # tow strap eye at the nose
        ctx.set_line_width(12)
        ctx.move_to(278, -18)
        ctx.line_to(258, 40)
        ctx.move_to(278, -18)
        ctx.line_to(236, -22)
        ctx.stroke()
        ctx.restore()
        # free tail below the fist, then the fist
        tail = [(hxh, hyh)]
        for u in np.linspace(0.05, 1, 24):
            tail.append((hxh - 4 + 26 * math.sin(u * 4.2 + 2.0 * t) * u, hyh + 270 * u))
        rope_path(ctx, tail, -run)
        draw_hand(ctx, hxh, hyh, jolt)
        # effort ticks around the fist
        if slipping:
            a = 0.35 + 0.65 * max(jolt, k * 0.7)
            ctx.set_source_rgba(1, 0.95, 0.8, a)
            ctx.set_line_width(8)
            for ang in (-2.5, -2.9, 3.0, 2.6):
                r0 = 96 + 14 * jolt
                ctx.move_to(hxh + r0 * math.cos(ang), hyh + r0 * math.sin(ang))
                ctx.line_to(hxh + (r0 + 24 + 24 * k) * math.cos(ang), hyh + (r0 + 24 + 24 * k) * math.sin(ang))
            ctx.stroke()
        self.draw_sparks(ctx, t, k)
        if t >= T_STOP:
            u = t - T_STOP
            ctx.set_source_rgba(0.55, 1.0, 0.65, max(0.0, 1 - u / 0.7))
            ctx.set_line_width(10)
            ctx.arc(hxh, hyh, 80 + 330 * ease_out(clamp(u / 0.7), 2), 0, TAU)
            ctx.stroke()

    def draw_sparks(self, ctx, t, k):
        ctx.save()
        for i, tl in enumerate(LURCH):
            u = t - tl
            if u < 0 or u > 0.7:
                continue
            n = int(10 + 46 * (i / len(LURCH)))
            for j in range(n):
                h1, h2, h3 = hash1(i, j), hash1(j, i + 3), hash1(i + 9, j)
                x0 = X0 + PITCH * turns(tl) * h3
                ang = -math.pi * (0.05 + 0.9 * h1)
                v = 220 + 520 * h2
                x = x0 + math.cos(ang) * v * u
                y = DY - 40 + math.sin(ang) * v * u + 800 * u * u
                a = 1 - u / 0.7
                ctx.set_source_rgba(1.0, 0.65 + 0.3 * h2, 0.2, a)
                ctx.set_line_width(5)
                ctx.move_to(x, y)
                ctx.line_to(x - math.cos(ang) * v * 0.035, y - (math.sin(ang) * v + 1600 * u) * 0.035)
                ctx.stroke()
            for j in range(5):                                          # friction smoke
                h1, h2 = hash1(j, i + 20), hash1(i + 31, j)
                x = X0 + 150 * h1 + (h2 - 0.5) * 80 * u
                y = DY - 70 - 190 * u * (0.5 + h2)
                r = 22 + 90 * u
                g = cairo.RadialGradient(x, y, 0, x, y, r)
                g.add_color_stop_rgba(0, 0.92, 0.9, 0.86, (0.18 + 0.25 * k) * (1 - u / 0.7))
                g.add_color_stop_rgba(1, 0.92, 0.9, 0.86, 0)
                ctx.set_source(g)
                ctx.arc(x, y, r, 0, TAU)
                ctx.fill()
        ctx.restore()

    def draw_cake(self, ctx, t, dr):
        cx, top = X0 + 8, CAKE_TOP
        close = dr / DROP_PX
        ctx.save()                                                     # truck shadow gathering on the cake and floor
        ctx.translate(cx, 1668)
        ctx.scale(1.0, 0.13)
        g = cairo.RadialGradient(0, 0, 10, 0, 0, 230 - 70 * close)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.35 + 0.4 * close)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 240, 0, TAU)
        ctx.fill()
        ctx.restore()
        ctx.set_source_rgb(0.34, 0.20, 0.12)                           # little table
        ctx.rectangle(cx - 12, top + 100, 24, 1668 - top - 100)
        ctx.fill()
        rounded_rect(ctx, cx - 130, top + 90, 260, 22, 9)
        ctx.set_source_rgb(0.62, 0.40, 0.22)
        ctx.fill()
        for w, y0, h, c in ((200, top + 36, 56, "#FF7FA8"), (140, top - 6, 46, "#FFF1DC")):
            c = hex_rgb(c)
            g = cairo.LinearGradient(cx - w / 2, 0, cx + w / 2, 0)
            g.add_color_stop_rgb(0, *darken(c, 0.28))
            g.add_color_stop_rgb(0.35, *lighten(c, 0.3))
            g.add_color_stop_rgb(1, *darken(c, 0.35))
            rounded_rect(ctx, cx - w / 2, y0, w, h, 14)
            ctx.set_source(g)
            ctx.fill_preserve()
            ctx.set_line_width(5)
            ctx.set_source_rgb(0.28, 0.08, 0.12)
            ctx.stroke()
            for i in range(5):
                ctx.arc(cx - w / 2 + 20 + i * (w - 40) / 4, y0 + 7, 9, 0, TAU)
                ctx.set_source_rgb(1.0, 0.98, 0.95)
                ctx.fill()
        # candle: the flame flattens as the bumper comes down
        ctx.set_source_rgb(0.30, 0.75, 1.0)
        ctx.rectangle(cx + 38, top - 28, 14, 24)
        ctx.fill()
        fl = 1.0 - 0.6 * ramp(close, 0.8, 1.0)
        ctx.save()
        ctx.translate(cx + 45 + 3 * math.sin(t * 13), top - 32)
        ctx.scale((9 + 5 * (1 - fl)), 17 * fl * (1 + 0.12 * math.sin(t * 21)))
        ctx.arc(0, -0.5, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgb(1.0, 0.82, 0.2)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, cx + 45, top - 40, 90, (1.0, 0.7, 0.2), 0.5)
        ctx.restore()

    # ------------------------------------------------------------ text
    def draw_question(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 880.0, 96.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 258, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 258 + sz * 1.1, sz, AMBER, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=14, shadow=7)
        if d > 0.08:
            a = ramp(d, 0.08, 0.24)
            sz = self._fit(font, self.WHY, 880.0, 82.0)
            font.draw(ctx, self.WHY[0], self.HX, 258, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            font.draw(ctx, self.WHY[1], self.HX, 258 + sz * 1.18, sz, GOLD, anchor="c", alpha=a, stroke=INK,
                      stroke_w=12, shadow=6)

    def draw_gauge(self, ctx, font, t, d):
        """One gauge: the pull the hand must give, falling toward what one hand can give."""
        n = turns(t)
        need = need_lb(min(n, TURNS_EXACT) if t < self.T_REV else n)
        k = self.progress(t)
        x, y, w, h = 120.0, 418.0, 760.0, 200.0
        if d >= 0:
            pop = 0.86 + 0.14 * ease_out_back(clamp(d / 0.35), 2.5)
        else:
            pop = 1.0 + 0.035 * kick_(t)
        ctx.save()
        ctx.translate(x + w / 2, y + h / 2)
        ctx.scale(pop, pop)
        ctx.translate(-x - w / 2, -y - h / 2)
        rounded_rect(ctx, x, y + 8, w, h, 34)
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.fill()
        rounded_rect(ctx, x, y, w, h, 34)
        ctx.set_source_rgba(0.04, 0.06, 0.11, 0.90)
        ctx.fill_preserve()
        ctx.set_line_width(7)
        ctx.set_source_rgb(*(GOLD if d >= 0 else mix(CREAM, AMBER, k)))
        ctx.stroke()
        cx = x + w / 2
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, cx, y + h / 2, 430, (1.0, 0.72, 0.25), 0.28 + 0.3 * math.exp(-d / 0.3))
            ctx.restore()
            font.draw(ctx, f"{ANSWER} FULL WRAPS", cx, y + 146, 132, GOLD, anchor="c", stroke=INK, stroke_w=14,
                      shadow=7)
        else:
            font.draw(ctx, "PULL", x + 44, y + 66, 50, CREAM, tracking=2.0)
            font.draw(ctx, "NEEDED", x + 44, y + 120, 50, CREAM, tracking=2.0)
            col = mix((1.0, 0.36, 0.28), AMBER, clamp((k - 0.4) / 0.6))
            font.draw(ctx, f"{int(math.ceil(need - 0.02)):,} LB", x + w - 44, y + 122, 118, col, anchor="r",
                      stroke=INK, stroke_w=10)
            # log bar: from the whole truck down to one hand
            bx, by, bw, bh = x + 40, y + 144, w - 80, 38.0
            lo, hi = math.log(HAND_LB), math.log(TRUCK_LB)
            f = clamp((math.log(max(need, HAND_LB)) - lo) / (hi - lo))
            gw = bw * 0.22
            rounded_rect(ctx, bx, by, bw, bh, 18)
            ctx.set_source_rgb(0.18, 0.21, 0.28)
            ctx.fill()
            fw = gw + (bw - gw) * f
            rounded_rect(ctx, bx, by, fw, bh, 18)
            ctx.set_source_rgb(*col)
            ctx.fill()
            rounded_rect(ctx, bx, by, gw, bh, 18)
            ctx.set_source_rgb(0.27, 0.85, 0.46)
            ctx.fill()
            font.draw(ctx, "1 HAND: 45", bx + gw / 2, by + 31, 31, INK, anchor="c")
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each lurch: a rope creak, a gritty slip scrape on the drum and a chain-heavy thud; pitch and level rise."""
        sr = au.SR
        tt = np.arange(int(0.5 * sr)) / sr
        f = 120.0 * 2 ** (1.3 * k)
        cr = au.glide(f * 1.5, f, 0.5, decay=0.22, harm=0.9) * (1 + 0.7 * np.sin(TAU * (28 + 30 * k) * tt))
        sc = au.swept_noise(rng, 0.42, 2800 + 2200 * k, 900) * np.exp(-np.arange(int(0.42 * sr)) / sr / 0.13)
        sc /= max(1e-9, np.abs(sc).max())
        out = [(cr, 0.16 + 0.16 * k, 0.1, 0.0), (sc, 0.25 + 0.35 * k, -0.15, 0.0),
               (au.glide(110 + 60 * k, 60, 0.3, decay=0.1, harm=0.6), 0.35 + 0.2 * k, -0.2, 0.18),
               (au.tick(1700 + 900 * k, 0.05), 0.14 + 0.1 * k, 0.3, 0.03)]
        gap = (self.ev_t[i + 1] - t) if i + 1 < len(self.ev_t) else 0.5
        m = int(1 + 5 * k)
        for j in range(m):                                              # rope winding on: ratchet ticks
            dt = 0.35 + (gap - 0.4) * j / m
            out.append((au.marimba(au.hz(60 + int(18 * k) + 2 * j), 0.2), 0.05 + 0.06 * k, 0.35, dt))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, au.boom(rng, 0.9, 120.0, 50.0), T_STOP, 0.35)       # the rope bites: truck stops
        au.place(fx, au.tick(2600, 0.08), T_STOP, 0.4)
        au.place(fx, au.boom(rng, 1.4, 110.0, 40.0), T, 0.45)
        wh = au.swept_noise(rng, 1.2, 600, 5000) * np.exp(-np.arange(int(1.2 * sr)) / sr / 0.35)
        au.place(fx, wh, T, 0.45)
        for j, m_ in enumerate((65, 69, 72, 77, 81)):
            au.place(fx, au.bell(au.hz(m_), 1.6), T + 0.05 + 0.07 * j, 0.13)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "One Hand Is Losing to a Pickup Truck. Then the Rope Bites"
        assert len(title) <= 60 and str(ANSWER) not in title
        desc = (
            "Over or under 5 wraps? Call it before the truck hits the cake \U0001F447\n"
            "A pickup hangs nose-up from a rope that goes around a fixed steel drum, and one gloved hand holds the "
            "loose end. The rope keeps winding on. The truck keeps slipping toward a birthday cake until the pull "
            "the hand has to give drops to what one hand can give. The gauge shows that pull falling.\n"
            "The physics is the capstan equation: load = hand pull x e^(friction x wrap angle). Assumptions: a "
            "5,500 lb (2,500 kg) truck, a hand pull of 45 lb (200 N), rope on steel friction of 0.30, a drum that "
            "does not turn, and a rope that does not stretch or break. That needs 2.55 turns of contact, so it "
            "takes 3 full wraps. With 2 wraps the hand would need about 127 lb (565 N). With 3 it needs only about "
            "19 lb (86 N). Even if you count an extra half turn where both ends hang down, 2 wraps still need about "
            "49 lb. The slipping is shown slowed down. Do not try this with a real load.\n"
            "Made by Predixel: I picked the truck, the one-hand limit and the cake underneath. A coded 2D "
            "animation of a physics calculation. No footage, samples or stock media.\n"
            "#physics #simulation #satisfying")
        return dict(
            title=title,
            description=desc,
            tags=["capstan equation", "rope friction", "pickup truck", "rope wraps", "how many wraps", "friction",
                  "euler eytelwein", "mechanical advantage", "physics", "physics simulation", "prediction",
                  "satisfying", "made with code", "simulation"],
            pinned_comment="Over or under 5 wraps? \U0001F447 Bonus points if you can say what 4 wraps would let "
                           "you hold with one hand.",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon pickup, rope, drum, glove "
                                              "and cake; nothing realistic that could be mistaken for real people, "
                                              "places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
