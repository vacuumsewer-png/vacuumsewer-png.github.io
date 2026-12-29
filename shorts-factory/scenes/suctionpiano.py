"""SUCTION PIANO (SCALE family): how many suction cups does it take to lift a grand piano?

A concert grand stands on a stage under a crane. Suction cups are lowered on their own hoses one at a time and slap
onto the closed lid; the pump pulls the air out of each, and the dial of the crane scale climbs. The casters leave the
boards only when the summed pull of the cups beats the piano's weight (the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * piano: concert grand, 1,060 lb (480.8 kg) -> weight 4,715 N;
  * cup: 8 cm (3.15 in) across -> 50.3 cm^2; vacuum 80% of one atmosphere (101,325 Pa) -> 81.1 kPa;
  * pull per cup = 81.1 kPa x 50.3 cm^2 = 407 N = 91.6 lb;
  * cups needed = ceil(4,715 / 407) = ceil(11.57) = 12 (ANSWER). 11 cups pull 1,008 lb, still 52 lb short.
Assumptions: perfect seals on a smooth rigid lid strong enough to carry the load, straight vertical pull, no safety
factor. The cups are drawn larger than life. The seed only changes cosmetics (landing order, note drift). Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lighten, mix, \
    ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
LB = 0.45359237
G = 9.80665
PIANO_LB = 1060.0
PIANO_N = PIANO_LB * LB * G
CUP_D = 0.080
VAC = 0.80
P_ATM = 101325.0
CUP_N = VAC * P_ATM * math.pi / 4 * CUP_D ** 2
CUP_LB = CUP_N / (LB * G)
ANSWER = int(math.ceil(PIANO_N / CUP_N))

T_REVEAL = 22.4
SLAP = [0.22, 2.25, 4.3, 6.35, 8.35, 10.3, 12.2, 14.0, 15.75, 17.45, 19.1, 21.95]
assert len(SLAP) == ANSWER
EVAC = [0.9] * (ANSWER - 1)
# the last cup's vacuum ramp is timed so the total crosses the weight exactly at the reveal
_frac = (PIANO_N - (ANSWER - 1) * CUP_N) / CUP_N
EVAC.append((T_REVEAL - SLAP[-1]) / _frac)
APPROACH = [1.0] + [1.15] * (ANSWER - 2) + [2.5]


def vac(i, t):
    """Share of full pull of cup i at time t (linear pump-down)."""
    return clamp((t - SLAP[i]) / EVAC[i])


def pull_lb(t):
    return CUP_LB * sum(vac(i, t) for i in range(ANSWER))


# ---------------------------------------------------------------------- layout (screen px)
CX = 505.0
DIAL = (505.0, 600.0, 142.0)
MANI_Y = 806.0
FLOOR = 1478.0
LIFT = 92.0
# cup landing spots on the lid (x, y, perspective scale)
SPOTS = ([(x, 1003.0, 0.84) for x in (232, 350, 466)] +
         [(x, 1068.0, 0.92) for x in (222, 354, 486, 618)] +
         [(x, 1141.0, 1.0) for x in (238, 375, 512, 649, 786)])
ORDER = [9, 4, 11, 0, 7, 5, 2, 8, 6, 10, 3, 1]
CUPC = hex_rgb("#18E0D0")


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def vgrad(ctx, y0, y1, *stops):
    g = cairo.LinearGradient(0, y0, 0, y1)
    for p, c in stops:
        g.add_color_stop_rgb(p, *c)
    ctx.set_source(g)


def lid_path(ctx, dy=0.0):
    ctx.new_path()
    ctx.move_to(132, 1185 + dy)
    ctx.line_to(142, 975 + dy)
    ctx.curve_to(148, 925 + dy, 220, 908 + dy, 340, 912 + dy)
    ctx.curve_to(500, 915 + dy, 560, 950 + dy, 590, 990 + dy)
    ctx.curve_to(630, 1040 + dy, 720, 1030 + dy, 800, 1060 + dy)
    ctx.curve_to(875, 1090 + dy, 885, 1130 + dy, 880, 1185 + dy)
    ctx.close_path()


def draw_leg(ctx, x, y0, y1, w):
    g = cairo.LinearGradient(x - w, 0, x + w, 0)
    g.add_color_stop_rgb(0, 0.02, 0.02, 0.04)
    g.add_color_stop_rgb(0.32, 0.38, 0.40, 0.52)
    g.add_color_stop_rgb(0.55, 0.07, 0.07, 0.11)
    g.add_color_stop_rgb(1, 0.01, 0.01, 0.02)
    ctx.new_path()
    ctx.move_to(x - w, y0)
    ctx.line_to(x + w, y0)
    ctx.line_to(x + w * 0.45, y1 - 24)
    ctx.line_to(x - w * 0.45, y1 - 24)
    ctx.close_path()
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_line_width(5)
    ctx.set_source_rgb(0.62, 0.55, 0.85)
    ctx.stroke()
    vgrad(ctx, y1 - 28, y1 - 18, (0, (1.0, 0.86, 0.42)), (1, (0.55, 0.38, 0.10)))
    ctx.rectangle(x - w * 0.65, y1 - 28, w * 1.3, 12)
    ctx.fill()
    ctx.arc(x, y1 - 10, 11, 0, TAU)
    ctx.set_source_rgb(0.85, 0.66, 0.25)
    ctx.fill()


def draw_piano(ctx, t, strain):
    """Concert grand seen from the keyboard side, a little from above."""
    # rear leg, pedal lyre, front legs
    draw_leg(ctx, 368, 1250, FLOOR - 62, 24)
    ctx.set_line_width(13)
    ctx.set_source_rgb(0.10, 0.10, 0.15)
    for x in (468, 542):
        ctx.move_to(x, 1270)
        ctx.line_to(x + (505 - x) * 0.25, FLOOR - 62)
    ctx.stroke()
    rounded_rect(ctx, 442, FLOOR - 70, 126, 28, 8)
    ctx.set_source_rgb(0.08, 0.08, 0.12)
    ctx.fill()
    for x in (468, 505, 542):
        rounded_rect(ctx, x - 9, FLOOR - 48, 18, 25, 8)
        ctx.set_source_rgb(0.95, 0.76, 0.30)
        ctx.fill()
    draw_leg(ctx, 182, 1262, FLOOR, 34)
    draw_leg(ctx, 832, 1262, FLOOR, 34)
    # case sides (extruded lid shape)
    for dy in range(70, 0, -5):
        lid_path(ctx, dy)
        k = dy / 70
        ctx.set_source_rgb(*mix((0.17, 0.16, 0.26), (0.03, 0.03, 0.06), k))
        ctx.fill()
    lid_path(ctx, 70)
    ctx.set_line_width(5)
    ctx.set_source_rgb(0.56, 0.48, 0.82)
    ctx.stroke()
    # lid top: glossy black lacquer
    lid_path(ctx)
    vgrad(ctx, 910, 1190, (0, (0.30, 0.28, 0.45)), (0.5, (0.09, 0.09, 0.15)), (1, (0.15, 0.13, 0.22)))
    ctx.fill_preserve()
    ctx.save()
    ctx.clip_preserve()
    for off, wd, a in ((0, 70, 0.16), (130, 26, 0.12), (430, 100, 0.09)):
        x = 150 + off + 18 * math.sin(0.7 * t)
        ctx.new_path()
        ctx.move_to(x, 1200)
        ctx.line_to(x + 170, 900)
        ctx.line_to(x + 170 + wd, 900)
        ctx.line_to(x + wd, 1200)
        ctx.close_path()
        ctx.set_source_rgba(0.80, 0.78, 1.0, a)
        ctx.fill()
    ctx.restore()
    lid_path(ctx)
    ctx.set_line_width(7)
    ctx.set_source_rgb(0.78, 0.72, 1.0)
    ctx.stroke()
    # keybed and keys
    rounded_rect(ctx, 120, 1184, 772, 110, 10)
    vgrad(ctx, 1184, 1294, (0, (0.23, 0.21, 0.34)), (0.2, (0.07, 0.07, 0.12)), (1, (0.02, 0.02, 0.04)))
    ctx.fill_preserve()
    ctx.set_line_width(5)
    ctx.set_source_rgb(0.62, 0.55, 0.88)
    ctx.stroke()
    kx, kw, n = 158.0, 696.0, 29
    step = kw / n
    for i in range(n):
        j = 2.5 * strain * math.sin(t * 40 + i * 2.1) + 4.0 * strain * (hash1(i, math.floor(t * 8)) > 0.93)
        x = kx + i * step
        ctx.rectangle(x + 1.2, 1200 + j, step - 2.4, 56)
        vgrad(ctx, 1200, 1258, (0, (0.80, 0.79, 0.76)), (0.35, (1.0, 0.99, 0.95)), (1, (0.90, 0.88, 0.82)))
        ctx.fill()
    for i in range(n - 1):
        if i % 7 in (2, 6):
            continue
        j = 2.5 * strain * math.sin(t * 40 + i * 2.1)
        rounded_rect(ctx, kx + (i + 0.68) * step, 1198 + j, step * 0.64, 35, 3)
        vgrad(ctx, 1198, 1234, (0, (0.02, 0.02, 0.03)), (0.8, (0.18, 0.17, 0.22)), (1, (0.05, 0.05, 0.07)))
        ctx.fill()
    ctx.rectangle(150, 1192, 712, 8)
    ctx.set_source_rgb(0.80, 0.08, 0.16)
    ctx.fill()
    ctx.rectangle(150, 1270, 712, 5)
    ctx.set_source_rgb(0.95, 0.77, 0.32)
    ctx.fill()


def draw_cup(ctx, x, y, sc, v, ang=0.0):
    """Rubber suction cup; (x, y) = centre of its lip, v = vacuum share (flattens the skirt, pulls the knob up)."""
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(ang)
    ctx.scale(sc, sc)
    rx = 52 + 6 * v
    ctx.save()                                                   # lip
    ctx.scale(1.0, 0.36)
    ctx.arc(0, 0, rx, 0, TAU)
    ctx.restore()
    ctx.set_source_rgb(*darken(CUPC, 0.55))
    ctx.fill_preserve()
    ctx.set_line_width(4)
    ctx.set_source_rgb(0.01, 0.12, 0.13)
    ctx.stroke()
    top = -34 - 10 * v                                           # bell
    ctx.new_path()
    ctx.move_to(-rx + 4, -3)
    ctx.curve_to(-34, -12 + 6 * v, -24, top, -17, top)
    ctx.line_to(17, top)
    ctx.curve_to(24, top, 34, -12 + 6 * v, rx - 4, -3)
    ctx.curve_to(24, 15, -24, 15, -rx + 4, -3)
    ctx.close_path()
    g = cairo.LinearGradient(-rx, 0, rx, 0)
    g.add_color_stop_rgb(0, *darken(CUPC, 0.35))
    g.add_color_stop_rgb(0.3, *lighten(CUPC, 0.6))
    g.add_color_stop_rgb(0.55, *CUPC)
    g.add_color_stop_rgb(1, *darken(CUPC, 0.5))
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.01, 0.12, 0.13)
    ctx.stroke()
    g = cairo.LinearGradient(-15, 0, 15, 0)                      # chrome fitting
    g.add_color_stop_rgb(0, 0.45, 0.48, 0.55)
    g.add_color_stop_rgb(0.35, 1.0, 1.0, 1.0)
    g.add_color_stop_rgb(1, 0.35, 0.37, 0.45)
    rounded_rect(ctx, -14, top - 23, 28, 26, 5)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.05, 0.05, 0.1)
    ctx.stroke()
    ctx.restore()


def draw_note(ctx, x, y, sc, col, a):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(sc, sc)
    for pass_ in (0, 1):
        ctx.new_path()
        ctx.save()
        ctx.rotate(-0.35)
        ctx.scale(17, 12)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.rectangle(11, -58, 7, 58)
        ctx.move_to(18, -58)
        ctx.curve_to(24, -42, 46, -40, 36, -18)
        ctx.curve_to(36, -32, 28, -36, 18, -38)
        if pass_ == 0:
            ctx.set_line_width(9)
            ctx.set_source_rgba(0.06, 0.03, 0.12, a)
            ctx.stroke()
        else:
            ctx.set_source_rgba(col[0], col[1], col[2], a)
            ctx.fill()
    ctx.restore()


class Scene(ScaleScene):
    QUESTION = ("HOW MANY SUCTION CUPS", "LIFT A GRAND PIANO?")
    WHY = ("Air itself presses each cup", "down with about 92 pounds")
    T_TOTAL = 24.2
    T_REV = T_REVEAL
    HX = 505.0
    ROOT = 46
    EQ = ((50, -10.0), (120, -5.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t = [0.0] + SLAP + [T_REVEAL]
        self.ev_c = [0] + list(range(1, ANSWER + 1)) + [ANSWER]
        self.stats = self.base_drama(
            piano_lb=PIANO_LB, piano_n=round(PIANO_N), cup_d_cm=8.0, vacuum_share=VAC,
            pull_per_cup_n=round(CUP_N, 1), pull_per_cup_lb=round(CUP_LB, 1), exact_cups=round(PIANO_N / CUP_N, 3),
            lb_with_one_fewer=round((ANSWER - 1) * CUP_LB), short_with_one_fewer_lb=round(PIANO_LB - (ANSWER - 1) * CUP_LB),
            note="answer = ceil(weight / (vacuum x area)); the lift starts when the summed pull passes the weight")
        self.stats["last_count_before_reveal"] = "not shown (the dial shows pull, never a cup count)"

    # ------------------------------------------------------------ state
    def strain(self, t):
        return clamp(pull_lb(min(t, self.T_REV)) / PIANO_LB)

    def lift(self, t):
        d = t - self.T_REV
        if d <= 0:
            return 0.0
        return LIFT * ease_out_back(clamp(d / 0.95), 1.5)

    def needle(self, t):
        """Dial reading (lb): the pull with a springy overshoot after every slap, shivering near the limit."""
        v = pull_lb(t)
        for i, ts in enumerate(SLAP):
            u = t - ts
            if 0 < u < 1.8:
                v += 38 * math.exp(-u / 0.35) * math.sin(u * 17.0)
        if t < self.T_REV:
            q = clamp(v / PIANO_LB)
            v += 7 * q ** 4 * math.sin(t * 53.0)
            return min(v, PIANO_LB - 6)
        d = t - self.T_REV
        return PIANO_LB + 45 * math.exp(-d / 0.3) * abs(math.sin(d * 16))

    # ------------------------------------------------------------ backdrop: concert stage
    def draw_stage(self, ctx, t, k):
        vgrad(ctx, 0, 1400, (0, mix(hex_rgb("#120B2E"), hex_rgb("#230A22"), k)),
              (1, mix(hex_rgb("#35246B"), hex_rgb("#7A2C55"), k)))
        ctx.paint()
        # spotlights sweep faster and warmer as the pull builds
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        for j, x0 in enumerate((90, 990)):
            sgn = 1 if j == 0 else -1
            aim = CX - sgn * 90 + sgn * (150 - 110 * k) * math.sin(t * (0.8 + 0.1 * j) + 2.2 * j + 1.4 * t * k * 0.2)
            col = mix((0.45, 0.65, 1.0), (1.0, 0.74, 0.32), k)
            g = cairo.LinearGradient(x0, 120, aim, FLOOR)
            g.add_color_stop_rgba(0, *col, 0.34 + 0.2 * k)
            g.add_color_stop_rgba(1, *col, 0.07 + 0.08 * k)
            ctx.move_to(x0 - 22, 90)
            ctx.line_to(x0 + 22, 90)
            ctx.line_to(aim + 240 - 60 * k, FLOOR)
            ctx.line_to(aim - 240 + 60 * k, FLOOR)
            ctx.close_path()
            ctx.set_source(g)
            ctx.fill()
        ctx.restore()
        # curtains
        for side in (0, 1):
            for i in range(4):
                x = i * 34 - 20 if side == 0 else W - i * 34 - 24
                g = cairo.LinearGradient(x, 0, x + 46, 0)
                g.add_color_stop_rgb(0, 0.22, 0.02, 0.08)
                g.add_color_stop_rgb(0.45, 0.74 - 0.07 * i, 0.08, 0.18)
                g.add_color_stop_rgb(1, 0.20, 0.02, 0.08)
                sway = 7 * math.sin(t * 1.2 + i + 3 * side)
                ctx.move_to(x, 0)
                ctx.line_to(x + 46, 0)
                ctx.curve_to(x + 46 + sway, 600, x + 46 - sway, 1000, x + 46 + sway, 1400)
                ctx.line_to(x + sway, 1400)
                ctx.curve_to(x - sway, 1000, x + sway, 600, x, 0)
                ctx.set_source(g)
                ctx.fill()
        # wooden boards in perspective
        vgrad(ctx, 1370, H, (0, (0.36, 0.18, 0.09)), (0.25, (0.72, 0.44, 0.21)), (1, (0.22, 0.10, 0.05)))
        ctx.rectangle(0, 1370, W, H - 1370)
        ctx.fill()
        ctx.set_line_width(3)
        ctx.set_source_rgba(0.18, 0.07, 0.02, 0.75)
        for i in range(-9, 10):
            ctx.move_to(CX + i * 90, 1370)
            ctx.line_to(CX + i * 250, H)
        for y in (1370, 1420, 1500, 1620, 1790):
            ctx.move_to(0, y)
            ctx.line_to(W, y)
        ctx.stroke()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        ctx.translate(CX, 1450)
        ctx.scale(1.0, 0.22)
        glow(ctx, 0, 0, 620, mix((0.6, 0.7, 1.0), (1.0, 0.75, 0.35), k), 0.30 + 0.25 * k)
        ctx.restore()

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.draw_stage(ctx, t, k)
        jolt = 0.0
        for i, ts in enumerate(SLAP):
            u = t - ts
            if 0 <= u < 0.6:
                jolt = max(jolt, math.exp(-u / 0.12) * (0.4 + 0.6 * i / ANSWER))
        amp = 13.0 * jolt + (6.0 * ramp(t, 16.0, self.T_REV) ** 1.5 if d < 0 else 0.0)
        if 0 <= d < 0.7:
            amp += 18.0 * math.exp(-d / 0.17)
        ctx.save()
        z = 1.0 + 0.035 * ease_in_out(clamp(t / self.T_REV)) + 0.03 * (1 - ease_out(clamp(t / 0.9), 2))
        ctx.translate(CX, 1200)
        ctx.scale(z, z)
        ctx.translate(-CX + amp * math.sin(t * 87.0), -1200 + amp * math.cos(t * 69.0))
        self.draw_rig(ctx, t, k, d, res["font"])
        ctx.restore()
        if d >= 0:
            self.draw_confetti(ctx, d)
            a = math.exp(-d / 0.12)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, CX, 1440, 950, (1.0, 0.9, 0.65), 0.55 * a)
                ctx.restore()
        self.draw_question(ctx, res["font"], t, d)

    def draw_rig(self, ctx, t, k, d, font):
        s = self.strain(t)
        lift = self.lift(t)
        shiver = (s ** 4) * math.sin(t * 61.0) if d < 0 else 0.0
        stretch = 20.0 * s                                          # the rig is drawn up as the cable loads
        sway = 9.0 * math.sin(1.9 * t + 0.6) * (1 - 0.6 * s)
        if d > 0.2:
            sway = 14.0 * math.sin(3.4 * (d - 0.2)) * math.exp(-d / 2.5)
        my = MANI_Y - stretch - lift
        mx = CX + sway
        tilt = 0.006 * shiver + (0.014 * math.sin(3.4 * d - 0.6) * math.exp(-d / 2.0) if d > 0 else 0.0)
        # floor shadow shrinks once the piano is up
        ctx.save()
        ctx.translate(CX, FLOOR - 8)
        ctx.scale(1.0, 0.14)
        sh = 1.0 - 0.45 * clamp(lift / LIFT)
        g = cairo.RadialGradient(0, 0, 40, 0, 0, 470 * sh)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.70 * sh)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 470, 0, TAU)
        ctx.fill()
        ctx.restore()
        # piano
        ctx.save()
        ctx.translate(CX + 1.8 * shiver, 1200 - lift)
        ctx.rotate(tilt)
        ctx.translate(-CX, -1200)
        draw_piano(ctx, t, s ** 3 if d < 0 else math.exp(-d / 0.6))
        ctx.restore()
        self.draw_cups(ctx, t, mx, my, lift, tilt, s, d)
        # crane cable, scale and hook
        dx, dy, r = DIAL
        dx += sway * 0.5
        dy += -stretch * 0.5 - lift
        ctx.set_line_width(18)
        ctx.set_source_rgb(0.12, 0.12, 0.17)
        ctx.move_to(CX, -60)
        ctx.line_to(dx, dy - r)
        ctx.move_to(dx, dy + r)
        ctx.line_to(mx, my - 36)
        ctx.stroke()
        ctx.set_line_width(7)
        ctx.set_source_rgb(0.72, 0.75, 0.86)
        ctx.set_dash([9, 10], 40 * s + lift * 0.5)
        ctx.move_to(CX, -60)
        ctx.line_to(dx, dy - r)
        ctx.move_to(dx, dy + r)
        ctx.line_to(mx, my - 36)
        ctx.stroke()
        ctx.set_dash([])
        self.draw_hook(ctx, mx, my)
        self.draw_dial(ctx, font, t, dx, dy, r, s, d)
        self.draw_notes(ctx, t, lift)
        if 0 <= d < 1.1:                                            # dust off the boards as the casters leave
            for i in range(26):
                h1, h2 = hash1(i, 1.0), hash1(i, 2.0)
                base = (182, 832, 368)[i % 3]
                x = base + (h1 - 0.5) * 520 * ease_out(d / 1.1, 2)
                y = (FLOOR - (62 if i % 3 == 2 else 0)) - 90 * h2 * ease_out(d / 1.1, 2)
                rr = 18 + 60 * d * (0.5 + h2)
                g = cairo.RadialGradient(x, y, 0, x, y, rr)
                g.add_color_stop_rgba(0, 1.0, 0.88, 0.68, 0.5 * (1 - d / 1.1))
                g.add_color_stop_rgba(1, 1.0, 0.88, 0.68, 0)
                ctx.set_source(g)
                ctx.arc(x, y, rr, 0, TAU)
                ctx.fill()

    def cup_state(self, i, t, mx, my, lift, tilt):
        """(x, y, scale, vacuum, angle) of cup i, or None before it leaves the manifold."""
        x1, y1, sc = SPOTS[ORDER[i]]
        t0 = SLAP[i] - APPROACH[i]
        if t < t0 and i > 0:
            return None
        if t >= SLAP[i]:
            c, sn = math.cos(tilt), math.sin(tilt)
            rx, ry = x1 - CX, y1 - 1200
            x = CX + rx * c - ry * sn
            y = 1200 + rx * sn + ry * c - lift
            u = t - SLAP[i]
            squash = 0.22 * math.exp(-u / 0.12) * math.cos(u * 30)
            return x, y, sc * (1.0 + squash), vac(i, t), tilt
        u = clamp((t - t0) / APPROACH[i])
        if i == 0:
            u = clamp((t + APPROACH[i] - SLAP[i]) / APPROACH[i])
        if i == ANSWER - 1:                                       # the last one creeps down, hangs, then slams
            p = 0.62 * ease_out(clamp(u / 0.75), 2) + 0.38 * ease_in(clamp((u - 0.8) / 0.2), 2)
        else:
            p = ease_in_out(u)
        side = 1 if x1 > mx else -1
        arc = math.sin(math.pi * min(p, 1.0))
        wob = 14 * math.sin(t * 8 + i) * (1 - p)
        x = mx + (x1 - mx) * p + side * 105 * arc + wob
        y = (my + 45) + (y1 - my - 45) * p - 55 * arc
        return x, y, sc * (0.6 + 0.4 * ease_out(clamp(u * 3))), 0.0, side * 0.35 * arc + wob * 0.006

    def draw_cups(self, ctx, t, mx, my, lift, tilt, s, d):
        states = [(i, self.cup_state(i, t, mx, my, lift, tilt)) for i in range(ANSWER)]
        states = sorted([(i, p) for i, p in states if p is not None], key=lambda q: SPOTS[ORDER[q[0]]][1])
        for i, (x, y, sc, v, ang) in states:
            knob = (x + 56 * sc * math.sin(ang), y - (57 + 8 * v) * sc * math.cos(ang))
            slack = 1.0 - (0.35 * v + 0.65 * v * s)
            side = 1 if x > mx else -1
            start = (mx + clamp((x - mx) / 300, -1, 1) * 62, my + 20)
            c1 = (start[0] + side * (20 + 90 * slack), start[1] + 60 + 40 * slack)
            c2 = (knob[0] + side * 55 * slack, knob[1] - 70 - 20 * slack)
            ctx.new_path()
            ctx.move_to(*start)
            ctx.curve_to(*c1, *c2, *knob)
            ctx.set_line_width(14)
            ctx.set_source_rgb(0.07, 0.04, 0.06)
            ctx.stroke_preserve()
            ctx.set_line_width(8)
            ctx.set_source_rgb(*mix((1.0, 0.55, 0.14), (1.0, 0.84, 0.30), v))
            ctx.stroke_preserve()
            if t >= SLAP[i] and (v < 1 or d < 0):                 # air being drawn up the hose
                ctx.set_line_width(4)
                ctx.set_source_rgba(1, 1, 1, 0.85 if v < 1 else 0.20 + 0.45 * s)
                ctx.set_dash([7, 34], (t * (150 + 260 * s)) % 41)
                ctx.stroke_preserve()
                ctx.set_dash([])
            ctx.new_path()
            draw_cup(ctx, x, y, sc, v, ang)
            u = t - SLAP[i]
            if 0 <= u < 0.55:                                     # pop ring
                q = ease_out(u / 0.55)
                ctx.save()
                ctx.translate(x, y)
                ctx.scale(1.0, 0.45)
                ctx.arc(0, 0, 50 + 130 * q, 0, TAU)
                ctx.restore()
                ctx.set_line_width(11 * (1 - q) + 2)
                ctx.set_source_rgba(0.85, 1.0, 0.98, 1 - q)
                ctx.stroke()
                ctx.set_line_width(9)
                for j in range(8):
                    a = j * TAU / 8 + i
                    r0, r1 = 66 + 90 * q, 92 + 120 * q
                    ctx.move_to(x + r0 * math.cos(a), y - 25 + 0.6 * r0 * math.sin(a))
                    ctx.line_to(x + r1 * math.cos(a), y - 25 + 0.6 * r1 * math.sin(a))
                ctx.set_source_rgba(1.0, 0.9, 0.4, 1 - q)
                ctx.stroke()

    def draw_hook(self, ctx, mx, my):
        ctx.set_line_width(22)
        ctx.set_source_rgb(0.20, 0.12, 0.01)
        ctx.arc(mx, my - 26, 24, -1.9, 2.4)
        ctx.stroke()
        ctx.set_line_width(13)
        ctx.set_source_rgb(1.0, 0.76, 0.10)
        ctx.arc(mx, my - 26, 24, -1.9, 2.4)
        ctx.stroke()
        rounded_rect(ctx, mx - 86, my, 172, 44, 20)                  # vacuum manifold
        vgrad(ctx, my, my + 44, (0, (1.0, 0.93, 0.50)), (0.45, (0.98, 0.70, 0.08)), (1, (0.55, 0.32, 0.02)))
        ctx.fill_preserve()
        ctx.set_line_width(5)
        ctx.set_source_rgb(0.20, 0.12, 0.01)
        ctx.stroke()
        for x in (-52, 0, 52):
            ctx.arc(mx + x, my + 22, 8, 0, TAU)
            ctx.set_source_rgb(0.25, 0.16, 0.03)
            ctx.fill()

    def draw_dial(self, ctx, font, t, x, y, r, s, d):
        """The one gauge: a round crane scale showing lift in pounds against the piano's weight."""
        a0, a1 = math.pi * 0.75, math.pi * 2.25
        full = 1250.0

        def ang(v):
            return a0 + (a1 - a0) * clamp(v / full)

        pop = 1.0 + (0.12 * ease_out_back(clamp(d / 0.35), 2.5) - 0.07 * ramp(d, 0.35, 0.7) if d >= 0 else 0.0)
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(pop, pop)
        if d >= 0 or s > 0.7:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, 330, (1.0, 0.7, 0.2) if d >= 0 else (1.0, 0.25, 0.2),
                 0.5 if d >= 0 else (s - 0.7) * (0.7 + 0.4 * math.sin(t * (6 + 14 * s))))
            ctx.restore()
        ctx.arc(0, 8, r + 6, 0, TAU)
        ctx.set_source_rgba(0, 0, 0, 0.4)
        ctx.fill()
        ctx.arc(0, 0, r + 4, 0, TAU)                                 # brass bezel
        g = cairo.LinearGradient(-r, -r, r, r)
        g.add_color_stop_rgb(0, 1.0, 0.94, 0.62)
        g.add_color_stop_rgb(0.5, 0.86, 0.62, 0.16)
        g.add_color_stop_rgb(1, 0.42, 0.26, 0.05)
        ctx.set_source(g)
        ctx.fill()
        ctx.arc(0, 0, r - 13, 0, TAU)
        g = cairo.RadialGradient(-30, -40, 10, 0, 0, r)
        if d >= 0:
            g.add_color_stop_rgb(0, 0.28, 0.17, 0.42)
            g.add_color_stop_rgb(1, 0.08, 0.03, 0.15)
        else:
            g.add_color_stop_rgb(0, 1.0, 0.99, 0.95)
            g.add_color_stop_rgb(1, 0.82, 0.80, 0.76)
        ctx.set_source(g)
        ctx.fill()
        if d >= 0:
            font.draw(ctx, str(ANSWER), 0, 32, 168, GOLD, anchor="c", stroke=INK, stroke_w=14, shadow=7)
            font.draw(ctx, "CUPS", 0, 99, 56, CREAM, anchor="c", stroke=INK, stroke_w=9, tracking=3.0)
            ctx.restore()
            return
        v = self.needle(t)
        ctx.set_line_width(18)                                       # filled arc and the weight mark
        ctx.set_source_rgba(0.15, 0.15, 0.2, 0.18)
        ctx.arc(0, 0, r - 31, a0, a1)
        ctx.stroke()
        ctx.set_source_rgb(*mix((0.05, 0.66, 0.62), (0.95, 0.22, 0.18), clamp((v / PIANO_LB - 0.45) * 2)))
        ctx.new_path()
        ctx.arc(0, 0, r - 31, a0, max(a0 + 0.01, ang(v)))
        ctx.stroke()
        for i in range(26):
            a = ang(i * 50)
            r0 = r - (50 if i % 5 == 0 else 45)
            ctx.set_line_width(5 if i % 5 == 0 else 3)
            ctx.set_source_rgb(0.12, 0.10, 0.18)
            ctx.move_to(r0 * math.cos(a), r0 * math.sin(a))
            ctx.line_to((r - 40) * math.cos(a), (r - 40) * math.sin(a))
            ctx.stroke()
        am = ang(PIANO_LB)                                           # the line to beat
        ctx.set_line_width(12)
        ctx.set_source_rgb(0.80, 0.05, 0.10)
        ctx.move_to((r - 60) * math.cos(am), (r - 60) * math.sin(am))
        ctx.line_to((r - 8) * math.cos(am), (r - 8) * math.sin(am))
        ctx.stroke()
        an = ang(v)                                                  # needle
        ctx.save()
        ctx.rotate(an)
        ctx.move_to(-22, -9)
        ctx.line_to(r - 36, -2)
        ctx.line_to(r - 36, 2)
        ctx.line_to(-22, 9)
        ctx.close_path()
        ctx.set_source_rgb(0.86, 0.10, 0.14)
        ctx.fill()
        ctx.restore()
        ctx.arc(0, 0, 14, 0, TAU)
        ctx.set_source_rgb(0.14, 0.10, 0.2)
        ctx.fill()
        rounded_rect(ctx, -88, 30, 176, 74, 14)
        ctx.set_source_rgb(0.08, 0.05, 0.14)
        ctx.fill()
        font.draw(ctx, f"{int(round(pull_lb(t))):,} LB", 0, 88, 56, CREAM, anchor="c")
        font.draw(ctx, "NEED 1,060", 0, -34, 34, (0.62, 0.04, 0.10), anchor="c")
        ctx.restore()

    def draw_notes(self, ctx, t, lift):
        """Every slap shakes notes out of the piano: more and faster as the build goes on."""
        cols = ((0.30, 1.0, 0.92), (1.0, 0.84, 0.30), (1.0, 0.50, 0.70))
        extra = [18.1, 19.9, 20.5, 21.0, 21.45]
        for i, ts in enumerate(SLAP + extra + [T_REVEAL]):
            u = t - ts
            if u < 0 or u > 1.7:
                continue
            kk = clamp(ts / T_REVEAL)
            n = 18 if ts == T_REVEAL else int(2 + 8 * kk)
            for j in range(n):
                h1, h2, h3 = hash1(i + self.seed, j), hash1(j, i + 11), hash1(i + 5, j + 3)
                side = -1 if j % 2 else 1
                x = CX + side * (190 + 190 * h1) + side * (20 + 70 * h2) * u + 18 * math.sin(5 * u + 6 * h3)
                x += 24 * math.sin(9 * h1 + 3 * u)
                y = 1200 - lift - 40 * h3 - (150 + 260 * h2) * u
                if y < 760:
                    y = 760 - (760 - y) * 0.3
                a = clamp(1.0 - (u - 0.7) / 1.0) * clamp(u * 8)
                draw_note(ctx, x, y, 0.65 + 0.45 * h1, cols[(i + j) % 3], a)

    def draw_confetti(self, ctx, d):
        cols = ((0.30, 1.0, 0.92), (1.0, 0.84, 0.30), (1.0, 0.50, 0.70), (1.0, 1.0, 1.0))
        for j in range(90):
            h1, h2, h3 = hash1(j, 31.0), hash1(j, 47.0), hash1(j, 59.0)
            x0 = 120 if j % 2 else 890
            vx = (1 if j % 2 else -1) * (100 + 560 * h1)
            x = x0 + vx * (1 - math.exp(-d * 1.6)) / 1.6
            y = 1470 - (900 + 700 * h2) * (1 - math.exp(-d * 2.0)) / 2.0 + 260 * d * d
            ctx.save()
            ctx.translate(x, y)
            ctx.rotate(6 * h3 + d * 8 * (h1 - 0.5))
            ctx.rectangle(-9, -5, 18, 10 * abs(math.cos(d * 9 + 7 * h2)) + 2)
            ctx.set_source_rgb(*cols[j % 4])
            ctx.fill()
            ctx.restore()

    def draw_question(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 850.0, 96.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 246, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 246 + sz * 1.1, sz, hex_rgb("#4CF0E0"), anchor="c", alpha=aq,
                      stroke=INK, stroke_w=14, shadow=7)
        if d > 0.1:
            a = ramp(d, 0.1, 0.26)
            sz = self._fit(font, self.WHY, 850.0, 74.0)
            font.draw(ctx, self.WHY[0], self.HX, 222, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            font.draw(ctx, self.WHY[1], self.HX, 222 + sz * 1.17, sz, GOLD, anchor="c", alpha=a, stroke=INK,
                      stroke_w=12, shadow=6)

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Cup i-1: a rubber pop, the pump sucking it down (rising hiss), the piano strings humming one step higher,
        and a wooden creak that grows with the load."""
        c = i - 1
        sr = au.SR
        pop = au.glide(620 + 380 * k, 130, 0.11, decay=0.035, harm=0.5)
        slap = au.noise(rng, 0.06, 900, 6000) * np.exp(-np.arange(int(0.06 * sr)) / sr / 0.012)
        slap /= max(1e-9, np.abs(slap).max())
        dur = min(0.9, EVAC[c])
        n = int(dur * sr)
        hiss = au.swept_noise(rng, dur, 900 + 1200 * k, 3600 + 3000 * k, width=0.35)
        hiss *= np.linspace(0.2, 1.0, n) * np.minimum(1.0, (n - np.arange(n)) / (0.05 * sr))
        hiss /= max(1e-9, np.abs(hiss).max())
        out = [(pop, 0.48 + 0.15 * k, 0.0, 0.0), (slap, 0.30 + 0.2 * k, 0.0, 0.0), (hiss, 0.10 + 0.20 * k, 0.2, 0.05)]
        scale = (0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24, 27)
        for j, off in enumerate((0, 7, 12)[:1 + int(2.6 * k)]):          # strings ringing
            out.append((au.pluck(au.hz(self.ROOT + 12 + scale[c] + off), 0.9), 0.17 + 0.10 * k, -0.3 + 0.3 * j,
                        0.07 + 0.05 * j))
        if k > 0.15:
            tt = np.arange(int(0.5 * sr)) / sr
            f = 90 + 190 * k
            cr = au.glide(f, f * 1.35, 0.5, decay=0.25, harm=0.9) * (1 + 0.7 * np.sin(TAU * (22 + 26 * k) * tt))
            out.append((cr, 0.05 + 0.20 * k, -0.2, 0.35))
        m = int(7 * k * k)
        for j in range(m):                                              # rattling keys between slaps
            out.append((au.tick(1100 + 2000 * hash1(c, j), 0.04), 0.05 + 0.06 * k, 0.6 * (hash1(j, c) - 0.5),
                        0.6 + 1.2 * j / max(1, m)))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        for j, off in enumerate((0, 7, 12, 16, 19, 24, 28)):             # one huge piano chord
            au.place(fx, au.pluck(au.hz(self.ROOT + off), 1.7), T + 0.025 * j, 0.30, 0.25 * (j - 3) / 3)
        au.place(fx, au.boom(rng, 1.3, 105.0, 40.0), T, 0.40)
        wh = au.swept_noise(rng, 1.3, 350, 4200) * np.exp(-np.arange(int(1.3 * sr)) / sr / 0.45)
        au.place(fx, wh, T + 0.02, 0.45)
        for j, m_ in enumerate((70, 74, 77, 82)):
            au.place(fx, au.bell(au.hz(m_), 1.5), T + 0.3 + 0.08 * j, 0.11)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Will One More Suction Cup Finally Lift This Grand Piano?"
        assert len(title) <= 60 and str(ANSWER) not in title
        desc = (
            "Higher or lower than 20 cups? Lock in your number before the piano moves \U0001F447\n"
            "A concert grand stands on stage under a crane. Suction cups come down on their own hoses and slap onto "
            "the closed lid, one at a time. A pump draws the air out of each one, the crane scale climbs, the keys "
            "start to rattle, and the piano stays on the boards until the cups together out-pull its weight.\n"
            "The physics is air pressure times area. Assumptions: a 1,060 lb (480 kg) concert grand, cups 3.15 in "
            "(8 cm) across, 80% of a full vacuum (about 11.8 psi, 81 kPa, at sea level), perfect seals, a smooth lid "
            "strong enough to carry the load, a straight vertical pull and no safety factor. Each cup then pulls "
            "about 92 lb (407 N). The piano needs 11.57 cups, so it takes 12. With 11 it is still about 52 lb "
            "(24 kg) short. The cups are drawn larger than life. Real lifting needs a big safety margin, and real "
            "pianos are not moved by the lid.\n"
            "Made by Predixel: I picked the concert grand, the palm-size cups and the 80% vacuum. A coded 2D "
            "animation of a physics calculation. No footage, samples or stock media.\n"
            "#physics #simulation #satisfying")
        return dict(
            title=title,
            description=desc,
            tags=["suction cups", "grand piano", "air pressure", "vacuum", "how many suction cups", "lifting a piano",
                  "crane", "vacuum lifter", "physics", "physics simulation", "prediction", "satisfying",
                  "made with code", "simulation"],
            pinned_comment="Higher or lower than 20 suction cups? \U0001F447 And what should the cups try to lift "
                           "next?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon piano, crane scale and "
                                              "suction cups; nothing realistic that could be mistaken for real "
                                              "people, places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
