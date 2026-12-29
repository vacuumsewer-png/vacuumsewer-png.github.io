"""PULLEY CAR (SCALE family, mechanical advantage with friction): how many pulleys let one kid lift a car?

Front view of a 1,200 kg hatchback in a garage at night, under a yellow steel gantry. A block and tackle hangs from the
beam to the car's roof cradle. A 30 kg kid hangs off the free rope end with full body weight, feet off the floor, and
bounces on it. Pulleys keep arriving, the rope turns into a curtain of strands, the car rises on its springs and rocks
every time the kid jerks the rope, but its wheels stay on the floor until the honest statics says it lifts (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * kid pull F = 30 kg x 9.81 = 294.3 N, car weight W = 1,200 kg x 9.81 = 11,772 N;
  * n pulleys, n rope parts holding the load, the free end comes off the fixed block straight down to the kid;
  * every pulley passes on 98% of the rope tension (ball-bearing sheave, eta = 0.98, stated simplification), so the
    parts carry F eta, F eta^2, ... and the hook gets F x eta (1 - eta^n) / (1 - eta);
  * ANSWER = smallest n with that >= W -> 84. Without friction it is W / F = 40 exactly, and even endless pulleys
    cap the kid at eta / (1 - eta) = 49 times their weight, so friction more than doubles the count.
Before the answer the hook carries F x MA(n): the body rises on its springs in proportion, the tyres unsquash, the
wheels stay down. Pulleys on screen are thinned (1:1 up to 10, then log-scaled), the counter shows every pulley.
The strands are spaced so the moving block always hangs centred over the car. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
M_KID, M_CAR, ETA = 30.0, 1200.0, 0.98
F_KID, W_CAR = M_KID * G, M_CAR * G


def ma(n):
    """Mechanical advantage of n pulleys / n rope parts with efficiency ETA per pulley (continuous in n)."""
    return ETA * (1.0 - ETA ** n) / (1.0 - ETA)


ANSWER = next(n for n in range(1, 1000) if F_KID * ma(n) >= W_CAR)
WEIGHT_ONLY = W_CAR / F_KID
CAP = ETA / (1.0 - ETA)
assert ANSWER == 84 and round(WEIGHT_ONLY, 6) == 40.0 and round(CAP) == 49
assert F_KID * ma(ANSWER - 1) < W_CAR

T_REVEAL = 23.0
T_TOTAL = 24.2

S = 330.0                         # px per metre for the car and the kid
GROUND = 1500.0                   # where the tyres touch the floor
XC = 552.0                        # car centre (and the moving block's hook)
XK = 165.0                        # the kid's rope (free end)
BEAM_Y = 560.0                    # top of the gantry beam
UB_Y = 606.0                      # underside of the fixed block's bar
RING0 = GROUND - 1.76 * S         # cradle ring at rest
HAND_Y = GROUND - 0.35 * S - 1.55 * S
RCAP = 95.0                       # largest pulley radius on screen
N_START = 3                       # pulleys already rigged on frame 0
VPX, VPY = 540.0, 900.0           # vanishing point of the floor
WALL_Y = 1236.0                   # floor meets back wall
SAG = 0.12 * S                    # body rise when the springs are fully unloaded
JOLT = 0.085 * S                  # how far a kid's jerk heaves the body
CLEAR = 0.26 * S                  # wheels off the floor after the reveal
ONE_TO_ONE = 10
M_SLOTS = 26
LURCHES = (-0.05, 1.7, 3.5, 5.2, 6.6, 8.0, 9.3, 10.6, 11.8, 12.9, 14.0, 15.0, 15.9, 16.8, 17.6, 18.4, 19.1, 19.8, 20.5,
           21.2, 21.8, 22.35)

CAR, CAR_HI, CAR_LO = hex_rgb("#E5322C"), hex_rgb("#FF7A62"), hex_rgb("#7E1016")
STEEL_HI, STEEL, STEEL_LO = hex_rgb("#E4EAF1"), hex_rgb("#A9B3C0"), hex_rgb("#5D6676")
BAR, BAR_HI = hex_rgb("#323A48"), hex_rgb("#59647A")
YEL, YEL_LO = hex_rgb("#FFC21A"), hex_rgb("#B57E00")
ROPE, ROPE_LO = hex_rgb("#F0D49A"), hex_rgb("#A57B3E")
STRAP = hex_rgb("#FF8A1C")
HOOD, HOOD_LO = hex_rgb("#2FA8FF"), hex_rgb("#1766B8")
SKIN, SKIN_LO = hex_rgb("#D59468"), hex_rgb("#A9663E")
HAIR = hex_rgb("#2B1A12")
SHORTS = hex_rgb("#2C2F5C")
WARM = (1.0, 0.72, 0.36)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m=M_SLOTS):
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


def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def jolt_shape(u):
    """Body response to one jerk of the rope: heaves up, slumps below rest with a thud, settles."""
    if u <= 0 or u > 2.2:
        return 0.0
    return math.exp(-u / 0.42) * math.sin(TAU * u / 0.64) * min(1.0, u / 0.04)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY PULLEYS", "TO LIFT THIS CAR?")
    UNIT = ("PULLEY", "PULLEYS")
    WHY = ("FRICTION: EVERY PULLEY", "HELPS A LITTLE LESS")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 43
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, _ = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        cs = [N_START]                                   # same event times, counted up from the 3 rigged pulleys
        for te in self.ev_t[1:-1]:
            cs.append(min(ANSWER - 1, max(cs[-1] + 1, int(round(N_START * (ANSWER / N_START) ** (te / self.T_REV))))))
        self.ev_c = cs + [ANSWER]
        self.ev_d = [drawn(c) for c in self.ev_c]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        assert max(pre) < ANSWER and self.ev_c[-1] == ANSWER
        self.stats = self.base_drama(
            kid_kg=M_KID, car_kg=M_CAR, pulley_efficiency=ETA, kid_pull_n=round(F_KID, 1), car_weight_n=round(W_CAR),
            weight_only_pulleys=round(WEIGHT_ONLY, 3), friction_cap_x=round(CAP, 2),
            hook_force_at_answer_n=round(F_KID * ma(ANSWER), 1), hook_force_one_less_n=round(F_KID * ma(ANSWER - 1), 1),
            lift_share_before_reveal_pct=round(100 * F_KID * ma(pre[-1]) / W_CAR, 1), pulleys_drawn_max=M_SLOTS,
            jerks_s=list(LURCHES),
            note="answer = smallest n with F x eta(1 - eta^n)/(1 - eta) >= W. Pulleys thinned on screen, counter exact")

    # ------------------------------------------------------------ motion
    def count_f(self, t):
        if self.event_index(t) <= 0:
            return float(self.ev_c[0])
        return super().count_f(t)

    def lift_share(self, t):
        """Hook force / car weight from the true pulley count (rolls with the counter)."""
        return min(1.0, F_KID * ma(self.count_f(t)) / W_CAR)

    def jerk(self, t):
        """(sum of body responses, signed roll, kid hand bounce, knee pull) from the kid's jerks so far."""
        if t >= self.T_REV:
            return 0.0, 0.0, 0.0, 0.0
        body = roll = hand = knee = 0.0
        nl = len(LURCHES)
        for i, t0 in enumerate(LURCHES):
            u = t - t0
            if u <= -0.25 or u > 2.2:
                continue
            w = 0.62 + 0.38 * i / (nl - 1)
            sg = 1.0 if i % 2 == 0 else -1.0
            if u > 0:
                body += w * jolt_shape(u)
                roll += w * sg * 0.045 * math.exp(-u / 0.55) * math.sin(TAU * u / 0.72)
                hand += w * 14.0 * math.exp(-u / 0.30) * math.sin(TAU * u / 0.46)
            knee = max(knee, w * math.exp(-((u + 0.06) / 0.14) ** 2))          # knees up just before each jerk
        return body, roll, hand, knee

    def pose(self, t):
        """Car body rise (px), tyre lift (px), roll (rad), tyre squash 0..1."""
        d = t - self.T_REV
        f = self.lift_share(t)
        body, roll, _, _ = self.jerk(t)
        if d < 0:
            k = self.progress(t)
            trem = (1.0 + 2.5 * f ** 4) * math.sin(t * 47.0) * 0.6 * k
            rise = f * SAG + JOLT * body + trem
            squash = clamp(1.0 - f - 0.5 * body, 0.0, 1.3)
            return rise, 0.0, roll + 0.004 * math.sin(t * 2.1), squash
        e = ease_out_back(clamp(d / 0.55), 1.4)
        lift = CLEAR * e
        droop = 0.05 * S * ease_out(clamp(d / 0.3), 2)
        sw = 0.035 * math.sin(d * 7.0) * math.exp(-d / 0.9)
        return SAG + droop + lift, lift, sw, 0.0

    # ------------------------------------------------------------ layout of the tackle
    def tackle(self, t):
        """Drawn pulley count (float, for the spacing), count to draw, pop progress of the newest ones, first new."""
        e = max(0, self.event_index(t))
        a = clamp((t - self.ev_t[e]) / 0.22)
        d_prev = self.ev_d[e - 1] if e > 0 else self.ev_d[0]
        d_now = self.ev_d[e]
        df = lerp(d_prev, d_now, ease_out(a, 2))
        return df, d_now, a, d_prev

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        rise, lift, roll, squash = self.pose(t)
        body, _, hand, knee = self.jerk(t)
        zoom = 1.0 + 0.075 * ease_out(clamp(t / self.T_REV), 1.3) + 0.05 * (1 - ease_out(clamp(t / 0.7), 2))
        shake = 1.2 * k * k + 4.0 * max(0.0, -body) * k + (10.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        cx, cy = 540.0, 1080.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_garage(ctx, t, k, d)
        self.draw_gantry(ctx, t, k)
        self.draw_car(ctx, t, k, rise, lift, roll, squash, d)
        self.draw_tackle(ctx, t, k, rise, roll, hand, body, d)
        self.draw_kid(ctx, t, k, hand, knee, body, d)
        self.draw_lamp(ctx, t, k)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, XC, 1150, 950, (1.0, 0.95, 0.8), 0.40 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    # ------------------------------------------------------------ garage
    def draw_garage(self, ctx, t, k, d):
        warm = 0.25 + 0.75 * k
        ctx.set_source(lin(0, 0, 0, WALL_Y, ((0, mix(hex_rgb("#0B1024"), hex_rgb("#1A0F22"), k)),
                                             (0.55, mix(hex_rgb("#1C2848"), hex_rgb("#33223A"), k)),
                                             (1, mix(hex_rgb("#2E3D63"), hex_rgb("#4C3442"), k)))))
        ctx.rectangle(-200, -200, W + 400, WALL_Y + 200)
        ctx.fill()
        # roller door behind the car
        x0, x1, y0 = 250.0, 830.0, 660.0
        ctx.rectangle(x0, y0, x1 - x0, WALL_Y - y0)
        ctx.set_source(lin(0, y0, 0, WALL_Y, ((0, mix(hex_rgb("#3B4A70"), hex_rgb("#5A4352"), k)),
                                             (1, mix(hex_rgb("#56658C"), hex_rgb("#7A5A5C"), k)))))
        ctx.fill()
        y = y0 + 6
        while y < WALL_Y:
            ctx.move_to(x0, y)
            ctx.line_to(x1, y)
            y += 30
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.rectangle(x0 - 14, y0 - 14, x1 - x0 + 28, 18)
        ctx.set_source_rgb(*mix(hex_rgb("#222B44"), hex_rgb("#3A2A36"), k))
        ctx.fill()
        # night window, top left
        wx, wy, ww, wh = 40.0, 690.0, 170.0, 190.0
        ctx.rectangle(wx, wy, ww, wh)
        ctx.set_source(lin(0, wy, 0, wy + wh, ((0, hex_rgb("#0A1440")), (1, hex_rgb("#2A3E86")))))
        ctx.fill()
        ctx.save()
        ctx.rectangle(wx, wy, ww, wh)
        ctx.clip()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, wx + 120, wy + 55, 70, (0.7, 0.8, 1.0), 0.45)
        ctx.restore()
        ell(ctx, wx + 120, wy + 55, 20, 20)
        ctx.set_source_rgb(0.95, 0.96, 1.0)
        ctx.fill()
        for i in range(7):
            h = (i * 0.618034) % 1.0
            sx, sy = wx + 15 + 140 * h, wy + 20 + 150 * ((i * 0.381966) % 1.0)
            tw = 0.5 + 0.5 * math.sin(t * 3.0 + i * 1.7)
            ell(ctx, sx, sy, 2.2, 2.2)
            ctx.set_source_rgba(1, 1, 1, 0.4 + 0.5 * tw)
            ctx.fill()
        ctx.rectangle(wx, wy, ww, wh)
        ctx.move_to(wx + ww / 2, wy)
        ctx.line_to(wx + ww / 2, wy + wh)
        ctx.move_to(wx, wy + wh / 2)
        ctx.line_to(wx + ww, wy + wh / 2)
        ctx.set_source_rgb(*mix(hex_rgb("#1A2038"), hex_rgb("#2A1C2A"), k))
        ctx.set_line_width(9)
        ctx.stroke()
        # pegboard with tools, right
        px0, py0, pw, ph = 858.0, 700.0, 200.0, 380.0
        ctx.rectangle(px0, py0, pw, ph)
        ctx.set_source_rgb(*mix(hex_rgb("#5A4A36"), hex_rgb("#7A5A3C"), k))
        ctx.fill()
        for i in range(9):
            for j in range(17):
                ell(ctx, px0 + 12 + i * 22, py0 + 12 + j * 22, 2.2, 2.2)
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.fill()
        tool = mix(hex_rgb("#8C93A0"), hex_rgb("#A8906E"), k)
        for (tx, ty, ln, wd, rot) in ((975, 760, 150, 16, 0.10), (1010, 750, 170, 12, -0.10), (1045, 770, 120, 20, 0.0)):
            ctx.save()
            ctx.translate(tx, ty)
            ctx.rotate(rot)
            rrect(ctx, -wd / 2, 0, wd, ln, wd / 2)
            ctx.set_source_rgb(*tool)
            ctx.fill_preserve()
            ink(ctx, 3)
            ell(ctx, 0, 0, wd * 1.3, wd * 1.0)
            ctx.set_source_rgb(*tool)
            ctx.fill_preserve()
            ink(ctx, 3)
            ctx.restore()
        rrect(ctx, 880, 950, 150, 40, 8)                   # red tool box on a shelf
        ctx.set_source_rgb(*hex_rgb("#C8262A"))
        ctx.fill_preserve()
        ink(ctx, 3)
        ctx.rectangle(860, 990, 200, 12)
        ctx.set_source_rgb(*hex_rgb("#3A2C22"))
        ctx.fill()
        # floor: concrete with expansion joints in perspective
        ctx.set_source(lin(0, WALL_Y, 0, H, ((0, mix(hex_rgb("#4A5574"), hex_rgb("#6A5562"), k)),
                                            (1, mix(hex_rgb("#1E2438"), hex_rgb("#2A2030"), k)))))
        ctx.rectangle(-200, WALL_Y, W + 400, H - WALL_Y + 250)
        ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.rectangle(-200, WALL_Y, W + 400, 6)
        ctx.fill()
        for j in range(-6, 8):
            xb = VPX + j * 260
            xa = VPX + (xb - VPX) * (WALL_Y - VPY) / (H + 250 - VPY)
            ctx.move_to(xa, WALL_Y)
            ctx.line_to(xb, H + 250)
        for a in (1.38, 2.0, 3.0, 4.6):
            yy = VPY + (WALL_Y - VPY) * a
            ctx.move_to(-200, yy)
            ctx.line_to(W + 200, yy)
        ctx.set_source_rgba(0, 0, 0, 0.22)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        ctx.save()
        ctx.translate(XC, GROUND - 10)
        ctx.scale(1.0, 0.30)
        glow(ctx, 0, 0, 640, WARM, 0.10 + 0.16 * warm)
        ctx.restore()
        glow(ctx, 960, 760, 520, WARM, 0.05 + 0.10 * warm)
        ctx.restore()

    def draw_gantry(self, ctx, t, k):
        for x in (30.0, 1050.0):                                  # legs (the A-frames splay away from us)
            ctx.move_to(x - 18, BEAM_Y + 30)
            ctx.line_to(x - 22, GROUND + 40)
            ctx.line_to(x + 22, GROUND + 40)
            ctx.line_to(x + 18, BEAM_Y + 30)
            ctx.close_path()
            ctx.set_source(lin(x - 22, 0, x + 22, 0, ((0, YEL_LO), (0.45, YEL), (1, YEL_LO))))
            ctx.fill_preserve()
            ink(ctx, 4)
            for j in range(9):                                     # hazard stripes low on the leg
                y0 = GROUND - 150 + j * 20
                ctx.move_to(x - 20, y0)
                ctx.line_to(x + 20, y0 - 14)
            ctx.set_source_rgba(*INK, 0.7)
            ctx.set_line_width(7)
            ctx.stroke()
            rrect(ctx, x - 70, GROUND + 30, 140, 24, 6)            # foot plate
            ctx.set_source_rgb(*BAR)
            ctx.fill_preserve()
            ink(ctx, 3)
        # the I-beam
        top, bot = BEAM_Y, UB_Y - 4
        ctx.rectangle(-60, top, W + 120, bot - top)
        ctx.set_source(lin(0, top, 0, bot, ((0, hex_rgb("#FFE27A")), (0.18, YEL), (0.82, YEL), (1, YEL_LO))))
        ctx.fill_preserve()
        ink(ctx, 5)
        for yy in (top + 9, bot - 9):
            ctx.move_to(-60, yy)
            ctx.line_to(W + 60, yy)
        ctx.set_source_rgba(0, 0, 0, 0.25)
        ctx.set_line_width(3)
        ctx.stroke()
        for x in range(-40, W + 60, 120):                          # bolts
            ell(ctx, x + 30, (top + bot) / 2, 5, 5)
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.fill()

    def draw_lamp(self, ctx, t, k):
        """Caged work lamp hanging from the beam, right, swinging a little after each jerk."""
        sw = 0.04 * math.sin(t * 1.9)
        ctx.save()
        ctx.translate(985, UB_Y - 4)
        ctx.rotate(sw)
        ctx.move_to(0, 0)
        ctx.line_to(0, 120)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.move_to(-46, 170)
        ctx.line_to(-14, 120)
        ctx.line_to(14, 120)
        ctx.line_to(46, 170)
        ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#2F6B4F"))
        ctx.fill_preserve()
        ink(ctx, 4)
        ell(ctx, 0, 176, 22, 16)
        ctx.set_source_rgb(1.0, 0.93, 0.7)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 0, 180, 170, WARM, 0.55 + 0.25 * k)
        ctx.restore()

    # ------------------------------------------------------------ car (front view, metres, y up = negative)
    def draw_car(self, ctx, t, k, rise, lift, roll, squash, d):
        sh = 1.0 - 0.6 * clamp(lift / CLEAR)
        ell(ctx, XC, GROUND + 4, 0.98 * S * (1 - 0.1 * (1 - sh)), 0.10 * S)
        ctx.set_source_rgba(0, 0, 0, 0.45 * sh)
        ctx.fill()
        lw = 4.5 / S
        ctx.save()
        ctx.translate(XC, GROUND - lift)
        ctx.scale(S, S)
        # tyres (stay on the floor until the reveal, squashed by the load)
        q = squash
        for sg in (-1, 1):
            x = sg * 0.60
            wd = 0.22 + 0.025 * q
            ctx.move_to(x - wd / 2, -0.62 + 0.012 * q)
            ctx.line_to(x - wd / 2 - 0.02 * q, -0.06)
            ctx.curve_to(x - wd / 2 - 0.02 * q, 0.0, x + wd / 2 + 0.02 * q, 0.0, x + wd / 2 + 0.02 * q, -0.06)
            ctx.line_to(x + wd / 2, -0.62 + 0.012 * q)
            ctx.close_path()
            ctx.set_source(lin(x - wd / 2, 0, x + wd / 2, 0, ((0, hex_rgb("#0E0F14")), (0.45, hex_rgb("#3A3D48")),
                                                               (1, hex_rgb("#0E0F14")))))
            ctx.fill_preserve()
            ink(ctx, lw)
            for j in range(5):
                yy = -0.06 - 0.09 * j
                ctx.move_to(x - wd * 0.32, yy)
                ctx.line_to(x + wd * 0.32, yy - 0.02)
            ctx.set_source_rgba(1, 1, 1, 0.12)
            ctx.set_line_width(0.012)
            ctx.stroke()
        ctx.restore()

        ctx.save()
        ctx.translate(XC, GROUND - rise)
        ctx.rotate(roll)
        ctx.scale(S, S)
        ctx.rectangle(-0.50, -0.30, 1.0, 0.16)                      # dark underbody between the wheels
        ctx.set_source_rgb(*hex_rgb("#14151C"))
        ctx.fill()
        # cradle straps down the sides, under the sills
        for sg in (-1, 1):
            ctx.move_to(sg * 0.90, -1.66)
            ctx.line_to(sg * 0.885, -0.24)
            ctx.curve_to(sg * 0.88, -0.18, sg * 0.80, -0.17, sg * 0.70, -0.18)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.075)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*STRAP)
            ctx.set_line_width(0.05)
            ctx.stroke()
        # body
        ctx.move_to(-0.86, -0.30)
        ctx.curve_to(-0.88, -0.24, -0.80, -0.20, -0.70, -0.20)
        ctx.line_to(0.70, -0.20)
        ctx.curve_to(0.80, -0.20, 0.88, -0.24, 0.86, -0.30)
        ctx.line_to(0.86, -0.80)
        ctx.curve_to(0.86, -0.92, 0.80, -0.99, 0.66, -1.0)
        ctx.line_to(-0.66, -1.0)
        ctx.curve_to(-0.80, -0.99, -0.86, -0.92, -0.86, -0.80)
        ctx.close_path()
        ctx.set_source(lin(0, -1.0, 0, -0.2, ((0, CAR_HI), (0.25, CAR), (0.8, CAR), (1, CAR_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # bumper, lower grille, plate, fog lights
        rrect(ctx, -0.80, -0.46, 1.60, 0.20, 0.08)
        ctx.set_source_rgb(*mix(CAR_LO, (0, 0, 0), 0.15))
        ctx.fill()
        rrect(ctx, -0.42, -0.42, 0.84, 0.15, 0.05)
        ctx.set_source_rgb(*hex_rgb("#17181F"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        rrect(ctx, -0.21, -0.50, 0.42, 0.11, 0.02)
        ctx.set_source_rgb(0.96, 0.96, 0.92)
        ctx.fill_preserve()
        ink(ctx, lw * 0.7)
        for sg in (-1, 1):
            ell(ctx, sg * 0.62, -0.35, 0.065, 0.045)
            ctx.set_source_rgb(1.0, 0.93, 0.65)
            ctx.fill_preserve()
            ink(ctx, lw * 0.6)
        # upper grille and badge
        rrect(ctx, -0.30, -0.72, 0.60, 0.13, 0.05)
        ctx.set_source_rgb(*hex_rgb("#1D1F28"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        for j in range(1, 3):
            ctx.move_to(-0.26, -0.72 + 0.043 * j)
            ctx.line_to(0.26, -0.72 + 0.043 * j)
        ctx.set_source_rgba(1, 1, 1, 0.18)
        ctx.set_line_width(0.012)
        ctx.stroke()
        ell(ctx, 0, -0.655, 0.045, 0.045)
        ctx.set_source_rgb(0.92, 0.92, 0.95)
        ctx.fill_preserve()
        ink(ctx, lw * 0.5)
        # headlights: a friendly face that strains
        strain = clamp(0.4 * k + 0.6 * max(0.0, -self.jerk(t)[0]))
        for sg in (-1, 1):
            ell(ctx, sg * 0.56, -0.68, 0.20, 0.115 - 0.02 * strain, sg * (0.10 + 0.08 * strain))
            ctx.set_source(rad(sg * 0.56, -0.68, 0.22, ((0, (1.0, 1.0, 0.92)), (0.6, (0.98, 0.9, 0.62)),
                                                         (1, (0.75, 0.62, 0.38)))))
            ctx.fill_preserve()
            ink(ctx, lw)
            ell(ctx, sg * 0.52, -0.70, 0.07, 0.06)
            ctx.set_source_rgba(1, 1, 1, 0.9)
            ctx.fill()
        # hood shine
        ctx.move_to(-0.62, -0.94)
        ctx.curve_to(-0.3, -0.97, 0.3, -0.97, 0.62, -0.94)
        ctx.set_source_rgba(1, 1, 1, 0.30)
        ctx.set_line_width(0.03)
        ctx.stroke()
        # mirrors
        for sg in (-1, 1):
            ctx.move_to(sg * 0.72, -1.02)
            ctx.line_to(sg * 0.82, -1.07)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.05)
            ctx.stroke()
            ell(ctx, sg * 0.865, -1.08, 0.062, 0.050)
            ctx.set_source_rgb(*CAR)
            ctx.fill_preserve()
            ink(ctx, lw)
        # greenhouse: pillars, windscreen, roof
        ctx.move_to(-0.76, -1.0)
        ctx.line_to(-0.58, -1.46)
        ctx.curve_to(-0.56, -1.53, -0.50, -1.55, -0.44, -1.55)
        ctx.line_to(0.44, -1.55)
        ctx.curve_to(0.50, -1.55, 0.56, -1.53, 0.58, -1.46)
        ctx.line_to(0.76, -1.0)
        ctx.close_path()
        ctx.set_source(lin(0, -1.55, 0, -1.0, ((0, CAR_HI), (0.3, CAR), (1, CAR))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-0.66, -1.03)
        ctx.line_to(-0.51, -1.42)
        ctx.line_to(0.51, -1.42)
        ctx.line_to(0.66, -1.03)
        ctx.close_path()
        ctx.set_source(lin(0, -1.42, 0, -1.03, ((0, hex_rgb("#1B2A4A")), (1, hex_rgb("#3B5C8C")))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ctx.save()
        ctx.move_to(-0.66, -1.03)
        ctx.line_to(-0.51, -1.42)
        ctx.line_to(0.51, -1.42)
        ctx.line_to(0.66, -1.03)
        ctx.close_path()
        ctx.clip()
        for sg in (-1, 1):                                          # headrests and steering wheel
            rrect(ctx, sg * 0.30 - 0.11, -1.30, 0.22, 0.16, 0.06)
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.fill()
        ell(ctx, 0.30, -1.10, 0.13, 0.09)
        ctx.set_source_rgba(0, 0, 0, 0.45)
        ctx.set_line_width(0.03)
        ctx.stroke()
        ctx.move_to(-0.45, -1.03)
        ctx.line_to(-0.05, -1.42)
        ctx.line_to(0.12, -1.42)
        ctx.line_to(-0.28, -1.03)
        ctx.close_path()
        ctx.set_source_rgba(1, 1, 1, 0.14)
        ctx.fill()
        ctx.restore()
        for sg in (-1, 1):                                          # wipers
            ctx.move_to(sg * 0.05, -1.05)
            ctx.line_to(sg * 0.42, -1.10)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.022)
        ctx.stroke()
        # roof cradle: spreader bar and ring, straps hang from its ends
        rrect(ctx, -0.96, -1.70, 1.92, 0.08, 0.03)
        ctx.set_source(lin(0, -1.70, 0, -1.62, ((0, hex_rgb("#FFE27A")), (1, YEL_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for sg in (-1, 1):
            ctx.move_to(sg * 0.40, -1.62)
            ctx.line_to(sg * 0.40, -1.55)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.04)
            ctx.stroke()
        ell(ctx, 0, -1.745, 0.05, 0.05)
        ctx.set_source_rgb(*STEEL)
        ctx.set_line_width(0.03)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.012)
        ctx.stroke()
        ctx.restore()
        # the ring in screen space, for the hook
        a = roll
        rx, ry = 0.0, -1.745 * S
        self.ring = (XC + rx * math.cos(a) - ry * math.sin(a), GROUND - rise + rx * math.sin(a) + ry * math.cos(a))
        if d > 0:                                                   # dust as the tyres leave the floor
            for j in range(14):
                h = (j * 0.618034) % 1.0
                u = clamp(d / (0.6 + 0.5 * h))
                sg = -1 if j % 2 else 1
                ell(ctx, XC + sg * (0.60 * S + (60 + 160 * h) * u), GROUND - 30 * u * h, 30 + 60 * u, 14 + 26 * u)
                ctx.set_source_rgba(0.85, 0.80, 0.74, 0.5 * (1 - u))
                ctx.fill()

    # ------------------------------------------------------------ block and tackle
    def draw_tackle(self, ctx, t, k, rise, roll, hand, body, d):
        df, dn, a, dp = self.tackle(t)
        p = 2.0 * (XC - XK) / (df + 1.0)
        r = min(p / 2.0, RCAP)
        rw = clamp(0.24 * p, 5.0, 12.0)
        ringx, ringy = self.ring
        lbar = ringy - 34.0                                            # moving block bar (bottom of the hook)
        yl = lbar - 10.0 - r
        yu = UB_Y + 10.0 + r
        s = lambda j: XK + (j + 1) * p
        nu, nl = (dn + 1) // 2, dn // 2
        hx, hy, _ = self.kid_hands(t, hand)
        vib = 3.0 * k * math.sin(t * 61.0) + 4.0 * max(0.0, body) * math.sin(t * 83.0)

        def grow(j):
            return 1.0 if j < dp else ease_out_back(a)

        # fixed block bar under the beam
        xr = max(XK + (2 * (nu - 1) + 0.5) * p + r, s(dn - 1) if dn % 2 == 0 else 0.0)
        rrect(ctx, XK - 26, UB_Y - 6, xr - XK + 52, 22, 6)
        ctx.set_source(lin(0, UB_Y - 6, 0, UB_Y + 16, ((0, BAR_HI), (1, BAR))))
        ctx.fill_preserve()
        ink(ctx, 4)
        # moving block bar and hook
        xl0 = s(0) - (r if nl else 30.0)
        xl1 = max(XK + (2 * (nl - 1) + 1.5) * p + r if nl else s(0) + 30.0, s(dn - 1) if dn % 2 else 0.0)
        rrect(ctx, xl0 - 14, lbar - 6, xl1 - xl0 + 28, 20, 6)
        ctx.set_source(lin(0, lbar - 6, 0, lbar + 14, ((0, BAR_HI), (1, BAR))))
        ctx.fill_preserve()
        ink(ctx, 4)
        ctx.move_to(XC, lbar + 12)                                     # hook into the cradle ring
        ctx.line_to(XC, ringy - 18)
        ctx.curve_to(XC, ringy + 14, ringx + 26, ringy + 14, ringx + 24, ringy - 6)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(17)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*STEEL)
        ctx.set_line_width(9)
        ctx.stroke()

        def sheave(cx, cy, rr, g, spin):
            if g <= 0.01:
                return
            rr = max(4.0, rr * g)
            ell(ctx, cx, cy, rr + 3, rr + 3)
            ctx.set_source(rad(cx, cy, rr + 3, ((0, STEEL_HI), (0.7, STEEL), (1, STEEL_LO)), -0.3 * rr, -0.4 * rr))
            ctx.fill_preserve()
            ink(ctx, max(2.5, min(4.5, 0.08 * rr)))
            ell(ctx, cx, cy, rr * 0.80, rr * 0.80)
            ctx.set_source_rgba(0, 0, 0, 0.22)
            ctx.set_line_width(max(1.5, 0.06 * rr))
            ctx.stroke()
            if rr > 14:
                for j in range(4):                                     # spokes holes
                    an = spin + j * TAU / 4
                    ell(ctx, cx + 0.50 * rr * math.cos(an), cy + 0.50 * rr * math.sin(an), 0.16 * rr, 0.16 * rr)
                ctx.set_source_rgba(*mix(STEEL_LO, (0, 0, 0), 0.4), 0.85)
                ctx.fill()

        spin = 0.8 * t + 1.5 * body
        for i in range(nu):
            sheave(XK + (2 * i + 0.5) * p, yu, r, grow(2 * i), spin)
        for i in range(nl):
            sheave(XK + (2 * i + 1.5) * p, yl, r, grow(2 * i + 1), -spin)

        # the rope: kid's hands up to the first pulley, then over and under every pulley to the dead end
        ctx.new_path()
        ctx.move_to(hx, hy)
        ctx.curve_to(hx, lerp(hy, yu, 0.5), XK + vib, lerp(hy, yu, 0.4), XK, yu)
        for j in range(dn):
            if j % 2 == 0:
                ctx.arc(XK + (j + 0.5) * p, yu, r, math.pi, TAU)
                ctx.line_to(s(j) + 0.5 * vib * ((j % 4) - 1.5), lerp(yu, yl, 0.5))
                ctx.line_to(s(j), yl if j + 1 < dn else lbar - 4)
            else:
                ctx.arc_negative(XK + (j + 0.5) * p, yl, r, math.pi, 0)
                ctx.line_to(s(j) - 0.5 * vib * ((j % 4) - 1.5), lerp(yl, yu, 0.5))
                ctx.line_to(s(j), yu if j + 1 < dn else UB_Y + 14)
        path = ctx.copy_path()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(rw + 5)
        ctx.stroke()
        ctx.append_path(path)
        ctx.set_source(lin(0, yu, 0, yl, ((0, ROPE), (1, mix(ROPE, ROPE_LO, 0.35)))))
        ctx.set_line_width(rw)
        ctx.stroke()
        ctx.append_path(path)
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(max(1.5, rw * 0.22))
        ctx.set_dash([rw * 0.6, rw * 0.9])
        ctx.stroke()
        ctx.set_dash([])
        # dead-end eye
        ex, ey = s(dn - 1), (lbar - 4 if dn % 2 else UB_Y + 14)
        ell(ctx, ex, ey, rw * 0.9 + 3, rw * 0.9 + 3)
        ctx.set_source_rgb(*BAR)
        ctx.fill_preserve()
        ink(ctx, 3)

        # yokes and axle bolts on top of the rope
        def yoke(cx, cy, rr, g, y_to):
            if g <= 0.01:
                return
            wd = max(5.0, 0.30 * rr * g)
            ctx.rectangle(cx - wd / 2, min(cy, y_to), wd, abs(y_to - cy))
            ctx.set_source(lin(cx - wd / 2, 0, cx + wd / 2, 0, ((0, BAR), (0.5, BAR_HI), (1, BAR))))
            ctx.fill_preserve()
            ink(ctx, 2.5)
            ell(ctx, cx, cy, max(4.0, 0.2 * rr * g), max(4.0, 0.2 * rr * g))
            ctx.set_source_rgb(*STEEL_HI)
            ctx.fill_preserve()
            ink(ctx, 2.5)

        for i in range(nu):
            yoke(XK + (2 * i + 0.5) * p, yu, r, grow(2 * i), UB_Y + 12)
        for i in range(nl):
            yoke(XK + (2 * i + 1.5) * p, yl, r, grow(2 * i + 1), lbar - 4)
        if a < 1.0 and dn > dp:                                        # sparkle where the new pulleys snap in
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            for j in range(dp, dn):
                cx = XK + (j + 0.5) * p
                cy = yu if j % 2 == 0 else yl
                glow(ctx, cx, cy, 30 + 1.6 * r, (1.0, 0.9, 0.6), 0.55 * (1 - a))
            ctx.restore()

    # ------------------------------------------------------------ the kid (front view, metres, origin at the grip)
    def kid_hands(self, t, hand):
        d = t - self.T_REV
        k = self.progress(t)
        sw = 0.035 * math.sin(TAU * t / 1.7) + 0.02 * math.sin(TAU * t / 0.63) * k
        if d > 0:
            sw = 0.05 * math.sin(d * 5.0) * math.exp(-d / 1.2)
        hx = XK + (HAND_Y - 600.0) * math.sin(sw)
        hy = HAND_Y + hand + (8.0 * ease_out(clamp(d / 0.4)) if d > 0 else 0.0)
        return hx, hy, sw

    def draw_kid(self, ctx, t, k, hand, knee, body, d):
        won = d > 0
        hx, hy, sw = self.kid_hands(t, hand)
        effort = clamp(0.35 + 0.5 * k + 0.6 * knee + 0.4 * max(0.0, body))
        kick = (0.5 + 0.5 * math.sin(d * 14.0)) if won else 0.0
        kb = clamp(0.25 * k + 0.9 * knee + 0.10 * math.sin(t * 3.1) ** 2)
        lw = 4.0 / S
        ell(ctx, XK, GROUND + 6, 0.30 * S, 0.05 * S)
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.fill()
        ctx.save()
        ctx.translate(hx, hy)
        ctx.rotate(-sw * 0.6)
        ctx.scale(S, S)
        ctx.move_to(0, 0.02)                                           # rope tail below the hands
        ctx.curve_to(0.02, 0.10, -0.02 + 0.03 * math.sin(t * 4), 0.18, 0.01, 0.26)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.045)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*ROPE)
        ctx.set_line_width(0.028)
        ctx.stroke()
        # legs: thigh and shin, knees pulled up on a jerk, kicking when the car lifts
        for sg in (-1, 1):
            hip = (sg * 0.08, 1.04)
            bend = kb + (0.5 * kick if sg > 0 else 0.5 * (1 - kick))
            kx = sg * (0.10 + 0.05 * bend)
            ky = hip[1] + 0.24 - 0.10 * bend
            fx = sg * (0.09 + 0.02 * bend) - sg * 0.06 * bend
            fy = ky + 0.24 - 0.06 * bend
            for col, wd in ((INK, 0.105), (SKIN, 0.075)):
                ctx.move_to(*hip)
                ctx.line_to(kx, ky)
                ctx.line_to(fx, fy)
                ctx.set_source_rgb(*col)
                ctx.set_line_width(wd)
                ctx.stroke()
            ctx.move_to(fx, fy - 0.06)                                 # socks
            ctx.line_to(fx, fy - 0.01)
            ctx.set_source_rgb(1, 1, 1)
            ctx.set_line_width(0.07)
            ctx.stroke()
            ell(ctx, fx + sg * 0.025, fy + 0.03, 0.075, 0.045, sg * 0.15)     # sneakers
            ctx.set_source_rgb(1, 1, 1)
            ctx.fill_preserve()
            ink(ctx, lw)
            ctx.move_to(fx + sg * 0.025 - 0.06, fy + 0.055)
            ctx.line_to(fx + sg * 0.025 + 0.06, fy + 0.055)
            ctx.set_source_rgb(*CAR)
            ctx.set_line_width(0.018)
            ctx.stroke()
        # shorts
        ctx.move_to(-0.16, 0.90)
        ctx.line_to(-0.17, 1.12)
        ctx.line_to(-0.01, 1.12)
        ctx.line_to(0.0, 1.03)
        ctx.line_to(0.01, 1.12)
        ctx.line_to(0.17, 1.12)
        ctx.line_to(0.16, 0.90)
        ctx.close_path()
        ctx.set_source_rgb(*SHORTS)
        ctx.fill_preserve()
        ink(ctx, lw)
        # arms up to the rope
        for sg in (-1, 1):
            for col, wd in ((INK, 0.115), (HOOD, 0.085)):
                ctx.move_to(sg * 0.17, 0.58)
                ctx.curve_to(sg * 0.20, 0.42, sg * 0.10, 0.18, sg * 0.035, 0.05)
                ctx.set_source_rgb(*col)
                ctx.set_line_width(wd)
                ctx.stroke()
        # hoodie
        ctx.move_to(-0.19, 0.56)
        ctx.curve_to(-0.20, 0.70, -0.18, 0.86, -0.17, 0.95)
        ctx.line_to(0.17, 0.95)
        ctx.curve_to(0.18, 0.86, 0.20, 0.70, 0.19, 0.56)
        ctx.curve_to(0.10, 0.50, -0.10, 0.50, -0.19, 0.56)
        ctx.close_path()
        ctx.set_source(lin(-0.2, 0, 0.2, 0, ((0, HOOD_LO), (0.4, HOOD), (1, HOOD_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        rrect(ctx, -0.11, 0.78, 0.22, 0.09, 0.03)                       # pocket
        ctx.set_source_rgba(0, 0, 0, 0.18)
        ctx.fill()
        ctx.move_to(-0.17, 0.93)
        ctx.line_to(0.17, 0.93)
        ctx.set_source_rgb(*HOOD_LO)
        ctx.set_line_width(0.035)
        ctx.stroke()
        # fists on the rope
        for sg in (-1, 1):
            ell(ctx, sg * 0.035, 0.035 + (0.05 if sg > 0 else 0.0), 0.045, 0.040)
            ctx.set_source_rgb(*SKIN)
            ctx.fill_preserve()
            ink(ctx, lw)
        # head
        hy0 = 0.40
        ell(ctx, 0, hy0, 0.125, 0.135)
        ctx.set_source(rad(0, hy0, 0.15, ((0, mix(SKIN, (1, 1, 1), 0.15)), (1, SKIN_LO)), -0.03, -0.04))
        ctx.fill_preserve()
        ink(ctx, lw)
        for sg in (-1, 1):                                              # ears
            ell(ctx, sg * 0.128, hy0 + 0.01, 0.025, 0.035)
            ctx.set_source_rgb(*SKIN)
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
        ctx.move_to(-0.13, hy0 - 0.02)                                  # hair
        ctx.curve_to(-0.15, hy0 - 0.16, -0.04, hy0 - 0.19, 0.03, hy0 - 0.15)
        ctx.curve_to(0.06, hy0 - 0.20, 0.13, hy0 - 0.16, 0.135, hy0 - 0.06)
        ctx.curve_to(0.10, hy0 - 0.10, 0.02, hy0 - 0.08, -0.13, hy0 - 0.02)
        ctx.close_path()
        ctx.set_source_rgb(*HAIR)
        ctx.fill_preserve()
        ink(ctx, lw)
        # face: squeezed eyes and gritted teeth while straining, wide eyes and a grin when it lifts
        for sg in (-1, 1):
            ex = sg * 0.048
            ey = hy0 + 0.0
            if won:
                ell(ctx, ex, ey, 0.026, 0.030)
                ctx.set_source_rgb(1, 1, 1)
                ctx.fill_preserve()
                ink(ctx, lw * 0.7)
                ell(ctx, ex, ey - 0.004, 0.013, 0.016)
                ctx.set_source_rgb(*INK)
                ctx.fill()
            elif effort > 0.7:
                ctx.move_to(ex - sg * 0.025, ey - 0.018)
                ctx.line_to(ex + sg * 0.018, ey)
                ctx.line_to(ex - sg * 0.025, ey + 0.018)
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(0.014)
                ctx.stroke()
            else:
                ell(ctx, ex, ey, 0.018, 0.022)
                ctx.set_source_rgb(*INK)
                ctx.fill()
                ell(ctx, ex + 0.006, ey - 0.008, 0.006, 0.006)
                ctx.set_source_rgb(1, 1, 1)
                ctx.fill()
            by = ey - 0.045 - (0.02 if won else 0.0)
            ctx.move_to(ex - sg * 0.035, by - (0.0 if won else 0.012 * effort))
            ctx.line_to(ex + sg * 0.025, by + (0.0 if won else 0.014 * effort))
            ctx.set_source_rgb(*HAIR)
            ctx.set_line_width(0.016)
            ctx.stroke()
            ell(ctx, sg * 0.080, hy0 + 0.055, 0.025, 0.016)            # red cheeks with effort
            ctx.set_source_rgba(0.95, 0.35, 0.35, 0.25 + 0.4 * effort)
            ctx.fill()
        my = hy0 + 0.075
        if won:
            ctx.move_to(-0.05, my - 0.01)
            ctx.curve_to(-0.04, my + 0.06, 0.04, my + 0.06, 0.05, my - 0.01)
            ctx.close_path()
            ctx.set_source_rgb(0.45, 0.08, 0.12)
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
        else:
            rrect(ctx, -0.045, my - 0.018, 0.09, 0.036, 0.012)
            ctx.set_source_rgb(1, 1, 1)
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
            ctx.move_to(-0.045, my)
            ctx.line_to(0.045, my)
            for j in (-1, 0, 1):
                ctx.move_to(0.022 * j, my - 0.018)
                ctx.line_to(0.022 * j, my + 0.018)
            ctx.set_source_rgba(*INK, 0.6)
            ctx.set_line_width(0.006)
            ctx.stroke()
        if effort > 0.75 and not won:                                   # sweat drop
            ph = (t * 0.9) % 1.0
            ell(ctx, 0.15, hy0 - 0.08 + 0.12 * ph, 0.014, 0.022)
            ctx.set_source_rgba(0.75, 0.9, 1.0, 0.85 * (1 - ph))
            ctx.fill()
        ctx.restore()

    # ------------------------------------------------------------ text
    QY = 238.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 840.0, 74.0)
            for j, (line, col) in enumerate(zip(self.QUESTION, (CREAM, hex_rgb("#FFC23D")))):
                font.draw(ctx, line, 540, self.QY + j * sz * 1.06, sz, col, anchor="c", alpha=aq, stroke=INK,
                          stroke_w=13, shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 840.0, 74.0)
            ctx.save()
            ctx.translate(540, self.QY)
            ctx.scale(sc, sc)
            for j, line in enumerate(self.WHY):
                font.draw(ctx, line, 0, j * sz * 1.06, sz, GOLD if j else CREAM, anchor="c", alpha=a, stroke=INK,
                          stroke_w=12, shadow=6)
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
            pop = 1.0 + 0.13 * ease_out_back(clamp(d / 0.3)) - 0.04 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(540, 444)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 112, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 46, 38, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    @staticmethod
    def creak(rng, dur, f0, f1, wob=23.0):
        """Rope or spring creak: a gliding buzz with a fast irregular wobble."""
        n = int(dur * au.SR)
        tt = np.arange(n) / au.SR
        f = f0 * (f1 / f0) ** (tt / dur) * (1 + 0.06 * np.sin(TAU * wob * tt) + 0.03 * rng.standard_normal(n).cumsum()
                                            / np.sqrt(n))
        ph = TAU * np.cumsum(f) / au.SR
        x = np.sin(ph) + 0.6 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph) + 0.2 * np.sin(5 * ph)
        grain = 0.6 + 0.4 * (np.sin(TAU * 31.0 * tt) > 0.3)
        env = np.minimum(1.0, tt / 0.02) * np.minimum(1.0, np.maximum(0.0, (dur - tt) / 0.06))
        return x * grain * env

    @staticmethod
    def ratchet(rng, n, gap, f):
        x = np.zeros(int((n * gap + 0.08) * au.SR))
        for j in range(n):
            c = au.tick(f * (1 + 0.05 * rng.standard_normal()), 0.05)
            i = int(j * gap * au.SR)
            x[i:i + len(c)] += c * (1.0 - 0.15 * j)
        return x

    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=23, gain=0.42)
        for i, te in enumerate(self.ev_t[1:-1], start=1):              # ratchet and a clink as each pulley snaps in
            k = self.progress(te)
            if te > T_REVEAL - 0.3:
                continue
            pan = clamp((XK + (self.ev_d[i] - 0.5) * 2 * (XC - XK) / (self.ev_d[i] + 1) - 540) / 500, -0.7, 0.7)
            au.place(fx, self.ratchet(rng, 2 + int(2 * k), 0.032 - 0.01 * k, 2300 + 900 * k), te, 0.10 + 0.10 * k, pan)
            au.place(fx, au.bell(au.hz(self.ROOT + 36 + (0, 3, 7, 10, 12)[i % 5] + int(5 * k)), 0.35), te + 0.01,
                     0.05 + 0.05 * k, pan)
        for i, t0 in enumerate(max(0.0, x) for x in LURCHES):           # rope creak, spring creak, slump thud
            k = (i + 1) / len(LURCHES)
            au.place(fx, self.creak(rng, 0.30, 210 + 70 * k, 330 + 120 * k), t0, 0.06 + 0.08 * k, -0.5)
            au.place(fx, self.creak(rng, 0.38, 150 + 30 * k, 110, wob=9.0), t0 + 0.10, 0.07 + 0.09 * k, 0.15)
            au.place(fx, au.boom(rng, 0.35, 340.0, 130.0), t0 + 0.40, 0.30 + 0.25 * k, 0.1)        # the slump clunk
            au.place(fx, au.noise(rng, 0.14, 500, 3500) * np.exp(-np.arange(int(0.14 * sr)) / sr / 0.035),
                     t0 + 0.40, 0.22 + 0.18 * k, 0.1)
            i0, i1 = int((t0 + 0.26) * sr), int((t0 + 0.40) * sr)               # the bed holds its breath before it
            if 0 <= i0 < n:
                dip = np.ones(int(0.30 * sr))
                dip[:i1 - i0] = np.linspace(1.0, 0.22, i1 - i0)
                dip[i1 - i0:] = np.linspace(0.22, 1.0, len(dip) - (i1 - i0))
                m = min(len(dip), n - i0)
                bed[i0:i0 + m] *= dip[:m, None]
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 80.0, 36.0), T, 0.30)
        au.place(fx, au.glide(900.0, 260.0, 0.6, decay=0.35, harm=0.6), T, 0.12, -0.4)       # the rope lets go a zing
        au.place(fx, self.creak(rng, 0.7, 120, 200, wob=6.0), T + 0.05, 0.10, 0.2)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 1.4), T + 0.05 + 0.05 * j, 0.11, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Pulley After Pulley\u2026 When Will This Kid Lift the Car? \U0001F697"
        assert len(title) <= 60
        desc = (
            "Comment your number \U0001F447\n"
            "A 30 kg kid hangs off the rope with full body weight, a pull of 294 N. The hatchback weighs 1,200 kg, "
            "11,772 N. Every pulley adds one more rope part holding the car, so with perfect pulleys you would need "
            "1,200 / 30 = 40 of them. Real pulleys rub. Here every ball-bearing pulley passes on 98% of the rope's "
            "pull (a stated simplification), so each new part carries a little less than the one before: the car gets "
            "294 N x (0.98 + 0.98\u00b2 + 0.98\u00b3 + ...). Even endless pulleys would cap the kid at 49 times his "
            "own weight, and this car needs 40 times. Until the last pulley the car only rises on its springs and the "
            "wheels stay down. Statics only: rope weight is ignored, the kid's bounces are for show, the pull is held at his "
            "body weight (a real bounce tugs harder for a moment), and a real kid would sink tens of meters on a very "
            "long rope as the car rises. The garage shows a sample of the pulleys, the counter has every pulley.\n"
            "Made by Predixel: my first guess was just over 40, then friction turned it into a whole other number. I "
            "drew the garage and built every sound from plain math, with no footage, samples or stock media.\n"
            "New How Many? every day.\n"
            "#simulation #physics #pulley #satisfying")
        pinned = "Under or over 60 pulleys? \U0001F447"
        assert len(" ".join(self.QUESTION).split()) <= 8
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt
        assert ";" not in "".join(self.QUESTION + self.WHY + self.UNIT)
        return dict(
            title=title, description=desc,
            tags=["pulley", "block and tackle", "how many pulleys", "mechanical advantage", "friction", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "car"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of a kid, a car and pulleys, nothing "
                                              "realistic that could be mistaken for a real person or event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "kid 30 kg hanging with full body weight: pull F = 30 x 9.81 = 294.3 N",
                "hatchback 1,200 kg: weight W = 11,772 N",
                "n pulleys give n rope parts on the load, the free end comes off the fixed block",
                "every pulley passes on 98% of the rope tension (ball-bearing sheave, stated simplification)",
                f"hook force = F x 0.98 (1 - 0.98^n) / 0.02, first n with hook force >= W is {ANSWER} "
                f"({F_KID * ma(ANSWER):,.0f} N, one fewer gives {F_KID * ma(ANSWER - 1):,.0f} N)",
                "without friction W / F = 40 exactly, the friction cap with endless pulleys is 49 x F",
                "statics only: rope weight, rope stretch and the length of rope the kid would have to pull are ignored",
                "before the answer the body rises on its springs in proportion to the hook force, wheels stay down",
            ],
        )
