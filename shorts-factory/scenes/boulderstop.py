"""BOULDER STOP (SCALE family): how many tennis balls to stop a rolling boulder?

A round granite boulder, 2 m across, rolls along a desert road at 5 m/s. It is already rolling on frame 0. Tennis-ball
machines up the road fire balls straight at its middle, in bigger and bigger volleys. Each ball bounces off and takes a
little of the boulder's motion with it. Every volley the boulder shudders, dust puffs off it, it hops over the carpet of balls
on the road, and it rolls on. It stops only when the balls have taken all of its motion (the reveal).

Physics (impulse and angular momentum, constants stated here and in the description, nothing is tuned):
  * boulder: granite sphere, 2.0 m across, 2,700 kg/m3 -> M = 11,310 kg, rolling at v0 = 5 m/s;
  * a rolling ball carries spin as well as speed. About the point where it touches the road its angular momentum is
    (2/5 + 1) M v R = 1.4 M v R, and the road's grip cannot change that (it acts at that point). So it is 40% harder to
    stop than the same boulder sliding;
  * a ball hits at the boulder's center height R, so it removes J * R of that angular momentum, J = m (1 + e) (u + v):
    tennis ball m = 57 g, machine speed u = 30 m/s (67 mph), restitution on rock e = 0.6, v = the boulder's speed now;
  * dN = 1.4 M dv / (m (1 + e) (u + v))  ->  N = 1.4 M / (m (1 + e)) * ln((u + v0) / u)
    = 1.4 x 11,310 / (0.057 x 1.6) x ln(35 / 30) = 26,800 -> ANSWER (rounded up to whole balls).
Ideal case: every ball hits dead center, no rolling resistance from the road (that would help a little).
The balls on screen are thinned out (1:1 up to 20, then log-scaled), the counter shows every ball. The boulder speed
on screen is computed from the count. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

# ---------------------------------------------------------------------- physics
D_BOULDER = 2.0
R_B = D_BOULDER / 2
RHO_GRANITE = 2700.0
M_B = 4.0 / 3.0 * math.pi * R_B ** 3 * RHO_GRANITE
V0 = 5.0
M_BALL = 0.057
U_BALL = 30.0
E_BALL = 0.6
KCOEF = M_BALL * (1 + E_BALL) / (1.4 * M_B)          # d ln(u + v) per ball
EXACT = math.log((U_BALL + V0) / U_BALL) / KCOEF
ANSWER = int(math.ceil(EXACT))


def speed_after(n):
    return max(0.0, (U_BALL + V0) * math.exp(-KCOEF * n) - U_BALL)


assert speed_after(ANSWER - 1) > 0.0 and speed_after(ANSWER) == 0.0

T_REVEAL = 23.0
T_TOTAL = 24.05

# ---------------------------------------------------------------------- layout
S = 300.0                         # px per metre
BX = 420.0                        # screen x of the boulder center
GY = 1360.0                       # road line
HX = 530.0
ONE_TO_ONE = 20
M_DRAWN = 160
VOLLEYS = (0.9, 2.7, 4.5, 6.2, 7.8, 9.3, 10.7, 12.0, 13.2, 14.3, 15.3, 16.2, 17.1, 17.9, 18.7, 19.4, 20.1, 20.7,
           21.3, 21.8, 22.3, 22.7)
GRANITE = (hex_rgb("#CDA88C"), hex_rgb("#8C6450"), hex_rgb("#3E2820"))
BALL = hex_rgb("#D9F24A")
TEAL = hex_rgb("#5FE0D0")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (M_DRAWN - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def jolt_shape(u):
    """Volley hits: shove back, shudder, settle (0..1 -> displacement)."""
    if u < 0 or u > 0.9:
        return 0.0
    if u < 0.08:
        return ease_out(u / 0.08, 2)
    return math.exp(-(u - 0.08) / 0.18) * math.cos((u - 0.08) * 24.0)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY BALLS TO STOP THIS BOULDER?",)
    UNIT = ("BALL", "BALLS")
    WHY = ("ITS SPIN FIGHTS BACK: 40% MORE BALLS",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.45, 0.05)
    ROOT = 42
    EQ = ((50, -16.0), (120, -10.0), (300, -2.0), (900, 0.0), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.42, dt1=0.16)
        # boulder speed and position from the count (fine time grid)
        dt = 1.0 / 240
        self.tg = np.arange(0, T_TOTAL + 0.5, dt)
        cnt = np.array([self.count_at(t) for t in self.tg])
        v = np.array([speed_after(c) for c in cnt])
        v[self.tg >= T_REVEAL] = 0.0
        self.vg = v
        self.xg = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
        # drawn balls: incoming, impact, rebound, bounce on the road, then lie there
        rng = np.random.default_rng(17)
        balls = []
        prev = 0
        for te, c in zip(self.ev_t[1:], self.ev_c[1:]):
            n = max(1, drawn(c) - prev) if te < T_REVEAL else 1
            prev = max(prev, drawn(c))
            for j in range(n):
                th = te + 0.03 * j + 0.02 * rng.random()
                if th > T_REVEAL + 0.02:
                    th = T_REVEAL
                hy = rng.uniform(-0.35, 0.35)
                balls.append(dict(th=th, hy=hy, vx=rng.uniform(2.5, 7.5), vy=rng.uniform(1.0, 5.5) + 2.0 * hy,
                                  spin=rng.uniform(-20, 20)))
        for tv in VOLLEYS:                               # extra drawn balls once each drawn ball stands for many
            if tv >= T_REVEAL or self.count_at(tv) < 100:
                continue
            for j in range(7):
                hy = rng.uniform(-0.3, 0.3)
                balls.append(dict(th=tv + 0.015 * j, hy=hy, vx=rng.uniform(2.5, 7.5), vy=rng.uniform(1.0, 5.0) + 2.0 * hy,
                                  spin=rng.uniform(-20, 20)))
        for b in balls:
            xb = self.xb(b["th"])
            b["vx"] += self.vb(b["th"] - 0.01)          # it bounces off a moving rock, so it leaves faster than it
            hx = xb + math.sqrt(max(0.0, R_B ** 2 - b["hy"] ** 2))
            b["hx"], b["hyw"] = hx, R_B + b["hy"]
            # flight after the hit (world frame), bounce twice on the road, then rest
            t1 = (b["vy"] + math.sqrt(b["vy"] ** 2 + 2 * 9.81 * b["hyw"])) / 9.81
            b["t1"] = t1
            b["x1"] = hx + b["vx"] * t1
            vy2 = 0.45 * (b["vy"] - 9.81 * t1) * -1.0
            b["vy2"] = vy2
            b["t2"] = 2 * vy2 / 9.81
            b["x2"] = b["x1"] + 0.6 * b["vx"] * b["t2"]
            b["rest"] = b["x2"] + 0.3 * rng.random()
        self.balls = balls
        self.specks = [(rng.uniform(0, TAU), rng.uniform(0.1, 0.95), rng.uniform(0.012, 0.05), rng.integers(0, 3))
                       for _ in range(140)]
        self.chips = []
        for i, tv in enumerate(VOLLEYS):
            for _ in range(5 + i // 3):
                self.chips.append(dict(t0=tv, a=rng.uniform(-0.9, 0.9), sp=rng.uniform(1.5, 4.5),
                                       sz=rng.uniform(5, 13), rot=rng.uniform(0, TAU)))
        self.scenery = [(rng.uniform(0, 1), rng.uniform(0.6, 1.4), rng.integers(0, 3)) for _ in range(30)]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            boulder_diameter_m=D_BOULDER, boulder_mass_kg=round(M_B), start_speed_ms=V0, ball_mass_kg=M_BALL,
            ball_speed_ms=U_BALL, restitution=E_BALL, exact_balls=round(EXACT, 1),
            speed_before_reveal_ms=round(speed_after(pre[-1]), 3), distance_rolled_m=round(float(self.xb(T_REVEAL)), 1),
            balls_drawn=len(balls), volleys_s=list(VOLLEYS),
            note="N = 1.4 M / (m (1 + e)) ln((u + v0) / u): angular momentum about the contact point, impulse at "
                 "center height, balls thinned on screen, counter exact, boulder speed from the count")

    def count_at(self, t):
        e = int(np.searchsorted(self.ev_t, t, side="right")) - 1
        return self.ev_c[max(0, e)] if e > 0 else 1

    def xb(self, t):
        return float(np.interp(t, self.tg, self.xg))

    def vb(self, t):
        return float(np.interp(t, self.tg, self.vg))

    def jolt(self, t):
        s = 0.0
        for i, tv in enumerate(VOLLEYS):
            if tv <= t < T_REVEAL + 0.1:
                s += (0.5 + 0.5 * i / (len(VOLLEYS) - 1)) * jolt_shape(t - tv)
        return s

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - T_REVEAL
        k = clamp(t / T_REVEAL)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        x = self.xb(t)
        v = self.vb(t)
        jo = self.jolt(t)
        shake = 0.6 + 1.6 * k * k + 7.0 * abs(jo) * (0.4 + k) + (10.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        zoom = 1.0 + 0.16 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.07 * k ** 1.5
        ctx.save()
        ctx.translate(540 + shake * math.sin(t * 61.0), 1100 + shake * math.cos(t * 47.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-540, -1100)
        self.draw_sky(ctx, t, k, x)
        self.draw_road(ctx, t, k, x, v)
        self.draw_rest_balls(ctx, t, x)
        self.draw_dust(ctx, t, x, v, k)
        bxs = BX - 70.0 * jo * (0.6 + 0.6 * k)
        hop = self.hop(t, x) + 24.0 * max(0.0, jo) * (0.6 + 0.6 * k)
        self.draw_boulder(ctx, t, x, bxs, hop, jo, d)
        self.draw_flying(ctx, t, x, bxs)
        self.draw_chips(ctx, t, bxs, hop)
        self.draw_volley_flash(ctx, t, bxs, hop)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, BX, GY - R_B * S, 800, (1.0, 0.92, 0.7), 0.35 * a)
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def hop(self, t, x):
        """The boulder rides up over the balls lying under it (a few cm, it squashes them)."""
        n = sum(1 for b in self.balls if b["th"] + b["t1"] < t and abs(b["rest"] - x) < 0.25)
        return min(0.05, 0.006 * n) * S * (0.5 + 0.5 * math.sin(t * 23.0) ** 2)

    def draw_sky(self, ctx, t, k, x):
        g = cairo.LinearGradient(0, -100, 0, GY)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#3C7BD6"), hex_rgb("#5B3E8C"), 0.6 * k))
        g.add_color_stop_rgb(0.7, *mix(hex_rgb("#9CCBF0"), hex_rgb("#F08A5A"), 0.75 * k))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#F4E2C0"), hex_rgb("#FFC27A"), k))
        ctx.set_source(g)
        ctx.rectangle(-100, -100, W + 200, GY + 100)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, 700 + 260 * k, 520, mix((1.0, 0.95, 0.8), (1.0, 0.6, 0.3), k), 0.35 + 0.15 * k)
        ctx.restore()
        # far mesas (slow parallax), then mid rocks and cacti
        for layer, (par, base, col, hgt) in enumerate(((0.05, GY - 170, mix(hex_rgb("#C98E6A"), hex_rgb("#9A5A5A"), k), 220),
                                                       (0.18, GY - 60, mix(hex_rgb("#B46A44"), hex_rgb("#7E4038"), k), 150))):
            off = (x * S * par) % 900
            ctx.move_to(-100, GY + 10)
            for j in range(-1, 4):
                x0 = j * 900 - off
                ctx.line_to(x0 + 60, base)
                ctx.line_to(x0 + 120, base - hgt)
                ctx.line_to(x0 + 330, base - hgt)
                ctx.line_to(x0 + 380, base - hgt * 0.55)
                ctx.line_to(x0 + 520, base - hgt * 0.55)
                ctx.line_to(x0 + 560, base)
                ctx.line_to(x0 + 900, base)
            ctx.line_to(W + 100, GY + 10)
            ctx.close_path()
            ctx.set_source(lin(0, base - hgt, 0, base, ((0, col), (1, mix(col, (0.3, 0.15, 0.1), 0.35)))))
            ctx.fill_preserve()
            ctx.set_source_rgba(*INK, 0.5)
            ctx.set_line_width(4)
            ctx.stroke()
        off = (x * S * 0.55) % 1600
        for j, (fx, sc, kind) in enumerate(self.scenery[:8]):
            cx = (j * 200 + fx * 120 - off) % 1600 - 200
            self.draw_cactus(ctx, cx, GY - 4, 0.8 * sc, k) if kind < 2 else self.draw_rock(ctx, cx, GY - 2, 0.9 * sc)

    def draw_cactus(self, ctx, x, y, sc, k):
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(sc, sc)
        for rect in ((-14, -170, 28, 170, 14), (-52, -120, 22, 60, 11), (30, -140, 22, 70, 11)):
            rounded_rect(ctx, *rect)
        ctx.move_to(-41, -65)
        ctx.line_to(-41, -55)
        ctx.line_to(0, -55)
        ctx.move_to(41, -75)
        ctx.line_to(41, -65)
        ctx.line_to(0, -65)
        ctx.set_source(lin(-50, 0, 50, 0, ((0, hex_rgb("#2E6B3A")), (0.45, hex_rgb("#5FA860")), (1, hex_rgb("#22502C")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.restore()

    def draw_rock(self, ctx, x, y, sc):
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(sc, sc)
        ctx.move_to(-60, 0)
        ctx.curve_to(-55, -50, 20, -70, 55, -20)
        ctx.line_to(62, 0)
        ctx.close_path()
        ctx.set_source(lin(0, -60, 0, 0, ((0, hex_rgb("#C9A080")), (1, hex_rgb("#6E4A36")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.restore()

    def draw_road(self, ctx, t, k, x, v):
        ctx.set_source(lin(0, GY, 0, H, ((0, mix(hex_rgb("#D9B98A"), hex_rgb("#C9965E"), k)), (1, hex_rgb("#6A4A2C")))))
        ctx.rectangle(-100, GY, W + 200, H - GY + 100)
        ctx.fill()
        ctx.set_source(lin(0, GY, 0, GY + 150, ((0, (0.34, 0.33, 0.35)), (1, (0.22, 0.21, 0.23)))))
        ctx.rectangle(-100, GY, W + 200, 150)
        ctx.fill()
        dash = 2.0 * S
        off = (x * S) % (2 * dash)
        ctx.set_source_rgba(1.0, 0.9, 0.5, 0.9)
        xx = -off - dash
        while xx < W + 100:
            ctx.rectangle(xx, GY + 66, dash, 14)
            xx += 2 * dash
        ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.rectangle(-100, GY, W + 200, 4)
        ctx.fill()
        # speed streaks on the road (gone when it stops)
        if v > 0.05:
            ctx.set_source_rgba(1, 1, 1, 0.10 * clamp(v / V0))
            ctx.set_line_width(4)
            for j in range(8):
                xs = (j * 173 - x * S * 1.0) % 1300 - 100
                ctx.move_to(xs, GY + 110 + 9 * (j % 3))
                ctx.line_to(xs + 90 * clamp(v / V0), GY + 110 + 9 * (j % 3))
            ctx.stroke()

    def ball_at(self, ctx, sx, sy, r, ang, alpha=1.0):
        ctx.arc(sx, sy, r, 0, TAU)
        g = cairo.RadialGradient(sx - 0.35 * r, sy - 0.4 * r, 0.1 * r, sx, sy, r)
        g.add_color_stop_rgba(0, 1.0, 1.0, 0.85, alpha)
        g.add_color_stop_rgba(0.5, *BALL, alpha)
        g.add_color_stop_rgba(1, 0.55, 0.65, 0.12, alpha)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgba(*INK, alpha)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.save()
        ctx.translate(sx, sy)
        ctx.rotate(ang)
        ctx.arc(-1.25 * r, 0, r, -0.75, 0.75)
        ctx.arc_negative(1.25 * r, 0, r, math.pi + 0.75, math.pi - 0.75)
        ctx.restore()
        ctx.set_source_rgba(1, 1, 1, 0.85 * alpha)
        ctx.set_line_width(2)
        ctx.stroke()

    def draw_rest_balls(self, ctx, t, x):
        """Balls lying on the road ahead and behind (the boulder rolls over and flattens them)."""
        r = 0.034 * S * 2.0
        for b in self.balls:
            tr = b["th"] + b["t1"] + b["t2"]
            if t < tr:
                continue
            wx = b["rest"]
            sx = BX + (wx - x) * S
            if sx < -40 or sx > W + 40:
                continue
            squash = abs(wx - x) < R_B * 0.25 or (wx < x and t > tr)
            if squash:
                ctx.save()
                ctx.translate(sx, GY - 4)
                ctx.scale(1.4, 0.35)
                ctx.arc(0, 0, r, 0, TAU)
                ctx.restore()
                ctx.set_source_rgba(*mix(BALL, (0.4, 0.45, 0.1), 0.4), 0.9)
                ctx.fill()
            else:
                self.ball_at(ctx, sx, GY - r, r, b["spin"])

    def draw_flying(self, ctx, t, x, bxs):
        r = 0.034 * S * 2.0
        for b in self.balls:
            u = t - b["th"]
            if u < -0.10 or u > b["t1"] + b["t2"]:
                continue
            if u < 0:                                          # incoming: a fast streak from the right
                hx = BX + (b["hx"] - x) * S
                sy = GY - b["hyw"] * S
                x1 = hx + (-u) * 9000.0
                if x1 - 300 > W + 60:
                    continue
                g = cairo.LinearGradient(x1 + 260, sy, x1, sy)
                g.add_color_stop_rgba(0, *BALL, 0.0)
                g.add_color_stop_rgba(1, *BALL, 0.9)
                ctx.set_source(g)
                ctx.set_line_width(2 * r * 0.8)
                ctx.move_to(x1 + 260, sy)
                ctx.line_to(x1, sy)
                ctx.stroke()
                self.ball_at(ctx, x1, sy, r, 0.0)
                continue
            if u < b["t1"]:
                wx = b["hx"] + b["vx"] * u
                wy = b["hyw"] + b["vy"] * u - 4.905 * u * u
            else:
                w = u - b["t1"]
                wx = b["x1"] + 0.6 * b["vx"] * w
                wy = max(0.0, b["vy2"] * w - 4.905 * w * w)
            sx = BX + (wx - x) * S
            sy = GY - wy * S - r
            if -40 < sx < W + 40:
                self.ball_at(ctx, sx, sy, r, b["spin"] * u)
            if u < 0.09:                                       # impact puff on the rock
                hx = bxs + (b["hx"] - self.xb(b["th"])) * S
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, hx, GY - b["hyw"] * S, 46, (1.0, 1.0, 0.7), 0.5 * (1 - u / 0.09))
                ctx.restore()

    def draw_dust(self, ctx, t, x, v, k):
        for j in range(14):
            u = (t * 1.3 + j / 14) % 1.0
            sx = BX - R_B * S * 0.6 - u * 380 * (0.3 + v / V0)
            sy = GY - 20 - u * 90 * ((j % 3) + 1) / 2
            rr = 20 + 70 * u
            a = 0.22 * (1 - u) * clamp(v / V0 * 1.5)
            if a < 0.01:
                continue
            g = cairo.RadialGradient(sx, sy, 0, sx, sy, rr)
            g.add_color_stop_rgba(0, 0.85, 0.72, 0.52, a)
            g.add_color_stop_rgba(1, 0.85, 0.72, 0.52, 0)
            ctx.set_source(g)
            ctx.arc(sx, sy, rr, 0, TAU)
            ctx.fill()

    def draw_boulder(self, ctx, t, x, bxs, hop, jo, d):
        rr = R_B * S
        cy = GY - rr - hop
        sq = 1.0 + 0.05 * jo
        ctx.save()                                                 # contact shadow
        ctx.translate(bxs + 20, GY + 4)
        ctx.scale(1.0, 0.12)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, rr * 1.2)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.55)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, rr * 1.2, 0, TAU)
        ctx.fill()
        ctx.restore()
        rock = x / R_B                                             # rolling angle
        if d > 0:
            rock += 0.03 * math.exp(-d / 0.35) * math.sin(d * 9.0)   # rocks back and forth as it stops
        ctx.save()
        ctx.translate(bxs, cy)
        ctx.scale(1.0 / sq, sq)
        ctx.arc(0, 0, rr, 0, TAU)
        g = cairo.RadialGradient(-0.35 * rr, -0.4 * rr, 0.05 * rr, 0, 0, rr * 1.05)
        g.add_color_stop_rgb(0, *mix(GRANITE[0], (1, 1, 1), 0.35))
        g.add_color_stop_rgb(0.5, *GRANITE[0])
        g.add_color_stop_rgb(0.85, *GRANITE[1])
        g.add_color_stop_rgb(1, *GRANITE[2])
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        ctx.rotate(rock)
        for a, rad, sz, kind in self.specks:                       # speckles and patches turn with the roll
            px, py = rad * rr * math.cos(a), rad * rr * math.sin(a)
            ctx.arc(px, py, sz * rr, 0, TAU)
            col = ((0.25, 0.2, 0.2, 0.55), (0.95, 0.9, 0.85, 0.5), (0.55, 0.38, 0.34, 0.45))[kind]
            ctx.set_source_rgba(*col)
            ctx.fill()
        for a0 in (0.3, 2.2, 4.1):                                 # big strata bands
            ctx.move_to(rr * math.cos(a0), rr * math.sin(a0))
            ctx.curve_to(0.3 * rr * math.cos(a0 + 1.0), 0.3 * rr * math.sin(a0 + 1.0),
                         0.2 * rr * math.cos(a0 + 2.0), 0.2 * rr * math.sin(a0 + 2.0),
                         rr * math.cos(a0 + 2.6), rr * math.sin(a0 + 2.6))
            ctx.set_source_rgba(0.2, 0.15, 0.13, 0.35)
            ctx.set_line_width(10)
            ctx.stroke()
        nv = sum(1 for tv in VOLLEYS if tv <= t)
        ctx.set_line_width(4)
        for i in range(5):                                       # old weathering cracks, they never grow
            a = 0.25 + i * 0.52
            ctx.move_to(rr * 0.98 * math.cos(a), rr * 0.98 * math.sin(a))
            ctx.line_to(rr * 0.72 * math.cos(a + 0.08), rr * 0.72 * math.sin(a + 0.08))
            ctx.line_to(rr * 0.6 * math.cos(a - 0.05), rr * 0.6 * math.sin(a - 0.05))
            ctx.set_source_rgba(0.12, 0.08, 0.07, 0.7)
            ctx.stroke()
        ctx.restore()
        ctx.restore()
        ctx.save()                                                 # fixed lighting: rim light and shading
        ctx.translate(bxs, cy)
        ctx.scale(1.0 / sq, sq)
        ctx.arc(0, 0, rr, 0, TAU)
        g = cairo.RadialGradient(-0.3 * rr, -0.35 * rr, 0.4 * rr, 0, 0, rr)
        g.add_color_stop_rgba(0, 0, 0, 0, 0)
        g.add_color_stop_rgba(1, 0, 0, 0, 0.45)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(8)
        ctx.stroke()
        ctx.arc(0, 0, rr - 10, -1.9, -0.6)
        ctx.set_source_rgba(1, 1, 1, 0.45)
        ctx.set_line_width(8)
        ctx.stroke()
        ctx.restore()

    def draw_volley_flash(self, ctx, t, bxs, hop):
        """Each volley: a burst of impact light and a shock ring where the balls hit the rock."""
        rr = R_B * S
        for tv in VOLLEYS:
            u = t - tv
            if 0 <= u < 0.35 and tv < T_REVEAL:
                cx, cy = bxs + rr * 0.97, GY - rr - hop
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, cx, cy, 170, (1.0, 0.95, 0.6), 0.55 * (1 - u / 0.35))
                ctx.restore()
                ctx.arc(cx, cy, 40 + 260 * u, -1.2, 1.2)
                ctx.set_source_rgba(1.0, 1.0, 0.85, 0.8 * (1 - u / 0.35))
                ctx.set_line_width(8)
                ctx.stroke()

    def draw_chips(self, ctx, t, bxs, hop):
        rr = R_B * S
        for c in self.chips:
            u = t - c["t0"]
            if u < 0 or u > 1.0:
                continue
            a = c["a"]
            x0 = bxs + rr * math.cos(a)
            y0 = GY - rr - hop + rr * math.sin(a)
            sx = x0 + c["sp"] * S * 0.35 * u * math.cos(a)
            sy = y0 + c["sp"] * S * 0.35 * u * math.sin(a) - 60 * u
            if sy > GY:
                continue
            rr2 = c["sz"] * (2.0 + 6.0 * u)                     # dust shaken off the rock, not chips
            al = 0.45 * (1 - u)
            g = cairo.RadialGradient(sx, sy, 0, sx, sy, rr2)
            g.add_color_stop_rgba(0, 0.88, 0.76, 0.58, al)
            g.add_color_stop_rgba(1, 0.88, 0.76, 0.58, 0)
            ctx.set_source(g)
            ctx.arc(sx, sy, rr2, 0, TAU)
            ctx.fill()

    # ------------------------------------------------------------ text: one question line, counter under it
    QY = 392.0
    CY = 560.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 80.0)
            font.draw(ctx, self.QUESTION[0], HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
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
        col = mix(CREAM, BALL, ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        txt = f"{n:,}"
        unit = self.UNIT[0] if n == 1 else self.UNIT[1]
        ctx.save()
        ctx.translate(HX, self.CY)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 320, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, txt, 0, 0, 150, col, anchor="c", alpha=ta, stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, unit, 0, 72, 54, CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 41)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=23, gain=0.5)
        env = np.ones(n + tail)
        for tv in VOLLEYS:
            if 11.0 < tv < T_REVEAL - 0.8:
                i0, i1, i2 = int((tv - 0.18) * sr), int((tv - 0.13) * sr), int(tv * sr)
                env[i0:i1] = np.minimum(env[i0:i1], np.linspace(1.0, 0.25, i1 - i0))
                env[i1:i2] = np.minimum(env[i1:i2], 0.25)
        bed *= env[:, None]
        # rolling rumble that fades as the boulder slows
        rum = au.noise(rng, self.dur, 160, 700)
        sp = np.interp(np.arange(len(rum)) / sr, self.tg, self.vg) / V0
        rum *= 0.5 * sp * (1.0 + 0.4 * np.sin(TAU * np.arange(len(rum)) / sr * 1.6))
        au.place(fx, rum, 0.0, 0.16)
        for i, te in enumerate(self.ev_t[1:-1], start=1):
            if te > T_REVEAL - 0.3:
                continue
            k = self.progress(te)
            for j in range(1 + int(3 * k)):                     # thwocks of balls on the rock
                au.place(fx, au.tick(900 + 500 * rng.random(), 0.05), te + 0.03 * j, 0.10 + 0.10 * k,
                         rng.uniform(-0.2, 0.6))
            au.place(fx, au.glide(260, 180, 0.08, decay=0.04, harm=0.5), te, 0.10 + 0.08 * k, 0.3)
        for i, tv in enumerate(VOLLEYS):                         # volley: crunch, creak of the stone, chips
            k = (i + 1) / len(VOLLEYS)
            au.place(fx, au.boom(rng, 0.6, 110.0, 50.0), tv, 0.30 + 0.35 * k)
            au.place(fx, au.clap(rng, 0.10), tv, 0.30 + 0.30 * k, 0.1)
            au.place(fx, au.glide(150 + 30 * rng.random(), 100, 0.4, decay=0.22, harm=0.95), tv + 0.05,
                     0.10 + 0.14 * k, -0.1)
            for c in range(3 + i // 4):
                au.place(fx, au.tick(2200 + 1800 * rng.random(), 0.04), tv + 0.08 + 0.35 * rng.random(),
                         0.06 + 0.05 * k, rng.uniform(-0.7, 0.7))
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 90.0, 35.0), T, 0.5)
        au.place(fx, au.clap(rng, 0.14), T, 0.35)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.05 + 0.05 * j, 0.2, 0.2 * (j - 2))
        for j, m_ in enumerate((79, 84, 86, 91)):
            au.place(fx, au.bell(au.hz(m_), 0.9), T + 0.3 + 0.06 * j, 0.08)
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=0.9, wet=0.12) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Tennis Balls to Stop a Rolling Boulder?"
        assert len(title) <= 60
        desc = (
            "How many tennis balls stop a rolling 12-ton boulder? Pick 3,000, 30,000 or 300,000 \U0001F447\n"
            "A round granite boulder 2 m (6.6 ft) across weighs about 11,300 kg (25,000 lb) and rolls at 5 m/s "
            "(11 mph). We fire 57 g tennis balls at 30 m/s (67 mph) straight at its middle, and each "
            "one bounces back off the rock (restitution 0.6). Every bounce takes a little of its motion away. "
            "The catch: a rolling boulder also spins, and the spin has to be stopped too, which makes it 40% "
            "harder to stop than the same rock sliding. Ideal case: every ball hits dead center and the road adds "
            "no drag.\n"
            "Made by Predixel: I honestly expected a few thousand. The spin is what surprised me. The desert, the "
            "rock and every thwock are generated by code, frame by frame, nothing filmed or recorded.\n"
            "New How Many? every day. Tomorrow: Which try gets the ice block through the hole?\n"
            "#simulation #satisfying #physics")
        pinned = "Under or over 10,000 balls? Pick one before it stops \U0001F3BE"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title,
            description=desc,
            tags=["boulder", "rolling boulder", "tennis balls", "how many tennis balls", "momentum",
                  "angular momentum", "physics", "physics simulation", "prediction", "satisfying",
                  "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon boulder, tennis balls and a "
                                              "desert road, nothing realistic that could be mistaken for real people, "
                                              "places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
            assumptions=[
                f"granite sphere 2.0 m across at 2,700 kg/m3 = {M_B:,.0f} kg, rolling without slipping at 5 m/s",
                "angular momentum about the road contact point = (2/5 + 1) M v R = 1.4 M v R, road grip acts at that "
                "point so it cannot change it",
                "tennis ball 57 g, fired at 30 m/s, hits at center height, coefficient of restitution on rock 0.6",
                "impulse per ball J = m (1 + e) (30 m/s + boulder speed), so N = 1.4 M / (m (1 + e)) ln(35 / 30)",
                f"N = {EXACT:,.1f}, rounded up to whole balls",
                "no rolling resistance from the road (it would help stop it a little), every ball hits dead center",
            ],
        )
