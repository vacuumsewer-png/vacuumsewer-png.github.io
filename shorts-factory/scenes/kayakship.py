"""KAYAK SHIP (SCALE family, wind against a crowd): how many kayakers to pull a cruise ship off the dock?

A cruise ship is pressed against its dock by a steady side wind. It is already rocking on frame 0. Kayakers tie on and
paddle away from the dock in bigger and bigger groups. Each new group snaps the towlines taut: the ship leans out,
creaks, the fenders spring a little, then a gust shoves it back onto the dock. It comes off for real only when the
kayakers together pull harder than the wind pushes on its side (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * wind push on the ship's side F = 1/2 rho Cd A v^2: air 1.225 kg/m3, drag coefficient 0.9 for a box-like side,
    side area above water 250 m x 45 m = 11,250 m2, wind 6 m/s (13 mph, a moderate breeze) -> 223.3 kN;
  * one kayaker can hold a steady towline pull of about 80 N (18 lbf), sprint peaks are 2 to 3 times that;
  * kayakers needed = 223,256 / 80 = 2,790.7 -> ANSWER = 2,791.
Before that the ship cannot leave the dock: the lean and creak on screen are the hull rolling a little on the fenders,
never a move away. After the reveal water drag (it grows with speed squared) keeps it slow. Ideal case: every kayaker
pulls straight out, all at the same time. The kayaks on screen are thinned (1:1 up to 16, then log-scaled), the
counter shows every kayaker. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

RHO, CD, A_SIDE, V_WIND = 1.225, 0.9, 250.0 * 45.0, 6.0
F_WIND = 0.5 * RHO * CD * A_SIDE * V_WIND ** 2
F_KAYAK = 80.0
EXACT = F_WIND / F_KAYAK
ANSWER = int(math.ceil(EXACT))
assert (ANSWER - 1) * F_KAYAK < F_WIND <= ANSWER * F_KAYAK

T_REVEAL = 23.0
T_TOTAL = 24.05

HX = 540.0
WATER_Y = 1180.0
SHIP_X = 330.0                    # screen x of the ship's center line
SC = 11.0                         # px per metre for the ship
ONE_TO_ONE = 16
M_SLOTS = 64
LURCHES = (0.5, 2.3, 4.1, 5.7, 7.2, 8.6, 9.9, 11.1, 12.2, 13.2, 14.2, 15.1, 16.0, 16.8, 17.6, 18.3, 19.0, 19.7,
           20.3, 20.9, 21.5, 22.0)
TEAL = hex_rgb("#5FE0D0")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m=M_SLOTS):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (m - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def lurch_shape(u):
    """Lean out as the lines snap taut, hold and shudder, gust shoves it back onto the fenders, small rebound."""
    if u <= 0 or u >= 1.5:
        return 0.0
    if u < 0.25:
        return ease_out(u / 0.25, 2)
    if u < 0.5:
        return 1.0 - 0.08 * math.sin((u - 0.25) * 55.0) ** 2
    if u < 0.75:
        return 1.0 - ease_in((u - 0.5) / 0.25, 2) * 1.25
    return -0.25 * math.exp(-(u - 0.75) / 0.2) * math.cos((u - 0.75) * 16.0)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY KAYAKS TO PULL THIS SHIP?",)
    UNIT = ("KAYAKER", "KAYAKERS")
    WHY = ("THE WIND PINS ITS HUGE SIDE TO THE DOCK",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.42, 0.05)
    ROOT = 43
    EQ = ((50, -18.0), (120, -13.0), (250, -8.0), (500, 0.0), (900, 0.5), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        rng = np.random.default_rng(13)
        cand = []
        for _ in range(20000):
            y = rng.uniform(1250, 1800)
            x = rng.uniform(600, 1020)
            cand.append((math.hypot((x - 640) / 1.6, y - 1300) + 40 * rng.random(), x, y))
        cand.sort()
        slots = []
        for _, x, y in cand:
            r = self.kr(y)
            if x + r * 1.6 > 1040:
                continue
            if all((x - o["x"]) ** 2 / 2.6 + (y - o["y"]) ** 2 > (0.75 * (r + o["r"])) ** 2 for o in slots):
                slots.append(dict(x=x, y=y, r=r, ph=TAU * rng.random(), col=int(rng.integers(0, 4))))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.02 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.order = sorted(range(self.m), key=lambda i: slots[i]["y"])
        self.gulls = [(rng.uniform(0, 1), rng.uniform(0.3, 1.0)) for _ in range(5)]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            wind_ms=V_WIND, side_area_m2=A_SIDE, drag_coefficient=CD, air_density=RHO, wind_force_n=round(F_WIND),
            kayaker_pull_n=F_KAYAK, exact_kayakers=round(EXACT, 2),
            pull_before_reveal_pct=round(100 * pre[-1] * F_KAYAK / F_WIND, 1), kayaks_drawn_max=self.m,
            lurches_s=list(LURCHES),
            note="answer = ceil(0.5 x 1.225 x 0.9 x 11,250 m2 x (6 m/s)^2 / 80 N); kayaks thinned on screen, counter exact")

    @staticmethod
    def kr(y):
        return 20.0 + 0.06 * (y - 1250)

    def lurch(self, t):
        if t >= self.T_REV:
            return 0.0
        return sum((0.45 + 0.55 * (i / (len(LURCHES) - 1)) ** 1.1) * lurch_shape(t - t0) for i, t0 in enumerate(LURCHES))

    def lnorm(self, t):
        """Unweighted lean: +1 leaning out on taut lines, negative while a gust shoves it back."""
        if t >= self.T_REV:
            return 0.0
        return clamp(sum(lurch_shape(t - t0) for t0 in LURCHES), -0.4, 1.0)

    def gust_amt(self, t):
        """0..1, strongest while a gust shoves the ship back onto the dock."""
        g = 0.0
        for i, t0 in enumerate(LURCHES):
            u = t - t0
            if 0.35 < u < 1.1:
                g = max(g, math.sin(math.pi * (u - 0.35) / 0.75) * (0.6 + 0.4 * i / len(LURCHES)))
        return g

    def gap(self, t):
        """Distance off the dock (m): zero before the reveal, then slow drift (drag grows with speed squared)."""
        d = t - self.T_REV
        return 0.0 if d <= 0 else 3.0 * d * d

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        lu = self.lurch(t)
        zoom = 1.0 + 0.16 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.04 * k ** 1.5
        shake = 0.5 + 1.4 * k * k + 5.0 * abs(lu) * (0.3 + k) + (8.0 * math.exp(-d / 0.3) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 53.0), 1100.0 + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -1100.0)
        self.draw_sky(ctx, t, k)
        self.draw_dock(ctx, t)
        ln = self.lnorm(t)
        roll = math.radians(4.0 + 2.5 * k) * ln                          # heel toward the kayaks, then shoved back
        if d > 0:
            roll = math.radians(6.5) * ease_out(clamp(d / 0.3), 2)
        sx = SHIP_X + self.gap(t) * SC + 8.0 * ln
        self.draw_ship(ctx, t, sx, roll, lu, d)
        self.draw_water(ctx, t, k, sx, d)
        self.draw_lines_and_kayaks(ctx, t, k, sx, roll, lu, d)
        self.draw_gust(ctx, t, k, sx)
        self.draw_splash(ctx, t, sx)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, SHIP_X, 900, 900, (1.0, 0.95, 0.8), 0.35 * a)
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t, k):
        g = cairo.LinearGradient(0, -100, 0, WATER_Y)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#3F86D8"), hex_rgb("#40407E"), 0.6 * k))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#CDEBFF"), hex_rgb("#FFB27A"), 0.8 * k))
        ctx.set_source(g)
        ctx.rectangle(-100, -100, W + 200, WATER_Y + 100)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, 760 + 250 * k, 520, mix((1, 0.97, 0.85), (1, 0.6, 0.3), k), 0.3 + 0.2 * k)
        ctx.restore()
        for i in range(7):                                    # clouds racing left: the wind
            h1 = (i * 0.618034) % 1.0
            cx = (1500 - (h1 * 1500 + 40 * t * (0.7 + 0.5 * h1)) % 1500) - 200
            cy = 520 + 520 * ((i * 0.381966 + 0.2) % 1.0)
            r = 80 + 60 * h1
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(1.0, 0.42)
            for ox, rr in ((-0.8, 0.7), (0.0, 1.0), (0.85, 0.75)):
                gg = cairo.RadialGradient(ox * r, 0, 0, ox * r, 0, rr * r)
                gg.add_color_stop_rgba(0, 1, 1, 1, 0.5)
                gg.add_color_stop_rgba(1, 1, 1, 1, 0.0)
                ctx.set_source(gg)
                ctx.arc(ox * r, 0, rr * r, 0, TAU)
                ctx.fill()
            ctx.restore()
        for j, (fx, sp) in enumerate(self.gulls):              # gulls blown sideways
            x = (1200 - (fx * 1200 + 90 * t * sp) % 1300)
            y = 620 + 90 * j + 10 * math.sin(t * 3 + j)
            ctx.move_to(x - 14, y)
            ctx.curve_to(x - 7, y - 9 * abs(math.sin(t * 7 + j)), x - 3, y - 6, x, y)
            ctx.curve_to(x + 3, y - 6, x + 7, y - 9 * abs(math.sin(t * 7 + j)), x + 14, y)
            ctx.set_source_rgba(*INK, 0.8)
            ctx.set_line_width(3)
            ctx.stroke()

    def draw_dock(self, ctx, t):
        x1 = SHIP_X - 16.5 * SC - 6                            # dock face, the ship's port side rests on fenders
        ctx.rectangle(-100, WATER_Y - 70, x1 + 100, 70 + 260)
        ctx.set_source(lin(0, WATER_Y - 70, 0, WATER_Y + 200, ((0, hex_rgb("#BDB6AA")), (1, hex_rgb("#6E675E")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.rectangle(x1 - 30, WATER_Y - 96, 18, 26)                   # bollard
        ctx.set_source_rgb(0.25, 0.25, 0.28)
        ctx.fill()

    def draw_ship(self, ctx, t, sx, roll, lu, d):
        """Cruise ship seen bow-on: white superstructure in decks, blue hull, funnel. Rolls about the waterline."""
        bw = 32.0 * SC
        ctx.save()
        ctx.translate(sx, WATER_Y)
        ctx.rotate(roll)
        # hull (below and just above the water)
        ctx.move_to(-bw / 2, -8 * SC)
        ctx.line_to(bw / 2, -8 * SC)
        ctx.line_to(bw / 2 - 1.5 * SC, 4 * SC)
        ctx.curve_to(bw / 4, 8 * SC, -bw / 4, 8 * SC, -bw / 2 + 1.5 * SC, 4 * SC)
        ctx.close_path()
        ctx.set_source(lin(-bw / 2, 0, bw / 2, 0, ((0, hex_rgb("#0E2A5A")), (0.4, hex_rgb("#2E5FA8")),
                                                   (1, hex_rgb("#0A1E40")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.move_to(0, -8 * SC)                                       # the bow stem, pointing at us
        ctx.line_to(0, 6 * SC)
        ctx.set_source_rgb(0.04, 0.1, 0.22)
        ctx.set_line_width(6)
        ctx.stroke()
        for sgn in (-1, 1):                                            # hull flare toward the bow
            ctx.move_to(0, -8 * SC)
            ctx.curve_to(sgn * bw * 0.2, -2 * SC, sgn * bw * 0.25, 3 * SC, sgn * bw * 0.4, 5 * SC)
            ctx.set_source_rgba(1, 1, 1, 0.18)
            ctx.set_line_width(4)
            ctx.stroke()
        # superstructure decks
        y = -8 * SC
        for i in range(11):
            w_ = bw * (1.0 - 0.02 * i) if i < 9 else bw * (0.75 - 0.1 * (i - 9))
            h_ = 3.2 * SC
            rounded_rect(ctx, -w_ / 2, y - h_, w_, h_, 4)
            ctx.set_source(lin(-w_ / 2, 0, w_ / 2, 0, ((0, hex_rgb("#C9D2DE")), (0.35, hex_rgb("#FFFFFF")),
                                                       (1, hex_rgb("#A9B4C4")))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(3)
            ctx.stroke()
            ctx.set_source_rgba(0.15, 0.3, 0.5, 0.75)                   # balcony windows
            for j in range(9):
                wx = -w_ / 2 + (0.06 + 0.1 * j) * w_
                ctx.rectangle(wx, y - h_ * 0.75, 0.065 * w_, h_ * 0.45)
            ctx.fill()
            if i == 2:                                                 # lifeboats along the sides
                for sgn in (-1, 1):
                    rounded_rect(ctx, sgn * w_ / 2 - (0 if sgn > 0 else 2.2 * SC), y - h_ * 0.9, 2.2 * SC, h_ * 0.7, 6)
                    ctx.set_source_rgb(1.0, 0.55, 0.1)
                    ctx.fill_preserve()
                    ctx.set_source_rgb(*INK)
                    ctx.set_line_width(3)
                    ctx.stroke()
            y -= h_
        # mast with a flag streaming toward the dock (the wind blows from the right)
        fy = y - 7 * SC
        ctx.move_to(0, fy)
        ctx.line_to(0, fy - 9 * SC)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        gs = self.gust_amt(t)
        L = 7 * SC
        ctx.move_to(0, fy - 9 * SC)
        for j in range(1, 9):
            ctx.line_to(-L * j / 8, fy - 9 * SC + (2 + 5 * gs) * math.sin(t * (9 + 10 * gs) + j * 0.9) * j / 8 * 3)
        for j in range(8, -1, -1):
            ctx.line_to(-L * j / 8, fy - 6 * SC + (2 + 5 * gs) * math.sin(t * (9 + 10 * gs) + j * 0.9) * j / 8 * 3)
        ctx.close_path()
        ctx.set_source_rgb(0.95, 0.3, 0.25)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
        # funnel
        ctx.move_to(-5 * SC, y)
        ctx.line_to(-4 * SC, y - 7 * SC)
        ctx.line_to(4 * SC, y - 7 * SC)
        ctx.line_to(5 * SC, y)
        ctx.close_path()
        ctx.set_source(lin(-5 * SC, 0, 5 * SC, 0, ((0, hex_rgb("#A82828")), (0.4, hex_rgb("#E84A3A")),
                                                   (1, hex_rgb("#7A1818")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.restore()
        # fenders between hull and dock: squeezed, spring a little with each lean, free after the reveal
        x1 = SHIP_X - 16.5 * SC - 6
        ln = self.lnorm(t)
        sq = clamp(0.55 + 0.4 * max(0.0, ln) - 0.8 * max(0.0, -ln), 0.22, 1.0)
        for fy in (WATER_Y - 45, WATER_Y - 125):
            free = d > 0
            w_ = 44 if free else 44 * sq
            hh = 70 * (1.0 + 0.25 * (1.0 - sq)) if not free else 70
            ctx.save()
            ctx.translate(x1 + w_ / 2 + 2, fy)
            ctx.scale(w_ / 44, hh / 70)
            rounded_rect(ctx, -22, -35, 44, 70, 18)
            ctx.restore()
            ctx.set_source(lin(x1, 0, x1 + 30, 0, ((0, (0.1, 0.1, 0.12)), (0.5, (0.35, 0.35, 0.4)), (1, (0.08, 0.08, 0.1)))))
            ctx.fill()

    def draw_water(self, ctx, t, k, sx, d):
        ctx.set_source(lin(0, WATER_Y, 0, H, ((0, mix(hex_rgb("#3A86B8"), hex_rgb("#5A6A9A"), k)),
                                              (1, hex_rgb("#0E2A46")))))
        x1 = SHIP_X - 16.5 * SC - 6
        ctx.rectangle(x1, WATER_Y, W + 100 - x1, H - WATER_Y + 60)
        ctx.rectangle(-100, WATER_Y + 200, x1 + 100, H)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.35)                     # wind ripples running left
        ctx.set_line_width(3)
        for j in range(16):
            y = WATER_Y + 25 + j * j * 2.4
            off = (t * (60 + 4 * j) + j * 97) % 220
            x = x1 + 20 - off
            while x < W + 40:
                if x > x1 + 10:
                    ctx.move_to(x, y)
                    ctx.line_to(x + 30 + j * 2, y)
                x += 220
        ctx.stroke()
        if d > 0:                                              # churned water opening between dock and hull
            a = clamp(d / 0.25)
            gx0, gx1 = x1, sx - 16 * SC + 6
            for j in range(6):
                ctx.save()
                ctx.translate(lerp(gx0, gx1 + 30, (j + 0.5) / 6), WATER_Y + 6)
                ctx.scale(1.0, 0.35)
                ctx.arc(0, 0, 18 + 30 * a + 6 * math.sin(t * 20 + j), 0, TAU)
                ctx.restore()
                ctx.set_source_rgba(1, 1, 1, 0.75 * a)
                ctx.fill()

    def draw_gust(self, ctx, t, k, sx):
        """Gust streaks and spray racing left onto the ship's side."""
        g = self.gust_amt(t)
        base = 0.15 + 0.1 * k
        for j in range(22):
            sp = 1500 + 300 * (j % 5)
            x = W + 120 - ((t * sp + j * 211) % (W + 400))
            y = 650 + (j * 37) % 520
            ln_ = 80 + 220 * g
            ctx.move_to(x, y)
            ctx.line_to(x + ln_, y - 6)
            ctx.set_source_rgba(1, 1, 1, min(0.85, base + 0.6 * g))
            ctx.set_line_width(4 + 6 * g)
            ctx.stroke()
        if g > 0.05:
            for j in range(10):                                   # spray off the water against the hull
                u = (t * 3 + j / 10) % 1.0
                x = sx + 16 * SC + 60 + 160 * (1 - u)
                y = WATER_Y - 10 - 90 * math.sin(math.pi * u) * (0.4 + 0.6 * ((j * 7) % 5) / 5)
                ctx.arc(x, y, 6 + 8 * g, 0, TAU)
                ctx.set_source_rgba(1, 1, 1, 0.8 * g * (1 - u))
                ctx.fill()

    def draw_splash(self, ctx, t, sx):
        """Waterline splash each time the hull rolls out or is shoved back."""
        for t0 in LURCHES:
            for ts in (t0 + 0.05, t0 + 0.6):
                u = t - ts
                if 0 <= u < 0.6 and t0 < self.T_REV:
                    for side in (-1, 1):
                        ctx.save()
                        ctx.translate(sx + side * 16 * SC, WATER_Y + 4)
                        ctx.scale(1.0, 0.45)
                        ctx.arc(0, 0, 30 + 200 * u, math.pi, TAU)
                        ctx.restore()
                        ctx.set_source_rgba(1, 1, 1, 0.85 * (1 - u / 0.6))
                        ctx.set_line_width(9)
                        ctx.stroke()

    def draw_kayak(self, ctx, x, y, r, ph, col, t, pull):
        """Kayak pointing away from the ship (to the right), paddler stroking."""
        cols = (hex_rgb("#F0B020"), hex_rgb("#E8443A"), hex_rgb("#2FB37A"), hex_rgb("#F07A1A"))
        ctx.save()
        ctx.translate(x, y)
        ctx.save()
        ctx.scale(1.0, 0.3)
        ctx.arc(0, r * 0.4, r * 1.7, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(1, 1, 1, 0.25 + 0.2 * pull)        # wake
        ctx.fill()
        ctx.move_to(-r * 1.6, 0)
        ctx.curve_to(-r * 0.8, -r * 0.35, r * 0.8, -r * 0.35, r * 1.6, -r * 0.05)
        ctx.curve_to(r * 0.8, r * 0.3, -r * 0.8, r * 0.3, -r * 1.6, 0)
        ctx.close_path()
        c = cols[col]
        ctx.set_source(lin(0, -r * 0.35, 0, r * 0.3, ((0, mix(c, (1, 1, 1), 0.4)), (1, mix(c, (0, 0, 0), 0.35)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(max(2.0, r * 0.1))
        ctx.stroke()
        ctx.arc(0, -r * 0.55, r * 0.28, 0, TAU)                 # paddler
        ctx.set_source_rgb(0.95, 0.75, 0.55)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        a = math.sin(t * 7.0 + ph) * 0.9
        ctx.move_to(-r * 0.9 * math.cos(a), -r * 0.3 - r * 0.5 * math.sin(a))
        ctx.line_to(r * 0.9 * math.cos(a), -r * 0.3 + r * 0.5 * math.sin(a))
        ctx.set_line_width(max(2.0, r * 0.12))
        ctx.stroke()
        ctx.restore()

    def draw_lines_and_kayaks(self, ctx, t, k, sx, roll, lu, d):
        bx, by = sx + 16.5 * SC, WATER_Y - 8 * SC              # towlines tie on at the starboard deck edge
        bx += math.sin(roll) * 8 * SC
        taut = clamp(0.3 + 0.7 * max(0.0, lu)) if d < 0 else 1.0
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            pop = ease_out_back(clamp(age / 0.25)) if age < 0.25 and sl["ta"] > 0 else 1.0
            kx = sl["x"] + self.gap(t) * SC * 0.9 + 4.0 * max(0.0, lu) + (40.0 * d if d > 0 else 0.0)
            ky = sl["y"]
            tx = kx - 1.5 * sl["r"]
            sag = 40.0 * (1.0 - taut)
            ctx.move_to(bx, by)
            ctx.curve_to(lerp(bx, tx, 0.35), lerp(by, ky, 0.35) + sag, lerp(bx, tx, 0.7), lerp(by, ky, 0.7) + sag, tx, ky)
            ctx.set_source_rgba(0.95, 0.9, 0.7, 0.9)
            ctx.set_line_width(2.5)
            ctx.stroke()
            self.draw_kayak(ctx, kx, ky, sl["r"] * pop, sl["ph"], sl["col"], t, taut)

    # ------------------------------------------------------------ text
    QY = 392.0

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
        col = mix(CREAM, TEAL, ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(780, 640)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        txt = f"{n:,}"
        sz = min(130.0, 300.0 / max(1e-6, font.width(txt, 1.0)))
        font.draw(ctx, txt, 0, 0, sz, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 60, 46, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 3)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=31, gain=0.5)
        env = np.ones(n + tail)
        for tv in LURCHES:
            h = tv + 0.5
            if 11.0 < h < T_REVEAL - 0.8:
                i0, i1, i2 = int((h - 0.18) * sr), int((h - 0.13) * sr), int(h * sr)
                env[i0:i1] = np.minimum(env[i0:i1], np.linspace(1.0, 0.3, i1 - i0))
                env[i1:i2] = np.minimum(env[i1:i2], 0.3)
        bed *= env[:, None]
        wind = au.noise(rng, self.dur, 400, 2500)
        wind *= 0.5 + 0.3 * np.sin(TAU * np.arange(len(wind)) / sr * 0.31)
        au.place(fx, wind, 0.0, 0.05)
        for i, te in enumerate(self.ev_t[1:-1], start=1):            # paddle splashes as groups join
            k = self.progress(te)
            sp = au.noise(rng, 0.1, 900, 4000) * np.exp(-np.arange(int(0.1 * sr)) / sr / 0.025)
            au.place(fx, sp, te, 0.12 + 0.1 * k, rng.uniform(0.1, 0.7))
            au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 2, 4, 7, 9)[i % 5] + int(5 * k)), 0.2), te,
                     0.06 + 0.06 * k, 0.3)
        for i, t0 in enumerate(LURCHES):                               # lines twang taut, hull creaks, fender thump
            k = (i + 1) / len(LURCHES)
            au.place(fx, au.glide(520, 760, 0.12, decay=0.06, harm=0.4), t0, 0.08 + 0.08 * k, 0.4)
            au.place(fx, au.glide(330 + 40 * rng.random(), 250, 0.45, decay=0.25, harm=0.95), t0 + 0.1,
                     0.10 + 0.14 * k, 0.0)
            au.place(fx, au.boom(rng, 0.4, 240.0, 120.0), t0 + 0.72, 0.14 + 0.24 * k, -0.4)
            au.place(fx, au.clap(rng, 0.07), t0 + 0.72, 0.08 + 0.2 * k, -0.4)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        horn = au.pad(au.hz(self.ROOT + 24), 1.0, attack=0.05, release=0.3) + 0.5 * au.pad(au.hz(self.ROOT + 31), 1.0, attack=0.05, release=0.3)
        au.place(fx, horn, T + 0.05, 0.22)                             # ship's horn as it comes off
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.16, 0.2 * (j - 2))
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
        title = "The Wind Pins a Cruise Ship to the Dock… Can Kayakers Win?"
        assert len(title) <= 60
        desc = (
            "Tow lines on, paddles in: how big does the kayak crowd get before the ship lets go? \U0001F447\n"
            "A steady 6 m/s (13 mph) breeze presses on the ship's side, about 250 m long and 45 m tall above the "
            "water. Wind push grows with the wind speed squared times the area it hits, so that side takes about "
            "223 kN (50,000 lbf). One kayaker can hold a steady towline pull of about 80 N (18 lbf). The ship only "
            "leaves the dock once the kayakers out-pull the wind. Ideal case: everyone pulls straight out at the "
            "same moment.\n"
            "Made by Predixel: I like that the real opponent here is invisible, it is just air. I wrote the waves, "
            "the flag and the paddles as a few hundred lines of Python, there is no filmed or recorded material.\n"
            "New How Many? every day.\n"
            "#simulation #satisfying #physics")
        pinned = "Team 1,000 or team 10,000? \U0001F6F6"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["cruise ship", "kayak", "kayakers", "how many kayaks", "wind force", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon cruise ship and kayaks, "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "side area above water 250 m x 45 m = 11,250 m2, drag coefficient 0.9 for a flat, box-like side",
                "steady wind 6 m/s (13 mph) straight onto the side, air density 1.225 kg/m3",
                f"wind push = 0.5 x 1.225 x 0.9 x 11,250 x 6^2 = {F_WIND:,.0f} N",
                "one kayaker holds a steady towline pull of 80 N (18 lbf), sprint peaks are 2 to 3 times that",
                f"kayakers = {F_WIND:,.0f} / 80 = {EXACT:,.1f}, rounded up",
                "before that the ship stays on the dock (the lean on screen is the hull rolling on the fenders), "
                "after it water drag, which grows with speed squared, keeps it slow",
            ],
        )
