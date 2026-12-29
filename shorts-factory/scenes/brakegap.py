"""BRAKE GAP (PARADOX family): will the train stop before the snowman?

A 40 mph train has its emergency brakes on from before frame 0. A snowman stands on the snowy track 656 ft ahead. The
camera looks down the track over the snowman, so the train starts small and ends up filling the frame. Four icy
stretches cut the grip in half: every time the train hits one it stops slowing properly, fishtails and throws snow.
The gap and the speed are on screen all the way. It stops 15 inches short (the reveal).

Model (constants stated here and in the description, the motion is computed from them, nothing is edited):
  * every wheel braked, so the braking force is grip x weight and the train's weight cancels: a = grip x g + r(v);
  * grip 0.088 on snowy rail, 0.045 on the icy stretches (steel on steel at the slippery end of the range);
  * rolling resistance r(v) = 0.015 + 0.0003 v m/s2;
  * 17.88 m/s (40 mph) with 200.10 m (656 ft) to go on frame 0, integrated at 2,400 steps per second;
  * the starting gap was picked by the author to make it close. The stopping distance is computed.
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
FT = 0.3048
MPH = 0.44704
V0 = 40.0 * MPH
GAP0 = 200.10
GRIP_SNOW, GRIP_ICE = 0.088, 0.045
R0, R1 = 0.015, 0.0003
ICE = ((125.0, 108.0), (72.0, 60.0), (38.0, 31.0), (13.5, 11.0))     # icy stretches, as gap to the snowman (m)
DT = 1 / 2400


def simulate():
    t, x, v, on = 0.0, 0.0, V0, False
    ts, xs, vs, ev = [0.0], [0.0], [V0], []
    while True:
        g = GAP0 - x
        ice = any(lo < g <= hi for hi, lo in ICE)
        if ice != on:
            ev.append((t, ice))
            on = ice
        a = (GRIP_ICE if ice else GRIP_SNOW) * G + R0 + R1 * v
        v -= a * DT
        t += DT
        if v <= 0:
            break
        x += v * DT
        assert x < GAP0
        ts.append(t)
        xs.append(x)
        vs.append(v)
    return np.array(ts), np.array(xs), np.array(vs), ev, t


SIM_T, SIM_X, SIM_V, EVENTS, T_STOP = simulate()
GAP_END = GAP0 - float(SIM_X[-1])
ANSWER_IN = int(round(GAP_END / 0.0254))
ICE_ON = [t for t, ice in EVENTS if ice]
ICE_OFF = [t for t, ice in EVENTS if not ice]
T_REVEAL = T_STOP
T_TOTAL = round((T_REVEAL + 2.05) * 30) / 30
assert len(ICE_ON) == 4 and 21.5 < T_REVEAL < 23.2, (EVENTS, T_REVEAL)


def gap_at(t):
    return GAP0 - float(np.interp(t, SIM_T, SIM_X))


def speed_at(t):
    return float(np.interp(t, SIM_T, SIM_V)) if t < T_STOP else 0.0


def ice_level(t):
    """0..1, how much the train is sliding (smooth, display only)."""
    k = 0.0
    for a, b in zip(ICE_ON, ICE_OFF):
        k = max(k, ramp(t, a, a + 0.12) * (1.0 - ramp(t, b, b + 0.35)))
    return k


# ---------------------------------------------------------------------- camera (true perspective, long lens)
CAM_X, CAM_Y = 2.2, 3.4      # camera beside and above the rail center (m)
Z_SNOW = 25.0                # snowman distance from the camera (m)
HALF_BODY = 0.55             # snowman back is this far behind its center
HOR = 612.0                  # horizon on screen
NIGHT = (hex_rgb("#0B1A3A"), hex_rgb("#2C4C80"), hex_rgb("#E58E8A"))
SNOW_FAR, SNOW_NEAR = hex_rgb("#8FB2DC"), hex_rgb("#3E64A0")
RED, RED_D = hex_rgb("#E23A2C"), hex_rgb("#7A1712")
TEAL = hex_rgb("#5FE0D8")
GAUGE = 0.75
LOCO_W, LOCO_H = 1.55, 4.55
CARS = ((0.0, 17.0), (18.0, 38.0), (39.0, 59.0), (60.0, 80.0))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER_IN)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        g.add_color_stop_rgba(o, *(c if len(c) == 4 else (*c, 1.0)))
    return g


class Cam:
    def __init__(self, t):
        k = ease_in_out(clamp(t / T_REVEAL))
        self.f = lerp(6050.0, 6500.0, k) * (1.0 + 0.05 * (1.0 - ease_out(clamp(t / 0.9), 2)))
        self.vx = lerp(925.0, 985.0, k)

    def s(self, z):
        return self.f / z

    def p(self, x, y, z):
        s = self.f / z
        return self.vx + (x - CAM_X) * s, HOR + (CAM_Y - y) * s


class Scene(ScaleScene):
    QUESTION = ("WILL THE TRAIN STOP IN TIME?",)
    WHY = ("TWICE THE SPEED NEEDS 4X THE ROOM",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.30, 0.05)
    ROOT = 41
    EQ = ((50, -12.0), (120, -6.0), (300, -1.0), (900, 0.0), (3000, 1.0), (8000, 0.0), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER_IN)
        rng = np.random.default_rng(11)
        self.flakes = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.3, 1.0), rng.uniform(0, TAU))
                       for _ in range(190)]
        self.stars = [(rng.uniform(0, W), rng.uniform(0, 470), rng.uniform(1.0, 2.5)) for _ in range(45)]
        self.pines = sorted([(rng.uniform(-46, -8.0), rng.uniform(75, 260), rng.uniform(5, 10)) for _ in range(46)],
                            key=lambda q: -q[1])
        self.spray = [(rng.uniform(-1, 1), rng.uniform(0.4, 1.0), rng.uniform(0.6, 1.4), rng.uniform(0, 1))
                      for _ in range(97)]
        self.humps = [(rng.uniform(-14, 3.2), rng.uniform(15, 70), rng.uniform(0.5, 1.6)) for _ in range(26)]
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner=f"STOPS {ANSWER_IN} IN SHORT", answer=f"{ANSWER_IN} inches short",
            reveal_s=round(T_REVEAL, 3), start_gap_ft=round(GAP0 / FT, 1), start_speed_mph=40.0,
            stopping_distance_ft=round((GAP0 - GAP_END) / FT, 1), gap_left_m=round(GAP_END, 3),
            ice_hits=[dict(t=round(a, 2), gap_ft=round(gap_at(a) / FT, 1), mph_in=round(speed_at(a) / MPH, 1),
                           mph_out=round(speed_at(b) / MPH, 1)) for a, b in zip(ICE_ON, ICE_OFF)],
            note="grip 0.088 on snow, 0.045 on ice, all wheels braked, the train's weight cancels out")

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - T_REVEAL
        gap, v = gap_at(t), speed_at(t)
        near = clamp(26.0 / (gap + 26.0))                          # 0.1 far away .. 1 at the snowman
        ice = ice_level(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        c = Cam(t)
        shake = (0.4 + 4.0 * near) * (v / V0) ** 0.5 * (1.0 + 1.8 * ice)
        if d > 0:
            shake = 15.0 * math.exp(-d / 0.16)
        ctx.save()
        ctx.translate(shake * math.sin(t * 57.0), shake * math.cos(t * 43.0))
        self.draw_back(ctx, c, t, near)
        self.draw_track(ctx, c, t, near)
        self.draw_train(ctx, c, t, gap, v, near, ice, d)
        self.draw_spray(ctx, c, t)
        self.draw_light(ctx, c, t, gap, near)
        self.draw_snowman(ctx, c, t, near, v, d)
        self.draw_flakes(ctx, t)
        ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d, gap, v, ice)

    def draw_back(self, ctx, c, t, near):
        ctx.set_source(lin(0, 0, 0, HOR, ((0, NIGHT[0]), (0.6, NIGHT[1]), (1, NIGHT[2]))))
        ctx.rectangle(-60, -60, W + 120, HOR + 80)
        ctx.fill()
        for x, y, r in self.stars:
            ctx.arc(x, y, r, 0, TAU)
            ctx.set_source_rgba(1, 1, 1, 0.55 * (1 - y / 520))
            ctx.fill()
        for off, h, col in ((0.0, 74, "#6C6FA6"), (2.1, 44, "#4A5E96")):   # hills
            ctx.move_to(-80, HOR + 6)
            for x in range(-80, W + 121, 40):
                ctx.line_to(x, HOR - h * (0.55 + 0.45 * math.sin(x * 0.006 + off) * math.cos(x * 0.0023 + off)))
            ctx.line_to(W + 120, HOR + 6)
            ctx.close_path()
            ctx.set_source_rgb(*hex_rgb(col))
            ctx.fill()
        ctx.set_source(lin(0, HOR, 0, H, ((0, SNOW_FAR), (0.35, mix(SNOW_FAR, SNOW_NEAR, 0.45)), (1, SNOW_NEAR))))
        ctx.rectangle(-60, HOR, W + 120, H - HOR + 60)
        ctx.fill()
        for x, z, w in self.humps:                                 # soft drifts
            px, py = c.p(x, 0, z)
            s = c.s(z)
            ctx.save()
            ctx.translate(px, py)
            ctx.scale(w * s, 0.13 * w * s)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            ctx.set_source_rgba(0.78, 0.88, 1.0, 0.13)
            ctx.fill()
        for x, z, h in self.pines:
            px, py = c.p(x, 0, z)
            s = c.s(z)
            if px < -200 or px > W + 200:
                continue
            fade = clamp((z - 75) / 200)
            for j in range(3):
                y0, wd = py - s * h * (0.10 + 0.27 * j), s * h * (0.24 - 0.055 * j)
                polygon(ctx, ((px - wd, y0), (px + wd, y0), (px, y0 - s * h * 0.42)))
                ctx.set_source_rgb(*mix(hex_rgb("#143A4A"), hex_rgb("#5A74A6"), fade))
                ctx.fill()
                polygon(ctx, ((px - wd * 0.62, y0 - s * h * 0.16), (px + wd * 0.40, y0 - s * h * 0.25),
                              (px, y0 - s * h * 0.42)))
                ctx.set_source_rgba(0.90, 0.95, 1.0, 0.85)
                ctx.fill()

    def quad(self, ctx, c, x0, x1, z0, z1, y=0.0):
        polygon(ctx, (c.p(x0, y, z0), c.p(x1, y, z0), c.p(x1, y, z1), c.p(x0, y, z1)))

    def draw_track(self, ctx, c, t, near):
        self.quad(ctx, c, -2.1, 2.1, 9.0, 420.0)
        ctx.set_source(lin(0, HOR, 0, H, ((0, hex_rgb("#7C9CCB")), (1, hex_rgb("#2C4B80")))))
        ctx.fill()
        z = 140.0
        while z > 9.0:                                             # sleepers under a dusting of snow
            self.quad(ctx, c, -1.3, 1.3, z, z + 0.26)
            ctx.set_source_rgba(0.24, 0.17, 0.17, 0.75 * clamp((150 - z) / 60))
            ctx.fill()
            z -= 0.65
        for hi, lo in ICE:                                         # icy stretches: glossy cyan
            z0, z1 = Z_SNOW + HALF_BODY + lo, Z_SNOW + HALF_BODY + hi
            self.quad(ctx, c, -1.75, 1.75, z0, z1)
            y0, y1 = c.p(0, 0, z1)[1], c.p(0, 0, z0)[1]
            sh = 0.5 + 0.5 * math.sin(t * 2.4 + lo)
            ctx.set_source(lin(0, y0, 0, y1, ((0, (0.55, 0.98, 1.0, 0.85)), (0.5, (0.86, 1.0, 1.0, 0.75 + 0.2 * sh)),
                                              (1, (0.36, 0.85, 0.98, 0.85)))))
            ctx.fill()
        for x in (-GAUGE, GAUGE):
            self.quad(ctx, c, x - 0.055, x + 0.055, 9.0, 420.0)
            ctx.set_source_rgb(*INK)
            ctx.fill()
            self.quad(ctx, c, x - 0.03, x + 0.035, 9.0, 420.0, 0.05)
            ctx.set_source(lin(0, HOR, 0, H, ((0, (1.0, 0.82, 0.72)), (0.4, (0.75, 0.82, 0.92)), (1, (0.55, 0.64, 0.78)))))
            ctx.fill()

    # ------------------------------------------------------------ train
    def draw_train(self, ctx, c, t, gap, v, near, ice, d):
        zf = Z_SNOW + HALF_BODY + gap
        yaw = 0.0
        for a in ICE_ON:                                           # fishtail when it hits ice (display only)
            u = t - a
            if u > 0:
                yaw += 0.34 * math.sin(u * 9.0) * math.exp(-u / 0.75) * min(1.0, u / 0.08)
        rock = math.radians(3.6) * yaw / 0.34 + math.radians(0.35) * math.sin(t * 21) * v / V0
        nod = 0.0
        if d > 0:
            nod = 0.13 * math.sin(d * 13) * math.exp(-d / 0.28)     # settles back on its springs after the stop
        for a, b in reversed(CARS):
            self.draw_side(ctx, c, zf + a, zf + b, a == 0.0, yaw * (0.5 if a == 0 else -0.7))
            if a > 0:
                self.draw_plain_front(ctx, c, zf + a)
        s = c.s(zf)
        px, py = c.p(yaw * 0.5, 0, zf)
        ctx.save()                                                 # shadow under the nose
        ctx.translate(px, py)
        ctx.scale(1.9 * s, 0.10 * s + 2)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0.02, 0.05, 0.14, 0.6)
        ctx.fill()
        ctx.save()
        ctx.translate(px, py)
        ctx.rotate(rock)
        ctx.scale(s, -s)
        ctx.translate(0, nod)
        self.draw_face(ctx, s, t, near)
        ctx.restore()

    def draw_plain_front(self, ctx, c, z):
        polygon(ctx, (c.p(-LOCO_W, 0.6, z), c.p(LOCO_W, 0.6, z), c.p(LOCO_W, 4.2, z), c.p(-LOCO_W, 4.2, z)))
        ctx.set_source_rgb(*mix(RED_D, INK, 0.4))
        ctx.fill()

    def draw_side(self, ctx, c, z0, z1, loco, dx):
        X = LOCO_W
        xa, xb = X + dx, X + dx * 0.2

        def q(y0, y1, k0=0.0, k1=1.0):
            za, zb = lerp(z0, z1, k0), lerp(z0, z1, k1)
            x0, x1 = lerp(xa, xb, k0), lerp(xa, xb, k1)
            polygon(ctx, (c.p(x0, y0, za), c.p(x1, y0, zb), c.p(x1, y1, zb), c.p(x0, y1, za)))
        top = 4.1 if loco else 4.2
        x0, _ = c.p(xa, 0, z0)
        x1, _ = c.p(xb, 0, z1)
        q(0.25, 0.95)
        ctx.set_source_rgb(0.05, 0.06, 0.10)
        ctx.fill()
        q(0.85, top)
        body = mix(RED, RED_D, 0.35)
        ctx.set_source(lin(x0, 0, x1 + 0.1, 0, ((0, body), (1, mix(RED_D, NIGHT[1], 0.35)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(max(1.0, 0.03 * c.s(z0)))
        ctx.stroke()
        q(1.75, 2.1)
        ctx.set_source_rgb(*mix(CREAM, RED_D, 0.15))
        ctx.fill()
        n = 5 if loco else 7
        for j in range(n):
            q(2.55, 3.45, (j + 0.25) / n, (j + 0.75) / n)
            ctx.set_source_rgb(*((0.10, 0.14, 0.24) if loco else (1.0, 0.83, 0.48)))
            ctx.fill()
        q(top, top + 0.16)
        ctx.set_source_rgb(0.90, 0.95, 1.0)
        ctx.fill()
        for k in (0.10, 0.22, 0.78, 0.90):                          # wheels
            zc = lerp(z0, z1, k)
            pts = [c.p(X, 0.5 + 0.46 * math.sin(a), zc + 0.46 * math.cos(a)) for a in np.linspace(0, TAU, 14)[:-1]]
            polygon(ctx, pts)
            ctx.set_source_rgb(0.30, 0.34, 0.42)
            ctx.fill()

    def draw_face(self, ctx, s, t, near):
        """Locomotive front in metres, y up, origin on the rail top at the track center."""
        lw = 0.05
        px = 1.0 / s
        # running gear and plow
        ctx.rectangle(-1.3, 0.25, 2.6, 0.7)
        ctx.set_source_rgb(0.05, 0.06, 0.10)
        ctx.fill()
        # body
        ctx.new_path()
        ctx.move_to(-LOCO_W, 0.85)
        ctx.line_to(LOCO_W, 0.85)
        ctx.line_to(LOCO_W, 3.35)
        ctx.curve_to(LOCO_W, 4.2, 1.1, LOCO_H, 0.55, LOCO_H)
        ctx.line_to(-0.55, LOCO_H)
        ctx.curve_to(-1.1, LOCO_H, -LOCO_W, 4.2, -LOCO_W, 3.35)
        ctx.close_path()
        ctx.set_source(lin(-LOCO_W, 4.4, LOCO_W, 0.8, ((0, mix(RED, CREAM, 0.28)), (0.4, RED), (1, RED_D))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(max(lw, 1.6 * px))
        ctx.stroke()
        # snow cap on the roof
        ctx.move_to(-1.22, 4.22)
        ctx.curve_to(-1.0, 4.62, -0.6, 4.74, 0, 4.74)
        ctx.curve_to(0.6, 4.74, 1.0, 4.62, 1.22, 4.22)
        ctx.curve_to(0.9, 4.36, 0.7, 4.30, 0.45, 4.40)
        ctx.curve_to(0.2, 4.28, -0.2, 4.44, -0.5, 4.36)
        ctx.curve_to(-0.8, 4.44, -1.0, 4.32, -1.22, 4.22)
        ctx.close_path()
        ctx.set_source_rgb(0.94, 0.97, 1.0)
        ctx.fill()
        # cream chevron band
        polygon(ctx, ((-LOCO_W, 2.35), (0, 1.75), (LOCO_W, 2.35), (LOCO_W, 1.95), (0, 1.30), (-LOCO_W, 1.95)))
        ctx.set_source_rgb(*CREAM)
        ctx.fill()
        # windshields
        for sx in (-1, 1):
            polygon(ctx, ((sx * 0.10, 2.72), (sx * 1.28, 2.82), (sx * 1.18, 3.72), (sx * 0.10, 3.82)))
            ctx.set_source(lin(0, 3.8, 0, 2.7, ((0, (0.16, 0.24, 0.42)), (1, (0.04, 0.06, 0.12)))))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.07)
            ctx.stroke()
            polygon(ctx, ((sx * 0.35, 3.72), (sx * 0.62, 3.72), (sx * 0.42, 2.82), (sx * 0.22, 2.80)))
            ctx.set_source_rgba(0.8, 0.92, 1.0, 0.25)
            ctx.fill()
        # plow
        polygon(ctx, ((-1.5, 0.95), (1.5, 0.95), (1.62, 0.12), (0, 0.04), (-1.62, 0.12)))
        ctx.set_source(lin(-1.5, 1, 1.5, 0, ((0, hex_rgb("#FFC23D")), (1, hex_rgb("#A8641A")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(max(lw, 1.4 * px))
        ctx.stroke()
        for j in range(-3, 4):
            polygon(ctx, ((j * 0.44 - 0.10, 0.93), (j * 0.44 + 0.10, 0.93), (j * 0.44 + 0.02, 0.10),
                          (j * 0.44 - 0.18, 0.10)))
            ctx.set_source_rgba(0.06, 0.06, 0.10, 0.85)
            ctx.fill()
        # lamps
        for x, y, r in ((-1.12, 1.45, 0.20), (1.12, 1.45, 0.20), (0, 4.06, 0.16)):
            ctx.arc(x, y, r + 0.06, 0, TAU)
            ctx.set_source_rgb(*INK)
            ctx.fill()
            ctx.arc(x, y, r, 0, TAU)
            ctx.set_source_rgb(1.0, 0.98, 0.86)
            ctx.fill()

    def draw_light(self, ctx, c, t, gap, near):
        """Headlight glare and the light it throws on the snow in front of the train."""
        zf = Z_SNOW + HALF_BODY + gap
        s = c.s(zf)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        fl = 1.0 + 0.05 * math.sin(t * 31)
        for x, y in ((-1.12, 1.45), (1.12, 1.45), (0, 4.06)):
            px, py = c.p(x, y, zf)
            glow(ctx, px, py, (55 + 1.15 * s) * fl, (1.0, 0.90, 0.62), 0.75 - 0.25 * near)
        px, py = c.p(0, 0, zf)
        ctx.save()
        ctx.translate(px - 40 * near, py)
        ctx.scale(1.0, 0.34)
        glow(ctx, 0, 0, 150 + 4.0 * s, (1.0, 0.80, 0.52), 0.30 + 0.12 * near)
        ctx.restore()
        ctx.restore()

    def draw_spray(self, ctx, c, t):
        """Snow and sparks thrown out by the locked wheels (emitted where the train was at that moment)."""
        rate, life = 60, 0.75
        i1 = int(min(t, T_REVEAL) * rate)
        for i in range(max(0, int((t - life) * rate)) - 20, i1 + 1):
            te = i / rate
            u = t - te
            if u < 0 or u > life or te > T_REVEAL:
                continue
            te0 = max(0.0, te)
            v = speed_at(te0)
            pwr = (v / V0) ** 0.6 * (0.55 + 1.3 * ice_level(te0))
            zt = Z_SNOW + HALF_BODY + gap_at(te0) - v * 0.55 * u + 0.4
            zt = max(zt, Z_SNOW + HALF_BODY + gap_at(t) - 0.2)
            for m in range(2):
                q = self.spray[(i * 2 + m) % 97]
                side = 1 if m else -1
                x = side * (1.45 + (1.0 + 3.2 * q[1]) * u * pwr)
                y = 0.2 + (3.8 * q[1] * pwr) * u - 0.5 * 5.0 * u * u
                if y < 0:
                    continue
                px, py = c.p(x, y, zt)
                r = (0.16 + 0.75 * u) * q[2] * c.s(zt) * (0.5 + 0.55 * pwr)
                a = 0.34 * (1 - u / life) * min(1.0, pwr)
                g = cairo.RadialGradient(px, py, 0, px, py, r)
                g.add_color_stop_rgba(0, 0.95, 0.98, 1.0, a)
                g.add_color_stop_rgba(0.55, 0.90, 0.95, 1.0, a * 0.6)
                g.add_color_stop_rgba(1, 0.90, 0.95, 1.0, 0)
                ctx.set_source(g)
                ctx.arc(px, py, r, 0, TAU)
                ctx.fill()
                if u < 0.35 and ice_level(te0) < 0.4:               # sparks only while the brakes bite
                    sx = side * (0.9 + 5.0 * q[3] * u)
                    sy = 0.15 + 4.2 * q[1] * u - 9 * u * u
                    if sy > 0:
                        ax, ay = c.p(sx, sy, zt)
                        bx, by = c.p(sx - side * 0.22 * q[3], sy - 0.10, zt)
                        ctx.save()
                        ctx.set_operator(cairo.OPERATOR_ADD)
                        ctx.move_to(ax, ay)
                        ctx.line_to(bx, by)
                        ctx.set_source_rgba(1.0, 0.62, 0.20, (1 - u / 0.35) * (v / V0) ** 0.3)
                        ctx.set_line_width(max(2.0, 0.045 * c.s(zt)))
                        ctx.stroke()
                        ctx.restore()

    # ------------------------------------------------------------ snowman
    def draw_snowman(self, ctx, c, t, near, v, d):
        s = c.s(Z_SNOW)
        px, py = c.p(0, 0, Z_SNOW)
        hop = hat = arms = 0.0
        for j, a in enumerate(ICE_ON):                              # the horn blast at every icy stretch makes it jump
            u = t - a - 0.05
            if u > 0:
                b = 0.7 + 0.12 * j
                hop += b * 0.22 * abs(math.sin(u * 9.0)) * math.exp(-u / 0.30)
                hat += b * 0.34 * max(0.0, math.sin(min(u, 0.42) / 0.42 * math.pi))
                arms += b * math.exp(-u / 0.6) * min(1.0, u / 0.06)
        tremble = 0.028 * near * (v / V0) ** 0.4 * math.sin(t * 61) if d < 0 else 0.0
        ctx.save()                                                  # shadow thrown toward us by the headlights
        ctx.translate(px, py)
        L = (0.5 + 1.0 * near)
        polygon(ctx, ((-0.5 * s, 0), (0.5 * s, 0), (0.34 * s - 0.5 * L * s, L * s), (-0.40 * s - 0.5 * L * s, L * s)))
        ctx.set_source(lin(0, 0, 0, L * s, ((0, (0.03, 0.07, 0.20, 0.25 + 0.4 * near)), (1, (0.03, 0.07, 0.20, 0.0)))))
        ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.translate(px + tremble * s, py)
        ctx.scale(s, -s)
        lw = 0.032
        rim = 0.25 + 0.6 * near
        ctx.translate(0, hop)

        def ball(y, r, sq=0.94):
            ctx.save()
            ctx.translate(0, y)
            ctx.scale(1, sq)
            ctx.arc(0, 0, r, 0, TAU)
            ctx.restore()
            g = cairo.RadialGradient(-0.3 * r, y + 0.35 * r, 0.1 * r, 0, y, 1.05 * r)
            g.add_color_stop_rgb(0, 1, 1, 1)
            g.add_color_stop_rgb(0.6, 0.86, 0.92, 1.0)
            g.add_color_stop_rgb(1, *mix((0.55, 0.68, 0.90), (1.0, 0.86, 0.62), rim * 0.7))
            ctx.set_source(g)
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(lw)
            ctx.stroke()
        # twig arms (behind the body), thrown up at every blast
        up = clamp(arms) if d < 0 else max(clamp(arms), ease_out_back(clamp((d - 0.03) / 0.25)))
        for sx in (-1, 1):
            a = lerp(0.18, 1.05, up) + 0.05 * math.sin(t * 7 + sx)
            x0, y0 = sx * 0.33, 1.20
            x1, y1 = x0 + sx * 0.72 * math.cos(a), y0 + 0.72 * math.sin(a)
            for w, col in ((0.085, INK), (0.045, hex_rgb("#7A4B28"))):
                ctx.move_to(x0, y0)
                ctx.line_to(x1, y1)
                for da in (-0.6, 0.6):
                    ctx.move_to(x1 - sx * 0.14 * math.cos(a), y1 - 0.14 * math.sin(a))
                    ctx.line_to(x1 + sx * 0.10 * math.cos(a + da), y1 + 0.10 * math.sin(a + da))
                ctx.set_source_rgb(*col)
                ctx.set_line_width(w)
                ctx.stroke()
        ball(0.50, 0.56)
        ball(1.17, 0.42)
        for y in (0.98, 1.18):
            ctx.arc(0, y, 0.04, 0, TAU)
            ctx.set_source_rgb(*INK)
            ctx.fill()
        ball(1.70, 0.32, 0.97)
        # scarf
        for w, col in ((0.20, INK), (0.145, hex_rgb("#FFC23D"))):
            ctx.move_to(-0.25, 1.44)
            ctx.curve_to(-0.12, 1.36, 0.12, 1.36, 0.25, 1.44)
            fl = 0.10 * math.sin(t * 6)
            ctx.move_to(0.20, 1.40)
            ctx.curve_to(0.32, 1.28, 0.30 + fl, 1.12, 0.42 + fl, 1.00)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()
        # face: eyes get wider as the train gets closer, they shut on the last meters and open at the stop
        shut = ramp(t, T_REVEAL - 1.6, T_REVEAL - 1.45) * (1.0 - ramp(d, 0.03, 0.10))
        r = 0.045 + 0.022 * near
        for sx in (-1, 1):
            if shut > 0.5:
                ctx.move_to(sx * 0.07, 1.77)
                ctx.line_to(sx * 0.17, 1.80)
                ctx.move_to(sx * 0.07, 1.77)
                ctx.line_to(sx * 0.17, 1.74)
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(0.03)
                ctx.stroke()
            else:
                ctx.arc(sx * 0.12, 1.78, r, 0, TAU)
                ctx.set_source_rgb(*INK)
                ctx.fill()
                ctx.arc(sx * 0.12 + 0.015, 1.795, r * 0.35, 0, TAU)
                ctx.set_source_rgb(1, 1, 1)
                ctx.fill()
        if d > 0.08:                                                # relieved smile
            ctx.arc(0, 1.64, 0.13, math.pi * 1.12, math.pi * 1.88)
        else:                                                       # wobbly worried mouth
            ctx.move_to(-0.11, 1.53)
            for j in range(1, 9):
                ctx.line_to(-0.11 + 0.0275 * j, 1.53 + 0.016 * math.sin(j * 2.2 + t * 14))
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.03)
        ctx.stroke()
        polygon(ctx, ((-0.01, 1.71), (0.0, 1.62), (0.30, 1.635)))
        ctx.set_source_rgb(*hex_rgb("#FF8A3D"))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.02)
        ctx.stroke()
        # hat: hops at every blast, tips over at the stop
        tip = ease_out_back(clamp((d - 0.1) / 0.35)) if d > 0.1 else 0.0
        jump = 0.15 * math.sin(math.pi * clamp((d - 0.05) / 0.45)) if d > 0 else 0.0
        ctx.save()
        ctx.translate(0.05 * tip, 1.95 + hat + jump - 0.03 * tip)
        ctx.rotate(-0.30 * tip + 0.5 * hat)
        rounded_rect(ctx, -0.20, 0.0, 0.40, 0.36, 0.04)
        rounded_rect(ctx, -0.33, -0.04, 0.66, 0.08, 0.04)
        ctx.set_source_rgb(0.42, 0.55, 0.85)
        ctx.set_line_width(0.05)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.08, 0.10, 0.18)
        ctx.fill()
        ctx.rectangle(-0.20, 0.045, 0.40, 0.08)
        ctx.set_source_rgb(*hex_rgb("#FFC23D"))
        ctx.fill()
        ctx.restore()
        ctx.restore()
        # clumps shaken off at every blast
        for j, a in enumerate(ICE_ON):
            u = t - a - 0.05
            if 0 < u < 0.9:
                for m in range(10):
                    q = self.spray[(j * 13 + m * 7) % 97]
                    x = q[0] * (0.35 + 1.5 * u)
                    y = 1.5 + 1.6 * q[1] * u - 0.5 * G * u * u
                    if y > 0:
                        ctx.arc(px + x * s, py - y * s, 0.035 * q[2] * s, 0, TAU)
                        ctx.set_source_rgba(0.96, 0.98, 1.0, 0.95)
                        ctx.fill()

    def draw_flakes(self, ctx, t):
        for x, y, dpt, ph in self.flakes:
            px = (x * (W + 80) + 26 * math.sin(t * 1.1 + ph) - 70 * dpt * t) % (W + 80) - 40
            py = (y * (H + 40) + 330 * dpt * t) % (H + 40) - 20
            ctx.arc(px, py, 1.5 + 4.2 * dpt ** 2, 0, TAU)
            ctx.set_source_rgba(1, 1, 1, 0.30 + 0.45 * dpt)
            ctx.fill()

    # ------------------------------------------------------------ text
    QY = 240.0
    HX = 480.0
    CX, CY = 745.0, 1430.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.44, self.T_TOTAL - 0.30)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.06) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 850.0, 84.0)
            font.draw(ctx, self.QUESTION[0], self.HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=14, shadow=7)
        if d > 0.06:
            a = ramp(d, 0.06, 0.16) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 850.0, 84.0)
            ctx.save()
            ctx.translate(self.HX, self.QY)
            ctx.scale(sc, sc)
            font.draw(ctx, self.WHY[0], 0, 0, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=13, shadow=6)
            ctx.restore()

    def draw_count(self, ctx, font, t, d, gap, v, ice):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        ft = gap / FT
        big = f"{ft:.0f} FT" if ft >= 10 else f"{ft:.1f} FT"
        mph = max(0.1, v / MPH)
        sub, col, pop = (f"{mph:.0f} MPH" if mph >= 3 else f"{mph:.1f} MPH"), CREAM, 1.0
        if d >= 0:
            big, sub, col = f"{ANSWER_IN} IN LEFT", "STOPPED", GOLD
            pop = 1.0 + 0.10 * ease_out_back(clamp(d / 0.3)) - 0.06 * ramp(d, 0.3, 0.7)
        else:
            for a in ICE_ON:
                if t > a:
                    pop = max(pop, 1.0 + 0.10 * math.exp(-(t - a) / 0.12))
        ctx.save()
        ctx.translate(self.CX, self.CY)
        ctx.scale(pop, pop)
        w = 372.0
        rounded_rect(ctx, -w / 2, -106, w, 182, 34)
        ctx.set_source_rgba(0.02, 0.05, 0.13, 0.66 * ta)
        ctx.fill()
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -30, 260, (1.0, 0.85, 0.4), ta * 0.35)
            ctx.restore()
        sz = min(100.0, 330.0 / font.width(big, 1.0, 0.0))
        font.draw(ctx, big, 0, 0, sz, col, anchor="c", alpha=ta, stroke=INK, stroke_w=12, shadow=6)
        font.draw(ctx, sub, 0, 58, 50, mix(TEAL, hex_rgb("#FF6A4A"), ice) if d < 0 else TEAL, anchor="c", alpha=ta,
                  stroke=INK, stroke_w=8, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound (all synthesized)
    @staticmethod
    def horn(dur, bend=1.0):
        t = np.arange(int(dur * au.SR)) / au.SR
        x = np.zeros(len(t))
        for f in (311.1, 370.0, 466.2, 554.4):
            for k in range(1, 8):
                x += np.sin(TAU * f * bend * k * t + 0.7 * k) / k ** 1.15
        env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (dur - t) / 0.12)
        return x * env / 5.0

    def audio(self):
        rng = np.random.default_rng(self.seed + 91)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=17, gain=0.5)
        tt = np.arange(n) / sr
        grid = np.arange(0, self.dur + 0.02, 0.01)
        near = np.array([clamp(26.0 / (gap_at(g) + 26.0)) for g in grid])
        vel = np.array([speed_at(g) / V0 for g in grid])
        ice = np.array([ice_level(g) for g in grid])
        near, vel, ice = (np.interp(tt, grid, a) for a in (near, vel, ice))
        loud = 0.18 + 0.82 * near
        run = (tt < T_REVEAL).astype(float) * np.minimum(1.0, np.maximum(0.0, (T_REVEAL - tt) / 0.04))
        # wheels: low roar, fades with speed, grows with closeness
        roar = au.bandpass(rng.standard_normal(n), 70, 700)
        roar /= np.abs(roar).max()
        # brakes: wavering metallic squeal, gone on the ice
        wob = np.interp(tt, np.arange(0, self.dur + 0.1, 0.05), rng.uniform(-1, 1, int(self.dur / 0.05) + 3)[
            :len(np.arange(0, self.dur + 0.1, 0.05))])
        sq = np.zeros(n)
        for f, a in ((1180.0, 1.0), (1765.0, 0.6), (2490.0, 0.35)):
            fr = f * (0.80 + 0.20 * vel) * (1 + 0.012 * wob)
            sq += a * np.sin(TAU * np.cumsum(fr) / sr)
        sq *= 0.65 + 0.35 * np.sin(TAU * np.cumsum(17 + 6 * wob) / sr)
        hiss = au.bandpass(rng.standard_normal(n), 2200, 7000)
        hiss /= np.abs(hiss).max()
        # the squeal comes in separate screeches with a sharp start, and everything ducks before each horn blast
        gate, g0 = np.full(n, 0.06), 0.25
        while g0 < T_REVEAL - 0.2:
            ln = rng.uniform(0.45, 0.85)
            u = tt - g0
            gate = np.maximum(gate, np.where((u >= 0) & (u < ln), np.minimum(1.0, u / 0.012) * np.exp(-u / 0.45), 0.0))
            g0 += ln + rng.uniform(0.25, 0.5)
        sq *= gate
        duck = np.ones(n)
        for a in ICE_ON:
            duck = np.minimum(duck, 1.0 - 0.8 * np.clip((tt - a + 0.22) / 0.06, 0, 1) * (tt < a + 0.02))
        bed[:n] *= duck[:, None]
        mono = duck * run * (roar * 0.42 * loud * (0.25 + 0.75 * vel) + sq * 0.17 * loud * (1 - ice) + hiss * 0.45 * loud * ice)
        pan = 0.45 * (1 - near)
        fx[:n, 0] += mono * (1 - 0.6 * pan)
        fx[:n, 1] += mono * (1 + 0.3 * pan)
        # wheels over rail joints: clacks that slow down with the train (one per 12 m of track)
        k = 1
        while 6.0 * k < SIM_X[-1]:
            tc = float(np.interp(6.0 * k, SIM_X, SIM_T))
            nr = clamp(26.0 / (gap_at(tc) + 26.0))
            for dt_ in (0.0, 0.11):
                au.place(fx, au.clap(rng, 0.09), tc + dt_, 0.34 + 0.40 * nr, 0.3 * (1 - nr))
                au.place(fx, au.boom(rng, 0.25, 130.0, 70.0), tc + dt_, 0.18 + 0.26 * nr, 0.3 * (1 - nr))
            k += 1
        for j, a in enumerate(ICE_ON):                               # horn and slide at every icy stretch
            nr = clamp(26.0 / (gap_at(a) + 26.0))
            au.place(fx, self.horn(0.26), a + 0.02, 0.34 + 0.30 * nr, 0.2)
            au.place(fx, self.horn(0.55), a + 0.36, 0.34 + 0.30 * nr, 0.2)
            au.place(fx, au.swept_noise(rng, 0.9, 900, 3600), a, 0.18 + 0.2 * nr)
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + 3 * j), 0.5), a + 0.05, 0.25)
        beat = T_REVEAL - 3.0                                        # heartbeat on the last creep
        while beat < T_REVEAL - 0.1:
            for dt_, g in ((0.0, 0.6), (0.17, 0.4)):
                au.place(fx, au.boom(rng, 0.3, 120.0, 60.0), beat + dt_, g)
                au.place(fx, au.tick(420.0, 0.08), beat + dt_, 0.25 * g)
            beat += 0.58
        T = T_REVEAL
        au.place(fx, au.boom(rng, 0.9, 120.0, 45.0), T, 1.0)
        au.place(fx, au.clap(rng, 0.2), T, 0.9)
        psh = au.noise(rng, 1.0, 1800, 9000)
        au.place(fx, psh / np.abs(psh).max() * np.exp(-np.arange(len(psh)) / sr / 0.28), T + 0.05, 0.55)   # brake air
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 1.2), T + 0.25 + 0.07 * j, 0.24, 0.2 * (j - 2))
        au.place(fx, self.horn(0.14), T + 0.95, 0.20)
        au.place(fx, self.horn(0.20), T + 1.14, 0.20)
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 41), 0.35), self.T_TOTAL - 0.6 + 0.11 * j, 0.12)
        mix_ = au.reverb(fx, rng, decay=1.0, wet=0.14) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (2.6 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "A Train, Icy Rails and One Snowman. Does It Stop in Time?"
        assert len(title) <= 60, len(title)
        desc = (
            "Stop or smash? Call it before the second patch of ice \U0001F447\n"
            "A train doing 40 mph (64 km/h) slams on its emergency brakes with a snowman on the track 656 feet "
            "(200 m) ahead. Steel wheels on snowy steel rails have very little grip, and four icy stretches cut that "
            "grip roughly in half. In this model every wheel brakes, so the train's weight cancels out: slowing down "
            "depends on grip and gravity, not on how heavy the train is. Grip is 0.088 on snow and 0.045 on ice, plus "
            "a little rolling resistance. With steady grip, stopping distance grows with the square of the speed, so "
            "twice the speed needs four times the room.\n"
            "Made by Predixel: I picked the starting gap to make it close and let the math decide the rest. The "
            "snowman's hat was my favorite thing to animate. The scene and every squeal and horn blast are written in "
            "code, with no filmed or borrowed clips. The wobbling and the jumping snowman are for show.\n"
            "Tomorrow there is another physics question to call.\n"
            "#physics #train #simulation")
        pinned = "Be honest, did you trust the brakes or feel sorry for the snowman? \u26C4"
        for txt in (title, desc, pinned):
            assert ";" not in txt and f"{ANSWER_IN} in" not in txt.lower()
        return dict(
            title=title, description=desc,
            tags=["train", "snowman", "train braking", "stopping distance", "icy rails", "physics",
                  "physics simulation", "will it stop", "prediction", "friction", "simulation", "winter"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon train and snowman, nothing "
                                              "realistic that could be mistaken for real people, places or events.",
            answer=f"yes, {ANSWER_IN} inches short", seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "40 mph (17.88 m/s) and 200.10 m to the snowman on frame 0, brakes already fully on",
                "all wheels braked: a = grip x g + 0.015 + 0.0003 v (m/s2), the train's weight cancels out",
                "grip 0.088 on snowy rail, 0.045 on ice (assumed, slippery end of the steel-on-steel range)",
                f"icy stretches at {[(round(a / FT), round(b / FT)) for a, b in ICE]} ft from the snowman",
                f"stopping distance {(GAP0 - GAP_END) / FT:.1f} ft, {GAP_END:.3f} m left. The start gap was chosen by "
                "the author, the stopping distance is computed",
                "train size, fishtail, snowman jumps and spray are display only",
            ])
