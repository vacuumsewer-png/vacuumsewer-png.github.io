"""FAN MILL (SCALE family): how many desk fans until a big Dutch windmill turns?

A tall Dutch tower windmill stands in a field on a windless afternoon. Desk fans are switched on in front of it, in
bigger and bigger batches, all aimed up at its four huge sails. Again and again the sails creak forward a few
degrees, shudder, and slip back, held by their own weight and the friction in the bearings. They break free and turn for real only when the fans together
push on the sails as hard as the steady breeze the mill needs to start (the reveal).

Physics (wind pressure on the sails, constants stated here and in the description, the answer is computed from
them, nothing is tuned):
  * the push of moving air on a sail grows with the air speed squared times the area it hits (same sail, same
    drag coefficient, so the coefficient and the air density cancel);
  * the mill needs a steady breeze of about 4 m/s over its whole sail area to start turning;
  * sail area: four sails of 12 m by 2 m = 96 m2;
  * one 30 cm desk fan blows a jet of about 5 m/s over about 0.07 m2;
  * fans needed = (4 / 5)^2 x 96 / 0.07 = 877.7, ANSWER = 878 fans (they cover 61 m2, so they fit on the sails).
Ideal case: every fan jet hits the sails head-on and nothing is lost between them. The creaks before the reveal are
drawn as the gust of each new batch rocking the sails against their weight and bearing friction, they never
turn them. The fans on screen are thinned
out (1:1 up to 18, then log-scaled) while the counter shows every fan. The seed only changes cosmetics.
Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

# ---------------------------------------------------------------------- physics
V_START = 4.0
SAIL_AREA = 4 * 12.0 * 2.0
V_FAN = 5.0
FAN_AREA = 0.07
EXACT = (V_START / V_FAN) ** 2 * SAIL_AREA / FAN_AREA
ANSWER = int(math.ceil(EXACT))
PER = V_FAN ** 2 * FAN_AREA                     # push of one fan, in units of (m/s)^2 m2
NEED = V_START ** 2 * SAIL_AREA
assert (ANSWER - 1) * PER < NEED <= ANSWER * PER
assert ANSWER * FAN_AREA < SAIL_AREA

T_REVEAL = 22.9
T_TOTAL = 25.3

# ---------------------------------------------------------------------- layout
HX = 540.0
HUB = (560.0, 870.0)
SAIL_R = 395.0
BASE_Y = 1330.0
HORIZON = 1300.0
M_SLOTS = 70
ONE_TO_ONE = 18
LURCHES = (0.9, 3.0, 4.9, 6.6, 8.1, 9.5, 10.8, 12.0, 13.1, 14.1, 15.0, 15.9, 16.7, 17.5, 18.2, 18.9, 19.6,
           20.2, 20.8, 21.4, 21.9)
SKY_BLUE = hex_rgb("#7EC8F2")
FAN_COL = hex_rgb("#E8F3FA")
TEAL = hex_rgb("#4FD1C5")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m=M_SLOTS):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (m - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def lurch_shape(u):
    """Sails creak forward, hold and shudder, slip back, small rebound (0..1)."""
    if u <= 0 or u >= 1.5:
        return 0.0
    if u < 0.30:
        return ease_out(u / 0.30, 2)
    if u < 0.55:
        return 1.0 - 0.06 * math.sin((u - 0.30) * 60.0) ** 2
    if u < 0.80:
        return 1.0 - ease_in((u - 0.55) / 0.25, 2) * 1.12
    return -0.12 * math.exp(-(u - 0.80) / 0.2) * math.cos((u - 0.80) * 18.0)


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def draw_fan(ctx, x, y, r, ang, pop=1.0, aim=0.0):
    """Desk fan seen from behind in three-quarter view, tilted up and aimed at the sails: cord, base, stem, a
    foreshortened cage with the blades spinning inside and a big motor housing toward the viewer."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(pop, pop)
    for col, lw in ((INK, 5), ((0.22, 0.24, 0.28), 2.5)):       # power cord
        ctx.move_to(0.2 * r, 1.55 * r)
        ctx.curve_to(0.9 * r, 1.75 * r, 0.5 * r, 2.05 * r, 1.5 * r, 2.1 * r)
        ctx.set_source_rgb(*col)
        ctx.set_line_width(lw)
        ctx.stroke()
    ctx.save()
    ctx.translate(0, 1.55 * r)
    ctx.scale(0.75 * r, 0.20 * r)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source(lin(0, 1.35 * r, 0, 1.75 * r, ((0, (0.92, 0.95, 0.98)), (1, (0.55, 0.62, 0.70)))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3)
    ctx.stroke()
    rounded_rect(ctx, -0.10 * r, 0.45 * r, 0.20 * r, 1.1 * r, 0.08 * r)
    ctx.set_source(lin(-0.1 * r, 0, 0.1 * r, 0, ((0, (0.55, 0.62, 0.70)), (0.4, (0.98, 1, 1)), (1, (0.5, 0.56, 0.64)))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(2.5)
    ctx.stroke()
    ctx.rotate(aim)
    ctx.save()                                                   # cage tilted up: its back face, foreshortened
    ctx.translate(0, -0.15 * r)
    ctx.scale(1.0, 0.62)
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source(lin(0, -r, 0, r, ((0, (0.30, 0.55, 0.70, 0.55)), (1, (0.10, 0.22, 0.32, 0.70)))))
    ctx.fill()
    for b in range(3):
        a = ang + b * TAU / 3
        ctx.save()
        ctx.rotate(a)
        ctx.move_to(0, 0)
        ctx.curve_to(0.30 * r, -0.30 * r, 0.85 * r, -0.25 * r, 0.85 * r, 0.05 * r)
        ctx.curve_to(0.60 * r, 0.20 * r, 0.25 * r, 0.15 * r, 0, 0)
        ctx.set_source_rgba(*TEAL, 0.85)
        ctx.fill()
        ctx.arc(0, 0, 0.82 * r, -0.9, 0.0)
        ctx.arc_negative(0, 0, 0.3 * r, 0.0, -0.9)
        ctx.close_path()
        ctx.set_source_rgba(*TEAL, 0.22)
        ctx.fill()
        ctx.restore()
    ctx.set_source_rgba(0.95, 0.97, 1.0, 0.85)
    ctx.set_line_width(1.4)
    for rr in (0.35, 0.62, 0.86):
        ctx.arc(0, 0, rr * r, 0, TAU)
        ctx.stroke()
    for i in range(12):
        a = i * TAU / 12
        ctx.move_to(0.2 * r * math.cos(a), 0.2 * r * math.sin(a))
        ctx.line_to(r * math.cos(a), r * math.sin(a))
    ctx.stroke()
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(6)
    ctx.stroke()
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source(lin(-r, -r, r, r, ((0, (1, 1, 1)), (0.5, FAN_COL), (1, (0.55, 0.62, 0.72)))))
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.restore()
    ctx.save()                                                   # big motor housing, nearest the viewer
    ctx.translate(0, 0.22 * r)
    ctx.scale(0.40 * r, 0.34 * r)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    g = cairo.RadialGradient(-0.12 * r, 0.10 * r, 0, 0, 0.22 * r, 0.42 * r)
    g.add_color_stop_rgb(0, 1, 1, 1)
    g.add_color_stop_rgb(0.6, *FAN_COL)
    g.add_color_stop_rgb(1, 0.50, 0.58, 0.68)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(3)
    ctx.stroke()
    ctx.set_source_rgba(0.2, 0.25, 0.32, 0.8)                    # vent slits
    ctx.set_line_width(2)
    for j in (-1, 0, 1):
        ctx.move_to(-0.18 * r, 0.22 * r + 0.10 * r * j)
        ctx.line_to(0.18 * r, 0.22 * r + 0.10 * r * j)
    ctx.stroke()
    ctx.restore()


def ducked_audio(scene, hits):
    """The base ScaleScene mix, with the music bed ducked for 150 ms before each late hit so it reads as a
    clear transient over the bed."""
    rng = np.random.default_rng(scene.seed + 777)
    sr = au.SR
    n, tail = int(scene.dur * sr), 3 * sr
    fx = np.zeros((n + tail, 2))
    bed = np.zeros((n + tail, 2))
    bed[:n] = au.tension_bed(scene.dur, scene.T_REV, root=scene.ROOT, seed=scene.seed % 97 + 3, gain=0.55)
    env = np.ones(n + tail)
    for h in hits:
        i0, i1, i2 = int((h - 0.19) * sr), int((h - 0.15) * sr), int(h * sr)
        env[i0:i1] = np.minimum(env[i0:i1], np.linspace(1.0, 0.18, i1 - i0))
        env[i1:i2] = np.minimum(env[i1:i2], 0.18)
    bed *= env[:, None]
    for i, te in enumerate(scene.ev_t[1:-1], start=1):
        if te > scene.T_REV - 0.35:
            continue
        for x, g, pan, dt in scene.event_sound(i, te, scene.progress(te), rng):
            au.place(fx, x, te + dt, g, pan)
    scene.reveal_sound(fx, rng)
    for j, m_ in enumerate((60, 64, 67, 72)):
        au.place(fx, au.marimba(au.hz(m_ + scene.ROOT - 45), 0.4), scene.T_TOTAL - 0.62 + 0.13 * j, 0.12)
    mix_ = au.reverb(fx, rng, decay=1.0, wet=0.12) + bed
    out = mix_[:n].copy()
    out[:tail] += mix_[n:]
    out = au.eq(out, scene.EQ)
    out[:int(0.04 * sr)] *= np.linspace(0, 1, int(0.04 * sr))[:, None]
    out[-int(0.25 * sr):] *= np.linspace(1, 0, int(0.25 * sr))[:, None]
    pk = np.abs(out).max()
    return np.tanh(out * (scene.DRIVE / max(1e-9, pk)))


# ---------------------------------------------------------------------- scene
class Scene(ScaleScene):
    QUESTION = ("HOW MANY FANS TO TURN THE WINDMILL?",)
    UNIT = ("FAN", "FANS")
    WHY = ("EACH FAN PUSHES ONLY A TINY PATCH OF SAIL",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.48, 0.06)
    HX = HX
    ROOT = 47
    EQ = ((50, -14.0), (120, -8.0), (300, -2.0), (900, 0.0), (3000, 1.5), (8000, 0.0), (14000, -8.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.55, dt1=0.18)
        rng = np.random.default_rng(21)
        cand = []
        for _ in range(30000):
            x = rng.uniform(50, 1030)
            y = rng.uniform(1470, 1840)
            dist = math.hypot((x - 540) / 2.2, (y - 1640) * 1.0)
            cand.append((dist + 30 * rng.random(), x, y))
        cand.sort()
        slots = []
        for _, x, y in cand:
            r = self.fan_r(y)
            if x - r < 30 or x + r > W - 30:
                continue
            if all((x - o["x"]) ** 2 + (y - o["y"]) ** 2 > (r + o["r"] + 6) ** 2 for o in slots):
                slots.append(dict(x=x, y=y, r=r, ph=TAU * rng.random(), sp=rng.uniform(0.9, 1.1)))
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
        srng = np.random.default_rng(3)
        self.streaks = [(srng.uniform(0, 1), srng.uniform(-1, 1), srng.uniform(0, TAU), srng.uniform(0.7, 1.3))
                        for _ in range(40)]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            start_wind_ms=V_START, sail_area_m2=SAIL_AREA, fan_jet_ms=V_FAN, fan_jet_area_m2=FAN_AREA,
            exact_fans=round(EXACT, 3), push_before_reveal_pct=round(100 * pre[-1] * PER / NEED, 1),
            fan_area_covered_m2=round(ANSWER * FAN_AREA, 2), fans_drawn_max=self.m, lurches_s=list(LURCHES),
            sails_turn_s=T_REVEAL,
            note="answer = ceil((4 / 5)^2 x 96 m2 / 0.07 m2), wind push grows with speed squared times area; "
                 "the fans on screen are thinned out (1:1 up to 18, then log-scaled), the counter is exact")

    @staticmethod
    def fan_r(y):
        return 30.0 + 0.075 * (y - 1470)

    # ------------------------------------------------------------ state
    def lurch(self, t):
        s = 0.0
        if t >= self.T_REV:
            return 0.0
        for i, t0 in enumerate(LURCHES):
            s += (0.50 + 0.50 * (i / (len(LURCHES) - 1)) ** 1.1) * lurch_shape(t - t0)
        return s

    def sail_angle(self, t):
        k = self.progress(t)
        d = t - self.T_REV
        a = 0.38 + math.radians(11.0) * self.lurch(t)
        a += math.radians(0.4 + 1.0 * k) * math.sin(TAU * t / 0.23) * (0.3 + k)  # quiver in the fan wind
        if d > 0:
            a += 1.3 * d * d / (1.0 + 0.55 * d)                                   # breaks free and turns
        return a

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        lu = self.lurch(t)
        zoom = 1.0 + 0.20 * (1.0 - ease_out(clamp(t / 1.0), 2)) + 0.035 * k ** 1.5
        shake = 0.4 + 1.6 * k ** 2 + 6.0 * abs(lu) * (0.3 + k) + (9.0 * math.exp(-d / 0.3) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 53.0), 1100.0 + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -1100.0)
        self.draw_sky(ctx, t)
        self.draw_field(ctx, t)
        ctx.save()                                             # the whole mill rocks a little with each lurch
        ctx.translate(HUB[0], BASE_Y)
        ctx.rotate(math.radians(0.35) * lu)
        ctx.translate(-HUB[0], -BASE_Y)
        self.draw_mill(ctx, t, d)
        ctx.restore()
        self.draw_wind(ctx, t, k, d)
        self.draw_fans(ctx, t, k, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.13)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HUB[0], HUB[1], 1000, (1.0, 0.95, 0.80), 0.7 * a)
                ctx.set_source_rgba(1.0, 0.98, 0.92, 0.25 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t):
        w = self.warmth(t)
        g = cairo.LinearGradient(0, 0, 0, HORIZON)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#2F7FD0"), hex_rgb("#3A5FB8"), w))
        g.add_color_stop_rgb(0.65, *mix(SKY_BLUE, hex_rgb("#F0A878"), w))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#D8F0FF"), hex_rgb("#FFD8A0"), w))
        ctx.set_source(g)
        ctx.rectangle(-60, -60, W + 120, HORIZON + 62)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 180, 600 + 300 * w, 520, mix((1.0, 1.0, 0.9), (1.0, 0.7, 0.4), w), 0.30 + 0.15 * w)
        ctx.restore()
        for i in range(6):                                     # puffy clouds, drifting slowly (no wind!)
            h1 = (i * 0.618034) % 1.0
            cx = (h1 * 1500 + 6 * t * (0.6 + 0.5 * h1)) % 1500 - 220
            cy = 560 + 560 * ((i * 0.381966 + 0.1) % 1.0)
            r = 90 + 60 * h1
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(1.0, 0.45)
            for ox, rr in ((-0.8, 0.7), (0.0, 1.0), (0.85, 0.75)):
                gg = cairo.RadialGradient(ox * r, 0, 0, ox * r, 0, rr * r)
                gg.add_color_stop_rgba(0, 1, 1, 1, 0.55)
                gg.add_color_stop_rgba(1, 1, 1, 1, 0.0)
                ctx.set_source(gg)
                ctx.arc(ox * r, 0, rr * r, 0, TAU)
                ctx.fill()
            ctx.restore()

    def draw_field(self, ctx, t):
        w = self.warmth(t)
        ctx.set_source(lin(0, HORIZON, 0, H, ((0, mix(hex_rgb("#7CC46A"), hex_rgb("#9CB85A"), w)),
                                              (0.4, mix(hex_rgb("#4E9A48"), hex_rgb("#6A8E3E"), w)),
                                              (1, hex_rgb("#22501E")))))
        ctx.rectangle(-60, HORIZON, W + 120, H - HORIZON + 60)
        ctx.fill()
        for j, col in enumerate(("#E8434E", "#FFD23F", "#F07ACB", "#E8434E")):  # tulip rows in perspective
            y = HORIZON + 22 + j * 30 + j * j * 6
            ctx.set_source_rgba(*hex_rgb(col), 0.85)
            ctx.rectangle(-60, y, W + 120, 6 + 3 * j)
            ctx.fill()
        ctx.set_source_rgba(0.1, 0.25, 0.1, 0.25)
        ctx.rectangle(-60, HORIZON, W + 120, 3)
        ctx.fill()
        ctx.save()                                             # mill shadow
        ctx.translate(HUB[0] + 60, BASE_Y + 8)
        ctx.scale(1.0, 0.10)
        gs = cairo.RadialGradient(0, 0, 0, 0, 0, 300)
        gs.add_color_stop_rgba(0, 0, 0.08, 0, 0.55)
        gs.add_color_stop_rgba(1, 0, 0.08, 0, 0)
        ctx.set_source(gs)
        ctx.arc(0, 0, 300, 0, TAU)
        ctx.fill()
        ctx.restore()

    def draw_mill(self, ctx, t, d):
        cx = HUB[0]
        top, bot = 930.0, BASE_Y
        h0, h1 = 170.0, 92.0
        body = [(cx - h0, bot), (cx + h0, bot), (cx + h1, top), (cx - h1, top)]
        ctx.move_to(*body[0])
        for p in body[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source(lin(cx - h0, 0, cx + h0, 0, ((0, hex_rgb("#3A2A22")), (0.30, hex_rgb("#8A6A50")),
                                                    (0.55, hex_rgb("#5E4434")), (1, hex_rgb("#24180F")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        ctx.save()                                             # octagon edges
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.set_line_width(3)
        for f in (-0.55, 0.0, 0.55):
            ctx.move_to(cx + f * h0, bot)
            ctx.line_to(cx + f * h1, top)
        ctx.stroke()
        ctx.restore()
        rounded_rect(ctx, cx - 40, bot - 110, 80, 110, 30)    # door and windows
        ctx.set_source_rgb(*hex_rgb("#2E5E3A"))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        for wy, wx in ((1010, -20), (1080, 30)):
            ctx.rectangle(cx + wx - 16, wy, 32, 40)
            ctx.set_source_rgb(*hex_rgb("#F4EFE0"))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.stroke()
        # stage (balcony) with railing
        sy = 1160.0
        rounded_rect(ctx, cx - 210, sy, 420, 22, 6)
        ctx.set_source(lin(0, sy, 0, sy + 22, ((0, hex_rgb("#C08A5A")), (1, hex_rgb("#5A3A22")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.set_line_width(3)
        for i in range(15):
            x = cx - 200 + i * 28.5
            ctx.move_to(x, sy)
            ctx.line_to(x, sy - 30)
        ctx.move_to(cx - 205, sy - 30)
        ctx.line_to(cx + 205, sy - 30)
        ctx.stroke()
        # cap
        ctx.move_to(cx - 110, top + 4)
        ctx.curve_to(cx - 110, 840, cx + 110, 840, cx + 110, top + 4)
        ctx.close_path()
        ctx.set_source(lin(cx - 110, 0, cx + 110, 0, ((0, hex_rgb("#5A1E1E")), (0.35, hex_rgb("#C84040")),
                                                      (1, hex_rgb("#3A1010")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        # sails
        a = self.sail_angle(t)
        ctx.save()
        ctx.translate(*HUB)
        if d > 0.15:                                           # turning sails get a soft blur disc
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, SAIL_R, (1.0, 1.0, 1.0), 0.10 * clamp((d - 0.15) / 0.6))
            ctx.restore()
        for i in range(4):
            ctx.save()
            ctx.rotate(a + i * TAU / 4)
            self.draw_sail(ctx)
            ctx.restore()
        ctx.restore()
        ctx.arc(*HUB, 22, 0, TAU)                               # hub
        ctx.set_source(lin(HUB[0] - 22, HUB[1] - 22, HUB[0] + 22, HUB[1] + 22,
                           ((0, (0.9, 0.85, 0.7)), (1, (0.35, 0.28, 0.2)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()

    def draw_sail(self, ctx):
        """One sail along +x from the hub: the stock (spar) and a lattice frame with canvas, pseudo-3D."""
        L = SAIL_R
        ctx.move_to(14, -8)
        ctx.line_to(L, -5)
        ctx.line_to(L, 5)
        ctx.line_to(14, 8)
        ctx.close_path()
        ctx.set_source(lin(0, -8, 0, 8, ((0, hex_rgb("#E8D8B8")), (1, hex_rgb("#6A5030")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
        x0, x1, w0, w1 = 0.24 * L, 0.98 * L, 52.0, 64.0
        ctx.move_to(x0, 6)
        ctx.line_to(x1, 6)
        ctx.line_to(x1, 6 + w1)
        ctx.line_to(x0, 6 + w0)
        ctx.close_path()
        ctx.set_source(lin(0, 6, 0, 6 + w1, ((0, (0.98, 0.95, 0.88, 0.95)), (1, (0.78, 0.70, 0.58, 0.95)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.set_source_rgba(0.35, 0.22, 0.12, 0.8)             # lattice bars
        ctx.set_line_width(2)
        n = 11
        for j in range(n + 1):
            x = lerp(x0, x1, j / n)
            ctx.move_to(x, 6)
            ctx.line_to(x, 6 + lerp(w0, w1, j / n))
        ctx.move_to(x0, 6 + w0 / 2)
        ctx.line_to(x1, 6 + w1 / 2)
        ctx.stroke()

    @staticmethod
    def aim(x, y):
        return 0.8 * clamp(math.atan2(HUB[0] - x, y - HUB[1]), -0.5, 0.5)

    def draw_wind(self, ctx, t, k, d):
        """Air streaks from the running fans up to the sails: more and stronger as fans are added."""
        lit = [i for i in range(self.m) if self.slots[i]["ta"] <= t]
        if not lit:
            return
        step = max(1, len(lit) // 26)
        ctx.save()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for n, i in enumerate(lit[::step]):
            sl = self.slots[i]
            fx, fy, ph, sp = self.streaks[n % len(self.streaks)]
            x0, y0 = sl["x"] + 0.5 * sl["r"] * math.sin(self.aim(sl["x"], sl["y"])), sl["y"] - 0.5 * sl["r"]
            x1, y1 = HUB[0] + 330 * fy, HUB[1] + 90 * fx - 40
            for m in range(2):
                u = (t * 0.8 * sp + ph / TAU + 0.5 * m) % 1.0
                u2 = min(1.0, u + 0.10)
                p = lambda v: (lerp(x0, x1, v), lerp(y0, y1, v) - 50 * math.sin(math.pi * v))
                a = (0.30 + 0.35 * k) * math.sin(math.pi * u)
                for col, lw, al in (((0.25, 0.45, 0.65), 7 + 3 * k, 0.25), ((0.97, 1.0, 1.0), 3 + 2 * k, 1.0)):
                    ctx.move_to(*p(u))
                    ctx.line_to(*p(u2))
                    ctx.set_source_rgba(*col, a * al)
                    ctx.set_line_width(lw)
                    ctx.stroke()
        ctx.restore()

    def draw_fans(self, ctx, t, k, d):
        spin = 22.0 + 6.0 * k
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            pop = ease_out_back(clamp(age / 0.22)) if age < 0.22 and sl["ta"] > 0 else 1.0
            sp = spin * sl["sp"] * clamp(age / 0.4 + 0.2) if sl["ta"] > 0 else spin * sl["sp"]
            draw_fan(ctx, sl["x"], sl["y"], sl["r"], sp * t + sl["ph"], max(0.01, pop), self.aim(sl["x"], sl["y"]))

    # ------------------------------------------------------------ text: two lines on top, counter low in a pill
    QY = 384.0
    CY = 1412.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.66, self.T_TOTAL - 0.46)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.10) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 940.0, 80.0)
            font.draw(ctx, self.QUESTION[0], self.HX, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
        if d > 0.30:                                        # the why lands like a stamp just above the counter
            a = ramp(d, 0.30, 0.40) * self.tail(t)
            sc = 1.08 - 0.08 * ease_out(clamp((d - 0.30) / 0.18), 2)
            sz = self._fit(font, self.WHY, 800.0, 60.0)
            ctx.save()
            ctx.translate(self.HX, 1262.0)
            ctx.rotate(math.radians(-3.0))
            ctx.scale(sc, sc)
            rounded_rect(ctx, -440, -54, 880, 96, 24)
            ctx.set_source_rgba(0.05, 0.08, 0.16, 0.78 * a)
            ctx.fill_preserve()
            ctx.set_source_rgba(*TEAL, a)
            ctx.set_line_width(5)
            ctx.stroke()
            font.draw(ctx, self.WHY[0], 0, sz * 0.36, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=10,
                      shadow=5)
            ctx.restore()

    def draw_count(self, ctx, font, t, d):
        n = self.count(t)
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.04 + 0.06 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, TEAL, ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.14 * ease_out_back(clamp(d / 0.3)) - 0.04 * ramp(d, 0.3, 0.7)
            col = GOLD
        txt = f"{n:,}"
        unit = self.UNIT[0] if n == 1 else self.UNIT[1]
        w = font.width(txt, 112)
        wu = font.width(unit, 54, 3.0)
        tw = w + 22 + wu
        ctx.save()
        ctx.translate(self.HX, self.CY - 42)
        ctx.scale(pop, pop)
        rounded_rect(ctx, -tw / 2 - 34, -70, tw + 68, 118, 40)
        ctx.set_source_rgba(0.04, 0.10, 0.08, 0.50 * ta)
        ctx.fill()
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -10, 280, (1.0, 0.85, 0.4), ta * 0.40 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        x0 = -tw / 2
        font.draw(ctx, txt, x0, 40, 112, col, anchor="l", alpha=ta, stroke=INK, stroke_w=14, shadow=7)
        font.draw(ctx, unit, x0 + w + 22, 40, 54, CREAM, anchor="l", alpha=ta, stroke=INK, stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each batch: switch clicks, a fan whoosh spinning up, a pentatonic marimba step."""
        out = []
        for j in range(1 + int(3 * k)):
            out.append((au.tick(1500 + 500 * rng.random(), 0.03), 0.10 + 0.08 * k, rng.uniform(-0.6, 0.6), 0.025 * j))
        sw = au.swept_noise(rng, 0.35, 500, 2200) * np.exp(-np.arange(int(0.35 * au.SR)) / au.SR / 0.15)
        out.append((sw, 0.08 + 0.10 * k, rng.uniform(-0.4, 0.4), 0.02))
        scale = (0, 2, 4, 7, 9)
        step = scale[(i * 2) % 5] + 12 * ((i // 4) % 2)
        out.append((au.marimba(au.hz(self.ROOT + 12 + step + int(4 * k)), 0.25), 0.07 + 0.07 * k,
                    0.3 if i % 2 else -0.3, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        sr = au.SR
        for i, t0 in enumerate(LURCHES):                      # each lurch: wood creak, axle squeal, thud back
            k = (i + 1) / len(LURCHES)
            au.place(fx, au.glide(170 + 40 * rng.random(), 120, 0.45, decay=0.25, harm=0.95), t0 + 0.02,
                     0.10 + 0.16 * k, -0.1)
            au.place(fx, au.glide(1500, 1180, 0.30, decay=0.18, harm=0.25), t0 + 0.25, 0.04 + 0.07 * k, 0.2)
            au.place(fx, au.tick(320, 0.08), t0 + 0.80, 0.25 + 0.55 * k, 0.0)
            au.place(fx, au.clap(rng, 0.08), t0 + 0.80, 0.10 + 0.35 * k, 0.0)
            au.place(fx, au.clap(rng, 0.06), t0 + 0.02, 0.08 + 0.25 * k, -0.2)
        T = self.T_REV
        au.place(fx, au.tick(500, 0.10), T, 0.35)
        au.place(fx, au.boom(rng, 1.0, 100.0, 38.0), T, 0.40)
        for j in range(6):                                    # sails sweeping past, faster and faster
            tj = T + 0.35 + 0.55 * j / (1 + 0.35 * j)
            sw = au.swept_noise(rng, 0.30, 300, 1400) * np.exp(-np.arange(int(0.30 * sr)) / sr / 0.12)
            au.place(fx, sw, tj, 0.16, 0.3 * math.sin(j))
        for j, off in enumerate((0, 4, 7, 12, 16, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.3), T + 0.04 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((79, 83, 86, 91)):
            au.place(fx, au.bell(au.hz(m_), 1.0), T + 0.35 + 0.07 * j, 0.08)

    def audio(self):
        return ducked_audio(self, [t0 + 0.80 for t0 in LURCHES if 12.0 < t0 < self.T_REV - 1.0])

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Desk Fans to Turn a Windmill?"
        assert len(title) <= 60
        desc = (
            "Think it through: the fans are small, the sails are huge. What is your count? \U0001F447\n"
            "Wind pushes on a sail with a force that grows with the air speed squared times the area it hits. "
            "This mill needs a steady breeze of about 4 m/s (9 mph) over its four 12 m by 2 m sails (96 m\u00b2) "
            "to start turning. A 30 cm (12-inch) desk fan blows about 5 m/s (11 mph), but only over about "
            "0.07 m\u00b2. Ideal case: every fan points straight at the sails and no air is wasted.\n"
            "Made by Predixel: I chose a dead calm day so every bit of push comes from the fans, and aimed each one "
            "at the sails. The mill, the tulips and every creak were built from code, frame by frame, with no "
            "filmed footage or recorded sounds.\n"
            "New How Many? every day. Tomorrow: a brand-new How Many? with a new giant.\n"
            "#simulation #windmill #physics")
        pinned = "Guess the fan count, closest one gets a heart \U0001F32C"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title,
            description=desc,
            tags=["windmill", "dutch windmill", "desk fan", "how many fans", "wind power", "wind pressure",
                  "physics", "physics simulation", "prediction", "satisfying", "made with code", "simulation",
                  "scale comparison"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon windmill, desk fans and a "
                                              "tulip field, nothing realistic that could be mistaken for real "
                                              "people, places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
