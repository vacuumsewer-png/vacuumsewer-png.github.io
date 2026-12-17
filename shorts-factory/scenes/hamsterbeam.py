"""HAMSTER BEAM (SCALE family): how many hamsters on wheels to light up a lighthouse?

A striped lighthouse stands on a rock at night. Its big lamp is wired to a growing heap of hamster wheels on the
rocks below, each wheel with a small dynamo. More and more hamsters start running. Every few seconds the power
surges: the cable sparks and buzzes, the wheels jolt, the lantern shudders and the lens creaks a few degrees,
and the filament flickers dull red-orange. The lamp only blazes, the lens turns and
the full white beam sweeps the sea when the hamsters together reach the lamp's rated power (the reveal).

Physics (electric power, constants stated here and in the description, the answer is computed from them, nothing
is tuned):
  * a hamster sprinting on its wheel puts out about 0.5 W of mechanical power;
  * a small dynamo on each wheel turns about 60% of that into electricity: 0.3 W per hamster;
  * the lamp is a classic 1,000 W lighthouse bulb and shines properly only at full power;
  * ANSWER = ceil(1000 / (0.5 x 0.6)) = 3,334 hamsters.
Ideal case: no cable losses, every hamster runs flat out. Before the reveal there is no beam and no lantern
glow, only a dull red-orange filament that flickers on each surge. The heap on screen is thinned out (1:1 up to 20, then
log-scaled) while the counter shows every hamster. The seed only changes cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

# ---------------------------------------------------------------------- physics
HAMSTER_W = 0.5
DYNAMO_EFF = 0.6
LAMP_W = 1000.0
PER = HAMSTER_W * DYNAMO_EFF
EXACT = LAMP_W / PER
ANSWER = int(math.ceil(EXACT - 1e-9))
assert (ANSWER - 1) * PER < LAMP_W <= ANSWER * PER + 1e-9

T_REVEAL = 22.4
T_TOTAL = 24.6

# ---------------------------------------------------------------------- layout
HX = 540.0
LX, GY = 720.0, 1500.0              # lighthouse axis, rock line
LAMP = (LX, 760.0)
HORIZON = 1180.0
M_SLOTS = 60
ONE_TO_ONE = 20
WR = 33.0                           # wheel radius px
SURGES = (-0.10, 1.4, 3.9, 5.6, 8.4, 10.1, 12.6, 14.2, 16.3, 17.6, 19.6, 20.6, 21.5)
AMBER_L = hex_rgb("#FFB04A")
EMBER = hex_rgb("#E0601E")
FUR = hex_rgb("#E89A52")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m=M_SLOTS):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (m - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def surge_shape(u):
    """Power surge u seconds after it starts: flare, sputter, brown out below the baseline, recover."""
    if u <= 0 or u >= 1.3:
        return 0.0
    if u < 0.12:
        return ease_out(u / 0.12, 2)
    if u < 0.50:
        return 0.75 + 0.25 * abs(math.sin((u - 0.12) * 55.0))
    if u < 0.62:
        return lerp(0.75, -0.45, ease_in((u - 0.50) / 0.12, 2))
    return -0.45 * (1.0 - ease_out((u - 0.62) / 0.68, 2))


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
    for o, c in stops:
        if len(c) == 4:
            g.add_color_stop_rgba(o, *c)
        else:
            g.add_color_stop_rgb(o, *c)
    return g


def draw_wheel(ctx, x, y, r, ang, leg, led, pop=1.0):
    """Hamster wheel on an A-frame stand with a dynamo at the hub; the hamster runs at the bottom."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(pop, pop)
    # stand
    ctx.move_to(-0.75 * r, 1.25 * r)
    ctx.line_to(0, 0)
    ctx.line_to(0.75 * r, 1.25 * r)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(7)
    ctx.stroke()
    ctx.move_to(-0.75 * r, 1.25 * r)
    ctx.line_to(0, 0)
    ctx.line_to(0.75 * r, 1.25 * r)
    ctx.set_source_rgb(0.42, 0.44, 0.52)
    ctx.set_line_width(3)
    ctx.stroke()
    # wheel disc (back) and spokes
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source(lin(0, -r, 0, r, ((0, (0.20, 0.30, 0.48, 0.55)), (1, (0.08, 0.10, 0.18, 0.75)))))
    ctx.fill()
    ctx.set_source_rgba(0.75, 0.80, 0.90, 0.7)
    ctx.set_line_width(1.6)
    for i in range(8):
        a = ang + i * TAU / 8
        ctx.move_to(0, 0)
        ctx.line_to(r * math.cos(a), r * math.sin(a))
    ctx.stroke()
    # hamster at the bottom, running toward +x
    bx, by = 0.0, 0.50 * r
    for j in range(2):                                        # legs
        p = math.sin(leg + j * math.pi)
        ctx.move_to(bx - 0.15 * r + 0.3 * r * j, by + 0.20 * r)
        ctx.line_to(bx - 0.15 * r + 0.3 * r * j + 0.16 * r * p, by + 0.40 * r)
    ctx.set_source_rgb(*hex_rgb("#F2A7A0"))
    ctx.set_line_width(3.2)
    ctx.stroke()
    ctx.save()
    ctx.translate(bx, by + 0.02 * r * math.sin(2 * leg))
    ctx.scale(0.52 * r, 0.30 * r)
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()
    ctx.set_source(lin(0, by - 0.3 * r, 0, by + 0.3 * r, ((0, mix(FUR, (1, 1, 1), 0.35)), (0.55, FUR),
                                                         (1, hex_rgb("#FFF1DC")))))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(2.4)
    ctx.stroke()
    hx, hy = bx + 0.45 * r, by - 0.08 * r
    ctx.arc(hx, hy, 0.22 * r, 0, TAU)                         # head
    ctx.set_source_rgb(*mix(FUR, (1, 1, 1), 0.25))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.stroke()
    ctx.arc(hx - 0.08 * r, hy - 0.22 * r, 0.09 * r, 0, TAU)  # ear
    ctx.set_source_rgb(*hex_rgb("#F2A7A0"))
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(1.6)
    ctx.stroke()
    ctx.arc(hx + 0.08 * r, hy - 0.04 * r, 0.045 * r + 0.6, 0, TAU)
    ctx.set_source_rgb(0, 0, 0)
    ctx.fill()
    ctx.arc(hx + 0.19 * r, hy + 0.04 * r, 0.04 * r + 0.5, 0, TAU)
    ctx.set_source_rgb(*hex_rgb("#F27C8C"))
    ctx.fill()
    # rim (front) with a metallic highlight
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(7)
    ctx.stroke()
    ctx.arc(0, 0, r, 0, TAU)
    ctx.set_source(lin(-r, -r, r, r, ((0, (0.95, 0.97, 1.0)), (0.5, (0.55, 0.60, 0.70)), (1, (0.30, 0.33, 0.40)))))
    ctx.set_line_width(3.5)
    ctx.stroke()
    # dynamo with an LED
    rounded_rect(ctx, -0.22 * r, -0.22 * r, 0.44 * r, 0.44 * r, 3)
    ctx.set_source_rgb(0.25, 0.27, 0.32)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(2)
    ctx.stroke()
    ctx.arc(0, 0, 0.09 * r + 1, 0, TAU)
    ctx.set_source_rgb(*mix((0.4, 0.15, 0.1), (1.0, 0.75, 0.3), led))
    ctx.fill()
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
    QUESTION = ("HOW MANY HAMSTERS", "TO LIGHT IT UP?")
    UNIT = ("HAMSTER", "HAMSTERS")
    WHY = ("EACH HAMSTER ADDS", "ONLY 0.3 WATTS")
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.46, 0.06)
    HX = HX
    ROOT = 41
    EQ = ((50, -14.0), (120, -8.0), (300, -2.0), (900, 0.0), (3000, 1.5), (8000, 0.0), (14000, -8.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.42, dt1=0.20)
        rng = np.random.default_rng(11)
        cand = []
        for _ in range(30000):
            x = rng.uniform(55, 640)
            y = rng.uniform(1330, 1860)
            e = ((x - 345) / 315) ** 2 + ((y - 1900) / 580) ** 2
            if e > 1.0:
                continue
            dist = math.hypot((x - 470) / 1.3, y - 1640)
            cand.append((dist + 40 * rng.random(), x, y))
        cand.sort()
        slots = []
        for _, x, y in cand:
            if all((x - o["x"]) ** 2 + (y - o["y"]) ** 2 > (2 * WR + 6) ** 2 for o in slots):
                slots.append(dict(x=x, y=y, ph=TAU * rng.random(), sp=rng.uniform(0.85, 1.15)))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.025 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.order = sorted(range(self.m), key=lambda i: slots[i]["y"])
        srng = np.random.default_rng(5)
        self.stars = [(srng.uniform(0, W), srng.uniform(0, HORIZON - 40), srng.uniform(1.0, 3.2), TAU * srng.random())
                      for _ in range(150)]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            hamster_w=HAMSTER_W, dynamo_eff=DYNAMO_EFF, per_hamster_w=PER, lamp_w=LAMP_W, exact_hamsters=round(EXACT, 3),
            power_one_fewer_w=round((ANSWER - 1) * PER, 2), power_answer_w=round(ANSWER * PER, 2),
            power_before_reveal_pct=round(100 * pre[-1] * PER / LAMP_W, 1), wheels_drawn_max=self.m,
            surges_s=list(SURGES), lamp_lights_s=T_REVEAL,
            note="answer = ceil(1000 W / (0.5 W x 0.6)), electric power; the heap on screen is thinned out "
                 "(1:1 up to 20, then log-scaled), the counter is exact")

    # ------------------------------------------------------------ state
    def power(self, t):
        return clamp(self.count_f(t) * PER / LAMP_W)

    def surge(self, t):
        s = 0.0
        for i, t0 in enumerate(SURGES):
            if t < self.T_REV:
                s += (0.55 + 0.45 * i / (len(SURGES) - 1)) * surge_shape(t - t0)
        return s

    def lamp(self, t):
        """Filament level: a dull red-orange filament that flickers on every surge (0.3 at most), 1+ lit."""
        d = t - self.T_REV
        if d >= 0:
            return 1.0 + 0.6 * math.exp(-d / 0.35)
        f = self.power(t)
        return min(0.30, max(0.0, 0.20 * self.surge(t) + 0.14 * f))

    def lens_angle(self, t):
        """Still until the reveal (a creak of a few degrees on each surge), then it spins up."""
        d = t - self.T_REV
        a = 0.6 + math.radians(7.0) * self.surge(t)
        if d > 0:
            a += 1.6 * d * d / (1 + 0.6 * d)
        return a

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        g = self.lamp(t)
        sg = max(0.0, self.surge(t))
        zoom = 1.0 + 0.10 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.04 * k ** 1.5
        shake = 0.4 + 1.8 * k ** 2 + 7.0 * sg * (0.4 + k) + (10.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 59.0), 1150.0 + shake * math.cos(t * 43.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -1150.0)
        self.draw_sky(ctx, t, k, g)
        self.draw_sea(ctx, t, k, g)
        self.draw_beam(ctx, t, g)
        self.draw_rock(ctx)
        ctx.save()                                             # the tower shudders with each surge
        ctx.translate(LX, GY)
        ctx.rotate(math.radians(0.45) * self.surge(t))
        ctx.translate(4.5 * max(0.0, self.surge(t)) * math.sin(t * 80.0), 0.0)   # lantern rattle
        ctx.translate(-LX, -GY)
        self.draw_tower(ctx, t, g)
        ctx.restore()
        self.draw_cable(ctx, t, k, sg)
        self.draw_heap(ctx, t, k, g)
        if d < 0 and sg > 0.05:                                # a surge: sparks where the cable meets the tower
            self.draw_sparks(ctx, t, sg)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, LAMP[0], LAMP[1], 1100, (1.0, 0.97, 0.88), 0.8 * a)
                ctx.set_source_rgba(1.0, 0.98, 0.92, 0.28 * math.exp(-d / 0.07))
                ctx.paint()
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t, k, g):
        w = self.warmth(t)
        lit = clamp(g - 1.0 + 1.0) if g >= 1.0 else 0.0
        gr = cairo.LinearGradient(0, 0, 0, HORIZON)
        gr.add_color_stop_rgb(0, *mix(hex_rgb("#070B26"), hex_rgb("#0E0A2A"), w))
        gr.add_color_stop_rgb(0.6, *mix(hex_rgb("#17235A"), hex_rgb("#2A1E5E"), w))
        gr.add_color_stop_rgb(1, *mix(hex_rgb("#3A4C8C"), hex_rgb("#7A3F7E"), w))
        ctx.set_source(gr)
        ctx.rectangle(-60, -60, W + 120, HORIZON + 62)
        ctx.fill()
        for (x, y, r, ph) in self.stars:
            a = (0.35 + 0.45 * (0.5 + 0.5 * math.sin(t * 2.2 + ph * 5))) * (1.0 - 0.6 * lit)
            ctx.arc(x, y, r * 0.7, 0, TAU)
            ctx.set_source_rgba(1, 1, 0.95, a)
            ctx.fill()
        # moon with a soft halo
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 900, 400, 220, (0.7, 0.75, 1.0), 0.22)
        ctx.restore()
        ctx.arc(900, 400, 40, 0, TAU)
        ctx.set_source(lin(870, 365, 930, 435, ((0, (1.0, 0.98, 0.90)), (1, (0.85, 0.83, 0.78)))))
        ctx.fill()
        for i in range(4):                                     # thin night clouds
            h1 = (i * 0.618034) % 1.0
            cx = (h1 * 1500 + 10 * t * (0.6 + 0.5 * h1)) % 1500 - 220
            cy = 640 + 380 * ((i * 0.381966 + 0.25) % 1.0)
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(1.0, 0.14)
            gg = cairo.RadialGradient(0, 0, 0, 0, 0, 240)
            gg.add_color_stop_rgba(0, 0.75, 0.75, 1.0, 0.18)
            gg.add_color_stop_rgba(1, 0.75, 0.75, 1.0, 0.0)
            ctx.set_source(gg)
            ctx.arc(0, 0, 240, 0, TAU)
            ctx.fill()
            ctx.restore()

    def draw_sea(self, ctx, t, k, g):
        ctx.set_source(lin(0, HORIZON, 0, 1640, ((0, hex_rgb("#22336E")), (0.5, hex_rgb("#132350")),
                                                (1, hex_rgb("#0A1434")))))
        ctx.rectangle(-60, HORIZON, W + 120, 1640 - HORIZON)
        ctx.fill()
        ctx.set_line_width(3)
        for j in range(14):                                   # moving wave crests, wider closer in
            y = HORIZON + 14 + j * j * 2.4 + j * 8
            amp = 2 + j * 0.8
            ctx.set_source_rgba(0.75, 0.85, 1.0, 0.10 + 0.012 * j)
            for s in range(6):
                x0 = ((s * 230 + j * 97 + t * (14 + 4 * j)) % 1400) - 200
                ctx.move_to(x0, y)
                ctx.curve_to(x0 + 30, y - amp, x0 + 60, y - amp, x0 + 90 + 4 * j, y)
            ctx.stroke()
        ctx.save()                                            # moon glitter path
        ctx.set_operator(cairo.OPERATOR_ADD)
        for j in range(16):
            y = HORIZON + 10 + j * 26
            x = 900 + 30 * math.sin(t * 1.7 + j * 1.3)
            ctx.rectangle(x - 40 + 2 * j, y, 80 - 3 * j, 3)
            ctx.set_source_rgba(0.6, 0.65, 0.9, 0.10)
            ctx.fill()
        ctx.restore()

    def beam_level(self, g):
        return 0.16 * g if g < 1.0 else 0.62 * min(1.0, g)

    def draw_beam(self, ctx, t, g):
        if g < 1.0:
            return
        lv = self.beam_level(g)
        if g < 1.0:
            lv += 0.12 * max(0.0, self.surge(t))
        a = self.lens_angle(t)
        for side in (1.0, -1.0):
            face = max(0.0, side * math.cos(a)) ** 2
            if face * lv < 0.004:
                continue
            spread = 70 + 90 * (1 - face)
            x1 = -400 if side > 0 else W + 400
            dy = 120 * math.sin(a) * side
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            ctx.move_to(LAMP[0], LAMP[1] - 14)
            ctx.line_to(x1, LAMP[1] - spread * 4 + dy)
            ctx.line_to(x1, LAMP[1] + spread * 4 + dy)
            ctx.line_to(LAMP[0], LAMP[1] + 14)
            ctx.close_path()
            col = (1.0, 0.97, 0.85) if g >= 1.0 else AMBER_L
            ctx.set_source(lin(LAMP[0], 0, x1, 0, ((0, (*col, lv * face)), (1, (*col, 0.0)))))
            ctx.fill()
            if g >= 1.0 and side > 0:                         # light on the water under the beam
                ctx.save()
                ctx.translate(LAMP[0] - 420, HORIZON + 30)
                ctx.scale(1.0, 0.08)
                glow(ctx, 0, 0, 520, (1.0, 0.95, 0.8), 0.5 * face)
                ctx.restore()
            ctx.restore()

    def draw_rock(self, ctx):
        ctx.move_to(-60, 1590)
        ctx.curve_to(200, 1540, 380, 1530, 520, 1505)
        ctx.curve_to(600, 1470, 900, 1468, 1000, 1500)
        ctx.curve_to(1060, 1520, 1100, 1560, 1140, 1600)
        ctx.line_to(1140, H + 60)
        ctx.line_to(-60, H + 60)
        ctx.close_path()
        ctx.set_source(lin(0, 1470, 0, H, ((0, hex_rgb("#4A4458")), (0.35, hex_rgb("#2C2838")),
                                           (1, hex_rgb("#141220")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        for (x, y, rx, ry) in ((860, 1560, 120, 40), (980, 1640, 90, 34), (640, 1580, 70, 24), (930, 1760, 140, 50)):
            ctx.save()
            ctx.translate(x, y)
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1, math.pi, TAU)
            ctx.restore()
            ctx.set_source(lin(0, y - ry, 0, y, ((0, hex_rgb("#6A6278")), (1, hex_rgb("#3A3448")))))
            ctx.fill()

    def draw_tower(self, ctx, t, g):
        top, half0, half1 = 840.0, 150.0, 92.0
        raw, g = g, (g if g >= 1.0 else 0.0)                   # nothing glows before the reveal
        body = [(LX - half0, GY), (LX + half0, GY), (LX + half1, top), (LX - half1, top)]
        # soft shadow on the rock
        ctx.save()
        ctx.translate(LX + 40, GY + 6)
        ctx.scale(1.0, 0.10)
        gs = cairo.RadialGradient(0, 0, 0, 0, 0, 260)
        gs.add_color_stop_rgba(0, 0, 0, 0.05, 0.6)
        gs.add_color_stop_rgba(1, 0, 0, 0.05, 0)
        ctx.set_source(gs)
        ctx.arc(0, 0, 260, 0, TAU)
        ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.move_to(*body[0])
        for p in body[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.clip_preserve()
        ctx.set_source_rgb(*hex_rgb("#F4EFE6"))
        ctx.fill()
        for y0, y1 in ((GY, 1340), (1180, 1020)):            # red bands
            ctx.rectangle(LX - 200, y1, 400, y0 - y1)
        ctx.rectangle(LX - 200, top, 400, 870 - top)
        ctx.set_source_rgb(*hex_rgb("#D8322E"))
        ctx.fill()
        ctx.rectangle(LX - 200, top, 400, GY - top)            # cylinder shading
        ctx.set_source(lin(LX - half0, 0, LX + half0, 0, ((0, (0, 0, 0.08, 0.55)), (0.30, (1, 1, 1, 0.22)),
                                                          (0.55, (0, 0, 0, 0.0)), (1, (0, 0, 0.1, 0.62)))))
        ctx.fill()
        warm = clamp(g)                                        # lamp light spills down the tower
        ctx.rectangle(LX - 200, top, 400, GY - top)
        ctx.set_source(lin(0, top, 0, top + 300, ((0, (1.0, 0.7, 0.3, 0.25 * warm)), (1, (1.0, 0.7, 0.3, 0.0)))))
        ctx.fill()
        ctx.restore()
        ctx.move_to(*body[0])
        for p in body[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        for wy in (1260, 1100, 950):                           # small windows
            rounded_rect(ctx, LX - 14, wy, 28, 44, 12)
            ctx.set_source_rgb(*mix(hex_rgb("#1A2040"), hex_rgb("#FFB75A"), 0.25 + 0.5 * clamp(g)))
            ctx.fill_preserve()
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(4)
            ctx.stroke()
        rounded_rect(ctx, LX - 30, GY - 92, 60, 92, 26)       # door
        ctx.set_source_rgb(*hex_rgb("#2A2030"))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.stroke()
        # gallery deck and railing
        rounded_rect(ctx, LX - 128, top - 22, 256, 26, 6)
        ctx.set_source(lin(0, top - 22, 0, top + 4, ((0, (0.38, 0.40, 0.46)), (1, (0.14, 0.15, 0.19)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        for i in range(11):
            x = LX - 118 + i * 23.6
            ctx.move_to(x, top - 22)
            ctx.line_to(x, top - 52)
        ctx.move_to(LX - 122, top - 52)
        ctx.line_to(LX + 122, top - 52)
        ctx.stroke()
        # lantern room: glass, lens, lamp
        lx0, ly0, lw, lh = LX - 78, 700.0, 156.0, 118.0
        ctx.rectangle(lx0, ly0, lw, lh)
        ctx.set_source(lin(lx0, 0, lx0 + lw, 0, ((0, hex_rgb("#1B2A4A")), (0.4, hex_rgb("#30466E")),
                                                 (1, hex_rgb("#101A30")))))
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        col = (1.0, 0.98, 0.9)
        if g >= 1.0:
            glow(ctx, LAMP[0], LAMP[1], 70 + 60 * min(g, 1.4), col, 0.35 + 0.55 * min(g, 1.0))
        ctx.restore()
        a = self.lens_angle(t)                                 # Fresnel lens: ribs, a highlight that turns
        ctx.save()
        rounded_rect(ctx, LX - 44, 712, 88, 98, 30)
        ctx.clip()
        ctx.set_source_rgba(*mix((0.55, 0.45, 0.30), (1.0, 0.95, 0.80), clamp(g)), 0.55)
        ctx.paint()
        for j in range(7):
            ctx.move_to(LX - 44, 716 + j * 14)
            ctx.line_to(LX + 44, 716 + j * 14)
        ctx.set_source_rgba(0.2, 0.15, 0.1, 0.55)
        ctx.set_line_width(2)
        ctx.stroke()
        for s in range(4):
            u = ((a / TAU * 4 + s / 4.0) % 1.0)
            x = LX - 44 + 88 * u
            ctx.rectangle(x - 6, 712, 12, 98)
            ctx.set_source_rgba(1, 1, 1, 0.20 + 0.5 * clamp(g) * math.sin(math.pi * u))
            ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        if g >= 1.0:
            glow(ctx, LAMP[0], LAMP[1], 26 + 40 * min(g, 1.5), (1.0, 0.95, 0.8), 0.4 + 0.6 * min(g, 1.0))
        ctx.restore()
        if 0.0 < raw < 1.0:                                    # dull red filament, sputtering
            q = raw / 0.30
            ctx.move_to(LAMP[0] - 21, LAMP[1])
            for j in range(1, 8):
                ctx.line_to(LAMP[0] - 21 + 6 * j, LAMP[1] + (6 if j % 2 else -6))
            ctx.set_source_rgb(*mix((0.40, 0.08, 0.03), (1.0, 0.45, 0.10), q))
            ctx.set_line_width(5)
            ctx.stroke()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        for x in (lx0, lx0 + lw / 3, lx0 + 2 * lw / 3, lx0 + lw):
            ctx.move_to(x, ly0)
            ctx.line_to(x, ly0 + lh)
        ctx.stroke()
        ctx.rectangle(lx0, ly0, lw, lh)
        ctx.set_line_width(6)
        ctx.stroke()
        # dome, vent ball, rod
        ctx.move_to(LX - 90, ly0)
        ctx.curve_to(LX - 86, 640, LX + 86, 640, LX + 90, ly0)
        ctx.close_path()
        ctx.set_source(lin(LX - 90, 0, LX + 90, 0, ((0, hex_rgb("#7A1A1A")), (0.35, hex_rgb("#E04A3A")),
                                                    (1, hex_rgb("#4A0E12")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.move_to(LX, 640)
        ctx.line_to(LX, 596)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.arc(LX, 636, 12, 0, TAU)
        ctx.set_source(lin(LX - 12, 624, LX + 12, 648, ((0, (0.9, 0.85, 0.6)), (1, (0.4, 0.35, 0.2)))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()

    def draw_cable(self, ctx, t, k, sg):
        p0, p1, p2, p3 = (430, 1560), (520, 1600), (600, 1520), (LX - 30, GY - 20)
        ctx.move_to(*p0)
        ctx.curve_to(*p1, *p2, *p3)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(16)
        ctx.stroke()
        ctx.move_to(*p0)
        ctx.curve_to(*p1, *p2, *p3)
        ctx.set_source_rgb(0.20, 0.22, 0.28)
        ctx.set_line_width(9)
        ctx.stroke()
        ctx.save()                                             # power pulses running to the tower
        ctx.set_operator(cairo.OPERATOR_ADD)
        n = 3 + int(5 * k)
        for i in range(n):
            u = (t * (0.8 + 1.6 * k) + i / n) % 1.0
            x = (1 - u) ** 3 * p0[0] + 3 * (1 - u) ** 2 * u * p1[0] + 3 * (1 - u) * u * u * p2[0] + u ** 3 * p3[0]
            y = (1 - u) ** 3 * p0[1] + 3 * (1 - u) ** 2 * u * p1[1] + 3 * (1 - u) * u * u * p2[1] + u ** 3 * p3[1]
            glow(ctx, x, y, 22 + 30 * sg, (1.0, 0.75, 0.3), 0.35 + 0.4 * sg)
        ctx.restore()

    def draw_sparks(self, ctx, t, sg):
        rng = np.random.default_rng(int(t * 30) + 7)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        for (x, y) in ((LX - 30, GY - 20), (430, 1560)):
            glow(ctx, x, y, 40 + 40 * sg, (1.0, 0.85, 0.5), 0.5 * min(1.0, sg))
            for _ in range(int(4 + 8 * sg)):
                a = rng.uniform(-math.pi, 0.2)
                l_ = rng.uniform(15, 45) * (0.6 + sg)
                ctx.move_to(x, y)
                ctx.line_to(x + l_ * math.cos(a), y + l_ * math.sin(a))
            ctx.set_source_rgba(1.0, 0.95, 0.7, 0.9)
            ctx.set_line_width(2.5)
            ctx.stroke()
        ctx.restore()

    def draw_heap(self, ctx, t, k, g):
        d = t - self.T_REV
        jolt = 6.0 * max(0.0, self.surge(t))
        spin = 7.0 + 6.0 * k + (5.0 if d > 0 else 0.0)
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            pop = ease_out_back(clamp(age / 0.25)) if age < 0.25 and sl["ta"] > 0 else 1.0
            ang = spin * sl["sp"] * t + sl["ph"]
            led = clamp(0.2 + 0.8 * (g >= 1.0) + 0.3 * math.sin(t * 9 + sl["ph"]))
            jy = jolt * math.sin(sl["ph"] * 7 + t * 40)
            draw_wheel(ctx, sl["x"], sl["y"] - abs(jy), WR, ang, ang * 2.2, led, max(0.01, pop))

    # ------------------------------------------------------------ text: two lines low in the sky at left,
    # stacked counter under them; the why replaces the question there, the answer stays in place
    QX, QY = 70.0, 590.0
    CX, CY = 270.0, 1000.0
    BLUE = hex_rgb("#BFE3FF")

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.64, self.T_TOTAL - 0.44)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 520.0, 84.0)
            font.draw(ctx, self.QUESTION[0], self.QX, self.QY, sz, CREAM, anchor="l", alpha=aq, stroke=INK,
                      stroke_w=13, shadow=7)
            font.draw(ctx, self.QUESTION[1], self.QX, self.QY + sz * 1.10, sz, AMBER_L, anchor="l", alpha=aq,
                      stroke=INK, stroke_w=13, shadow=7)
        if d > 0.35:                                        # the why rises into the question's place
            a = ramp(d, 0.35, 0.55) * self.tail(t)
            sz = self._fit(font, self.WHY, 520.0, 76.0)
            dy = 18.0 * (1.0 - ease_out(ramp(d, 0.35, 0.65), 2))
            for j, line in enumerate(self.WHY):
                font.draw(ctx, line, self.QX, self.QY + dy + j * sz * 1.10, sz, CREAM if j == 0 else self.BLUE,
                          anchor="l", alpha=a, stroke=INK, stroke_w=12, shadow=6)

    def draw_count(self, ctx, font, t, d):
        n = self.count(t)
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.04 + 0.07 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, AMBER_L, ease_out(k, 2))
        if d >= 0:                                          # the answer stays put, turns lamp-white and swells
            pop = 1.0 + 0.15 * ease_out(clamp(d / 0.35), 3)
            col = (1.0, 1.0, 1.0)
        ctx.save()
        ctx.translate(self.CX, self.CY)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (0.75, 0.88, 1.0), ta * 0.40 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 124, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        unit = self.UNIT[0] if n == 1 else self.UNIT[1]
        font.draw(ctx, unit, 0, 66, 50, CREAM, anchor="c", alpha=ta, stroke=INK, stroke_w=10, tracking=3.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each new batch: squeaky wheels spinning up, a little rattle and a rising marimba step."""
        out = [(au.glide(1900 + 300 * rng.random(), 2500, 0.07, decay=0.04, harm=0.3), 0.06 + 0.06 * k,
                rng.uniform(-0.6, 0.2), 0.0)]
        for j in range(2 + int(3 * k)):
            out.append((au.tick(2600 + 600 * rng.random(), 0.03), 0.06 + 0.08 * k, rng.uniform(-0.6, 0.2), 0.03 * j))
        scale = (0, 3, 5, 7, 10)
        step = scale[i % 5] + 12 * ((i // 5) % 2)
        out.append((au.marimba(au.hz(self.ROOT + 19 + step + int(5 * k)), 0.25), 0.08 + 0.07 * k,
                    -0.3 if i % 2 else 0.1, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        sr = au.SR
        for i, t0 in enumerate(SURGES):                       # each surge: buzz up, filament ping, crackle, clunk
            k = (i + 1) / len(SURGES)
            t0 = max(0.0, t0)
            au.place(fx, au.glide(110, 230, 0.45, decay=0.25, harm=0.95), t0, 0.12 + 0.18 * k, 0.3)
            au.place(fx, au.bell(au.hz(72 + int(5 * k)), 0.6), t0 + 0.05, 0.05 + 0.07 * k, 0.4)
            for j in range(4 + int(5 * k)):
                au.place(fx, au.tick(3000 + 1500 * rng.random(), 0.02), t0 + 0.13 + 0.04 * j, 0.06 + 0.12 * k,
                         rng.uniform(0.1, 0.6))
            au.place(fx, au.glide(260, 70, 0.30, decay=0.15, harm=0.9), t0 + 0.50, 0.12 + 0.14 * k, 0.3)
            au.place(fx, au.tick(420, 0.07), t0 + 0.55, 0.25 + 0.55 * k, 0.3)
            au.place(fx, au.clap(rng, 0.08), t0 + 0.55, 0.10 + 0.35 * k, 0.2)
            au.place(fx, au.clap(rng, 0.06), t0 + 0.02, 0.10 + 0.30 * k, -0.2)
        T = self.T_REV
        au.place(fx, au.tick(600, 0.08), T, 0.35)
        au.place(fx, au.glide(90, 180, 0.6, decay=0.5, harm=0.9), T, 0.25)
        au.place(fx, au.boom(rng, 1.0, 110.0, 40.0), T, 0.40)
        horn = au.glide(150, 146, 1.3, decay=0.9, harm=0.85)
        au.place(fx, horn, T + 0.15, 0.22, -0.2)
        sw = au.swept_noise(rng, 0.8, 600, 4000) * np.exp(-np.arange(int(0.8 * sr)) / sr / 0.35)
        au.place(fx, sw, T + 0.02, 0.18, -0.4)
        for j, off in enumerate((0, 4, 7, 12, 16, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.3), T + 0.04 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((79, 84, 88, 91)):
            au.place(fx, au.bell(au.hz(m_), 1.0), T + 0.45 + 0.08 * j, 0.08)

    def audio(self):
        return ducked_audio(self, [t0 + 0.02 for t0 in SURGES if 11.5 < t0 < self.T_REV - 0.4]
                            + [t0 + 0.55 for t0 in SURGES if 11.5 < t0 < self.T_REV - 0.9])

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Hamsters Keep Running... When Will the Lighthouse Light Up?"
        assert len(title) <= 60
        desc = (
            "Guess first, then watch: how many hamsters does one lighthouse need? \U0001F447\n"
            "Every hamster sprints on its own wheel, and a sprinting hamster puts out about half a watt. A small "
            "dynamo on each wheel turns about 60% of that into electricity. The lighthouse lamp is a classic "
            "1,000 W bulb that only shines properly at full power. Ideal case: no losses in the cables and every "
            "hamster running flat out.\n"
            "Made by Predixel: I picked the 60% dynamo because good small dynamos sit around there, and I gave "
            "every hamster its own wheel so nobody gets squashed. No camera or sound library was used. The "
            "hamsters, the sea and every buzz are generated line by line in code.\n"
            "New How Many? every day. Tomorrow: How many desk fans to turn a windmill?\n"
            "#simulation #hamster #lighthouse")
        pinned = "Write your guess, then scrub back to the counter and see how close you got \U0001F439"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title,
            description=desc,
            tags=["hamster", "hamster wheel", "lighthouse", "how many hamsters", "hamster power", "watts",
                  "electricity", "physics", "physics simulation", "prediction", "satisfying", "made with code",
                  "simulation", "scale comparison"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of cartoon hamsters, wheels and a "
                                              "lighthouse at night, nothing realistic that could be mistaken for "
                                              "real people, places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
