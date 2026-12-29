"""BELL PILLOW (SCALE family): how many pillows to catch a falling church bell?

A 1,000 kg bronze church bell, strapped to a 2.0 m by 1.5 m steel-framed pallet, hangs 4 m up from a crane hook. It is
already swinging on frame 0. Bed pillows are stacked under it, 8 per layer, in bigger and bigger batches. The gusts make
it swing, the rope bounces and the clapper rings. At the reveal the hook opens: the bell drops onto the stack, crushes
the pillows and stops just before the ground.

Model (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * bell 1,000 kg + pallet 50 kg = 1,050 kg, pallet bottom 4.0 m above the ground when the hook opens;
  * a standard pillow is 50 cm by 75 cm (0.375 m2) and 15 cm thick, and crushes to 3 cm (12 cm of stroke);
  * model simplification: a crushed pillow pushes back with an average of 6 kPa over its whole stroke (soft at
    first, very stiff as it bottoms out), so one pillow soaks up 6,000 x 0.375 x 0.12 = 270 J. 8 pillows per layer
    cover 3.0 m2 under the pallet, so the stack pushes back with 18 kN while it is being crushed (the bell weighs
    10.3 kN);
  * with n layers the stack is 0.15 n tall: the bell falls d = 4.0 - 0.15 n, then needs a stroke
    s = m g d / (F - m g) to stop. Caught when s <= 0.12 n (before the pillows bottom out).
The pillows on screen are exact (8 per layer). Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

# ---------------------------------------------------------------------- model
M = 1050.0
G = 9.81
H0 = 4.0
P_CRUSH = 6000.0
A_PILLOW = 0.50 * 0.75
T_PILLOW, T_CRUSHED = 0.15, 0.03
PER_LAYER = 8
F_STACK = P_CRUSH * A_PILLOW * PER_LAYER
E_PILLOW = P_CRUSH * A_PILLOW * (T_PILLOW - T_CRUSHED)


def stroke_needed(n):
    d = H0 - T_PILLOW * n
    return M * G * d / (F_STACK - M * G)


LAYERS = next(n for n in range(1, 100) if stroke_needed(n) <= (T_PILLOW - T_CRUSHED) * n)
ANSWER = LAYERS * PER_LAYER
assert stroke_needed(LAYERS - 1) > (T_PILLOW - T_CRUSHED) * (LAYERS - 1)

T_REVEAL = 23.45
T_TOTAL = 24.5
STACK_H = T_PILLOW * LAYERS
D_FALL = H0 - STACK_H
V_HIT = math.sqrt(2 * G * D_FALL)
A_DEC = (F_STACK - M * G) / M
T_FALL = math.sqrt(2 * D_FALL / G)
T_STOP = V_HIT / A_DEC
S_STOP = stroke_needed(LAYERS)
T_DROP = T_REVEAL - T_FALL - T_STOP

# ---------------------------------------------------------------------- look
HX = 540.0
CXS = 560.0                       # screen x of the stack center
LURCHES = (-0.25, 2.4, 4.2, 5.8, 7.3, 8.7, 10.0, 11.2, 12.3, 13.4, 14.4, 15.4, 16.3, 17.2, 18.0, 18.8, 19.5,
           20.2, 20.8)
BRONZE = (hex_rgb("#F2C46A"), hex_rgb("#B07A2E"), hex_rgb("#5A3812"))
PILLOW = hex_rgb("#F4F1EA")
TEAL = hex_rgb("#5FD8E0")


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


def gust(u):
    if u < 0 or u > 1.6:
        return 0.0
    return math.sin(u * 5.2) * math.exp(-u / 0.55) * ease_out(clamp(u / 0.12), 2)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY PILLOWS TO CATCH THIS BELL?",)
    UNIT = ("PILLOW", "PILLOWS")
    WHY = ("EACH PILLOW SOAKS UP ONLY ABOUT 270 J",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.42, 0.05)
    ROOT = 46
    EQ = ((50, -18.0), (120, -12.0), (250, -6.0), (450, 0.0), (900, 0.5), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        # the counter is the stack: the last pillow lands just as the hook opens (about 22.0 s, hook opens 22.18 s)
        self.ev_t, self.ev_c = schedule(self.answer, T_DROP - 0.15, dt0=0.5, dt1=0.2)
        rng = np.random.default_rng(9)
        self.jit = [(rng.uniform(-0.03, 0.03), rng.uniform(-0.02, 0.02), rng.uniform(-0.04, 0.04), rng.integers(0, 3))
                    for _ in range(ANSWER)]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < T_DROP - 0.1]
        self.stats = self.base_drama(
            bell_and_pallet_kg=M, drop_height_m=H0, pillow_m=[0.5, 0.75, 0.15], crushed_m=T_CRUSHED,
            crush_pressure_pa=P_CRUSH, joules_per_pillow=round(E_PILLOW), stack_force_n=F_STACK,
            layers=LAYERS, per_layer=PER_LAYER, stack_height_m=round(STACK_H, 2), fall_m=round(D_FALL, 2),
            impact_speed_ms=round(V_HIT, 2), stroke_used_m=round(S_STOP, 3),
            stroke_available_m=round((T_PILLOW - T_CRUSHED) * LAYERS, 2),
            one_layer_less_stroke_needed_m=round(stroke_needed(LAYERS - 1), 3),
            one_layer_less_stroke_available_m=round((T_PILLOW - T_CRUSHED) * (LAYERS - 1), 2),
            hook_opens_s=round(T_DROP, 2), lurches_s=list(LURCHES), last_count_before_reveal=pre[-1],
            note="caught when m g (4.0 - 0.15 n) / (F - m g) <= 0.12 n, F = 6 kPa x 0.375 m2 x 8, 8 pillows per layer")

    # ------------------------------------------------------------ state
    def count(self, t):
        return int(round(self.count_f(min(t, T_DROP - 0.15 + 1e-6)))) if t < T_REVEAL else ANSWER

    def sway(self, t):
        k = clamp(t / T_REVEAL)
        s = 0.02 * math.sin(t * 2.1) + 0.012 * math.sin(t * 3.3 + 1)
        for i, t0 in enumerate(LURCHES):
            s += (0.05 + 0.05 * i / len(LURCHES)) * gust(t - t0)
        return s * (1.0 if t < T_DROP else math.exp(-(t - T_DROP) / 0.3))

    def bob(self, t):
        b = 0.0
        for i, t0 in enumerate(LURCHES):
            u = t - t0
            if 0 <= u < 1.2:
                b += (0.05 + 0.05 * i / len(LURCHES)) * math.exp(-u / 0.25) * math.cos(u * 16)
        return b

    def bell_y(self, t):
        """Height of the pallet bottom above the ground (m), and the crush of the stack (m)."""
        if t < T_DROP:
            return H0 + self.bob(t), 0.0
        u = t - T_DROP
        if u < T_FALL:
            return H0 - 0.5 * G * u * u, 0.0
        w = u - T_FALL
        if w < T_STOP:
            c = V_HIT * w - 0.5 * A_DEC * w * w
            return STACK_H - c, c
        r = w - T_STOP                                       # small springy settle on the crushed pillows
        c = S_STOP - 0.025 * math.exp(-r / 0.2) * math.sin(r * 18)
        return STACK_H - c, c

    def cam(self, t):
        """(px per metre, world y at screen y 1000)."""
        k = ease_out(clamp(t / 8.5), 2)
        return lerp(400.0, 218.0, k), lerp(H0 + 0.8, 3.4, k)

    def to_s(self, x, y, t):
        sc, yc = self.cam(t)
        return CXS + x * sc, 1000.0 - (y - yc) * sc

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - T_REVEAL
        k = clamp(t / T_REVEAL)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        yb, crush = self.bell_y(t)
        land = t - (T_DROP + T_FALL)
        shake = 0.5 + 1.5 * k * k + 4.0 * abs(self.bob(t)) * 20 + (12.0 * math.exp(-land / 0.25) if land > 0 else 0)
        ctx.save()
        ctx.translate(shake * math.sin(t * 59.0), shake * math.cos(t * 43.0))
        self.draw_back(ctx, t, k)
        self.draw_stack(ctx, t, crush)
        self.draw_bell(ctx, t, yb, d)
        ctx.restore()
        if land > 0:
            a = math.exp(-land / 0.15)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                x, y = self.to_s(0, STACK_H, t)
                glow(ctx, x, y, 700, (1.0, 0.95, 0.8), 0.3 * a)
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_back(self, ctx, t, k):
        sc, yc = self.cam(t)
        gy = self.to_s(0, 0, t)[1]
        g = cairo.LinearGradient(0, 0, 0, gy)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#4A86D8"), hex_rgb("#3A3F8C"), 0.6 * k))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#CFE8FA"), hex_rgb("#FFB98A"), 0.8 * k))
        ctx.set_source(g)
        ctx.rectangle(-60, -60, W + 120, gy + 60)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 880, 500 + 300 * k, 560, mix((1, 0.97, 0.85), (1, 0.6, 0.3), k), 0.3 + 0.2 * k)
        ctx.restore()
        # old town houses behind (parallax with the zoom)
        par = 0.55
        for j, (x0, w, hh, col) in enumerate(((-3.6, 1.8, 6.5, "#D9A27A"), (-1.9, 1.5, 8.2, "#C97B6A"),
                                              (1.8, 1.7, 7.4, "#E0C089"), (3.4, 2.0, 9.0, "#B98A9A"),
                                              (-5.6, 2.1, 7.8, "#A9B7C9"), (5.3, 2.0, 6.8, "#9FB89A"))):
            x1, y1 = CXS + x0 * sc * par, gy - hh * sc * par
            ctx.rectangle(x1, y1, w * sc * par, gy - y1)
            ctx.set_source(lin(x1, 0, x1 + w * sc * par, 0, ((0, mix(hex_rgb(col), (1, 1, 1), 0.2)),
                                                            (1, mix(hex_rgb(col), (0, 0, 0), 0.25)))))
            ctx.fill_preserve()
            ctx.set_source_rgba(*INK, 0.6)
            ctx.set_line_width(4)
            ctx.stroke()
            for r in range(int(hh / 1.6)):
                for c in range(2):
                    wx = x1 + (0.25 + 0.4 * c) * w * sc * par
                    wy = y1 + (0.6 + 1.5 * r) * sc * par
                    ctx.rectangle(wx, wy, 0.22 * sc * par, 0.45 * sc * par)
            ctx.set_source_rgba(0.2, 0.25, 0.35, 0.55)
            ctx.fill()
        ctx.set_source(lin(0, gy, 0, H, ((0, hex_rgb("#A8A096")), (1, hex_rgb("#5A544C")))))  # cobbled square
        ctx.rectangle(-60, gy, W + 120, H - gy + 60)
        ctx.fill()
        ctx.set_source_rgba(0, 0, 0, 0.18)
        ctx.set_line_width(3)
        for j in range(12):
            y = gy + 18 + j * j * 6
            ctx.move_to(-60, y)
            ctx.line_to(W + 60, y)
        ctx.stroke()
        x, y = self.to_s(0, 0, t)
        ctx.save()
        ctx.translate(x, y + 4)
        ctx.scale(1.0, 0.12)
        gs = cairo.RadialGradient(0, 0, 0, 0, 0, 1.4 * sc)
        gs.add_color_stop_rgba(0, 0, 0, 0, 0.5)
        gs.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(gs)
        ctx.arc(0, 0, 1.4 * sc, 0, TAU)
        ctx.fill()
        ctx.restore()

    def pillow(self, ctx, x, y, w, h, shade, kind):
        """Puffy bed pillow seen from the side: rounded, with a seam, soft shading. (x, y) = bottom-left px."""
        ctx.save()
        ctx.translate(x + w / 2, y - h / 2)
        ctx.move_to(-w / 2, 0)
        ctx.curve_to(-w / 2, -h * 0.75, -w * 0.25, -h / 2, 0, -h / 2)
        ctx.curve_to(w * 0.25, -h / 2, w / 2, -h * 0.75, w / 2, 0)
        ctx.curve_to(w / 2, h * 0.75, w * 0.25, h / 2, 0, h / 2)
        ctx.curve_to(-w * 0.25, h / 2, -w / 2, h * 0.75, -w / 2, 0)
        ctx.close_path()
        base = (PILLOW, hex_rgb("#E8F0FA"), hex_rgb("#F8E9EC"))[kind]
        g = cairo.LinearGradient(0, -h / 2, 0, h / 2)
        g.add_color_stop_rgb(0, *mix(base, (1, 1, 1), 0.5))
        g.add_color_stop_rgb(1, *mix(base, (0.45, 0.45, 0.55), 0.35 + 0.2 * shade))
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.move_to(-w * 0.42, 0)
        ctx.curve_to(-w * 0.2, h * 0.08, w * 0.2, h * 0.08, w * 0.42, 0)
        ctx.set_source_rgba(0.4, 0.4, 0.5, 0.35)
        ctx.set_line_width(2)
        ctx.stroke()
        ctx.restore()

    def draw_stack(self, ctx, t, crush):
        sc, _ = self.cam(t)
        n = self.count(t)
        lay_t = T_PILLOW - crush / LAYERS
        for i in range(n):
            layer, j = divmod(i, PER_LAYER)
            age = t - self.pillow_time(i)
            drop = 0.0 if age > 0.18 else 0.5 * (1 - ease_out(clamp(age / 0.18), 2))
            jx, jy, jw, kind = self.jit[i]
            back = j >= 4
            col = j % 4
            x = -1.0 + 0.5 * col + jx + (0.10 if back else 0.0)
            y = layer * lay_t + jy * 0.2 + drop + (0.05 if back else 0.0)
            px, py = self.to_s(x, y, t)
            self.pillow(ctx, px, py, (0.5 + jw) * sc, lay_t * sc * (1.0 if not back else 0.95), 1.0 if back else 0.0, kind)

    def pillow_time(self, i):
        c = i + 1
        e = int(np.searchsorted(self.ev_c, c, side="left"))
        return self.ev_t[min(e, len(self.ev_t) - 1)]

    def draw_bell(self, ctx, t, yb, d):
        sc, _ = self.cam(t)
        sw = self.sway(t)
        hook_y = H0 + 0.15 + 1.35 + 1.6
        hx, hy = self.to_s(0, hook_y + 3.0, t)
        px, py = self.to_s(0, yb + 0.15, t)
        top = self.to_s(0, hook_y, t)
        opened = t >= T_DROP
        ctx.save()                                           # crane cable and hook (stays up when it opens)
        ctx.move_to(top[0], -50)
        ctx.line_to(top[0], top[1])
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(10)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.55, 0.55, 0.6)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.arc(top[0], top[1] + 0.12 * sc, 0.12 * sc, -0.3 if not opened else 0.6, math.pi + 0.3)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.07 * sc)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.95, 0.75, 0.2)
        ctx.set_line_width(0.04 * sc)
        ctx.stroke()
        ctx.restore()
        ctx.save()
        ctx.translate(top[0], top[1] + 0.2 * sc)
        ctx.rotate(sw)
        ctx.translate(-top[0], -top[1] - 0.2 * sc)
        off = 0.0 if not opened else (top[1] + 0.2 * sc) - (py - (1.6 + 1.5) * sc)
        bx, by = px, py                                      # pallet top-center on screen
        sling_top = (top[0], top[1] + 0.2 * sc + (0 if not opened else (by - (1.5 + 1.6) * sc) - (top[1] + 0.2 * sc)))
        apex = by - (3.0 if not opened else 1.45) * sc       # after the hook opens the slings drop slack
        for sx in (-0.9, 0.9):                               # slings from the pallet corners to the ring
            ctx.move_to(bx + sx * sc, by)
            ctx.line_to(sling_top[0], apex)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(9)
        ctx.stroke_preserve()
        ctx.set_source_rgb(0.85, 0.35, 0.2)
        ctx.set_line_width(5)
        ctx.stroke()
        if not opened:
            ctx.move_to(sling_top[0], by - 3.0 * sc)
            ctx.line_to(top[0], top[1] + 0.2 * sc)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(9)
            ctx.stroke()
        # pallet
        rounded_rect(ctx, bx - 1.0 * sc, by, 2.0 * sc, 0.15 * sc, 0.03 * sc)
        ctx.set_source(lin(0, by, 0, by + 0.15 * sc, ((0, hex_rgb("#C89A62")), (1, hex_rgb("#6A4A2A")))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
        # bell
        bw, bh = 1.3 * sc, 1.35 * sc
        ctx.move_to(bx - bw / 2, by)
        ctx.curve_to(bx - bw * 0.46, by - bh * 0.30, bx - bw * 0.30, by - bh * 0.45, bx - bw * 0.30, by - bh * 0.75)
        ctx.curve_to(bx - bw * 0.30, by - bh * 0.98, bx + bw * 0.30, by - bh * 0.98, bx + bw * 0.30, by - bh * 0.75)
        ctx.curve_to(bx + bw * 0.30, by - bh * 0.45, bx + bw * 0.46, by - bh * 0.30, bx + bw / 2, by)
        ctx.close_path()
        ctx.set_source(lin(bx - bw / 2, 0, bx + bw / 2, 0, ((0, BRONZE[2]), (0.28, BRONZE[0]), (0.45, (1, 0.93, 0.7)),
                                                           (0.7, BRONZE[1]), (1, BRONZE[2]))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(6)
        ctx.stroke()
        for f in (0.18, 0.62):                               # rings cast into the bronze
            y = by - bh * f
            wf = 0.47 if f < 0.3 else 0.31
            ctx.move_to(bx - bw * wf, y)
            ctx.line_to(bx + bw * wf, y)
            ctx.set_source_rgba(0.35, 0.2, 0.05, 0.6)
            ctx.set_line_width(5)
            ctx.stroke()
        rounded_rect(ctx, bx - bw / 2 - 6, by - 14, bw + 12, 16, 6)   # lip
        ctx.set_source(lin(bx - bw / 2, 0, bx + bw / 2, 0, ((0, BRONZE[2]), (0.4, BRONZE[0]), (1, BRONZE[2]))))
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.arc(bx, by - bh * 1.0, 0.12 * sc, math.pi, TAU)           # crown loop
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.09 * sc)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*BRONZE[1])
        ctx.set_line_width(0.05 * sc)
        ctx.stroke()
        ctx.restore()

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
        if 0 < e and t < T_DROP:
            pop += (0.05 + 0.07 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, TEAL, ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(190, 1060)
        ctx.scale(pop, pop)
        rounded_rect(ctx, -150, -140, 300, 220, 40)
        ctx.set_source_rgba(0.04, 0.06, 0.14, 0.5 * ta)
        ctx.fill()
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 260, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        sz = min(130.0, 250.0 / max(1e-6, font.width(f"{n:,}", 1.0)))
        font.draw(ctx, f"{n:,}", 0, 0, sz, col, anchor="c", alpha=ta, stroke=INK, stroke_w=14, shadow=7)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 58, 46, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, gain=0.5)
        env = np.ones(n + tail)
        for tv in LURCHES:
            if 11.0 < tv:
                i0, i1, i2 = int((tv - 0.18) * sr), int((tv - 0.13) * sr), int(tv * sr)
                env[i0:i1] = np.minimum(env[i0:i1], np.linspace(1.0, 0.3, i1 - i0))
                env[i1:i2] = np.minimum(env[i1:i2], 0.2)
        bed *= env[:, None]
        for i, te in enumerate(self.ev_t[1:-1], start=1):            # soft pillow flumps
            k = self.progress(te)
            au.place(fx, au.tick(1500 + 900 * k), te, 0.05 + 0.12 * k, 0.3)   # counter tick, sharper as it climbs
            fl = au.noise(rng, 0.12, 200, 1200) * np.exp(-np.arange(int(0.12 * sr)) / sr / 0.03)
            au.place(fx, fl, te, 0.18 + 0.1 * k, rng.uniform(-0.4, 0.4))
            au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(5 * k)), 0.2), te,
                     0.06 + 0.05 * k, 0.2)
        for i, t0 in enumerate(LURCHES):                              # gust: the clapper rings the bell, rope creaks
            k = (i + 1) / len(LURCHES)
            au.place(fx, au.bell(au.hz(self.ROOT + 19), 1.6), t0 + 0.08, 0.16 + 0.22 * k, -0.1)
            au.place(fx, au.bell(au.hz(self.ROOT + 31), 1.0), t0 + 0.08, 0.05 + 0.06 * k, 0.1)
            au.place(fx, au.glide(170 + 40 * rng.random(), 120, 0.4, decay=0.22, harm=0.95), t0, 0.08 + 0.12 * k)
            sw = au.swept_noise(rng, 0.6, 300, 1500) * np.exp(-np.arange(int(0.6 * sr)) / sr / 0.25)
            au.place(fx, sw, t0 - 0.1, 0.06 + 0.05 * k, 0.4)
            if t0 > 14.0:                                             # clapper knock, a crisp hit on each late gust
                au.place(fx, au.clap(rng, 0.1), t0 + 0.07, 0.2 + 0.2 * k, -0.1)
        au.place(fx, au.tick(700, 0.08), T_DROP, 0.4)                 # hook opens
        au.place(fx, au.clap(rng, 0.08), T_DROP, 0.3)
        land = T_DROP + T_FALL
        au.place(fx, au.boom(rng, 1.0, 85.0, 40.0), land, 0.55)       # big soft whump, then the bell rings
        fl = au.noise(rng, 0.6, 150, 900) * np.exp(-np.arange(int(0.6 * sr)) / sr / 0.2)
        au.place(fx, fl, land, 0.4)
        au.place(fx, au.bell(au.hz(self.ROOT + 19), 2.0), land + 0.02, 0.35)
        T = T_REVEAL
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.18, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = au.reverb(fx, rng, decay=1.1, wet=0.14) + bed
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Pillows to Catch a Falling Church Bell?"
        assert len(title) <= 60
        desc = (
            "Would a single bed of pillows save this falling church bell, or does it need a whole store? Guess the "
            "count \U0001F447\n"
            "The bronze bell and its pallet weigh 1,050 kg (2,300 lb) and hang 4 m (13 ft) up. The pillows are "
            "stacked 8 to a layer under it. In this model each 15 cm pillow squashes down to 3 cm and pushes back "
            "with about 6 kPa on average (soft at first, stiff at the end), so one pillow soaks up only about 270 J. "
            "The bell has to stop before the pillows bottom out.\n"
            "Made by Predixel: honestly, the clang when the gusts swing it is my favorite part. No camera was "
            "involved, every pillow, brick and bell note comes out of a Python script.\n"
            "New How Many? every day.\n"
            "#simulation #satisfying #physics")
        pinned = "Would 100 pillows be enough? \U0001F514"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt.replace("1,050", "")
        return dict(
            title=title, description=desc,
            tags=["church bell", "pillows", "how many pillows", "falling bell", "energy", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon bell, pillows and a town "
                                              "square, nothing realistic that could be mistaken for real people, "
                                              "places or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "bronze bell 1,000 kg plus a 50 kg pallet 2.0 m by 1.5 m, pallet bottom 4.0 m above the ground",
                "bed pillow 50 x 75 cm, 15 cm thick, crushes to 3 cm",
                "model simplification: a crushing pillow pushes back with an average 6 kPa over its whole stroke "
                "(soft at first, stiff as it bottoms out), so one pillow absorbs 6,000 x 0.375 x 0.12 = 270 J",
                "8 pillows per layer under the pallet, stack force while crushing 18 kN against a 10.3 kN weight",
                f"with n layers: fall 4.0 - 0.15 n, stroke needed m g fall / (F - m g), caught if it fits in 0.12 n, "
                f"first n that works: {LAYERS} layers = {ANSWER} pillows "
                f"(stroke {S_STOP:.2f} m of {0.12 * LAYERS:.2f} m, one layer less needs "
                f"{stroke_needed(LAYERS - 1):.2f} m of {0.12 * (LAYERS - 1):.2f} m)",
                "no rebound, no air drag on a 4 m fall, the stack stays upright",
            ],
        )
