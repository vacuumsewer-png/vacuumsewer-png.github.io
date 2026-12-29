"""DOG TUG (SCALE family, grip against grip): how many chihuahuas beat one elephant at tug of war?

Head-on view at human eye height on a fairground lawn. The elephant faces us and holds the rope in its trunk, the dogs
run toward us in harness. Each new pack surges, the elephant is tugged forward, ears out, then it hauls back and the
whole pack skids toward it on the grass. It is dragged over the chalk line only when the pack out-grips it (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * a tug of war is lost by whoever's feet slip first, so the most anybody can pull is grip x (weight on the feet);
  * same grip for paws and elephant feet on dry grass: mu = 0.6. Elephant 6,000 kg, chihuahua 2.7 kg (6 lb);
  * the rope runs from the trunk at 1.5 m down to the lead dog's harness at 0.2 m, 6 m away: slope 1.3 / 6 = 0.2167;
  * a sloped rope presses the elephant into the ground (more grip) and lifts the dogs (less grip). With horizontal
    pull P:  elephant slips at P = mu (M g + P s), dogs slip at P = mu (N m g - P s)
    -> N = M / m x (1 + mu s) / (1 - mu s) = 2,222.2 x 1.13 / 0.87 = 2,886.3 -> ANSWER = 2,887.
Same perspective for everything on the lawn: horizon at eye height 1.77 m, size on screen = metres x (y - horizon) /
1.77. The dogs on screen are thinned (1:1 up to 14, then log-scaled), the counter shows every dog. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

M_ELE, M_DOG, MU = 6000.0, 2.7, 0.6
SLOPE = (1.5 - 0.2) / 6.0
EXACT = M_ELE / M_DOG * (1 + MU * SLOPE) / (1 - MU * SLOPE)
ANSWER = int(math.ceil(EXACT))
EXTRA_PCT = 100.0 * ((1 + MU * SLOPE) / (1 - MU * SLOPE) - 1)
assert ANSWER == 2887 and round(EXTRA_PCT) == 30

T_REVEAL = 23.0
T_TOTAL = 24.2

HX = 540.0
HOR = 820.0                       # horizon (eye height) on screen
EYE = 1.77
FEET0 = 1130.0                    # elephant's feet at rest
LINE_Y = 1182.0                   # chalk line
KNOT_Y = 1285.0                   # where the rope splits into tug lines
ONE_TO_ONE = 14
M_SLOTS = 84
LURCHES = (-0.04, 1.9, 3.9, 5.4, 6.9, 8.4, 9.8, 11.1, 12.3, 13.4, 14.4, 15.4, 16.3, 17.2, 18.0, 18.8, 19.5, 20.2, 20.9,
           21.6, 22.2)
PINK = hex_rgb("#FF9AB8")
COATS = ((hex_rgb("#D99A55"), hex_rgb("#F6DDB8")), (hex_rgb("#2E2A2C"), hex_rgb("#C98A4A")),
         (hex_rgb("#F0E2C8"), hex_rgb("#FFFFFF")), (hex_rgb("#7A4A2C"), hex_rgb("#E0B080")))
HARNESS = (hex_rgb("#E8363A"), hex_rgb("#2C7BE5"), hex_rgb("#FFC23D"), hex_rgb("#19B48A"))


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


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def px(y):
    """Pixels per metre for something standing on the lawn at screen y."""
    return (y - HOR) / EYE


def tug_shape(u):
    """+1: the pack surges and the elephant is tugged forward. -1: it hauls back and the pack skids toward it."""
    if u <= 0 or u >= 1.45:
        return 0.0
    if u < 0.22:
        return ease_out(u / 0.22, 2)
    if u < 0.48:
        return 1.0 - 0.10 * math.sin((u - 0.22) * 50.0) ** 2
    if u < 0.78:
        return 1.0 - 2.0 * ease_in((u - 0.48) / 0.30, 2)
    return -1.0 * (1.0 - ease_out((u - 0.78) / 0.67, 2))


class Scene(ScaleScene):
    QUESTION = ("HOW MANY CHIHUAHUAS BEAT AN ELEPHANT?",)
    UNIT = ("CHIHUAHUA", "CHIHUAHUAS")
    WHY = ("SLOPED ROPE: 30% MORE DOGS THAN BY WEIGHT",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 45
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        rng = np.random.default_rng(21)
        slots = [dict(x=540.0, y=1430.0, ph=0.0, coat=0, har=0), dict(x=405.0, y=1452.0, ph=2.0, coat=1, har=2),
                 dict(x=680.0, y=1460.0, ph=4.0, coat=2, har=1)]
        cand = []
        for _ in range(26000):
            y = rng.uniform(1335, 1860)
            x = rng.uniform(70, 985)
            spread = 110 + 0.95 * (y - 1335)
            cand.append((abs(x - 540) / (spread + 260) + abs(y - 1440) / 420 + 0.35 * rng.random(), x, y))
        cand.sort()
        for _, x, y in cand:
            r = 0.30 * px(y)
            if all(((x - o["x"]) / 0.80) ** 2 + ((y - o["y"]) / 0.46) ** 2 > (0.5 * (r + 0.30 * px(o["y"]))) ** 2 * 1.35
                   for o in slots):
                slots.append(dict(x=x, y=y, ph=TAU * rng.random(), coat=int(rng.integers(0, 4)),
                                  har=int(rng.integers(0, 4))))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.03 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.order = sorted(range(self.m), key=lambda i: slots[i]["y"])
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            elephant_kg=M_ELE, chihuahua_kg=M_DOG, grip=MU, rope_slope=round(SLOPE, 4), exact_dogs=round(EXACT, 2),
            weight_only_dogs=round(M_ELE / M_DOG, 1), extra_for_slope_pct=round(EXTRA_PCT, 1),
            pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1), dogs_drawn_max=self.m, tugs_s=list(LURCHES),
            note="answer = ceil(M/m x (1 + mu s)/(1 - mu s)); dogs thinned on screen, counter exact")

    # ------------------------------------------------------------ motion
    def tug(self, t):
        """(signed tug -1..1, strength 0..1)"""
        if t >= self.T_REV:
            return 0.0, 1.0
        v, w = 0.0, 0.6
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                w = 0.6 + 0.4 * i / (len(LURCHES) - 1)
                u = (t - t0) * max(1.0, 1.45 / max(0.5, nxt - t0))      # tugs speed up as they get closer together
                v = tug_shape(u)
        return v, w

    def pose(self, t):
        d = t - self.T_REV
        v, w = self.tug(t)
        if d < 0:
            feet = FEET0 + w * (30.0 * max(0.0, v) - 16.0 * max(0.0, -v))
            pack = w * (30.0 * max(0.0, v) - 78.0 * max(0.0, -v))
            return feet, pack, v, w
        e = ease_out(clamp(d / 0.6), 2)
        return FEET0 + 84.0 * e, 110.0 * e, 1.0 - 0.4 * e, 1.0

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        feet, pack, v, w = self.pose(t)
        zoom = 1.0 + 0.11 * (1.0 - ease_out(clamp(t / 5.0), 2)) + 0.05 * k ** 2 + 0.05 * (1 - ease_out(clamp(t / 0.6), 2))
        shake = 1.5 * k * k + 5.0 * abs(v) * k + (11.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(HX + shake * math.sin(t * 53.0), 1180.0 + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-HX, -1180.0)
        self.draw_sky(ctx, t, k)
        self.draw_lawn(ctx, t, k)
        self.draw_elephant(ctx, t, feet, v, w, d)
        self.draw_dust(ctx, t, feet, pack, d)
        self.draw_pack(ctx, t, k, feet, pack, v, w, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HX, 900, 900, (1.0, 0.95, 0.8), 0.35 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, HOR, ((0, mix(hex_rgb("#4C7BE0"), hex_rgb("#4A2A78"), k)),
                                          (0.65, mix(hex_rgb("#9CCBFF"), hex_rgb("#E8608A"), k)),
                                          (1, mix(hex_rgb("#E6F5FF"), hex_rgb("#FFC07A"), k)))))
        ctx.rectangle(-200, -200, W + 400, HOR + 210)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 200, 560 + 200 * k, 480, mix((1, 0.95, 0.8), (1, 0.55, 0.3), k), 0.28 + 0.2 * k)
        ctx.restore()
        # far tree line and two striped fair tents
        for i in range(26):
            x = -120 + i * 54
            r = 34 + 16 * ((i * 0.618) % 1.0)
            ell(ctx, x, HOR - 6, r, r * 0.9)
        ctx.set_source_rgb(*mix(hex_rgb("#3F8A58"), hex_rgb("#3A3560"), k))
        ctx.fill()
        for x0, s, c in ((120, 1.0, hex_rgb("#E8443A")), (955, 0.85, hex_rgb("#2C7BE5"))):
            ww, hh = 105 * s, 92 * s
            for j in range(6):
                xa, xb = x0 - ww + j * ww / 3, x0 - ww + (j + 1) * ww / 3
                ctx.move_to(x0, HOR - hh * 1.75)
                ctx.line_to(xa, HOR - hh * 0.8)
                ctx.line_to(xa, HOR + 8)
                ctx.line_to(xb, HOR + 8)
                ctx.line_to(xb, HOR - hh * 0.8)
                ctx.close_path()
                ctx.set_source_rgb(*mix(c if j % 2 == 0 else (1, 0.97, 0.92), (0.25, 0.12, 0.3), 0.35 * k))
                ctx.fill()
            ctx.move_to(x0, HOR - hh * 1.75)
            ctx.line_to(x0, HOR - hh * 2.15)
            ink(ctx, 4)
            wv = 8 * math.sin(t * 6 + x0)
            ctx.move_to(x0, HOR - hh * 2.15)
            ctx.line_to(x0 + 34, HOR - hh * 2.05 + wv)
            ctx.line_to(x0, HOR - hh * 1.92)
            ctx.set_source_rgb(*GOLD)
            ctx.fill()

    def draw_lawn(self, ctx, t, k):
        ctx.set_source(lin(0, HOR, 0, H, ((0, mix(hex_rgb("#86C95A"), hex_rgb("#8A8A4A"), 0.8 * k)),
                                          (1, mix(hex_rgb("#2F7A35"), hex_rgb("#2E4A2C"), 0.8 * k)))))
        ctx.rectangle(-200, HOR, W + 400, H - HOR + 250)
        ctx.fill()
        for j in range(-9, 9, 2):                              # mowing stripes meeting at the vanishing point
            ctx.move_to(HX, HOR)
            ctx.line_to(HX + j * 260, H + 250)
            ctx.line_to(HX + (j + 1) * 260, H + 250)
            ctx.close_path()
        ctx.set_source_rgba(1, 1, 0.7, 0.10)
        ctx.fill()
        ctx.move_to(-200, LINE_Y - 8)                          # the chalk line it must not cross
        ctx.line_to(W + 200, LINE_Y - 8)
        ctx.line_to(W + 200, LINE_Y + 8)
        ctx.line_to(-200, LINE_Y + 8)
        ctx.close_path()
        ctx.set_source_rgba(1, 1, 1, 0.92)
        ctx.fill()

    def draw_elephant(self, ctx, t, feet, v, w, d):
        """Front view, metres with y down from the feet. Feet planted, body and head swing with the tug."""
        s = px(feet)
        fwd = max(0.0, v) * w
        back = max(0.0, -v) * w
        won = d > 0
        sway = 0.05 * math.sin(t * 2.6) + (0.05 * math.sin(t * 17) if won else 0.03 * math.sin(t * 31) * (fwd + back))
        hy = -2.28 + 0.34 * fwd - 0.20 * back                   # head dips when tugged, rears when it hauls
        hs = 1.0 + 0.16 * fwd - 0.05 * back                     # and comes toward us
        hx = sway
        lw = max(3.0, 0.035 * s)
        skin_hi, skin, skin_lo = hex_rgb("#B9BFD0"), hex_rgb("#8890A8"), hex_rgb("#555C76")
        ctx.save()
        ctx.translate(HX, feet)
        ell(ctx, 0, 0, 1.55 * s, 0.22 * s)                       # shadow
        ctx.set_source_rgba(0, 0, 0, 0.32)
        ctx.fill()
        ctx.scale(s, s)
        lw /= s

        def leg(x, yt, ww, lift, shade):
            ctx.move_to(x - ww * 0.5, yt)
            ctx.line_to(x - ww * 0.56, -lift)
            ctx.curve_to(x - ww * 0.5, 0.07 - lift, x + ww * 0.5, 0.07 - lift, x + ww * 0.56, -lift)
            ctx.line_to(x + ww * 0.5, yt)
            ctx.close_path()
            ctx.set_source(lin(x - ww / 2, 0, x + ww / 2, 0, ((0, mix(skin_lo, (0, 0, 0), shade)),
                                                              (0.4, mix(skin_hi, (0, 0, 0), shade)),
                                                              (1, mix(skin_lo, (0, 0, 0), shade)))))
            ctx.fill_preserve()
            ink(ctx, lw)
            for q in (-0.28, 0.0, 0.28):                         # toenails
                ell(ctx, x + q * ww, -0.02 - lift, 0.065, 0.05)
            ctx.set_source_rgb(0.93, 0.9, 0.82)
            ctx.fill()

        step = 0.10 * max(0.0, math.sin(t * 13.0)) * (fwd + back) if not won else 0.0
        step2 = 0.10 * max(0.0, -math.sin(t * 13.0)) * (fwd + back) if not won else 0.0
        leg(-0.92, -1.2, 0.46, 0.06, 0.35)                        # hind legs
        leg(0.92, -1.2, 0.46, 0.06, 0.35)
        bx = 0.6 * sway
        ell(ctx, bx, -1.72 - 0.08 * back, 1.24, 1.06)
        ctx.set_source(rad(bx, -1.8, 1.4, ((0, skin_hi), (0.6, skin), (1, skin_lo)), -0.3, -0.5))
        ctx.fill_preserve()
        ink(ctx, lw)
        leg(-0.52, -1.35, 0.56, step, 0.0)
        leg(0.52, -1.35, 0.56, step2, 0.0)

        ctx.save()
        ctx.translate(hx, hy)
        ctx.scale(hs, hs)
        flap = 0.10 * math.sin(t * 5.0) + 0.55 * fwd + 0.15 * back
        for sg in (-1, 1):                                        # ears: fold out wide when it is tugged
            ctx.save()
            ctx.scale(sg, 1)
            ctx.translate(0.42, -0.12)
            ctx.scale(0.80 + 0.34 * clamp(flap + 0.25, 0.0, 1.0), 1.0)
            ctx.rotate(-0.10 - 0.22 * flap)
            for inner in (False, True):
                q = 0.74 if inner else 1.0
                ctx.move_to(0, -0.42 * q)
                ctx.curve_to(0.45 * q, -0.82 * q, 1.15 * q, -0.62 * q, 1.10 * q, 0.02)
                ctx.curve_to(1.05 * q, 0.48 * q, 0.62 * q, 0.95 * q, 0.40 * q, 0.80 * q)
                ctx.curve_to(0.22 * q, 0.68 * q, 0.10 * q, 0.45 * q, 0, 0.35 * q)
                ctx.close_path()
                if inner:
                    ctx.set_source(lin(0, 0, 1.0, 0, ((0, mix(PINK, skin_lo, 0.65)), (1, mix(PINK, skin_hi, 0.45)))))
                    ctx.fill()
                else:
                    ctx.set_source(lin(0, 0, 1.1, 0, ((0, skin_lo), (0.5, skin), (1, skin_hi))))
                    ctx.fill_preserve()
                    ink(ctx, lw)
            ctx.restore()
        ell(ctx, 0, -0.05, 0.62, 0.68)                             # head
        ctx.set_source(rad(0, -0.05, 0.85, ((0, skin_hi), (0.65, skin), (1, skin_lo)), -0.15, -0.35))
        ctx.fill_preserve()
        ink(ctx, lw)
        for sg in (-1, 1):                                        # tusks
            ctx.move_to(sg * 0.26, 0.40)
            ctx.curve_to(sg * 0.34, 0.75, sg * 0.46, 0.95, sg * 0.62, 0.98)
            ctx.curve_to(sg * 0.50, 1.04, sg * 0.24, 0.90, sg * 0.14, 0.48)
            ctx.close_path()
            ctx.set_source_rgb(1.0, 0.97, 0.88)
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
        wide = 1.0 + 0.45 * fwd + (0.5 if won else 0.0)
        blink = 0.12 if (t % 3.1) > 2.98 and not won else 1.0
        for sg in (-1, 1):                                        # eyes and brows
            ell(ctx, sg * 0.36, -0.02, 0.10 * wide, 0.115 * wide * blink)
            ctx.set_source_rgb(1, 1, 1)
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
            ell(ctx, sg * 0.35, 0.02, 0.052, 0.06 * blink)
            ctx.set_source_rgb(*INK)
            ctx.fill()
            br = 0.10 * fwd + (0.14 if won else 0.0) - 0.06 * back
            ctx.move_to(sg * 0.50, -0.20 - 0.5 * br + 0.02)
            ctx.line_to(sg * 0.22, -0.17 - 2.0 * br + (0.06 * back))
            ink(ctx, lw * 1.6)
        ctx.restore()

        # trunk: from the head down to the rope grip at 1.5 m (perspective keeps the grip a little lower on screen)
        gx, gy = 0.0, -1.18 + 0.20 * fwd - 0.12 * back
        tx, ty = hx, hy + 0.16 * hs
        n = 15
        ptsl, ptsr = [], []
        for j in range(n + 1):
            u = j / n
            x = lerp(tx, gx, u) + 0.10 * (1 - fwd) * math.sin(u * math.pi * 2 + t * 2.0) * (1 - 0.5 * back)
            y = lerp(ty, gy, u)
            ww = lerp(0.24 * hs, 0.11, u ** 0.8)
            ptsl.append((x - ww, y))
            ptsr.append((x + ww, y))
        ctx.move_to(*ptsl[0])
        for p in ptsl[1:]:
            ctx.line_to(*p)
        ctx.curve_to(ptsl[-1][0], gy + 0.16, ptsr[-1][0], gy + 0.16, *ptsr[-1])
        for p in reversed(ptsr[:-1]):
            ctx.line_to(*p)
        ctx.set_source(lin(tx - 0.25, 0, tx + 0.25, 0, ((0, skin_lo), (0.4, skin_hi), (1, skin_lo))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for j in range(2, n, 2):                                  # trunk rings
            (xa, y), (xb, _) = ptsl[j], ptsr[j]
            ctx.move_to(xa + 0.03, y)
            ctx.curve_to(xa + 0.08, y + 0.05, xb - 0.08, y + 0.05, xb - 0.03, y)
        ctx.set_source_rgba(*INK, 0.35)
        ctx.set_line_width(lw * 0.7)
        ctx.stroke()
        ctx.restore()
        self.grip = (HX + gx * s, feet + (gy + 0.04) * s)

    def draw_dust(self, ctx, t, feet, pack, d):
        """Turf dust at the elephant's feet on every tug, under the pack on every skid, a big cloud at the end."""
        for i, t0 in enumerate(LURCHES):
            kk = (i + 1) / len(LURCHES)
            for dt, y, spread, n in ((0.05, FEET0 + 6, 250, 6), (0.62, 1420.0, 360, 9)):
                u = (t - t0 - dt) / 0.55
                if 0 <= u < 1 and t < self.T_REV:
                    for j in range(n):
                        h = ((i * 7 + j) * 0.618034) % 1.0
                        sx = HX + (2 * (j + 0.5) / n - 1) * spread * (1 + 0.3 * u)
                        ell(ctx, sx, y - 40 * u * (0.5 + h), (26 + 60 * u) * (0.7 + h), (16 + 34 * u) * (0.7 + h))
                        ctx.set_source_rgba(0.93, 0.86, 0.66, 0.5 * (1 - u) * (0.5 + 0.5 * kk))
                        ctx.fill()
        if d > 0:
            for j in range(16):
                h = (j * 0.618034) % 1.0
                u = clamp(d / (0.7 + 0.4 * h))
                ell(ctx, HX + (2 * h - 1) * (260 + 240 * u), feet + 6 - 60 * u * h, 50 + 90 * u, 26 + 50 * u)
                ctx.set_source_rgba(0.95, 0.88, 0.68, 0.55 * (1 - u))
                ctx.fill()

    def draw_dog(self, ctx, x, y, s, sl, t, v, d):
        """Chihuahua seen from the front, metres with y down from the paws (big ears, big eyes, trotting)."""
        coat, light = COATS[sl["coat"]]
        ph = sl["ph"]
        run = math.sin(t * 15.0 + ph)
        strain = max(0.0, v)
        skid = max(0.0, -v)
        hop = 0.02 * abs(run) * (1 - skid)
        lw = max(2.0, 0.018 * s) / s
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(s, s)
        ell(ctx, 0, 0.005, 0.15, 0.032)
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.fill()
        ctx.rotate(0.10 * math.sin(t * 9.0 + ph) * (0.4 + skid))
        for sg in (-1, 1):                                        # legs
            lift = 0.035 * max(0.0, sg * run) * (1 - skid)
            ctx.move_to(sg * 0.05, -0.12 - hop)
            ctx.line_to(sg * (0.062 + 0.05 * skid), -0.01 - lift)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.052 + lw)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*coat)
            ctx.set_line_width(0.044)
            ctx.stroke()
        ell(ctx, 0, -0.155 - hop, 0.092, 0.095)                    # chest
        ctx.set_source_rgb(*coat)
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, 0, -0.135 - hop, 0.05, 0.06)
        ctx.set_source_rgb(*light)
        ctx.fill()
        ctx.move_to(-0.085, -0.19 - hop)                           # harness
        ctx.curve_to(-0.04, -0.11 - hop, 0.04, -0.11 - hop, 0.085, -0.19 - hop)
        ctx.set_source_rgb(*HARNESS[sl["har"]])
        ctx.set_line_width(0.030)
        ctx.stroke()
        hy = -0.285 - hop + 0.02 * strain
        for sg in (-1, 1):                                        # ears, pinned back by a skid
            ctx.save()
            ctx.translate(sg * 0.065, hy - 0.035)
            ctx.rotate(sg * (0.50 + 0.35 * skid + 0.06 * run))
            ctx.move_to(-0.052, 0.02)
            ctx.curve_to(-0.06, -0.07, -0.02, -0.15, 0.0, -0.165)
            ctx.curve_to(0.02, -0.15, 0.06, -0.07, 0.052, 0.02)
            ctx.close_path()
            ctx.set_source_rgb(*coat)
            ctx.fill_preserve()
            ink(ctx, lw)
            ctx.move_to(-0.027, 0.0)
            ctx.curve_to(-0.03, -0.06, -0.01, -0.10, 0.0, -0.12)
            ctx.curve_to(0.01, -0.10, 0.03, -0.06, 0.027, 0.0)
            ctx.close_path()
            ctx.set_source_rgb(*mix(PINK, coat, 0.25))
            ctx.fill()
            ctx.restore()
        ell(ctx, 0, hy, 0.105, 0.092)                              # head
        ctx.set_source_rgb(*coat)
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, 0, hy + 0.042, 0.050, 0.038)
        ctx.set_source_rgb(*light)
        ctx.fill()
        for sg in (-1, 1):
            ell(ctx, sg * 0.052, hy - 0.004, 0.031, 0.033)
            ctx.set_source_rgb(*((1, 1, 1) if sl["coat"] == 1 else INK))
            ctx.fill()
            if sl["coat"] == 1:
                ell(ctx, sg * 0.050, hy - 0.002, 0.024, 0.027)
                ctx.set_source_rgb(*INK)
                ctx.fill()
            ell(ctx, sg * 0.052 + 0.009, hy - 0.014, 0.010, 0.010)
            ctx.set_source_rgb(1, 1, 1)
            ctx.fill()
        ell(ctx, 0, hy + 0.028, 0.016, 0.012)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        if strain > 0.2 or d > 0:                                  # tongue out while pulling
            ell(ctx, 0.006, hy + 0.072, 0.016, 0.026)
            ctx.set_source_rgb(0.95, 0.35, 0.45)
            ctx.fill()
        ctx.restore()

    def draw_pack(self, ctx, t, k, feet, pack, v, w, d):
        gx, gy = self.grip
        ky = KNOT_Y + pack
        taut = 1.0 if (v > 0.05 or d > 0) else 0.35 + 0.65 * min(1.0, abs(v))
        pts = []
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            y = sl["y"] + pack * (sl["y"] - HOR) / 600.0
            x = HX + (sl["x"] - HX) * (1 + 0.10 * (pack / 110.0))
            pop = ease_out_back(clamp(age / 0.25)) if age < 0.25 and sl["ta"] > 0 else 1.0
            pts.append((sl, x, y, px(sl["y"]) * 1.12 * pop))
        ctx.set_line_width(4)                                       # tug lines from the knot to each harness
        for sl, x, y, s in pts:
            hy = y - 0.17 * s
            sag = 26 * (1 - taut)
            ctx.move_to(HX, ky)
            ctx.curve_to(lerp(HX, x, 0.4), lerp(ky, hy, 0.4) + sag, lerp(HX, x, 0.75), lerp(ky, hy, 0.75) + sag, x, hy)
        ctx.set_source_rgba(0.98, 0.92, 0.72, 0.8)
        ctx.stroke()
        sag = 34 * (1 - taut)
        vib = 5 * math.sin(t * 70) * max(0.0, v) * k
        for col, ww in ((INK, 24), (hex_rgb("#E6C27A"), 16)):       # main rope, trunk to knot
            ctx.move_to(gx, gy)
            ctx.curve_to(gx + vib, lerp(gy, ky, 0.35) + sag, gx - vib, lerp(gy, ky, 0.7) + sag, HX, ky)
            ctx.set_source_rgb(*col)
            ctx.set_line_width(ww)
            ctx.stroke()
        for j in range(1, 9):                                       # rope twist
            y = lerp(gy, ky, j / 9)
            ctx.move_to(HX - 6, y - 5)
            ctx.line_to(HX + 6, y + 5)
        ctx.set_source_rgba(0.45, 0.28, 0.10, 0.7)
        ctx.set_line_width(3)
        ctx.stroke()
        fy = lerp(gy, ky, 0.62)                                      # red marker ribbon
        wv = 9 * math.sin(t * 11)
        for sg in (-1, 1):
            ctx.move_to(HX, fy)
            ctx.line_to(HX + sg * 62, fy + 22 + sg * wv)
            ctx.line_to(HX + sg * 46, fy + 50 + sg * wv)
            ctx.close_path()
            ctx.set_source_rgb(0.93, 0.18, 0.2)
            ctx.fill_preserve()
            ink(ctx, 4)
        ell(ctx, HX, ky, 17, 15)
        ctx.set_source_rgb(*hex_rgb("#C99A4E"))
        ctx.fill_preserve()
        ink(ctx, 4)
        for sl, x, y, s in pts:
            self.draw_dog(ctx, x, y, s, sl, t, v * w, d)

    # ------------------------------------------------------------ text
    QY = 262.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 820.0, 80.0)
            font.draw(ctx, self.QUESTION[0], HX - 20, self.QY, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=13,
                      shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 800.0, 74.0)
            ctx.save()
            ctx.translate(HX - 20, self.QY)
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
        col = mix(CREAM, hex_rgb("#FFC23D"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX - 20, 415)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 280, (1.0, 0.8, 0.35), ta * 0.45)
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 0, 130, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 58, 44, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=9, tracking=2.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    @staticmethod
    def yip(rng, k):
        f = 620.0 * 2 ** (0.5 * rng.random() + 0.35 * k)
        return au.glide(f * 0.8, f * 1.35, 0.09, decay=0.04, harm=0.9)

    @staticmethod
    def trumpet(rng, dur, f0, f1):
        a = au.glide(f0, f1, dur, decay=dur * 0.7, harm=0.95)
        b = au.glide(f0 * 1.5, f1 * 1.5, dur, decay=dur * 0.6, harm=0.8)
        n = min(len(a), len(b))
        x = a[:n] + 0.5 * b[:n]
        return x * (1.0 + 0.45 * np.sin(TAU * 31.0 * np.arange(n) / au.SR))

    def audio(self):
        rng = np.random.default_rng(self.seed + 5)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=17, gain=0.5)
        for i, te in enumerate(self.ev_t[:-1]):                        # a yip and a pluck as each pack joins
            k = self.progress(te)
            for _ in range(1 + int(2.2 * k)):
                au.place(fx, self.yip(rng, k), te + 0.06 * rng.random(), 0.07 + 0.13 * k, rng.uniform(-0.6, 0.6))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.07 + 0.06 * k, 0.1)
        for i, t0 in enumerate(max(0.0, x) for x in LURCHES):          # rope creak, stamp, skid through the grass
            k = (i + 1) / len(LURCHES)
            au.place(fx, au.glide(300 + 60 * k, 430 + 120 * k, 0.28, decay=0.18, harm=0.95), t0, 0.08 + 0.12 * k, 0.0)
            au.place(fx, au.boom(rng, 0.4, 230.0, 110.0), t0 + 0.55, 0.16 + 0.24 * k, 0.0)
            sk = au.noise(rng, 0.32, 700, 3200) * np.exp(-np.arange(int(0.32 * sr)) / sr / 0.12)
            au.place(fx, sk, t0 + 0.58, 0.10 + 0.16 * k, 0.1)
            if i % 3 == 1:
                au.place(fx, self.trumpet(rng, 0.45, 330, 470 + 60 * k), t0 + 0.5, 0.07 + 0.07 * k, 0.0)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        au.place(fx, self.trumpet(rng, 0.8, 420, 640), T + 0.02, 0.18)
        for j in range(12):
            au.place(fx, self.yip(rng, 1.0), T + 0.1 + 0.06 * j, 0.10, rng.uniform(-0.7, 0.7))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.17, 0.2 * (j - 2))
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
        title = "How Many Chihuahuas Beat an Elephant at Tug of War? \U0001F418"
        assert len(title) <= 60
        desc = (
            "One rope, one elephant, a lawn full of chihuahuas: would 1,000 of them be enough? \U0001F447\n"
            "Tug of war is a grip contest: you lose when your feet slide, not when your arms give up. Here paws and "
            "elephant feet get the same grip on dry grass (0.6), the elephant weighs 6,000 kg (13,200 lb) and each "
            "chihuahua 2.7 kg (6 lb). The rope slopes from the trunk, 1.5 m up, to the lead harness, 0.2 m up and 6 m "
            "away. That slope presses the elephant into the lawn and lifts the dogs off it, so matching its weight is "
            "not enough. Ideal case: the whole pack pulls together. The elephant's small steps before the end are for show, it always "
            "takes them back. The lawn shows a sample of the pack, the "
            "counter has every dog.\n"
            "Made by Predixel: my money was on the elephant until I worked out the rope angle. I drew the fair "
            "and built the barking from plain math, with no footage, samples or stock media.\n"
            "New How Many? every day.\n"
            "#simulation #satisfying #physics")
        pinned = "Team Elephant \U0001F418 or Team Chihuahua \U0001F415?"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["chihuahua", "elephant", "tug of war", "how many chihuahuas", "friction", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of an elephant and small dogs, nothing "
                                              "realistic that could be mistaken for real animals or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "African bush elephant bull about 6,000 kg, chihuahua 2.7 kg (6 lb, top of the breed standard)",
                "same grip coefficient 0.6 for paws and elephant feet on dry grass (stated simplification)",
                "rope from 1.5 m (trunk) to 0.2 m (lead harness) over 6 m, slope 0.2167",
                f"dogs = 6,000 / 2.7 x (1 + 0.13) / (1 - 0.13) = {EXACT:,.1f}, rounded up",
                "before that the elephant is leaned and stepped forward by each surge and always takes it back",
            ],
        )
