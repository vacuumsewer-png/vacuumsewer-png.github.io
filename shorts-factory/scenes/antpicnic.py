"""ANT PICNIC (SCALE family): how many ants to carry off a picnic basket?

A wicker picnic basket stands on a red and white checkered blanket in summer grass, seen from a low camera. Black
worker ants march in from both sides in bigger and bigger waves and crowd around and under the basket. The counter
climbs, the basket trembles harder, and it lifts and walks away only when the ants' combined carrying capacity
passes the basket's weight (the reveal, in the last ~2.5 s).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * worker ant body mass 3 mg (typical worker ants weigh about 1 to 5 mg);
  * carry multiple 10x body mass, the conservative end of the 10 to 50x range usually measured for ants, so
    30 mg per ant;
  * basket: 10 lb (4.536 kg) wicker picnic basket packed with lunch;
  * ANSWER = ceil(4,535,923.7 mg / 30 mg) = ceil(151,197.46) = 151,198 ants.
Ideal case: every ant gets a grip, the load is shared evenly, nobody wanders off. The swarm on screen is thinned out
(1:1 up to 30, then log-scaled) while the counter shows every ant. The seed only changes cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp, \
    rounded_rect
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
ANT_MG = 3.0
CARRY_X = 10.0
LOAD_MG = ANT_MG * CARRY_X
LB_KG = 0.45359237
BASKET_LB = 10.0
BASKET_KG = BASKET_LB * LB_KG
EXACT = BASKET_KG * 1e6 / LOAD_MG
ANSWER = int(math.ceil(EXACT))
assert (ANSWER - 1) * LOAD_MG < BASKET_KG * 1e6 <= ANSWER * LOAD_MG

T_REVEAL = 22.9
T_TOTAL = 25.4

# ---------------------------------------------------------------------- camera (pinhole over the blanket, metres)
HY, VX, FOC, CH = 600.0, 470.0, 1400.0, 0.5
Z_BASKET = 1.4                  # front bottom edge of the basket
ANT_LEN = 0.048                 # drawn ant length, m (stylized, bigger than a real 8 mm ant)
M_SLOTS = 300
N_HAZE = 1100
ONE_TO_ONE = 30
WALK = 1.3


def proj(X, Z):
    return VX + FOC * X / Z, HY + FOC * CH / Z


BX, BY = proj(0.0, Z_BASKET)    # basket base centre on screen (470, 1100)


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c):
    if c <= ONE_TO_ONE:
        return int(c)
    return int(ONE_TO_ONE + (M_SLOTS - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def haze(c):
    if c <= ONE_TO_ONE:
        return 0
    return int(N_HAZE * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))


def foot_dist(X, Z):
    """Distance (m) from a ground point to the basket footprint (|X| <= 0.25, 1.4 <= Z <= 1.75)."""
    dx = max(0.0, abs(X) - 0.25)
    dz = max(0.0, Z_BASKET - Z, Z - 1.75)
    return math.hypot(dx, dz)


# ---------------------------------------------------------------------- drawing helpers
ANT_INK = (0.05, 0.035, 0.03)


def draw_ant(ctx, x, y, s, ang, ph, alpha=1.0):
    """Top-down black ant (foreshortened), head along +x after rotation. s = length in px."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(1.0, 0.62)
    ctx.rotate(ang)
    ctx.set_source_rgba(*ANT_INK, alpha)
    ctx.set_line_width(max(1.0, 0.05 * s))
    for side in (-1, 1):
        for j in range(3):
            bx = (-0.02 + 0.09 * j) * s
            sw = 0.11 * s * math.sin(ph + j * 2.1 + (math.pi if side > 0 else 0.0))
            ctx.move_to(bx, 0)
            ctx.line_to(bx + 0.5 * sw + (j - 1) * 0.06 * s, side * 0.26 * s)
            ctx.line_to(bx + sw + (j - 1) * 0.20 * s, side * 0.46 * s)
        ctx.move_to(0.38 * s, side * 0.03 * s)
        ctx.line_to(0.50 * s, side * 0.14 * s)
        ctx.line_to(0.64 * s, side * 0.20 * s)
    ctx.stroke()
    for cx, rx, ry in ((-0.30, 0.24, 0.17), (-0.06, 0.06, 0.045), (0.09, 0.14, 0.08), (0.33, 0.10, 0.09)):
        ctx.save()
        ctx.translate(cx * s, 0)
        ctx.scale(rx * s, ry * s)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
    ctx.fill()
    ctx.set_source_rgba(1, 1, 1, 0.38 * alpha)            # gloss
    for cx, cy, rr in ((-0.34, -0.07, 0.07), (0.31, -0.035, 0.035), (0.08, -0.03, 0.035)):
        ctx.arc(cx * s, cy * s, rr * s, 0, TAU)
        ctx.fill()
    ctx.restore()


def draw_ant_side(ctx, x, y, s, ph, face=-1.0):
    """Side view of an ant standing on the ground at (x, y), body up near the basket bottom."""
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(face, 1.0)
    ctx.set_source_rgb(*ANT_INK)
    ctx.set_line_width(max(1.2, 0.06 * s))
    for j in range(3):
        bx = (-0.04 + 0.10 * j) * s
        sw = 0.10 * s * math.sin(ph + 2.1 * j)
        ctx.move_to(bx, -0.36 * s)
        ctx.line_to(bx + 0.10 * s + sw * 0.5, -0.50 * s)
        ctx.line_to(bx + 0.16 * s + sw, 0)
    ctx.move_to(0.36 * s, -0.42 * s)
    ctx.line_to(0.52 * s, -0.62 * s)
    ctx.line_to(0.62 * s, -0.56 * s)
    ctx.stroke()
    for cx, cy, rx, ry in ((-0.28, -0.40, 0.22, 0.15), (0.09, -0.38, 0.14, 0.07), (0.33, -0.42, 0.09, 0.08)):
        ctx.save()
        ctx.translate(cx * s, cy * s)
        ctx.scale(rx * s, ry * s)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
    ctx.fill()
    ctx.restore()


WICKER = hex_rgb("#C8914A")
WICKER_L = hex_rgb("#EDC583")
WICKER_D = hex_rgb("#7E4E22")


def weave(ctx, x0, x1, y0, y1, row=22.0, cell=32.0, light=0.0):
    """Basket-weave texture over the current clip."""
    g = cairo.LinearGradient(x0, 0, x1, 0)
    g.add_color_stop_rgb(0, *mix(WICKER_D, WICKER, 0.5 + 0.3 * light))
    g.add_color_stop_rgb(0.35, *mix(WICKER, WICKER_L, 0.6 + 0.3 * light))
    g.add_color_stop_rgb(1, *mix(WICKER_D, WICKER, 0.2 + 0.3 * light))
    ctx.set_source(g)
    ctx.paint()
    j = 0
    y = y1
    while y > y0 - row:
        off = (cell / 2) if j % 2 else 0.0
        x = x0 - cell + off
        while x < x1 + cell:
            ctx.save()
            ctx.translate(x, y - row / 2)
            ctx.scale(cell * 0.48, row * 0.40)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
            x += cell
        ctx.set_source_rgba(*WICKER_L, 0.55)
        ctx.fill_preserve()
        ctx.set_source_rgba(*WICKER_D, 0.55)
        ctx.set_line_width(2.0)
        ctx.stroke()
        y -= row
        j += 1
    g = cairo.LinearGradient(0, y1, 0, y0)                  # shading: darker at the bottom
    g.add_color_stop_rgba(0, 0.25, 0.12, 0.03, 0.45)
    g.add_color_stop_rgba(0.4, 0.25, 0.12, 0.03, 0.0)
    ctx.set_source(g)
    ctx.paint()


def make_basket():
    """Pre-rendered basket, origin at (320, 600) = base centre."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 640, 640)
    ctx = cairo.Context(surf)
    ctx.translate(320, 600)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    # handle (behind the lid at its feet, in front at the top)
    ctx.new_path()
    ctx.move_to(-215, -372)
    ctx.curve_to(-215, -600, 215, -600, 215, -372)
    path = ctx.copy_path()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(34)
    ctx.stroke()
    ctx.append_path(path)
    ctx.set_source_rgb(*WICKER)
    ctx.set_line_width(26)
    ctx.stroke()
    ctx.append_path(path)
    ctx.set_source_rgba(*WICKER_L, 0.8)
    ctx.set_line_width(8)
    ctx.stroke()
    for i in range(1, 26):                                   # cane wraps
        u = i / 26
        bx = (1 - u) ** 3 * -215 + 3 * (1 - u) ** 2 * u * -215 + 3 * (1 - u) * u * u * 215 + u ** 3 * 215
        by = (1 - u) ** 3 * -372 + 3 * (1 - u) ** 2 * u * -600 + 3 * (1 - u) * u * u * -600 + u ** 3 * -372
        ctx.move_to(bx - 7, by - 11)
        ctx.line_to(bx + 7, by + 11)
    ctx.set_source_rgba(*WICKER_D, 0.8)
    ctx.set_line_width(3)
    ctx.stroke()
    # body
    ctx.new_path()
    ctx.move_to(-225, 0)
    ctx.curve_to(-235, 0, -238, -6, -238, -14)
    ctx.line_to(-268, -345)
    ctx.line_to(268, -345)
    ctx.line_to(238, -14)
    ctx.curve_to(238, -6, 235, 0, 225, 0)
    ctx.close_path()
    body = ctx.copy_path()
    ctx.save()
    ctx.clip()
    weave(ctx, -270, 270, -345, 0)
    ctx.restore()
    ctx.append_path(body)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(6)
    ctx.stroke()
    # napkin peeking out over the rim
    ctx.new_path()
    ctx.move_to(-210, -352)
    ctx.line_to(-110, -352)
    ctx.line_to(-170, -268)
    ctx.close_path()
    nap = ctx.copy_path()
    ctx.save()
    ctx.clip()
    ctx.set_source_rgb(0.97, 0.95, 0.90)
    ctx.paint()
    ctx.set_source_rgba(0.85, 0.12, 0.18, 0.75)
    for k in range(-12, 12):
        ctx.rectangle(-220 + k * 16, -360, 8, 100)
        ctx.rectangle(-220, -360 + k * 16, 140, 8)
    ctx.fill()
    ctx.restore()
    ctx.append_path(nap)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(4)
    ctx.stroke()
    # rim
    rounded_rect(ctx, -284, -366, 568, 30, 14)
    g = cairo.LinearGradient(0, -366, 0, -336)
    g.add_color_stop_rgb(0, *WICKER_L)
    g.add_color_stop_rgb(1, *WICKER_D)
    ctx.set_source(g)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(5)
    ctx.stroke()
    for x in range(-276, 280, 14):
        ctx.move_to(x, -362)
        ctx.line_to(x + 9, -340)
    ctx.set_source_rgba(*WICKER_D, 0.7)
    ctx.set_line_width(2.5)
    ctx.stroke()
    # lid: two flaps
    for sg in (-1, 1):
        ctx.new_path()
        ctx.move_to(0, -366)
        ctx.line_to(sg * 278, -366)
        ctx.curve_to(sg * 278, -384, sg * 250, -398, sg * 200, -400)
        ctx.line_to(0, -404)
        ctx.close_path()
        lid = ctx.copy_path()
        ctx.save()
        ctx.clip()
        weave(ctx, -280, 280, -404, -366, row=14, cell=24, light=0.5)
        ctx.restore()
        ctx.append_path(lid)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(5)
        ctx.stroke()
    # leather straps with buckles
    for x in (-120, 120):
        rounded_rect(ctx, x - 13, -404, 26, 120, 6)
        g = cairo.LinearGradient(x - 13, 0, x + 13, 0)
        g.add_color_stop_rgb(0, 0.33, 0.17, 0.08)
        g.add_color_stop_rgb(0.4, 0.55, 0.30, 0.14)
        g.add_color_stop_rgb(1, 0.30, 0.15, 0.07)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3.5)
        ctx.stroke()
        rounded_rect(ctx, x - 18, -336, 36, 26, 5)
        ctx.set_source_rgb(0.92, 0.78, 0.35)
        ctx.set_line_width(6)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(2)
        ctx.stroke()
    for x in (-215, 215):                                    # brass handle rivets
        ctx.arc(x, -372, 11, 0, TAU)
        g = cairo.RadialGradient(x - 4, -376, 1, x, -372, 11)
        g.add_color_stop_rgb(0, 1.0, 0.95, 0.7)
        g.add_color_stop_rgb(1, 0.65, 0.48, 0.15)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(3)
        ctx.stroke()
    surf.flush()
    return surf


def make_ground():
    """Tree line, summer grass and the checkered blanket (pre-rendered, transparent above the horizon)."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    rng = np.random.default_rng(11)
    # distant tree line
    for layer, (col, base, amp) in enumerate((((0.30, 0.52, 0.32), 20, 95), ((0.18, 0.40, 0.20), 4, 70))):
        for i in range(40):
            x = -60 + i * 32 + rng.uniform(-10, 10)
            r = rng.uniform(34, 62) + amp * 0.25
            y = HY - base - rng.uniform(0.2, 1.0) * amp * 0.6
            ctx.arc(x, y, r, 0, TAU)
            ctx.set_source_rgb(*col)
            ctx.fill()
        ctx.rectangle(0, HY - base - 30, W, base + 32)
        ctx.fill()
    # grass
    g = cairo.LinearGradient(0, HY, 0, H)
    g.add_color_stop_rgb(0, 0.55, 0.76, 0.33)
    g.add_color_stop_rgb(0.4, 0.40, 0.66, 0.24)
    g.add_color_stop_rgb(1, 0.20, 0.45, 0.14)
    ctx.set_source(g)
    ctx.rectangle(0, HY, W, H - HY)
    ctx.fill()
    for _ in range(2600):
        y = HY + (H - HY) * rng.random() ** 1.4
        x = rng.uniform(-10, W + 10)
        hgt = 4 + 30 * (y - HY) / (H - HY)
        ctx.move_to(x, y)
        ctx.line_to(x + rng.uniform(-0.4, 0.4) * hgt, y - hgt)
        c = rng.uniform(-0.12, 0.12)
        ctx.set_source_rgba(0.30 + c, 0.62 + c, 0.20 + c, 0.7)
        ctx.set_line_width(1.0 + 2.0 * (y - HY) / (H - HY))
        ctx.stroke()
    # blanket
    xs = np.linspace(-0.9, 0.9, 9)
    zs = np.linspace(0.70, 3.0, 13)
    ctx.save()                                              # soft shadow of the blanket edge
    pts = [proj(-0.92, 3.02), proj(0.92, 3.02), proj(0.92, 0.70), proj(-0.92, 0.70)]
    ctx.move_to(pts[0][0] + 6, pts[0][1] + 5)
    for p in pts[1:]:
        ctx.line_to(p[0] + 6, p[1] + 5)
    ctx.close_path()
    ctx.set_source_rgba(0.05, 0.15, 0.03, 0.35)
    ctx.fill()
    ctx.restore()
    red, white, pink = hex_rgb("#D3263A"), hex_rgb("#F8F2E6"), hex_rgb("#E98A92")
    for j in range(12):
        for i in range(8):
            q = [proj(xs[i], zs[j]), proj(xs[i + 1], zs[j]), proj(xs[i + 1], zs[j + 1]), proj(xs[i], zs[j + 1])]
            ctx.move_to(*q[0])
            for p in q[1:]:
                ctx.line_to(*p)
            ctx.close_path()
            col = red if (i + j) % 2 == 0 else white
            fog = clamp((zs[j] - 0.7) / 2.3) * 0.25
            ctx.set_source_rgb(*mix(col, (0.80, 0.86, 0.80), fog))
            ctx.fill()
    ctx.set_line_width(2)                                   # gingham threads
    for i in range(9):
        for f in (0.33, 0.66):
            if i < 8:
                X = lerp(xs[i], xs[i + 1], f)
                ctx.move_to(*proj(X, 0.70))
                ctx.line_to(*proj(X, 3.0))
    ctx.set_source_rgba(*pink, 0.35)
    ctx.stroke()
    for z in zs:                                            # folds: faint shading across the cloth
        ctx.move_to(*proj(-0.9, z))
        ctx.line_to(*proj(0.9, z))
    ctx.set_source_rgba(0.3, 0.05, 0.05, 0.18)
    ctx.stroke()
    pts = [proj(-0.9, 3.0), proj(0.9, 3.0), proj(0.9, 0.70), proj(-0.9, 0.70)]
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    ctx.set_source_rgba(0.45, 0.06, 0.08, 0.8)
    ctx.set_line_width(4)
    ctx.stroke()
    surf.flush()
    return surf


class Scene(ScaleScene):
    QUESTION = ("HOW MANY ANTS TO", "CARRY THIS BASKET?")
    UNIT = ("ANT", "ANTS")
    WHY = "10 LB BASKET / 30 MG PER ANT"
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    HX = 470.0
    ROOT = 50
    EQ = ((50, -12.0), (120, -6.0), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.5), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        rng = np.random.default_rng(3)
        cand = []
        for _ in range(14000):
            X = rng.uniform(-0.95, 0.95)
            Z = rng.uniform(0.98, 2.2)
            dd = foot_dist(X, Z)
            if dd <= 0 or dd > 0.62:
                continue
            cand.append((dd + 0.05 * rng.random(), X, Z))
        cand.sort()
        slots = []
        for dd, X, Z in cand:
            x, y = proj(X, Z)
            s = FOC * ANT_LEN / Z
            if 1.40 <= Z and abs(x - BX) < 250:                     # hidden behind the basket
                continue
            if all((x - o["x"]) ** 2 + ((y - o["y"]) / 0.62) ** 2 > (0.62 * s) ** 2 for o in slots):
                slots.append(dict(X=X, Z=Z, x=x, y=y, s=s, ph=TAU * rng.random(),
                                  side=-1.0 if (X < 0 if abs(X) > 0.05 else rng.random() < 0.5) else 1.0,
                                  wob=rng.uniform(-1, 1)))
            if len(slots) >= M_SLOTS:
                break
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c))
            for j, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.025 * j
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.back = sorted([i for i in range(self.m) if slots[i]["Z"] >= Z_BASKET], key=lambda i: -slots[i]["Z"])
        self.front = sorted([i for i in range(self.m) if slots[i]["Z"] < Z_BASKET], key=lambda i: -slots[i]["Z"])
        hz = []
        while len(hz) < N_HAZE:
            X = rng.uniform(-0.75, 0.75)
            Z = rng.uniform(1.05, 2.0)
            dd = foot_dist(X, Z)
            if 0 < dd < 0.30 and not (Z >= 1.40 and abs(proj(X, Z)[0] - BX) < 245):
                hz.append((dd + 0.08 * rng.random(), X, Z, rng.random()))
        hz.sort()
        self.haze_pts = [(proj(X, Z), FOC * ANT_LEN / Z, r) for _, X, Z, r in hz]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            ant_mg=ANT_MG, carry_multiple=CARRY_X, load_per_ant_mg=LOAD_MG, basket_lb=BASKET_LB,
            basket_kg=round(BASKET_KG, 4), exact_ants=round(EXACT, 3),
            capacity_one_fewer_kg=round((ANSWER - 1) * LOAD_MG / 1e6, 6),
            capacity_answer_kg=round(ANSWER * LOAD_MG / 1e6, 6),
            capacity_before_reveal_pct=round(100 * pre[-1] * LOAD_MG / (BASKET_KG * 1e6), 1),
            ants_drawn_max=self.m, far_specks_max=N_HAZE, basket_lifts_s=T_REVEAL,
            note="answer = ceil(basket mass / (ant mass x carry multiple)); the basket lifts when the summed carrying "
                 "capacity passes its weight; the swarm on screen is thinned out (1:1 up to 30, then log-scaled), "
                 "the counter is exact")

    # ------------------------------------------------------------ state
    def kick(self, t):
        age, e = self.since_event(t)
        if e <= 0 or t >= self.T_REV:
            return 0.0
        return math.exp(-age / 0.09)

    def basket_pose(self, t):
        """(dx, dy, rot) of the basket: trembling before the reveal, lifted and walking left after it."""
        d = t - self.T_REV
        k = self.progress(t)
        if d < 0:
            amp = 0.4 + 7.0 * k ** 4 + (0.5 + 3.5 * k ** 2) * self.kick(t)
            return (amp * math.sin(t * 83.0), -0.5 * amp * abs(math.sin(t * 47.0)),
                    0.0035 * amp * math.sin(t * 59.0))
        lift = 75.0 * ease_out_back(clamp(d / 0.35), 2.0)
        walk = -(80.0 * d + 115.0 * d * d) * ease_in_out(clamp(d / 0.4) * 0.5 + 0.5)
        bob = 5.0 * math.sin(d * 26.0) * clamp(d / 0.3)
        return walk, -lift + bob, 0.025 * math.sin(d * 13.0) * clamp(d / 0.3)

    def carry_dx(self, t):
        d = t - self.T_REV
        return self.basket_pose(t)[0] if d > 0 else 0.0

    # ------------------------------------------------------------ frame
    def episode_resources(self, res):
        res["ground"] = make_ground()
        res["basket"] = make_basket()

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.draw_sky(ctx, t, k)
        zoom = 1.03 + 0.11 * (1.0 - ease_out(clamp(t / 0.9), 2)) + 0.05 * k ** 1.5
        if d > 0:
            zoom -= 0.03 * ease_in_out(clamp(d / 1.2))
        amp = 0.3 + 3.0 * k ** 3 + (0.6 + 2.5 * k) * self.kick(t) + (12.0 * math.exp(-d / 0.25) if d > 0 else 0)
        ctx.save()
        ctx.translate(VX + amp * math.sin(t * 71.0), 1000.0 + amp * math.cos(t * 53.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-VX, -1000.0)
        ctx.set_source_surface(res["ground"], 0, 0)
        ctx.paint()
        dx, dy, rot = self.basket_pose(t)
        cdx = self.carry_dx(t)
        lifted = -dy if d > 0 else 0.0
        # shadow on the blanket
        ctx.save()
        ctx.translate(BX + dx + 10, BY + 8)
        ctx.scale(1.0, 0.13)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 330)
        g.add_color_stop_rgba(0, 0.12, 0.02, 0.02, 0.55 - 0.004 * lifted)
        g.add_color_stop_rgba(1, 0.12, 0.02, 0.02, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 330, 0, TAU)
        ctx.fill()
        ctx.restore()
        self.draw_haze(ctx, t, d, cdx)
        for i in self.back:
            self.draw_slot_ant(ctx, i, t, d, k, cdx)
        if d > 0:
            self.draw_carriers(ctx, t, d, dx, lifted)
        ctx.save()
        ctx.translate(BX + dx, BY + dy)
        ctx.rotate(rot)
        ctx.set_source_surface(res["basket"], -320, -600)
        ctx.paint()
        ctx.restore()
        for i in self.front:
            self.draw_slot_ant(ctx, i, t, d, k, cdx)
        ctx.restore()
        # warm summer light builds through the video
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 160, 260, 760, (1.0, 0.70, 0.30), 0.05 + 0.20 * k ** 1.5)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.12)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, BX, BY - 250, 1100, (1.0, 0.95, 0.80), 0.8 * a)
                ctx.set_source_rgba(1.0, 0.97, 0.90, 0.28 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        font = res["font"]
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d)

    def draw_sky(self, ctx, t, k):
        w = self.warmth(t)
        g = cairo.LinearGradient(0, 0, 0, HY)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#3F93E2"), hex_rgb("#4F7FD0"), w))
        g.add_color_stop_rgb(0.65, *mix(hex_rgb("#8CC8F2"), hex_rgb("#F2B074"), w))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#E2F3FB"), hex_rgb("#FFE0A6"), w))
        ctx.set_source(g)
        ctx.rectangle(0, 0, W, HY + 40)
        ctx.fill()
        for i in range(4):                                   # slow clouds
            h1 = hash1(i, 2.0)
            cx = (h1 * 1400 + 16 * t * (0.6 + 0.5 * h1)) % 1400 - 200
            cy = 420 + 120 * hash1(i, 5.0)
            r = 70 + 50 * h1
            for ox, oy, rr in ((-0.9, 0.1, 0.6), (0.0, -0.15, 1.0), (0.9, 0.1, 0.7)):
                gg = cairo.RadialGradient(cx + ox * r, cy + oy * r, 0, cx + ox * r, cy + oy * r, rr * r)
                gg.add_color_stop_rgba(0, 1, 1, 1, 0.55)
                gg.add_color_stop_rgba(1, 1, 1, 1, 0.0)
                ctx.set_source(gg)
                ctx.arc(cx + ox * r, cy + oy * r, rr * r, 0, TAU)
                ctx.fill()

    def draw_haze(self, ctx, t, d, cdx):
        nh = haze(self.count(t)) if d < 0 else N_HAZE
        ctx.set_source_rgba(*ANT_INK, 0.85)
        for j in range(nh):
            (x, y), s, r = self.haze_pts[j]
            jit = 1.5 * math.sin(t * (7 + 5 * r) + 30 * r)
            ctx.save()
            ctx.translate(x + cdx + jit, y)
            ctx.scale(0.20 * s, 0.07 * s)
            ctx.arc(0, 0, 1, 0, TAU)
            ctx.restore()
        ctx.fill()

    def draw_slot_ant(self, ctx, i, t, d, k, cdx):
        sl = self.slots[i]
        u = (t - (sl["ta"] - WALK)) / WALK
        if u <= 0:
            return
        x1, y1, s = sl["x"], sl["y"], sl["s"]
        tx, ty = BX + cdx, BY - 60                            # they all face the basket
        if u < 1.0:
            x0 = -70.0 if sl["side"] < 0 else W + 70.0
            q = ease_out(u, 1.4)
            x = lerp(x0, x1, q)
            y = y1 + 18 * sl["wob"] * math.sin(math.pi * q)
            vx = x1 - x0
            ang = math.atan2(18 * sl["wob"] * math.pi * math.cos(math.pi * q) / 0.62, vx)
            draw_ant(ctx, x, y, s, ang, t * 22 + sl["ph"])
            return
        push = (0.3 + 1.4 * k) * math.sin(t * (8 + 3 * k) + sl["ph"])
        ang = math.atan2((ty - y1) / 0.62, tx - x1 - cdx)
        x = x1 + cdx + push * math.cos(ang)
        y = y1 + 0.62 * push * math.sin(ang)
        ph = t * (24 if d > 0 else 4 + 10 * k) + sl["ph"]
        draw_ant(ctx, x, y, s, ang, ph)

    def draw_carriers(self, ctx, t, d, dx, lifted):
        """Ants seen side-on in the gap under the lifted basket, walking it away."""
        if lifted < 4:
            return
        s = min(72.0, lifted * 1.0)
        n = 15
        for j in range(n):
            x = BX + dx - 215 + 430 * (j + 0.5) / n + 6 * math.sin(j * 3.1)
            draw_ant_side(ctx, x, BY + 2, s, d * 26 + j * 1.7)

    # ------------------------------------------------------------ text
    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.15) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 860.0, 92.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 250, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 250 + sz * 1.1, sz, hex_rgb("#FF5A5F"), anchor="c", alpha=aq,
                      stroke=INK, stroke_w=14, shadow=7)
        if d > 0.25:
            a = ramp(d, 0.25, 0.45) * self.tail(t)
            sz = self._fit(font, (self.WHY,), 860.0, 76.0)
            kk = 0.9 + 0.1 * ease_out_back(ramp(d, 0.25, 0.55))
            ctx.save()
            ctx.translate(self.HX, 290)
            ctx.scale(kk, kk)
            font.draw(ctx, self.WHY, 0, 0, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    def tail(self, t):
        """End text fades out before the dissolve back to frame 0, so nothing ghosts over the question."""
        return 1.0 - ramp(t, self.T_TOTAL - 0.95, self.T_TOTAL - 0.50)

    def draw_count(self, ctx, font, t, d):
        n = self.count(t)
        ta = self.tail(t)
        if ta <= 0.003:
            return
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.04 + 0.07 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, hex_rgb("#FFB347"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.16 * ease_out_back(clamp(d / 0.35)) - 0.05 * ramp(d, 0.35, 0.8)
            col = GOLD
        ctx.save()
        ctx.translate(self.HX, 1430)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, -40, 320, (1.0, 0.78, 0.3), ta * 0.45 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 20, 150, col, anchor="c", alpha=ta, stroke=INK, stroke_w=16, shadow=8)
        font.draw(ctx, self.UNIT[0] if n == 1 else self.UNIT[1], 0, 90, 54, CREAM, anchor="c", alpha=ta, stroke=INK,
                  stroke_w=10, tracking=4.0)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each wave: a patter of tiny feet (denser as the waves grow), a rising marimba step and, later, the
        wicker creaking under the strain."""
        out = []
        for j in range(2 + int(8 * k)):
            dt = -0.18 + 0.20 * rng.random()
            if t + dt > 0.02:
                out.append((au.tick(2600 + 2400 * rng.random() + 1200 * k, 0.018), 0.05 + 0.07 * k,
                            rng.uniform(-0.7, 0.7), dt))
        out.append((au.clap(rng, 0.10), 0.20 + 0.30 * k, -0.2 if i % 2 else 0.2, -0.01))   # the wave lands
        scale = (0, 2, 4, 7, 9)
        step = scale[i % 5] + 12 * ((i // 5) % 3)
        out.append((au.marimba(au.hz(self.ROOT + 7 + step + int(5 * k)), 0.25), 0.08 + 0.07 * k,
                    -0.3 if i % 2 else 0.3, 0.0))
        if k > 0.3:
            f = 260 + 520 * k
            out.append((au.glide(f, f * 0.78, 0.16 + 0.10 * k, decay=0.08, harm=0.85), 0.04 + 0.20 * (k - 0.3),
                        0.1, 0.02))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, au.glide(420, 300, 0.30, decay=0.12, harm=0.9), T, 0.30)          # wicker lets go
        au.place(fx, au.boom(rng, 1.0, 100.0, 45.0), T, 0.38)
        wh = au.swept_noise(rng, 0.9, 400, 4200) * np.exp(-np.arange(int(0.9 * sr)) / sr / 0.3)
        au.place(fx, wh, T, 0.30)
        for j in range(26):                                                            # thousands of feet
            au.place(fx, au.tick(3000 + 2500 * rng.random(), 0.02), T + 0.15 + 0.08 * j + 0.03 * rng.random(),
                     0.06, rng.uniform(-0.8, 0.8))
        for j, off in enumerate((0, 4, 7, 12, 16, 19)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.5), T + 0.03 * j, 0.20, 0.25 * (j - 2.5) / 2.5)
        for j, m_ in enumerate((79, 83, 86, 91)):
            au.place(fx, au.bell(au.hz(m_), 1.3), T + 0.3 + 0.08 * j, 0.08)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "How Many Ants to Carry This Picnic Basket?"
        assert len(title) <= 60
        desc = (
            "Guess the swarm: 50,000? 100,000? 200,000? \U0001F447\n"
            "Black worker ants march across a red and white picnic blanket and crowd around and under a wicker "
            "picnic basket, wave after bigger wave. The counter climbs and the basket trembles, but it only lifts "
            "and walks away once the ants can carry more than the basket weighs.\n"
            "The math: ants needed = basket mass / load per ant, rounded up. Constants: a picnic basket packed with "
            f"lunch at {BASKET_LB:.0f} lb ({BASKET_KG:.2f} kg), a worker ant of {ANT_MG:.0f} mg (typical worker "
            f"ants weigh about 1 to 5 mg), and a load of {CARRY_X:.0f} times its own body mass, so "
            f"{LOAD_MG:.0f} mg per ant. Ants are often measured carrying 10 to 50 times their weight, so this is "
            "the cautious end. Ideal case: every ant gets a grip, the load is shared evenly and no ant wanders off. "
            "Only a sample of the swarm is drawn, but the counter tallies every single ant.\n"
            "Made by Predixel: I picked a heavy, fully loaded basket and gave every ant only its weakest lift, so "
            "the swarm has to earn this one.\n"
            "Everything here is drawn and voiced in code, with no footage, samples or stock media.\n"
            "#physics #ants #satisfying")
        pinned = ("Guess the swarm before the basket moves \U0001F447 The closest guess earns a ✅ reply. "
                  "What should these ants haul away next?")
        for txt in (title, desc, pinned):
            assert ";" not in txt and f"{ANSWER:,}" not in txt and str(ANSWER) not in txt
        return dict(
            title=title,
            description=desc,
            tags=["ants", "picnic basket", "how many ants", "ant strength", "picnic", "insects", "strongest animal",
                  "physics", "physics simulation", "prediction", "satisfying", "made with code", "simulation",
                  "scale comparison"],
            pinned_comment=pinned,
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of cartoon ants, a basket and a blanket; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
