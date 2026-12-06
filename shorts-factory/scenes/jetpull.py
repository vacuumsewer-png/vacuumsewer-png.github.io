"""JET PULL (SCALE family, episode 11): people grab a tow rope one by one. When does a jumbo jet finally roll?

A 747-size jumbo jet stands on a runway, seen nose-on. A tow rope runs from its nose gear toward the camera. One
person is already pulling on frame 0, the rest run in and grab the rope one at a time (faster and faster). The jet
strains, the tires flex, a tension gauge creeps toward its red line, and the jet rolls only when the summed pull of
the crowd passes the jet's rolling resistance (the reveal, in the last ~2 s).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * jet mass 180 t (180,000 kg, about 397,000 lb): roughly an empty 747-400 with some fuel;
  * rolling resistance F = Crr x m x g with Crr = 0.015 (assumption: aircraft tires on dry concrete, commonly quoted
    as 0.01 to 0.02 once the jet is moving; break-away from rest is often higher, ignored here);
  * F = 0.015 x 180,000 x 9.81 = 26,487 N (about 5,955 lb);
  * one average adult keeps up about 450 N (about 101 lb) of pull on a rope while walking (assumption);
  * ANSWER = ceil(F / 450 N) = ceil(58.86) = 59 people. With 58 the crowd is 387 N (87 lb) short.
Brakes off, level runway, no wind, every pull lined up with the rope. Once moving, the roll is shown sped up.
The seed only changes cosmetics. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, lighten, mix, ramp
from engine.gfx import rounded_rect
from engine.scale import AMBER, CREAM, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
JET_KG = 180_000.0
CRR = 0.015
G = 9.81
PULL_N = 450.0
F_ROLL = CRR * JET_KG * G
EXACT = F_ROLL / PULL_N
ANSWER = int(math.ceil(EXACT))
N2LB = 0.224809
JET_LB = JET_KG * 2.20462

# ---------------------------------------------------------------------- timing
T_LAST_PRE = 21.45          # person ANSWER-1 grabs the rope here
T_REVEAL = 22.40            # person ANSWER grabs the rope: the jet starts to roll
RUN_IN = 0.45               # a new person runs in from the side for this long
ROLL_A = 8.0                # m/s^2 on screen once rolling (sped up)


def join_times():
    """Person 1 holds the rope from frame 0. Persons 2..ANSWER-1 join faster and faster, then a short wait at
    ANSWER-1 (the needle just under the red line), then the last one."""
    ts = [0.0]
    for n in range(2, ANSWER):
        ts.append(T_LAST_PRE * ((n - 1) / (ANSWER - 2)) ** 0.78)
    ts.append(T_REVEAL)
    return ts


JOIN = join_times()

# ---------------------------------------------------------------------- camera (pinhole, metres)
VX, HY = 540.0, 1050.0      # vanishing point
FOC = 2304.0                # focal length, px
CH = 4.33                   # camera height above the runway, m
ZJ = 76.8                   # distance to the jet's nose gear, m
Z1 = 18.8                   # distance to person 1 (the anchor, nearest the camera)
SPACING = 0.90              # m between people along the rope
SIDE_X = 0.55               # people stand this far left / right of the rope
HAND_Y = 1.0                # rope height in the hands, m


def proj(X, Y, Z):
    return VX + FOC * X / Z, HY + FOC * (CH - Y) / Z


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


SHIRTS = [hex_rgb(c) for c in ("#E8473C", "#2F7DE1", "#F2B632", "#3DBE6B", "#8E5CD9", "#FF8A3D", "#1FB5B0",
                               "#F25C9A", "#F4F1E8", "#4A5563")]
PANTS = [hex_rgb(c) for c in ("#2C3E66", "#1E2533", "#5B4636", "#47505E")]
HAIR = [hex_rgb(c) for c in ("#2A1B12", "#120D0A", "#6B4423", "#C99A52", "#8C8C8C", "#3B2416")]
SKIN = [hex_rgb(c) for c in ("#F1C9A5", "#D9A07A", "#B27650", "#7A4B2E")]


class Scene(ScaleScene):
    QUESTION = ("HOW MANY PEOPLE", "TO MOVE A JUMBO JET?")
    UNIT = ("PERSON", "PEOPLE")
    WHY = (f"ROLLING RESISTANCE = 1.5% OF {JET_LB / 1000:,.0f},000 LB",
           f"{F_ROLL * N2LB:,.0f} LB / {PULL_N * N2LB:,.0f} LB PER PERSON")
    T_TOTAL = 24.2
    T_REV = T_REVEAL
    HX = 540.0
    ROOT = 43
    EQ = ((50, -14.0), (120, -9.0), (250, -5.0), (500, -1.0), (900, 0.0), (3000, 3.0), (8000, 2.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t = list(JOIN)
        self.ev_c = list(range(1, ANSWER + 1))
        self.stats = self.base_drama(
            jet_kg=JET_KG, jet_lb=round(JET_LB), crr=CRR, g=G, rolling_resistance_n=round(F_ROLL, 1),
            rolling_resistance_lb=round(F_ROLL * N2LB, 1), pull_per_person_n=PULL_N,
            pull_per_person_lb=round(PULL_N * N2LB, 1), exact_people=round(EXACT, 3),
            short_with_one_fewer_n=round(F_ROLL - (ANSWER - 1) * PULL_N, 1),
            short_with_one_fewer_lb=round((F_ROLL - (ANSWER - 1) * PULL_N) * N2LB, 1),
            jet_rolls_s=T_REVEAL,
            note="answer = ceil(Crr m g / pull per person); the jet rolls when the summed pull passes rolling "
                 "resistance; the roll itself is shown sped up")

    # ------------------------------------------------------------ state over time
    def people_at(self, t):
        """Persons drawn at time t: (n, arrival 0..1)."""
        out = []
        for n, tj in enumerate(JOIN, start=1):
            a = 1.0 if n == 1 else clamp((t - (tj - RUN_IN)) / RUN_IN)
            if a > 0:
                out.append((n, a))
        return out

    def holders(self, t):
        return sum(1 for tj in JOIN if tj <= t)

    def strain(self, t):
        """Pull as a fraction of rolling resistance (smoothly following each grab)."""
        n = self.holders(t)
        f = n * PULL_N / F_ROLL
        e = self.event_index(t)
        if 0 < e < len(JOIN):
            u = t - JOIN[e]
            prev = (n - 1) * PULL_N / F_ROLL
            f = lerp(prev, f, ease_out(clamp(u / 0.25), 2))
        return f

    def roll(self, t):
        d = t - T_REVEAL
        return 0.5 * ROLL_A * d * d if d > 0 else 0.0

    def kick(self, t):
        e = self.event_index(t)
        if e <= 0:
            return 0.0
        return math.exp(-(t - JOIN[e]) / 0.12)

    # ------------------------------------------------------------ frame
    def episode_resources(self, res):
        res["ground"] = self.make_ground()

    def make_ground(self):
        """Runway seen from a low camera: concrete slabs, touchdown bars, edge lines, grass beyond (pre-rendered)."""
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        g = cairo.LinearGradient(0, HY, 0, H)
        g.add_color_stop_rgb(0, 0.34, 0.45, 0.30)
        g.add_color_stop_rgb(1, 0.20, 0.32, 0.17)
        ctx.set_source(g)
        ctx.rectangle(0, HY, W, H - HY)
        ctx.fill()

        def quad(X0, X1, Z0, Z1):
            pts = [proj(X0, 0, Z0), proj(X1, 0, Z0), proj(X1, 0, Z1), proj(X0, 0, Z1)]
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            ctx.close_path()

        quad(-22.5, 22.5, 6.0, 4000.0)                                   # runway surface
        g = cairo.LinearGradient(0, HY, 0, H)
        g.add_color_stop_rgb(0, 0.52, 0.53, 0.55)
        g.add_color_stop_rgb(0.25, 0.42, 0.43, 0.45)
        g.add_color_stop_rgb(1, 0.30, 0.31, 0.33)
        ctx.set_source(g)
        ctx.fill()
        rng = np.random.default_rng(5)
        ctx.set_line_width(2)
        for z in np.arange(7.0, 600.0, 5.0):                              # slab joints (across)
            x0, y = proj(-22.5, 0, z)
            x1, _ = proj(22.5, 0, z)
            ctx.move_to(x0, y)
            ctx.line_to(x1, y)
        for X in np.arange(-22.5, 23.0, 7.5):                             # slab joints (along)
            ctx.move_to(*proj(X, 0, 6.0))
            ctx.line_to(*proj(X, 0, 4000.0))
        ctx.set_source_rgba(0.15, 0.15, 0.17, 0.35)
        ctx.stroke()
        for _ in range(90):                                               # tire rubber streaks
            X = rng.normal(0, 4.0)
            z0 = rng.uniform(25, 300)
            quad(X, X + 0.35, z0, z0 * rng.uniform(1.4, 2.6))
            ctx.set_source_rgba(0.10, 0.10, 0.11, rng.uniform(0.05, 0.16))
            ctx.fill()
        ctx.set_source_rgba(0.97, 0.97, 0.95, 0.85)                       # markings
        for X0 in (-15.0, -11.0, 9.0, 13.0):
            for z0 in (30.0, 60.0, 150.0):
                quad(X0, X0 + 2.0, z0, z0 + 22.0)
                ctx.fill()
        for X0 in (-21.5, 20.6):
            quad(X0, X0 + 0.9, 6.0, 4000.0)
            ctx.fill()
        for z0 in np.arange(10.0, 900.0, 60.0):                            # centre line dashes
            quad(-0.45, 0.45, z0, z0 + 30.0)
            ctx.fill()
        surf.flush()
        return surf

    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        st = self.strain(t)
        R = self.roll(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.draw_sky_(ctx, t, k)
        # camera: pulling back on frame 0, then a slow push-in; shake grows with the strain and each grab
        zoom = 1.0 + 0.15 * (1.0 - ease_out(clamp(t / 0.9), 3)) + 0.055 * k ** 1.3 + (0.12 * ease_in_out(clamp(d / 1.3)) if d > 0 else 0)
        amp = (1.0 + 5.0 * st ** 4) * (0.5 + 0.5 * self.kick(t) + 0.4 * k) + (14.0 * math.exp(-d / 0.3) if d > 0 else 0.0)
        ctx.save()
        ctx.translate(VX + amp * math.sin(t * 83.0), 1120.0 + amp * math.cos(t * 61.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-VX, -1120.0)
        ctx.set_source_surface(res["ground"], 0, 0)
        ctx.paint()
        self.draw_heat(ctx, t, k)
        self.draw_jet(ctx, t, st, R, k, d)
        if d > 0:
            self.draw_roll_fx(ctx, d, R)
        self.draw_rope_and_people(ctx, t, st, R, k, d)
        ctx.restore()
        if d >= 0:
            self.draw_flash_(ctx, d)
        self.draw_question(ctx, res["font"], t, d)
        self.draw_counter(ctx, res["font"], t, d)
        self.draw_gauge(ctx, t, st, d, k)

    # ------------------------------------------------------------ backdrop
    def draw_sky_(self, ctx, t, k):
        w = self.warmth(t)
        top = mix(hex_rgb("#2E6FB8"), hex_rgb("#3B2357"), w)
        mid = mix(hex_rgb("#8EC3EE"), hex_rgb("#E0663C"), w)
        hor = mix(hex_rgb("#DDEFFB"), hex_rgb("#FFC07A"), w)
        g = cairo.LinearGradient(0, 0, 0, HY)
        g.add_color_stop_rgb(0, *top)
        g.add_color_stop_rgb(0.6, *mid)
        g.add_color_stop_rgb(1, *hor)
        ctx.set_source(g)
        ctx.rectangle(0, 0, W, HY + 2)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, HY - 140 + 120 * w, 620, mix((0.9, 0.95, 1.0), (1.0, 0.62, 0.28), w), 0.16 + 0.36 * w)
        ctx.restore()
        # distant terminal and hangars on the horizon
        ctx.set_source_rgba(*mix((0.42, 0.52, 0.62), (0.32, 0.20, 0.28), w), 1.0)
        for x0, w_, h_ in ((-20, 260, 34), (230, 90, 58), (300, 180, 26), (640, 150, 40), (770, 320, 22)):
            ctx.rectangle(x0, HY - h_, w_, h_ + 2)
        ctx.fill()
        ctx.rectangle(262, HY - 96, 14, 40)                                # control tower
        ctx.rectangle(250, HY - 110, 38, 16)
        ctx.fill()

    def draw_heat(self, ctx, t, k):
        """Warm haze over the runway that grows through the build."""
        if k < 0.2:
            return
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, VX, 1180, 620, (1.0, 0.55, 0.25), 0.12 * (k - 0.2))
        ctx.restore()

    def draw_flash_(self, ctx, d):
        a = math.exp(-d / 0.12)
        if a < 0.01:
            return
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, VX, 1100, 1100, (1.0, 0.95, 0.82), 0.8 * a)
        ctx.set_source_rgba(1.0, 0.97, 0.90, 0.28 * math.exp(-d / 0.06))
        ctx.paint()
        ctx.restore()

    # ------------------------------------------------------------ the jet (front view, metres, y up)
    def draw_jet(self, ctx, t, st, R, k, d):
        z = ZJ - R
        s = FOC / z
        gx, gy = proj(0, 0, z)
        e = self.kick(t)
        rock = 0.0025 * st * math.sin(t * 5.3) + 0.004 * e * (0.3 + st) * math.sin(t * 40.0)
        dip = 0.05 * st ** 2 + 0.03 * e * st                               # nose settles as the rope pulls
        ctx.save()                                                          # ground shadow
        ctx.translate(gx, gy + 4)
        ctx.scale(1.0, 0.07)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 22 * s)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.45)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 22 * s, 0, TAU)
        ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.translate(gx, gy)
        ctx.scale(s, -s)
        ctx.rotate(rock)
        lw = 2.6 / s                                                        # outline width in metres
        navy = (0.05, 0.08, 0.16)
        white = (0.96, 0.97, 0.98)

        def poly(pts, close=True):
            ctx.new_path()
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            if close:
                ctx.close_path()

        def finish(fill, alpha=1.0):
            ctx.set_source(fill) if isinstance(fill, cairo.Pattern) else ctx.set_source_rgba(*fill, alpha)
            ctx.fill_preserve()
            ctx.set_source_rgba(*navy, 0.95)
            ctx.set_line_width(lw)
            ctx.stroke()

        # horizontal stabilisers (behind) and the fin
        for sg in (-1, 1):
            poly([(sg * 1.0, 7.3 - dip), (sg * 11.0, 8.5 - dip), (sg * 11.0, 8.75 - dip), (sg * 1.0, 7.75 - dip)])
            finish((0.80, 0.82, 0.86))
        poly([(-0.42, 9.2), (0.42, 9.2), (0.20, 19.4), (-0.20, 19.4)])
        g = cairo.LinearGradient(-0.42, 0, 0.42, 0)
        g.add_color_stop_rgb(0, 0.70, 0.73, 0.78)
        g.add_color_stop_rgb(0.4, 1.0, 1.0, 1.0)
        g.add_color_stop_rgb(1, 0.62, 0.65, 0.72)
        finish(g)
        poly([(-0.30, 15.5), (0.30, 15.5), (0.20, 19.4), (-0.20, 19.4)])      # tail band (generic livery)
        finish((0.16, 0.36, 0.78))
        # wings with a little dihedral, running out of frame
        for sg in (-1, 1):
            poly([(sg * 2.6, 5.4 - dip), (sg * 36.0, 8.9 - dip), (sg * 36.0, 8.3 - dip), (sg * 2.6, 4.1 - dip)])
            g = cairo.LinearGradient(0, 4.1, 0, 5.6)
            g.add_color_stop_rgb(0, 0.52, 0.55, 0.60)
            g.add_color_stop_rgb(0.7, 0.86, 0.88, 0.91)
            g.add_color_stop_rgb(1, 1.0, 1.0, 1.0)
            finish(g)
            ctx.set_source_rgba(1, 1, 1, 0.7)                               # leading edge glint
            ctx.set_line_width(lw * 0.9)
            ctx.move_to(sg * 3.0, 5.25 - dip)
            ctx.line_to(sg * 36.0, 8.75 - dip)
            ctx.stroke()
        # engines (inboard pair in frame, outboard pair at the frame edges)
        for ex in (-21.0, -12.0, 12.0, 21.0):
            self.engine(ctx, ex, 2.95 - dip * 0.6, t, lw, navy)
        # main gear (body + wing gear), tires flex with the strain
        for gxm in (-5.4, -1.9, 1.9, 5.4):
            poly([(gxm - 0.12, 0.7), (gxm + 0.12, 0.7), (gxm + 0.12, 3.0 - dip), (gxm - 0.12, 3.0 - dip)])
            finish((0.62, 0.64, 0.68))
            for tx in (-0.46, 0.46):
                self.tire(ctx, gxm + tx, st, t, R, lw)
        # fuselage (nose-on): round lower lobe and the upper-deck hump
        ctx.save()
        ctx.translate(0, -dip)
        body = [(0, 2.35)]
        ctx.new_path()
        ctx.move_to(0, 2.35)
        ctx.curve_to(1.95, 2.35, 3.25, 3.7, 3.25, 5.6)
        ctx.curve_to(3.25, 7.0, 2.95, 7.9, 2.45, 8.7)
        ctx.curve_to(2.05, 9.6, 1.2, 10.3, 0, 10.35)
        ctx.curve_to(-1.2, 10.3, -2.05, 9.6, -2.45, 8.7)
        ctx.curve_to(-2.95, 7.9, -3.25, 7.0, -3.25, 5.6)
        ctx.curve_to(-3.25, 3.7, -1.95, 2.35, 0, 2.35)
        ctx.close_path()
        path = ctx.copy_path()
        g = cairo.LinearGradient(-3.3, 0, 3.3, 0)
        g.add_color_stop_rgb(0, 0.58, 0.62, 0.70)
        g.add_color_stop_rgb(0.30, 1.0, 1.0, 1.0)
        g.add_color_stop_rgb(0.55, 0.93, 0.94, 0.96)
        g.add_color_stop_rgb(1, 0.55, 0.58, 0.66)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        g = cairo.LinearGradient(0, 2.3, 0, 5.0)                            # grey belly
        g.add_color_stop_rgba(0, 0.42, 0.45, 0.52, 0.85)
        g.add_color_stop_rgba(1, 0.42, 0.45, 0.52, 0.0)
        ctx.set_source(g)
        ctx.paint()
        ctx.new_path()                                                      # blue cheatline under the cockpit
        ctx.move_to(-3.4, 6.9)
        ctx.curve_to(-1.5, 6.1, 1.5, 6.1, 3.4, 6.9)
        ctx.line_to(3.4, 7.35)
        ctx.curve_to(1.5, 6.6, -1.5, 6.6, -3.4, 7.35)
        ctx.close_path()
        ctx.set_source_rgb(0.16, 0.36, 0.78)
        ctx.fill()
        ctx.restore()
        ctx.new_path()
        ctx.append_path(path)
        ctx.set_source_rgba(*navy, 0.95)
        ctx.set_line_width(lw * 1.2)
        ctx.stroke()
        # nose radome
        g = cairo.RadialGradient(-0.5, 5.4, 0.1, 0, 5.0, 1.75)
        g.add_color_stop_rgb(0, 0.92, 0.93, 0.95)
        g.add_color_stop_rgb(1, 0.60, 0.63, 0.70)
        ctx.new_path()
        ctx.arc(0, 5.0, 1.7, 0, TAU)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgba(*navy, 0.6)
        ctx.set_line_width(lw * 0.7)
        ctx.stroke()
        # cockpit windows on the hump
        for sg in (-1, 1):
            for j, (xa, xb) in enumerate(((0.12, 0.72), (0.82, 1.42), (1.52, 1.98))):
                ya, yb = 8.05 + 0.10 * j, 8.75 + 0.05 * j
                poly([(sg * xa, ya + 0.02), (sg * xb, ya + 0.12 * j), (sg * (xb - 0.08 * j), yb), (sg * xa, yb + 0.02)])
                g = cairo.LinearGradient(0, ya, 0.6, yb)
                g.add_color_stop_rgb(0, 0.06, 0.12, 0.22)
                g.add_color_stop_rgb(0.6, 0.20, 0.36, 0.55)
                g.add_color_stop_rgb(1, 0.55, 0.75, 0.92)
                finish(g)
        ctx.new_path()                                                       # specular on the hump
        ctx.save()
        ctx.translate(-1.2, 9.2)
        ctx.scale(1.0, 0.35)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 1.0)
        g.add_color_stop_rgba(0, 1, 1, 1, 0.75)
        g.add_color_stop_rgba(1, 1, 1, 1, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 1.0, 0, TAU)
        ctx.fill()
        ctx.restore()
        ctx.restore()
        # nose gear with the tow fitting
        poly([(-0.11, 0.7), (0.11, 0.7), (0.11, 2.5 - dip), (-0.11, 2.5 - dip)])
        finish((0.70, 0.72, 0.76))
        for tx in (-0.42, 0.42):
            self.tire(ctx, tx, st * 1.2, t, R, lw, small=True)
        poly([(-0.30, 0.85), (0.30, 0.85), (0.30, 1.15), (-0.30, 1.15)])
        finish((0.95, 0.75, 0.15))
        ctx.restore()
        self._jet_scale = s

    def draw_roll_fx(self, ctx, d, R):
        """Once the jet rolls: tire dust kicked up and speed streaks on the runway, growing with the speed."""
        z = ZJ - R
        v = ROLL_A * d                                                      # m/s
        ctx.save()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for j, x in enumerate((-5.4, -1.9, 0.0, 1.9, 5.4)):
            for q in range(4):
                h1 = hash1(j * 7 + q, 2.0)
                x0, y0 = proj(x + (h1 - 0.5) * 1.2, 0.05, z - 0.3)
                x1, y1 = proj(x + (h1 - 0.5) * 1.2, 0.05, max(6.0, z - 0.3 - (0.5 + 0.9 * h1) * v))
                ctx.move_to(x0, y0)
                ctx.line_to(x1, y1)
                ctx.set_source_rgba(1, 0.95, 0.85, min(0.55, 0.06 * v))
                ctx.set_line_width(3 + 3 * h1)
                ctx.stroke()
            px, py = proj(x, 0.3, z - 0.5)
            rr = (20 + 22 * v) * (0.8 + 0.4 * hash1(j, 9.0))
            g = cairo.RadialGradient(px, py, 0, px, py, rr)
            g.add_color_stop_rgba(0, 0.90, 0.82, 0.68, min(0.5, 0.08 * v))
            g.add_color_stop_rgba(1, 0.90, 0.82, 0.68, 0)
            ctx.set_source(g)
            ctx.arc(px, py, rr, 0, TAU)
            ctx.fill()
        ctx.restore()

    def engine(self, ctx, ex, ey, t, lw, navy):
        ctx.new_path()                                                       # pylon
        ctx.move_to(ex - 0.25, ey + 1.1)
        ctx.line_to(ex + 0.25, ey + 1.1)
        ctx.line_to(ex + 0.18, ey + 2.6)
        ctx.line_to(ex - 0.18, ey + 2.6)
        ctx.close_path()
        ctx.set_source_rgb(0.80, 0.82, 0.86)
        ctx.fill_preserve()
        ctx.set_source_rgba(*navy, 0.95)
        ctx.set_line_width(lw)
        ctx.stroke()
        g = cairo.LinearGradient(ex - 1.4, ey + 1.4, ex + 1.4, ey - 1.4)
        g.add_color_stop_rgb(0, 1.0, 1.0, 1.0)
        g.add_color_stop_rgb(0.5, 0.82, 0.84, 0.88)
        g.add_color_stop_rgb(1, 0.50, 0.53, 0.60)
        ctx.new_path()
        ctx.arc(ex, ey, 1.38, 0, TAU)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgba(*navy, 0.95)
        ctx.set_line_width(lw)
        ctx.stroke()
        g = cairo.RadialGradient(ex, ey, 0.2, ex, ey, 1.12)
        g.add_color_stop_rgb(0, 0.30, 0.32, 0.36)
        g.add_color_stop_rgb(1, 0.05, 0.06, 0.08)
        ctx.arc(ex, ey, 1.12, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        ang = 0.9 * t + ex                                                   # fan windmilling in the breeze
        ctx.set_line_width(0.07)
        ctx.set_source_rgba(0.62, 0.65, 0.70, 0.9)
        for b in range(18):
            a = ang + b * TAU / 18
            ctx.move_to(ex + 0.25 * math.cos(a), ey + 0.25 * math.sin(a))
            ctx.line_to(ex + 1.05 * math.cos(a + 0.25), ey + 1.05 * math.sin(a + 0.25))
        ctx.stroke()
        g = cairo.RadialGradient(ex - 0.08, ey + 0.08, 0.02, ex, ey, 0.32)
        g.add_color_stop_rgb(0, 1.0, 1.0, 1.0)
        g.add_color_stop_rgb(1, 0.45, 0.48, 0.55)
        ctx.arc(ex, ey, 0.30, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        ctx.set_source_rgba(0.1, 0.1, 0.12, 0.8)                             # spinner swirl mark
        ctx.set_line_width(0.05)
        ctx.arc(ex, ey, 0.17, ang * 1.0, ang * 1.0 + 2.2)
        ctx.stroke()
        ctx.set_source_rgba(1, 1, 1, 0.6)
        ctx.set_line_width(0.09)
        ctx.arc(ex, ey, 1.28, 2.0, 3.0)
        ctx.stroke()

    def tire(self, ctx, x, st, t, R, lw, small=False):
        """A tire seen from the front: the sidewalls bulge and the tire squats as the pull rises; tread lines run
        down once the jet rolls."""
        r = 0.50 if small else 0.62
        hw = 0.20 if small else 0.24
        sq = 0.07 * clamp(st) ** 2
        top = 2 * r * (1 - sq)
        bul = hw * (1 + 0.45 * clamp(st) ** 2)
        ctx.new_path()
        ctx.move_to(x - hw * 0.85, top)
        ctx.curve_to(x - hw * 1.05, top, x - bul * 1.1, top * 0.55, x - bul, 0.05)
        ctx.line_to(x + bul, 0.05)
        ctx.curve_to(x + bul * 1.1, top * 0.55, x + hw * 1.05, top, x + hw * 0.85, top)
        ctx.close_path()
        g = cairo.LinearGradient(x - bul, 0, x + bul, 0)
        g.add_color_stop_rgb(0, 0.04, 0.04, 0.05)
        g.add_color_stop_rgb(0.35, 0.26, 0.27, 0.30)
        g.add_color_stop_rgb(1, 0.03, 0.03, 0.04)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.save()
        ctx.clip_preserve()
        ctx.set_source_rgba(0.45, 0.46, 0.50, 0.55)                         # tread grooves (move when rolling)
        ctx.set_line_width(0.035)
        off = (R / r) % 0.16
        y = top - off
        while y > 0:
            ctx.move_to(x - bul, y)
            ctx.line_to(x + bul, y)
            y -= 0.16
        ctx.stroke()
        ctx.restore()
        ctx.set_source_rgba(0.0, 0.0, 0.0, 0.95)
        ctx.set_line_width(lw)
        ctx.stroke()

    # ------------------------------------------------------------ rope and people
    def person_z(self, n, R):
        return Z1 + (n - 1) * SPACING - R

    def draw_rope_and_people(self, ctx, t, st, R, k, d):
        tow = proj(0, 1.0, ZJ - R)
        anchor = proj(0, HAND_Y, Z1 - R)
        # loose tail behind the anchor, lying on the runway toward the camera
        z0 = Z1 - R
        tail = [anchor]
        for j in range(1, 16):
            zz = z0 - j * 0.55
            tail.append(proj(0.25 * math.sin(j * 0.9 + 0.5), max(0.04, HAND_Y * (1 - j / 3.0)), zz))
        self.rope(ctx, tail, 12.0)
        people = self.people_at(t)
        # the taut rope from the jet to the anchor, then everybody far to near over it
        self.rope(ctx, [tow, anchor], 9.0, taut=st)
        for n, a in sorted(people, key=lambda p: -p[0]):
            self.person(ctx, n, a, t, st, R, k, d)

    def rope(self, ctx, pts, w, taut=0.0):
        ctx.new_path()
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        path = ctx.copy_path()
        ctx.set_source_rgb(0.20, 0.12, 0.05)
        ctx.set_line_width(w + 5)
        ctx.stroke()
        ctx.append_path(path)
        col = mix(hex_rgb("#E7B95C"), hex_rgb("#FF9A4A"), clamp(taut) ** 3 * 0.6)
        ctx.set_source_rgb(*col)
        ctx.set_line_width(w)
        ctx.stroke()
        ctx.append_path(path)
        ctx.set_source_rgba(1, 0.95, 0.8, 0.45)
        ctx.set_line_width(w * 0.3)
        ctx.stroke()

    def person(self, ctx, n, a, t, st, R, k, d):
        side = -1.0 if n % 2 else 1.0
        z = self.person_z(n, R)
        # running in from the side, then bracing on the rope
        run = 1.0 - ease_out(a, 2)
        X = side * (SIDE_X + 3.2 * run)
        fx, fy = proj(X, 0, z)
        h = 1.72 * (0.94 + 0.12 * hash1(n, 1.0)) * FOC / z
        hx, hy = proj(0, HAND_Y, z + 0.15)
        holding = a >= 1.0
        tj = JOIN[n - 1]
        grab = clamp((t - tj) / 0.25) if n > 1 else 1.0
        lean = 0.0
        if holding:
            lean = (0.10 + 0.20 * st) * ease_out(grab, 2) + 0.025 * math.sin(t * (2.3 + 0.4 * hash1(n, 2)) + n)
            if d > 0:
                lean += 0.10 * math.exp(-d / 0.5) * math.sin(d * 9.0)
        bob = 0.0 if holding else 0.06 * h * abs(math.sin(a * 9.0))
        shirt = SHIRTS[int(hash1(n, 3.1) * len(SHIRTS))]
        pants = PANTS[int(hash1(n, 4.7) * len(PANTS))]
        hair = HAIR[int(hash1(n, 5.3) * len(HAIR))]
        skin = SKIN[int(hash1(n, 6.9) * len(SKIN))]
        ink = (0.06, 0.05, 0.07)
        lw = max(1.2, 0.018 * h)
        ctx.save()                                                          # shadow
        ctx.translate(fx, fy)
        ctx.scale(1.0, 0.22)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 0.32 * h)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.38)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 0.32 * h, 0, TAU)
        ctx.fill()
        ctx.restore()
        ctx.save()
        ctx.translate(fx, fy - bob)
        ctx.rotate(side * lean)
        # hands target in this rotated frame
        dx, dy = hx - fx, hy - (fy - bob)
        ca, sa = math.cos(-side * lean), math.sin(-side * lean)
        tx, ty = dx * ca - dy * sa, dx * sa + dy * ca
        # legs (braced: the outer leg reaches out)
        stride = 0.0 if holding else 0.10 * math.sin(a * 18.0)
        for lx, fxo in ((-0.07, -0.13 + stride), (0.07, 0.13 - stride)):
            ctx.move_to(lx * h, -0.48 * h)
            ctx.line_to((fxo + side * 0.05) * h, -0.02 * h)
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(0.13 * h)
        ctx.stroke()
        for lx, fxo in ((-0.07, -0.13 + stride), (0.07, 0.13 - stride)):
            ctx.move_to(lx * h, -0.48 * h)
            ctx.line_to((fxo + side * 0.05) * h, -0.02 * h)
        ctx.set_source_rgb(*pants)
        ctx.set_line_width(0.10 * h)
        ctx.stroke()
        # torso (seen from behind)
        rounded_rect(ctx, -0.15 * h, -0.82 * h, 0.30 * h, 0.38 * h, 0.07 * h)
        g = cairo.LinearGradient(-0.15 * h, 0, 0.15 * h, 0)
        g.add_color_stop_rgb(0, *darken(shirt, 0.35))
        g.add_color_stop_rgb(0.35, *lighten(shirt, 0.18))
        g.add_color_stop_rgb(1, *darken(shirt, 0.40))
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(lw)
        ctx.stroke()
        # arms reach to the rope
        sh = ((-0.13 * h, -0.76 * h), (0.13 * h, -0.76 * h))
        if holding:
            hands = ((tx - 0.03 * h, ty), (tx + 0.03 * h, ty + 0.05 * h))
        else:
            sw = math.sin(a * 18.0)
            hands = ((-0.20 * h, -0.52 * h + 0.06 * h * sw), (0.20 * h, -0.52 * h - 0.06 * h * sw))
        for (sx, sy), (ux, uy) in zip(sh, hands):
            ctx.move_to(sx, sy)
            ctx.line_to(ux, uy)
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(0.10 * h)
        ctx.stroke()
        for (sx, sy), (ux, uy) in zip(sh, hands):
            ctx.move_to(sx, sy)
            ctx.line_to(ux, uy)
        ctx.set_source_rgb(*skin)
        ctx.set_line_width(0.07 * h)
        ctx.stroke()
        for (sx, sy), (ux, uy) in zip(sh, hands):                          # sleeves
            ctx.move_to(sx, sy)
            ctx.line_to(sx + (ux - sx) * 0.3, sy + (uy - sy) * 0.3)
        ctx.set_source_rgb(*shirt)
        ctx.set_line_width(0.085 * h)
        ctx.stroke()
        # head: back of the head (hair), ears
        for sg in (-1, 1):
            ctx.arc(sg * 0.068 * h, -0.885 * h, 0.018 * h, 0, TAU)
            ctx.set_source_rgb(*skin)
            ctx.fill()
        ctx.arc(0, -0.895 * h, 0.072 * h, 0, TAU)
        g = cairo.RadialGradient(-0.025 * h, -0.92 * h, 0.01 * h, 0, -0.895 * h, 0.075 * h)
        g.add_color_stop_rgb(0, *lighten(hair, 0.35))
        g.add_color_stop_rgb(1, *darken(hair, 0.2))
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(*ink)
        ctx.set_line_width(lw)
        ctx.stroke()
        ctx.restore()
        if n > 1 and 0 <= t - tj < 0.35:                                    # grab flash on the rope
            u = (t - tj) / 0.35
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, hx, hy, 0.5 * h, (1.0, 0.85, 0.5), 0.45 * (1 - u))
            ctx.restore()

    # ------------------------------------------------------------ text: question / why, counter, gauge
    def draw_question(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 880.0, 96.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 215, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 215 + sz * 1.08, sz, AMBER, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=14, shadow=7)
        if d > 0.06:
            a = ramp(d, 0.06, 0.22)
            sz = self._fit(font, self.WHY, 900.0, 70.0)
            font.draw(ctx, self.WHY[0], self.HX, 215, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            font.draw(ctx, self.WHY[1], self.HX, 215 + sz * 1.2, sz, GOLD, anchor="c", alpha=a, stroke=INK,
                      stroke_w=12, shadow=6)

    def draw_counter(self, ctx, font, t, d):
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.07 + 0.09 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, AMBER, ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.22 * ease_out_back(clamp(d / 0.35)) - 0.06 * ramp(d, 0.35, 0.8)
            col = GOLD
        y = 500.0
        ctx.save()
        ctx.translate(self.HX, y - 60)
        ctx.scale(pop, pop)
        if d >= 0:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, 0, 0, 330, (1.0, 0.75, 0.3), 0.5 * (0.5 + 0.5 * math.exp(-d / 0.4)))
            ctx.restore()
        font.draw(ctx, f"{n:,}", 0, 60, 160.0, col, anchor="c", stroke=INK, stroke_w=16, shadow=8)
        unit = self.UNIT[0] if n == 1 else self.UNIT[1]
        font.draw(ctx, unit, 0, 60 + 70, 54, CREAM, anchor="c", stroke=INK, stroke_w=10, tracking=3.0)
        ctx.restore()

    def draw_gauge(self, ctx, t, st, d, k):
        """The one gauge: rope tension against the jet's rolling resistance (red line). No numbers on it."""
        cx, cy, r = 838.0, 760.0, 98.0
        a0, a1 = math.radians(150), math.radians(390)
        vmax = 1.25

        def ang(v):
            return a0 + (a1 - a0) * clamp(v / vmax)
        v = st
        if d < 0:
            v += (0.004 + 0.012 * st ** 6) * math.sin(t * 37.0) + 0.02 * self.kick(t) * st
        else:
            v = min(1.06, 1.0 + 0.02 * ease_out(clamp(d / 0.3))) + 0.05 * math.exp(-d / 0.25) * math.sin(d * 30)
        pop = 1.0 + 0.04 * self.kick(t) + (0.10 * math.exp(-d / 0.3) if d >= 0 else 0.0)
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(pop, pop)
        ctx.arc(6, 10, r + 16, 0, TAU)                                        # drop shadow
        ctx.set_source_rgba(0, 0, 0, 0.35)
        ctx.fill()
        g = cairo.LinearGradient(-r, -r, r, r)                                # steel bezel
        g.add_color_stop_rgb(0, 0.95, 0.96, 0.98)
        g.add_color_stop_rgb(0.5, 0.55, 0.58, 0.64)
        g.add_color_stop_rgb(1, 0.25, 0.27, 0.32)
        ctx.arc(0, 0, r + 14, 0, TAU)
        ctx.set_source(g)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.05, 0.06, 0.09)
        ctx.set_line_width(4)
        ctx.stroke()
        hotk = clamp((st - 0.8) / 0.2) if d < 0 else 1.0
        g = cairo.RadialGradient(-20, -30, 10, 0, 0, r)
        g.add_color_stop_rgb(0, 1.0, 1.0, 0.98)
        g.add_color_stop_rgb(1, *mix((0.80, 0.83, 0.86), (1.0, 0.78, 0.62), hotk))
        ctx.arc(0, 0, r, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        ctx.new_path()                                                        # red zone: the jet rolls past here
        ctx.arc(0, 0, r - 14, ang(1.0), ang(vmax))
        ctx.set_source_rgb(0.90, 0.16, 0.14)
        ctx.set_line_width(20)
        ctx.stroke()
        ctx.set_line_width(4)
        ctx.set_source_rgb(0.12, 0.13, 0.16)
        for i in range(11):
            aa = ang(vmax * i / 10)
            ri = r - (26 if i % 5 == 0 else 18)
            ctx.move_to(ri * math.cos(aa), ri * math.sin(aa))
            ctx.line_to((r - 6) * math.cos(aa), (r - 6) * math.sin(aa))
        ctx.stroke()
        aa = ang(v)                                                           # needle
        ctx.save()
        ctx.translate(3, 4)
        ctx.move_to(-14 * math.cos(aa), -14 * math.sin(aa))
        ctx.line_to((r - 16) * math.cos(aa), (r - 16) * math.sin(aa))
        ctx.set_source_rgba(0, 0, 0, 0.3)
        ctx.set_line_width(8)
        ctx.stroke()
        ctx.restore()
        ctx.move_to(-14 * math.cos(aa), -14 * math.sin(aa))
        ctx.line_to((r - 16) * math.cos(aa), (r - 16) * math.sin(aa))
        ctx.set_source_rgb(*mix((0.95, 0.45, 0.10), (0.95, 0.10, 0.08), hotk))
        ctx.set_line_width(7)
        ctx.stroke()
        g = cairo.RadialGradient(-3, -3, 1, 0, 0, 13)
        g.add_color_stop_rgb(0, 0.9, 0.9, 0.95)
        g.add_color_stop_rgb(1, 0.2, 0.22, 0.27)
        ctx.arc(0, 0, 12, 0, TAU)
        ctx.set_source(g)
        ctx.fill()
        ctx.save()                                                            # glass glint
        ctx.set_operator(cairo.OPERATOR_ADD)
        ctx.new_path()
        ctx.arc(0, 0, r - 4, math.radians(200), math.radians(260))
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(9)
        ctx.stroke()
        if hotk > 0.01:
            glow(ctx, 0, 0, r * 1.6, (1.0, 0.35, 0.15), 0.25 * hotk * (0.7 + 0.3 * math.sin(t * (6 + 10 * k))))
        ctx.restore()
        ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Each new person: running footsteps, the grab (rope creak, pitch rising), a gauge tick and, as the pull
        builds, a low groan from the jet's gear."""
        side = -1.0 if (i + 1) % 2 else 1.0
        out = []
        for j, dt in enumerate((-0.40, -0.27, -0.14)):
            if t + dt > 0.02:
                out.append((au.tick(700 + 300 * j + 500 * k, 0.03), 0.10 + 0.08 * k, 0.4 * side, dt))
        f = 150.0 * 2 ** (1.3 * k)
        out.append((au.glide(f * 1.45, f, 0.32, decay=0.14, harm=0.9), 0.16 + 0.16 * k, 0.2 * side, 0.0))
        out.append((au.tick(2200 + 1600 * k, 0.04), 0.10 + 0.06 * k, 0.5, 0.02))
        if k > 0.25:
            out.append((au.glide(75 + 70 * k, 58, 0.45, decay=0.22, harm=0.7), 0.10 + 0.30 * k, -0.1, 0.05))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        au.place(fx, au.glide(180, 90, 0.5, decay=0.2, harm=0.9), T, 0.35)          # the gear lets go
        au.place(fx, au.boom(rng, 1.3, 110.0, 40.0), T, 0.45)
        n = int(1.7 * sr)
        tt = np.arange(n) / sr
        rum = au.noise(rng, 1.7, 40, 380) * np.minimum(1.0, tt / 0.6) * np.exp(-np.maximum(0, tt - 1.2) / 0.3)
        au.place(fx, rum, T + 0.05, 0.55)                                            # tires rolling
        wh = au.swept_noise(rng, 1.2, 600, 5000) * np.exp(-np.arange(int(1.2 * sr)) / sr / 0.35)
        au.place(fx, wh, T, 0.40)
        for j, m_ in enumerate((67, 71, 74, 79, 83)):
            au.place(fx, au.bell(au.hz(m_), 1.5), T + 0.05 + 0.07 * j, 0.12)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "They Keep Grabbing the Rope… When Will the Jumbo Jet Roll?"
        assert len(title) <= 60 and str(ANSWER) not in title
        desc = (
            "Over or under 50 people? Lock it in before the jet rolls \U0001F447\n"
            "A jumbo jet stands on the runway with a tow rope tied to its nose gear. One person pulls, then more "
            "people run in and grab the rope one at a time. The jet strains, the tires bulge and the tension gauge "
            "creeps toward its red line. The jet only rolls when the whole crowd out-pulls its rolling resistance.\n"
            f"The physics: rolling resistance = rolling coefficient x mass x g. Assumptions: a 747-size jet of "
            f"{JET_KG / 1000:.0f} t (about {JET_LB:,.0f} lb), a rolling coefficient of {CRR} for aircraft tires on "
            f"dry concrete (typical values are 0.01 to 0.02), and {PULL_N:.0f} N (about {PULL_N * N2LB:.0f} lb) of "
            f"steady pull per person. That gives {F_ROLL:,.0f} N (about {F_ROLL * N2LB:,.0f} lb) of rolling "
            "resistance. The jet rolls once the crowd's total pull beats that resistance. Brakes off, a level runway, no wind and "
            "every pull lined up with the rope. Getting a parked jet started can take more than this, and once it "
            "moves the roll is shown sped up.\n"
            "Made by Predixel: I picked the jet, the runway and the pull per person. A coded 2D animation of a "
            "physics calculation. No footage, samples or stock media.\n"
            "#physics #simulation #satisfying")
        return dict(
            title=title,
            description=desc,
            tags=["plane pull", "jumbo jet", "747", "rolling resistance", "tug of war", "how many people",
                  "airplane", "physics", "physics simulation", "prediction", "satisfying", "made with code",
                  "simulation", "friction"],
            pinned_comment="Over or under 50 people? \U0001F447 And what should the crowd try to pull next?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon jet, rope and simple "
                                              "figures seen from behind; nothing realistic that could be mistaken "
                                              "for real people, places or events.",
            answer=ANSWER,
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
