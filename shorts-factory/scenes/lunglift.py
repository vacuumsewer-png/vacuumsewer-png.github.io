"""LUNG LIFT (SCALE family, gas pressure x area): how many breaths lift the rear of a monster truck?

Rear view of a generic 5,400 kg monster truck in a dirt lot. Its rear lifting beam rests on a flat rescue lift bag on a
timber crib. Kids blow into the bag's hose (a one-way valve keeps the air in), first one kid, then more join. Every
breath pumps the bag a little: the squashed rear tires slowly unload, the rear end bobs and rocks at each batch, and
the wheels only leave the ground when the honest pressure x area balance says so (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * truck 5,400 kg, 46% of it on the rear axle: 24,368 N. Wheelbase 3.3 m. The bag pushes on a lifting beam 1.7 m
    behind the rear axle, the front tires are the pivot, so the bag must carry 24,368 x 3.3 / 5.0 = 16,083 N to lift;
  * the rear axle is chained to the frame (body and wheels rise together). The rear tires are squashed 6 cm under
    the load and spring back as the bag takes it over (linear tire spring). Rise at the beam = rise at the axle x 5.0/3.3;
  * bag: flat 2.4 m x 1.6 m, starts squashed 4 cm thick with 152 L of air at room pressure. Pillow model: when it is h
    thick its edges roll up into half-round sides of diameter h, so the flat top touching the beam plate is
    (2.4 - h) x (1.6 - h) and the volume is that patch x h plus the rounded edges and corners;
  * every breath adds 1.5 L of room air (101.3 kPa). Bag gauge p = 101.3 kPa x (air / volume - 1) (isothermal);
    the bag pushes with p x contact area. A kid blowing hard can hold about 6 kPa gauge (adults peak at 8-14 kPa),
    the code asserts the bag never needs more;
  * ANSWER = breaths until the rear tires clear the ground by 2.5 cm (1 inch), from the step-by-step balance.
Motion on screen is drawn 3.5 times larger (real moves are a few centimeters). The kids' bobbing, the rocking and the
hose kicks are for show, the counter and the lift come from the model. Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G, PATM = 9.81, 101325.0
M_TRUCK, REAR_SHARE, WB, ARM = 5400.0, 0.46, 3.3, 1.7
W_REAR = M_TRUCK * REAR_SHARE * G
F_LIFT = W_REAR * WB / (WB + ARM)          # bag force that unloads the rear tires completely
K_BEAM = (WB + ARM) / WB                    # beam rise / axle rise
BAG_A, BAG_B, H0 = 2.4, 1.6, 0.04
DELTA, GAP = 0.06, 0.025
BREATH = 1.5e-3
P_KID = 6000.0


def area(h):
    return (BAG_A - h) * (BAG_B - h)


def volume(h):
    return area(h) * h + (math.pi * h * h / 8.0) * 2.0 * (BAG_A + BAG_B - 2.0 * h) + math.pi * h ** 3 / 6.0


N0 = volume(H0)


def _bisect(f, lo, hi, it=60):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def state(b):
    """Axle rise a (m) and bag gauge pressure p (Pa) after b breaths (b may be fractional)."""
    n = N0 + BREATH * b

    def press(a):
        return PATM * (n / volume(H0 + K_BEAM * a) - 1.0)

    g1 = lambda a: press(a) * area(H0 + K_BEAM * a) - F_LIFT * a / DELTA
    if g1(DELTA) <= 0:
        a = _bisect(g1, 0.0, DELTA)
    else:
        a = _bisect(lambda a: press(a) * area(H0 + K_BEAM * a) - F_LIFT, DELTA, 0.5)
    return a, press(a)


ANSWER = next(b for b in range(1, 5000) if state(b)[0] - DELTA >= GAP)
A_ANS, P_ANS = state(ANSWER)
LIFTOFF = next(b for b in range(1, 5000) if state(b)[0] > DELTA)
assert P_ANS < P_KID and max(state(b)[1] for b in range(0, ANSWER + 1, 7)) < P_KID
assert F_LIFT / area(H0 + K_BEAM * (DELTA + GAP)) < P_KID      # the lift is possible under a kid's 6 kPa
assert state(ANSWER - 1)[0] - DELTA < GAP

T_REVEAL = 23.0
T_TOTAL = 24.2
S = 180.0                         # px per metre
GY = 1440.0                       # where the truck's tires touch the ground
XC = 590.0                        # truck center
EXAG = 3.5
R_T = 0.84                        # tire radius (66 inch tires)
TW = 1.1                          # tire width
TRACK = 2.6                       # tire center to tire center
CRIB_Y = 1466.0                   # crib base (a little nearer the camera than the truck)
CRIB_H = 0.74
PUFFS = (-0.05, 2.5, 5.3, 7.6, 9.7, 11.6, 13.4, 15.0, 16.5, 17.8, 19.0, 20.1, 21.0, 21.8, 22.45)
KID_IN = (0.0, 3.6, 7.0, 10.4, 14.2)

BODY, BODY_HI, BODY_LO = hex_rgb("#7B3FE4"), hex_rgb("#B58CFF"), hex_rgb("#3A1679")
LIME, LIME_LO = hex_rgb("#B6F23A"), hex_rgb("#5E8E0C")
RUB, RUB_HI = hex_rgb("#1B1C22"), hex_rgb("#4A4D58")
BAG, BAG_HI, BAG_LO = hex_rgb("#FF5A1F"), hex_rgb("#FFB074"), hex_rgb("#A82A06")
WOOD, WOOD_HI, WOOD_LO = hex_rgb("#C98A4B"), hex_rgb("#EDBB7C"), hex_rgb("#7A4A1E")
STEEL, STEEL_HI, STEEL_LO = hex_rgb("#9AA3AE"), hex_rgb("#E1E6EC"), hex_rgb("#4D5560")
HOSE = hex_rgb("#1FB7A6")
SKINS = (hex_rgb("#E0A57A"), hex_rgb("#A8693F"), hex_rgb("#F1C19A"), hex_rgb("#7A4A2A"), hex_rgb("#C98B5E"))
SHIRTS = (hex_rgb("#FF3D7F"), hex_rgb("#2F8CFF"), hex_rgb("#FFC61A"), hex_rgb("#22C55E"), hex_rgb("#FF7A1A"))
HAIRS = (hex_rgb("#2B1A12"), hex_rgb("#0E0E12"), hex_rgb("#7A3E14"), hex_rgb("#1A120C"), hex_rgb("#4A2A14"))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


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
    ctx.scale(max(rx, 0.01), max(ry, 0.01))
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def rrect(ctx, x, y, w, h, r):
    r = max(0.0, min(r, w / 2, h / 2))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def ink(ctx, w, a=1.0):
    ctx.set_source_rgba(*INK, a)
    ctx.set_line_width(w)
    ctx.stroke()


def bob_shape(u):
    if u <= 0 or u > 2.0:
        return 0.0
    return math.exp(-u / 0.38) * math.sin(TAU * u / 0.55) * min(1.0, u / 0.04)


class Scene(ScaleScene):
    QUESTION = ("HOW MANY BREATHS", "TO LIFT THIS TRUCK?")
    UNIT = ("BREATH", "BREATHS")
    WHY = ("A WEAK PUSH ON A HUGE BAG", "ADDS UP TO TONS OF LIFT")
    END = "NAILED IT? KEEP YOUR STREAK"
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 41
    HX = 475.0
    EQ = ((50, -16.0), (120, -10.0), (250, -5.0), (500, 0.0), (900, 0.5), (3000, 1.5), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, _ = schedule(self.answer, self.T_REV, dt0=0.42, dt1=0.16)
        cs = [1]
        for te in self.ev_t[1:-1]:
            u = te / self.T_REV
            cs.append(min(ANSWER - 1, max(cs[-1] + 1, int(round(ANSWER * u ** 2.1)))))
        self.ev_c = cs + [ANSWER]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        assert max(pre) < ANSWER and self.ev_c[-1] == ANSWER
        bs = np.arange(0, ANSWER + 1)
        self.tab = np.array([state(b) for b in bs])
        self.stats = self.base_drama(
            truck_kg=M_TRUCK, rear_share=REAR_SHARE, rear_axle_n=round(W_REAR), wheelbase_m=WB, beam_behind_axle_m=ARM,
            bag_force_to_lift_n=round(F_LIFT), bag_flat_m=[BAG_A, BAG_B], bag_start_thick_m=H0,
            bag_start_air_l=round(1000 * N0, 1), breath_l=1000 * BREATH, kid_max_gauge_pa=P_KID,
            tire_squash_m=DELTA, clearance_m=GAP, liftoff_breath=LIFTOFF,
            gauge_at_answer_pa=round(P_ANS), contact_m2_at_answer=round(area(H0 + K_BEAM * A_ANS), 3),
            clearance_one_less_m=round(state(ANSWER - 1)[0] - DELTA, 4),
            gauge_at_last_count_pa=round(state(pre[-1])[1]), puffs_s=list(PUFFS), exaggeration=EXAG,
            note="answer = first breath count where the rear tires clear 2.5 cm, isothermal pillow-bag balance")

    # ------------------------------------------------------------ motion
    def rise(self, b):
        b = clamp(b, 0.0, float(ANSWER))
        i = min(int(b), ANSWER - 1)
        f = b - i
        return lerp(self.tab[i][0], self.tab[i + 1][0], f), lerp(self.tab[i][1], self.tab[i + 1][1], f)

    def puff(self, t):
        """(body bob, roll, hose kick) from the batches of breaths so far."""
        if t >= self.T_REV:
            return 0.0, 0.0, 0.0
        bob = roll = kick = 0.0
        npf = len(PUFFS)
        for i, t0 in enumerate(PUFFS):
            u = t - t0
            if u <= 0 or u > 2.0:
                continue
            w = 0.55 + 0.45 * i / (npf - 1)
            sg = 1.0 if i % 2 == 0 else -1.0
            bob += w * bob_shape(u)
            roll += w * sg * 0.10 * math.exp(-u / 0.6) * math.sin(TAU * u / 0.8)
            kick += w * math.exp(-u / 0.25) * math.sin(TAU * u / 0.3)
        return bob, roll, kick

    def pose(self, t):
        """Axle rise drawn (px), tire squash drawn (px), tire lift (px), roll, bag thickness drawn (px)."""
        d = t - self.T_REV
        a, _ = self.rise(self.count_f(t))
        bob, roll, _ = self.puff(t)
        if d >= 0:
            extra = 1.0 * GAP * ease_out_back(clamp(d / 0.5), 1.6)
            a = A_ANS + extra
            roll = 0.012 * math.sin(d * 8.0) * math.exp(-d / 0.6)
            bob = 0.0
        k = self.progress(t)
        trem = (0.6 + 2.0 * k ** 3) * math.sin(t * 43.0) * k if d < 0 else 0.0
        rise_px = EXAG * a * S + 66.0 * bob + trem
        squash = max(0.0, EXAG * (DELTA - a) * S - 30.0 * bob)
        lift = max(0.0, EXAG * (a - DELTA) * S)
        bag = H0 * S + EXAG * K_BEAM * a * S * 0.55 + 38.0 * max(0.0, bob)
        return rise_px, squash, lift, roll, bag

    def kids(self, t):
        return sum(1 for x in KID_IN if t >= x - 0.2)

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        rise, squash, lift, roll, bag = self.pose(t)
        bob, _, kick = self.puff(t)
        zoom = 1.0 + 0.09 * ease_out(clamp(t / self.T_REV), 1.4) + 0.05 * (1 - ease_out(clamp(t / 0.7), 2))
        shake = 1.0 * k * k + 3.0 * abs(bob) * k + (9.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        cx, cy = 560.0, 1240.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 51.0), cy + shake * math.cos(t * 39.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_bg(ctx, t, k)
        self.draw_truck(ctx, t, k, rise, squash, lift, roll, d)
        self.draw_crib_bag(ctx, t, k, rise, bag, d)
        self.draw_hose_kids(ctx, t, k, bag, kick, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, XC, 1300, 950, (1.0, 0.95, 0.8), 0.42 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    # ------------------------------------------------------------ backdrop
    def draw_bg(self, ctx, t, k):
        hz_y = 1150.0
        top = mix(hex_rgb("#3E8FD8"), hex_rgb("#D9623B"), k)
        mid = mix(hex_rgb("#A9D8F5"), hex_rgb("#FFC07A"), k)
        ctx.set_source(lin(0, 0, 0, hz_y, ((0, top), (1, mid))))
        ctx.rectangle(-200, -200, W + 400, hz_y + 210)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, 980 - 120 * k, 520, mix((0.9, 0.95, 1.0), (1.0, 0.7, 0.35), k), 0.20 + 0.30 * k)
        ctx.restore()
        # distant stands of the dirt arena
        for row in range(3):
            y0 = hz_y - 120 + row * 40
            ctx.set_source_rgb(*mix(mix(hex_rgb("#5D7FA6"), hex_rgb("#8C5A6E"), k), (0.2, 0.2, 0.3), 0.15 * row))
            ctx.rectangle(-200, y0, W + 400, 44)
            ctx.fill()
            for j in range(40):
                x = -150 + j * 34 + (row * 17) % 34
                ctx.set_source_rgba(1, 1, 1, 0.10 + 0.05 * ((j * 7 + row) % 3))
                ctx.rectangle(x, y0 + 8, 14, 10)
                ctx.fill()
        ctx.set_source_rgb(*mix(hex_rgb("#2E3B52"), hex_rgb("#4A2E38"), k))
        ctx.rectangle(-200, hz_y - 4, W + 400, 10)
        ctx.fill()
        # dirt
        ctx.set_source(lin(0, hz_y, 0, H, ((0, mix(hex_rgb("#B98A5A"), hex_rgb("#C9874E"), k)),
                                          (1, mix(hex_rgb("#6B4628"), hex_rgb("#6E3A1E"), k)))))
        ctx.rectangle(-200, hz_y + 6, W + 400, H - hz_y + 200)
        ctx.fill()
        ctx.set_source_rgba(0.25, 0.15, 0.07, 0.18)
        for j in range(9):                                   # tire tracks fanning toward the camera
            x0 = 120 + 110 * j
            ctx.move_to(540 + (x0 - 540) * 0.35, hz_y + 8)
            ctx.line_to(540 + (x0 - 540) * 1.9, H + 100)
            ctx.set_line_width(10)
            ctx.stroke()
        rng = np.random.default_rng(3)
        for _ in range(70):
            x, y = rng.uniform(-100, 1180), rng.uniform(hz_y + 20, H)
            r = rng.uniform(2, 6) * (0.5 + (y - hz_y) / 700)
            ell(ctx, x, y, r * 1.6, r)
            ctx.set_source_rgba(0.3, 0.18, 0.08, 0.35)
            ctx.fill()

    # ------------------------------------------------------------ truck (rear view)
    def tire(self, ctx, xc, cy, squash, lift, k):
        r = R_T * S
        w = TW * S
        bottom = GY - lift
        top = cy - r
        bul = 1.2 * squash
        x0, x1 = xc - w / 2, xc + w / 2
        ctx.new_path()
        ctx.move_to(x0 + 18, top)
        ctx.line_to(x1 - 18, top)
        ctx.curve_to(x1 + 2, top, x1 + 4, top + 30, x1 + 4, top + 60)
        ctx.line_to(x1 + 4, bottom - 50)
        ctx.curve_to(x1 + 4 + bul, bottom - 30, x1 + bul, bottom, x1 - 22, bottom)
        ctx.line_to(x0 + 22, bottom)
        ctx.curve_to(x0 - bul, bottom, x0 - 4 - bul, bottom - 30, x0 - 4, bottom - 50)
        ctx.line_to(x0 - 4, top + 60)
        ctx.curve_to(x0 - 4, top + 30, x0 - 2, top, x0 + 18, top)
        ctx.close_path()
        ctx.set_source(lin(x0, 0, x1, 0, ((0, RUB_HI), (0.35, RUB), (0.7, hex_rgb("#101116")), (1, RUB_HI))))
        ctx.fill_preserve()
        ink(ctx, 6)
        # tread lugs (chevrons seen from behind)
        ctx.save()
        rrect(ctx, x0 + 6, top + 6, w - 12, bottom - top - 12, 26)
        ctx.clip()
        n = 11
        for j in range(n):
            y = top + 18 + (bottom - top - 30) * j / (n - 1)
            for side in (-1, 1):
                ctx.move_to(xc, y + 10)
                ctx.line_to(xc + side * w * 0.42, y - 6)
                ctx.line_to(xc + side * w * 0.42, y + 8)
                ctx.line_to(xc, y + 24)
                ctx.close_path()
                ctx.set_source_rgba(*RUB_HI, 0.55)
                ctx.fill()
        ctx.restore()
        ctx.set_source_rgba(1, 1, 1, 0.10)
        rrect(ctx, x0 + 10, top + 14, 16, bottom - top - 40, 8)
        ctx.fill()

    def draw_truck(self, ctx, t, k, rise, squash, lift, roll, d):
        r = R_T * S
        cy_t = GY - (R_T - EXAG * DELTA) * S - rise     # tire centers
        # ground shadow
        ctx.set_source(rad(XC, GY + 4, 560, ((0, (0.1, 0.06, 0.03)), (1, (0.1, 0.06, 0.03)))))
        ell(ctx, XC, GY + 6, 520 - 0.15 * lift, 30)
        ctx.set_source_rgba(0.12, 0.07, 0.03, 0.45 - 0.002 * lift)
        ctx.fill()
        if lift > 0.5 and d >= 0:                          # daylight under the tires (after the reveal)
            for side in (-1, 1):
                x = XC + side * TRACK / 2 * S
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                ctx.set_source_rgba(1.0, 0.92, 0.65, min(1.0, 0.15 * lift))
                rrect(ctx, x - TW * S / 2 - 6, GY - lift, TW * S + 12, lift + 2, 3)
                ctx.fill()
                ctx.restore()
                ell(ctx, x, GY + 4, TW * S * (0.55 - 0.004 * lift), 9)       # contact shadow left behind on the dirt
                ctx.set_source_rgba(0.08, 0.04, 0.02, 0.75)
                ctx.fill()
        for i, t0 in enumerate(PUFFS):                     # dust kicked up at the tires by each puff batch
            u = t - t0
            if 0 < u < 0.9 and d < 0:
                rng = np.random.default_rng(70 + i)
                for side in (-1, 1):
                    x = XC + side * TRACK / 2 * S
                    for _ in range(9):
                        vx, vy = rng.uniform(0.3, 1.0) * side * 140, rng.uniform(30, 90)
                        px = x + side * TW * S * 0.45 + vx * u
                        py = GY - 6 - vy * u + 60 * u * u
                        rr = 10 + 30 * u
                        ell(ctx, px, py, rr, rr * 0.7)
                        ctx.set_source_rgba(0.85, 0.66, 0.45, 0.55 * (1 - u / 0.9))
                        ctx.fill()
        ctx.save()
        ctx.translate(XC, GY)
        ctx.rotate(roll)
        ctx.translate(-XC, -GY)
        # axle housing and differential
        ay = cy_t
        ctx.set_source(lin(0, ay - 26, 0, ay + 26, ((0, STEEL_HI), (0.5, STEEL), (1, STEEL_LO))))
        rrect(ctx, XC - TRACK / 2 * S, ay - 22, TRACK * S, 44, 20)
        ctx.fill_preserve()
        ink(ctx, 5)
        ell(ctx, XC, ay + 6, 70, 60)
        ctx.set_source(rad(XC, ay + 6, 70, ((0, STEEL_HI), (1, STEEL_LO)), -20, -22))
        ctx.fill_preserve()
        ink(ctx, 5)
        # body
        bb = cy_t - 0.55 * S                              # body bottom (frame)
        bt = bb - 1.55 * S                                # body top
        bw = 2.5 * S
        # frame rails and coilovers
        for side in (-1, 1):
            x = XC + side * 0.62 * S
            ctx.set_source_rgb(*hex_rgb("#26262C"))
            ctx.rectangle(x - 14, bb - 10, 28, ay - bb + 10)
            ctx.fill()
            # chain axle-to-frame
            for j in range(6):
                yy = bb + 8 + j * (ay - bb - 16) / 5
                ell(ctx, x + side * 34, yy, 7, 10)
                ctx.set_source_rgb(*STEEL_HI)
                ctx.set_line_width(4)
                ctx.stroke()
            xs = XC + side * 0.98 * S
            ctx.set_source(lin(xs - 16, 0, xs + 16, 0, ((0, hex_rgb("#8A2BE2")), (0.5, LIME), (1, LIME_LO))))
            rrect(ctx, xs - 15, bb - 20, 30, ay - bb + 14, 10)
            ctx.fill_preserve()
            ink(ctx, 4)
            for j in range(7):
                yy = bb - 10 + j * (ay - bb) / 7
                ctx.move_to(xs - 20, yy)
                ctx.line_to(xs + 20, yy + 8)
                ctx.set_source_rgb(*LIME)
                ctx.set_line_width(5)
                ctx.stroke()
        # tires
        for side in (-1, 1):
            self.tire(ctx, XC + side * TRACK / 2 * S, cy_t, squash, lift, k)
        # body shell: bed + cab behind
        ctx.set_source(lin(0, bt - 1.0 * S, 0, bt, ((0, BODY_HI), (1, BODY))))
        rrect(ctx, XC - 0.95 * S, bt - 0.95 * S, 1.9 * S, 1.05 * S, 40)        # cab roof seen over the bed
        ctx.fill_preserve()
        ink(ctx, 6)
        ctx.set_source(lin(0, bt - 0.85 * S, 0, bt - 0.4 * S, ((0, hex_rgb("#9FD9FF")), (1, hex_rgb("#3A6E9E")))))
        rrect(ctx, XC - 0.75 * S, bt - 0.8 * S, 1.5 * S, 0.5 * S, 20)          # rear window
        ctx.fill_preserve()
        ink(ctx, 4)
        ctx.set_source(lin(0, bt, 0, bb, ((0, BODY_HI), (0.25, BODY), (1, BODY_LO))))
        rrect(ctx, XC - bw / 2, bt, bw, bb - bt, 34)
        ctx.fill_preserve()
        ink(ctx, 7)
        # fenders over the tires
        for side in (-1, 1):
            x = XC + side * TRACK / 2 * S
            ctx.move_to(x - 0.66 * S, bb + 4)
            ctx.curve_to(x - 0.6 * S, bb - 0.62 * S, x + 0.6 * S, bb - 0.62 * S, x + 0.66 * S, bb + 4)
            ctx.close_path()
            ctx.set_source(lin(0, bb - 0.6 * S, 0, bb, ((0, LIME), (1, LIME_LO))))
            ctx.fill_preserve()
            ink(ctx, 5)
        # tailgate detail: stripe and generic lights
        ctx.set_source_rgb(*LIME)
        ctx.rectangle(XC - bw / 2 + 24, bt + 0.55 * S, bw - 48, 18)
        ctx.fill()
        for side in (-1, 1):
            x = XC + side * (bw / 2 - 50)
            rrect(ctx, x - 26, bt + 30, 52, 92, 12)
            ctx.set_source(lin(0, bt + 30, 0, bt + 122, ((0, hex_rgb("#FF6A5E")), (1, hex_rgb("#9E0E12")))))
            ctx.fill_preserve()
            ink(ctx, 4)
        ctx.set_source_rgba(1, 1, 1, 0.22)
        rrect(ctx, XC - bw / 2 + 20, bt + 10, bw - 40, 16, 8)
        ctx.fill()
        # roll bar
        ctx.move_to(XC - 0.85 * S, bt + 4)
        ctx.line_to(XC - 0.7 * S, bt - 1.15 * S)
        ctx.line_to(XC + 0.7 * S, bt - 1.15 * S)
        ctx.line_to(XC + 0.85 * S, bt + 4)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(22)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*STEEL_HI)
        ctx.set_line_width(12)
        ctx.stroke()
        # lifting beam (bolted under the rear frame)
        by = cy_t + 0.02 * S
        self.beam_y = by + 30
        for side in (-1, 1):
            ctx.set_source_rgb(*hex_rgb("#2A2A30"))
            ctx.rectangle(XC + side * 0.5 * S - 12, bb, 24, by - bb + 4)
            ctx.fill()
        ctx.set_source(lin(0, by, 0, by + 30, ((0, hex_rgb("#FFD23A")), (1, hex_rgb("#A87800")))))
        rrect(ctx, XC - 1.35 * S, by, 2.7 * S, 30, 6)
        ctx.fill_preserve()
        ink(ctx, 5)
        ctx.restore()

    # ------------------------------------------------------------ crib and bag
    def draw_crib_bag(self, ctx, t, k, rise, bag, d):
        ch = CRIB_H * S
        top = CRIB_Y - ch
        # timber crib: 4 layers
        for j in range(4):
            y = CRIB_Y - (j + 1) * ch / 4
            if j % 2 == 0:
                for x in (XC - 230, XC + 150):
                    ctx.set_source(lin(0, y, 0, y + ch / 4, ((0, WOOD_HI), (1, WOOD_LO))))
                    rrect(ctx, x, y, 80, ch / 4 - 2, 5)
                    ctx.fill_preserve()
                    ink(ctx, 4)
            else:
                ctx.set_source(lin(0, y, 0, y + ch / 4, ((0, WOOD_HI), (0.6, WOOD), (1, WOOD_LO))))
                rrect(ctx, XC - 250, y, 500, ch / 4 - 2, 6)
                ctx.fill_preserve()
                ink(ctx, 4)
                ctx.set_source_rgba(*WOOD_LO, 0.5)
                for g in range(5):
                    ctx.move_to(XC - 230 + 90 * g, y + 10)
                    ctx.line_to(XC - 170 + 90 * g, y + 12)
                    ctx.set_line_width(2)
                    ctx.stroke()
        # the bag: a pillow whose rounded edges grow with its thickness
        bw = BAG_A * S
        hb = max(14.0, bag + 8.0)
        x0, x1 = XC - bw / 2, XC + bw / 2
        yb, yt = top, top - hb
        bul = 0.5 * hb
        ctx.new_path()
        ctx.move_to(x0 + bul, yt)
        ctx.line_to(x1 - bul, yt)
        ctx.curve_to(x1 + 0.3 * bul, yt, x1 + 0.3 * bul, yb, x1 - bul, yb)
        ctx.line_to(x0 + bul, yb)
        ctx.curve_to(x0 - 0.3 * bul, yb, x0 - 0.3 * bul, yt, x0 + bul, yt)
        ctx.close_path()
        ctx.set_source(lin(0, yt, 0, yb, ((0, BAG_HI), (0.35, BAG), (1, BAG_LO))))
        ctx.fill_preserve()
        ink(ctx, 6)
        ctx.save()
        ctx.rectangle(x0, yt, bw, hb)
        ctx.clip()
        ctx.set_source_rgba(*BAG_LO, 0.55)
        for j in range(16):
            x = x0 + 26 + j * (bw - 52) / 15
            ctx.move_to(x - 8, yt + 0.25 * hb)
            ctx.line_to(x, yt + 0.5 * hb)
            ctx.line_to(x - 8, yt + 0.75 * hb)
            ctx.set_line_width(3)
            ctx.stroke()
        ctx.set_source_rgba(1, 1, 1, 0.35)
        rrect(ctx, x0 + bul, yt + 2, bw - 2 * bul, max(2.0, 0.16 * hb), 3)
        ctx.fill()
        ctx.restore()
        # steel plate on top of the bag, the lifting beam rests on it
        ctx.set_source(lin(0, yt - 12, 0, yt, ((0, STEEL_HI), (1, STEEL_LO))))
        rrect(ctx, XC - 1.15 * S, yt - 12, 2.3 * S, 12, 3)
        ctx.fill_preserve()
        ink(ctx, 4)
        # posts from the plate up to the beam (the beam rests on the plate through blocks)
        by = getattr(self, "beam_y", yt - 12)
        if by < yt - 12:
            for side in (-1, 1):
                ctx.set_source(lin(0, by, 0, yt - 12, ((0, WOOD_HI), (1, WOOD_LO))))
                rrect(ctx, XC + side * 0.8 * S - 30, by, 60, yt - 12 - by, 4)
                ctx.fill_preserve()
                ink(ctx, 4)
        # valve nozzle on the left end
        self.valve = (x0 + 6, yt + 0.5 * hb)

    # ------------------------------------------------------------ hose and kids
    def draw_hose_kids(self, ctx, t, k, bag, kick, d):
        vx, vy = self.valve
        mx, my = 250.0, 1525.0                            # manifold with one-way valves
        kk = 30.0 * kick
        ctx.move_to(vx, vy)
        ctx.curve_to(vx - 80, vy + 10 + kk, mx + 120, my - 10 - kk, mx + 24, my)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(26)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*HOSE)
        ctx.set_line_width(16)
        ctx.stroke_preserve()
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(4)
        ctx.stroke()
        ctx.set_source(lin(mx - 30, my - 20, mx + 30, my + 20, ((0, STEEL_HI), (1, STEEL_LO))))
        rrect(ctx, mx - 34, my - 20, 68, 40, 10)
        ctx.fill_preserve()
        ink(ctx, 5)
        nk = self.kids(t) if d < 0 else len(KID_IN)
        e = max(0, self.event_index(t))
        for j in reversed(range(nk)):
            sc = 1.0 - 0.13 * j
            fx = 178.0 - 28 * j
            fy = 1530.0 - 46 * j
            age = t - KID_IN[j]
            pop = ease_out_back(clamp(age / 0.35)) if (d < 0 and j > 0) else 1.0
            blower = (e % nk) == j and d < 0
            since, _ = self.since_event(t)
            pf = math.exp(-since / 0.18) if blower else 0.0
            if d >= 0:
                pf = 0.0
            self.kid(ctx, j, fx, fy, sc * (0.6 + 0.4 * pop), pf, mx, my, t, d)

    def kid(self, ctx, j, fx, fy, sc, pf, mx, my, t, d):
        skin, shirt, hair = SKINS[j], SHIRTS[j], HAIRS[j]
        s = sc * S
        hop = 0.0
        if d > 0:
            hop = 0.18 * s * abs(math.sin(d * 9.0 + j)) * math.exp(-d / 1.2)
        fy = fy - hop
        hx, hy = fx + 0.06 * s, fy - 1.12 * s                # head center
        # tube from the mouth to the manifold
        ctx.move_to(hx + 0.13 * s, hy + 0.05 * s)
        ctx.curve_to(hx + 0.45 * s, hy + 0.2 * s, mx - 10, my - 140, mx, my - 18)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(max(6.0, 0.05 * s))
        ctx.stroke_preserve()
        ctx.set_source_rgb(*mix(HOSE, (1, 1, 1), 0.3))
        ctx.set_line_width(max(3.0, 0.028 * s))
        ctx.stroke()
        # legs
        for side in (-1, 1):
            rrect(ctx, fx + side * 0.07 * s - 0.05 * s, fy - 0.5 * s, 0.1 * s, 0.5 * s, 0.04 * s)
            ctx.set_source_rgb(*hex_rgb("#2C3A66"))
            ctx.fill_preserve()
            ink(ctx, 3)
        # torso
        rrect(ctx, fx - 0.16 * s, fy - 0.92 * s, 0.32 * s, 0.48 * s, 0.1 * s)
        ctx.set_source(lin(fx - 0.16 * s, 0, fx + 0.16 * s, 0, ((0, mix(shirt, (1, 1, 1), 0.3)), (1, mix(shirt, INK, 0.3)))))
        ctx.fill_preserve()
        ink(ctx, 4)
        # head
        r = 0.15 * s
        ell(ctx, hx, hy, r, r * 1.05)
        ctx.set_source(rad(hx, hy, r, ((0, mix(skin, (1, 1, 1), 0.25)), (1, skin)), -0.3 * r, -0.3 * r))
        ctx.fill_preserve()
        ink(ctx, 4)
        ctx.new_path()
        ctx.arc(hx, hy - 0.1 * r, r * 1.02, math.pi * 1.05, math.pi * 1.95)
        ctx.close_path()
        ctx.set_source_rgb(*hair)
        ctx.fill()
        # puffed cheek while blowing
        cr = r * (0.28 + 0.32 * pf)
        ell(ctx, hx + 0.55 * r, hy + 0.3 * r, cr, cr)
        ctx.set_source_rgb(*mix(skin, hex_rgb("#FF6F6F"), 0.35 + 0.3 * pf))
        ctx.fill()
        ell(ctx, hx + 0.35 * r, hy - 0.15 * r, 0.09 * r + 0.5, 0.14 * r + 0.5)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        # arm holding the tube
        ctx.move_to(fx + 0.1 * s, fy - 0.82 * s)
        ctx.line_to(hx + 0.2 * s, hy + 0.15 * s)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.075 * s + 4)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*skin)
        ctx.set_line_width(0.075 * s)
        ctx.stroke()

    # ------------------------------------------------------------ text
    QY = 238.0

    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.3, self.T_TOTAL - 0.12)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.12) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 790.0, 74.0)
            for j, (line, col) in enumerate(zip(self.QUESTION, (CREAM, hex_rgb("#B6F23A")))):
                font.draw(ctx, line, self.HX, self.QY + j * sz * 1.06, sz, col, anchor="c", alpha=aq, stroke=INK,
                          stroke_w=13, shadow=7)
        if d > 0.0:
            a = ramp(d, 0.0, 0.10) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            sz = self._fit(font, self.WHY, 790.0, 66.0)
            ctx.save()
            ctx.translate(self.HX, self.QY)
            ctx.scale(sc, sc)
            for j, line in enumerate(self.WHY):
                font.draw(ctx, line, 0, j * sz * 1.08, sz, GOLD if j else CREAM, anchor="c", alpha=a, stroke=INK,
                          stroke_w=12, shadow=6)
            ctx.restore()
            ae = ramp(d, 0.35, 0.5) * self.tail(t)
            if ae > 0.01:
                sz = self._fit(font, (self.END,), 760.0, 50.0)
                font.draw(ctx, self.END, self.HX, 600, sz, CREAM, anchor="c", alpha=ae, stroke=INK, stroke_w=10,
                          shadow=5)

    def draw_count(self, ctx, font, t, d):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        n = self.count(t)
        k = self.progress(t)
        age, e = self.since_event(t)
        pop = 1.0
        if e > 0 and d < 0:
            pop += (0.05 + 0.09 * k) * math.exp(-age / 0.07)
        col = mix(CREAM, hex_rgb("#B6F23A"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.13 * ease_out_back(clamp(d / 0.3)) - 0.04 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(self.HX, 444)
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
    def breath(rng, dur, lo, hi):
        """A breath into a tube: band noise that swells and fades, with a low tube resonance."""
        n = int(dur * au.SR)
        tt = np.arange(n) / au.SR
        env = np.sin(np.pi * np.clip(tt / dur, 0, 1)) ** 1.5
        x = au.noise(rng, dur, lo, hi) * env
        x += 0.25 * np.sin(TAU * (lo * 0.5) * tt) * env
        return x / max(1e-9, np.abs(x).max())

    @staticmethod
    def squeak(rng, dur, f0, f1):
        n = int(dur * au.SR)
        tt = np.arange(n) / au.SR
        f = f0 * (f1 / f0) ** (tt / dur) * (1 + 0.04 * np.sin(TAU * 17.0 * tt))
        ph = TAU * np.cumsum(f) / au.SR
        x = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)
        env = np.minimum(1.0, tt / 0.015) * np.minimum(1.0, np.maximum(0.0, (dur - tt) / 0.05))
        return x * env

    def audio(self):
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=31, gain=0.30)
        for i, te in enumerate(self.ev_t[:-1]):                   # a breath per event, higher and busier as it builds
            k = self.progress(te)
            if te > T_REVEAL - 0.3:
                continue
            dur = 0.34 - 0.16 * k
            lo = 500 + 900 * k
            pan = -0.55 + 0.1 * (i % 3)
            au.place(fx, au.tick(1300 + 700 * k, 0.05), te, 0.20 + 0.10 * k, pan)          # valve clack
            au.place(fx, self.breath(rng, dur, lo, lo * 3.5), te + 0.02, 0.16 + 0.10 * k, pan)
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + (0, 2, 4, 7, 9)[i % 5] + int(7 * k)), 0.3), te + dur * 0.8,
                     0.05 + 0.06 * k, 0.2)
        for i, t0 in enumerate(max(0.0, x) for x in PUFFS):     # rubber squeak, tire groan, settle thud
            k = (i + 1) / len(PUFFS)
            au.place(fx, self.squeak(rng, 0.22, 520 + 260 * k, 760 + 380 * k), t0 + 0.05, 0.05 + 0.06 * k, 0.15)
            au.place(fx, self.squeak(rng, 0.40, 95 + 30 * k, 70, ), t0 + 0.12, 0.07 + 0.08 * k, -0.1)
            au.place(fx, au.boom(rng, 0.32, 300.0, 120.0), t0 + 0.32, 0.40 + 0.30 * k, 0.05)
            au.place(fx, au.noise(rng, 0.12, 700, 4000) * np.exp(-np.arange(int(0.12 * sr)) / sr / 0.03),
                     t0 + 0.32, 0.30 + 0.25 * k, 0.05)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 75.0, 34.0), T, 0.30)
        au.place(fx, self.squeak(rng, 0.6, 300, 900), T, 0.08, 0.3)
        for j, off in enumerate((0, 4, 7, 11, 14)):
            au.place(fx, au.bell(au.hz(self.ROOT + 24 + off), 1.4), T + 0.05 + 0.05 * j, 0.11, 0.2 * (j - 2))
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
        title = "How Many Breaths to Lift a Monster Truck?"
        guess = int(round(ANSWER * 0.6, -1))
        desc = (
            "Five kids, one hose, one monster truck. How many breaths until the back wheels float? \U0001F447\n"
            "The monster truck weighs 5,400 kg and 46% of it sits on the rear axle (24,368 N). The flat rescue bag "
            "pushes on a beam 1.7 m behind the rear axle and the front tires act as the pivot, so the bag has to carry "
            "16,083 N before the rear tires leave the ground. The rear axle is chained to the frame.\n"
            "Each breath adds 1.5 L of room air through a one-way valve, and a kid blowing hard holds about 6 kPa. The "
            "bag is 2.4 m x 1.6 m flat and starts squashed 4 cm thick. As it swells its edges round off, so the patch "
            "touching the plate shrinks to (2.4 - h) x (1.6 - h) and the bag needs a bit more pressure as it rises.\n"
            "The rear tires are squashed 6 cm under the load and spring back first. The count stops when they clear "
            "the ground by 2.5 cm (1 inch). Motion is drawn 3.5 times larger, the bobbing and rocking are for show.\n"
            "Made by Predixel: my favorite part is the hose kicking on every big puff while the line of kids grows. I "
            "drew the arena and built every breath and squeak from plain math, with no footage, samples or stock "
            "media.\n"
            "New How Many? every day.\n"
            "#physics #simulation #monstertruck #howmany")
        pinned = "Lock in your breath count before the wheels float \U0001F69A"
        assert len(" ".join(self.QUESTION).split()) <= 8
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt.replace(",", "")
        assert ";" not in "".join(self.QUESTION + self.WHY + self.UNIT) + self.END
        return dict(
            title=title, description=desc,
            tags=["monster truck", "lift bag", "how many breaths", "air pressure", "pressure times area", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "lungs"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of kids, a truck and an air bag, nothing "
                                              "realistic that could be mistaken for a real person or event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "truck 5,400 kg, 46% on the rear axle: 24,368 N, wheelbase 3.3 m",
                "bag pushes on a lifting beam 1.7 m behind the rear axle, front tires are the pivot: 16,083 N to lift",
                "rear axle chained to the frame, rear tires squashed 6 cm under load, linear tire spring",
                "bag flat 2.4 x 1.6 m, starts 4 cm thick with 152 L of room air, pillow model: contact patch "
                "(2.4 - h)(1.6 - h), half-round edges of diameter h",
                "each breath adds 1.5 L of room air (101.3 kPa) through a one-way valve, isothermal",
                "a kid can hold about 6 kPa gauge when blowing hard (adults peak at 8-14 kPa)",
                f"answer = first breath count where the rear tires clear 2.5 cm: {ANSWER} breaths, "
                f"bag at {P_ANS / 1000:.2f} kPa (under 6 kPa), tires leave the ground at {LIFTOFF} breaths",
                "motion drawn 3.5 times larger, bobbing, rocking and hose kicks are for show",
            ],
        )
