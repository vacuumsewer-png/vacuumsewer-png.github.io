"""KITTEN TRUCK (SCALE family, rolling a wheel over a step): how many kittens push a fire truck out of a pothole?

Side view on a city street. A fire engine's front wheels have dropped into a lane-wide pothole 6 in deep. Kittens pile
in at the front bumper and push it backward. Every surge rolls the front wheel part of the way up the pothole's back edge,
the cab pitches up, then it rolls back down with a clunk and the kittens skid. Only when the pack can push hard enough to
lift the wheel over the edge does it pop out (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * a wheel of radius R stuck against an edge of height h pivots about the edge corner. A horizontal push P at the axle
    lifts it when P (R - h) >= W x sqrt(2 R h - h^2), so P = W tan(phi) with cos(phi) = (R - h) / R
    (rigid wheel, sharp edge: the standard wheel-over-a-step result);
  * fire engine 18,000 kg (39,700 lb), front axle carries 40% = 7,200 kg, rear axle 10,800 kg;
  * front tires 315/80R22.5: 1.0755 m tall, R = 0.538 m. Pothole depth h = 6 in = 0.1524 m -> phi = 44.2 deg, tan 0.973;
  * the rear wheels are on flat road and only need rolling resistance: 0.008 x rear axle weight;
  * kitten 1.0 kg (2.2 lb), paw grip on dry asphalt 0.8: the most a kitten can push is grip x its weight = 7.85 N;
  * kittens = (7,200 g tan(phi) + 0.008 x 10,800 g) / (0.8 x 1.0 g) = 8,868.0 -> ANSWER = 8,868.
The push reaches the front axle through the rigid truck body (load split held fixed). The kittens on screen are thinned
(1:1 up to 12, then log-scaled), the counter shows every kitten. The small climbs before the end are for show, not part of
the math, and they always roll back. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
M_TRUCK, FRONT_SHARE = 18000.0, 0.40
M_FRONT = M_TRUCK * FRONT_SHARE
M_REAR = M_TRUCK - M_FRONT
R = (22.5 * 0.0254 + 2 * 0.80 * 0.315) / 2          # 315/80R22.5 tire radius, m
HOLE = 6 * 0.0254                                   # pothole depth, m
CRR = 0.008
M_KIT, MU = 1.0, 0.8
COS_PHI = (R - HOLE) / R
PHI = math.acos(COS_PHI)
TAN_PHI = math.tan(PHI)
EDGE_D = R * math.sin(PHI)                          # corner sits this far behind the axle at rest
PUSH_FRONT = M_FRONT * G * TAN_PHI
PUSH_REAR = CRR * M_REAR * G
PUSH = PUSH_FRONT + PUSH_REAR
KIT_PUSH = MU * M_KIT * G
EXACT = PUSH / KIT_PUSH
ANSWER = int(math.ceil(EXACT))
PUSH_LBF = PUSH / 4.44822
assert ANSWER == 8868 and round(PUSH_LBF, -2) == 15600

T_REVEAL = 23.0
T_TOTAL = 24.07

S = 200.0                       # px per metre
GY = 1440.0                     # road surface on screen
WX0 = 650.0                     # front axle x on screen at rest
HX = 520.0                      # text center
WB = 5.0                        # wheelbase, m
BUMPER = -1.34                  # bumper face, m from the front axle (truck faces left)
ONE_TO_ONE = 12
M_SLOTS = 54
LURCHES = (-0.05, 1.8, 3.7, 5.3, 6.8, 8.3, 9.7, 11.0, 12.2, 13.3, 14.3, 15.3, 16.2, 17.1, 17.9, 18.7, 19.4, 20.1,
           20.8, 21.5, 22.1)
RED_HI, RED, RED_LO = hex_rgb("#FF5A4E"), hex_rgb("#D8231F"), hex_rgb("#7E0E12")
CHROME = (hex_rgb("#FFFFFF"), hex_rgb("#B9C2CF"), hex_rgb("#59606C"))
COATS = ((hex_rgb("#F29A3A"), hex_rgb("#FFE2B8"), hex_rgb("#B8601C")),     # orange tabby
         (hex_rgb("#8C93A3"), hex_rgb("#E8EBF2"), hex_rgb("#4D5363")),     # gray tabby
         (hex_rgb("#2B2930"), hex_rgb("#F4F1EC"), hex_rgb("#151318")),     # tuxedo
         (hex_rgb("#F3E6CF"), hex_rgb("#FFFFFF"), hex_rgb("#D9B98A")),     # cream
         (hex_rgb("#C77A43"), hex_rgb("#F7F2EA"), hex_rgb("#3A2A22")))     # calico
PINK = hex_rgb("#FF9AB8")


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


def rect(ctx, x0, y0, x1, y1):
    ctx.rectangle(x0, y0, x1 - x0, y1 - y0)


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def X(m):
    return WX0 + m * S


def Y(m):
    return GY - m * S


def hy(h):
    """Local body y (metres, y down, origin at the front axle) for a height h above the road."""
    return R - h


def tug_shape(u):
    """+1: the pack surges and the wheel rides up the edge. -1: it rolls back and the pack skids."""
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
    QUESTION = ("HOW MANY KITTENS FREE THE FIRE TRUCK?",)
    UNIT = ("KITTEN", "KITTENS")
    WHY = (f"GETTING OUT TAKES ABOUT {int(round(PUSH_LBF, -2)):,} LB OF PUSH",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 47
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        rng = np.random.default_rng(31)
        bx = X(BUMPER)
        def front(y):
            return bx - 0.21 * S * self.depth_scale(y) * 1.75

        slots = [dict(x=front(GY + 30), y=GY + 30, ph=0.0, coat=0), dict(x=front(GY - 6), y=GY - 6, ph=2.0, coat=2),
                 dict(x=front(GY + 70) - 8, y=GY + 70, ph=4.0, coat=1)]
        cand = []
        for _ in range(30000):
            y = rng.uniform(GY - 16, GY + 92)
            x = rng.uniform(-90, front(y))
            cand.append(((front(y) - x) / 320.0 + abs(y - GY - 35) / 260 + 0.30 * rng.random(), x, y))
        cand.sort()
        for _, x, y in cand:
            sc = self.depth_scale(y)
            if all(((x - o["x"]) / (52 * sc)) ** 2 + ((y - o["y"]) / (17 * sc)) ** 2 > 1.0 for o in slots):
                slots.append(dict(x=x, y=y, ph=TAU * rng.random(), coat=int(rng.integers(0, 5))))
            if len(slots) >= M_SLOTS:
                break
        base = sorted(slots, key=lambda o: (bx - o["x"]) / 320.0 + abs(o["y"] - GY - 35) / 260)
        for lvl, cnt in ((1, 20), (2, 11)):                            # later kittens climb onto the backs
            for o in base[:cnt]:
                sc = self.depth_scale(o["y"]) * 1.75
                slots.append(dict(x=o["x"] - 10 * lvl, y=o["y"], lvl=lvl, lift=lvl * 0.13 * S * sc,
                                  ph=TAU * rng.random(), coat=int(rng.integers(0, 5))))
        for o in slots:
            o.setdefault("lvl", 0)
            o.setdefault("lift", 0.0)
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
        self.order = sorted(range(self.m), key=lambda i: (slots[i]["lvl"], slots[i]["y"]))
        self.f = [0.30 + 0.58 * (i / (len(LURCHES) - 1)) ** 0.9 for i in range(len(LURCHES))]
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        # how far the cab front moves on screen during each surge between 5 s and 15 s
        reac = []
        for i, t0 in enumerate(LURCHES):
            if 5.0 <= t0 <= 15.0:
                ts = np.linspace(t0, t0 + 1.2, 80)
                ys = [self.cab_front(t)[1] for t in ts]
                xs = [self.cab_front(t)[0] for t in ts]
                reac.append(round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1))
        self.reactions = reac
        self.stats = self.base_drama(
            truck_kg=M_TRUCK, front_axle_kg=M_FRONT, rear_axle_kg=M_REAR, wheel_radius_m=round(R, 4),
            pothole_depth_m=round(HOLE, 4), edge_angle_deg=round(math.degrees(PHI), 2), tan_edge=round(TAN_PHI, 4),
            push_front_N=round(PUSH_FRONT, 1), push_rear_rolling_N=round(PUSH_REAR, 1), push_needed_N=round(PUSH, 1),
            push_needed_lbf=round(PUSH_LBF, 0), kitten_kg=M_KIT, grip=MU, kitten_push_N=round(KIT_PUSH, 3),
            exact_kittens=round(EXACT, 2), pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1),
            kittens_drawn_max=self.m, surges_s=list(LURCHES), climb_fraction=[round(v, 2) for v in self.f],
            cab_reaction_px_5_to_15s=reac,
            note="answer = ceil((W_front tan(phi) + Crr W_rear) / (mu m g)); kittens thinned on screen, counter exact")

    @staticmethod
    def depth_scale(y):
        return 0.86 + 0.30 * (y - (GY - 16)) / 108.0

    # ------------------------------------------------------------ motion
    def tug(self, t):
        """(signed tug -1..1, climb fraction reached by this surge, time since the wheel dropped back)"""
        if t >= self.T_REV:
            return 0.0, 1.0, -1.0, 0
        v, f, drop, idx = 0.0, self.f[0], -1.0, 0
        for i, t0 in enumerate(LURCHES):
            if t0 < t:
                nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
                sp = max(1.0, 1.45 / max(0.5, nxt - t0))
                u = (t - t0) * sp
                v = tug_shape(u)
                f = self.f[i]
                drop = (u - 0.70) / sp if u > 0.70 else -1.0
                idx = i
        return v, f, drop, idx

    def climb(self, t):
        v, f, _, _ = self.tug(t)
        return f * max(0.0, v)

    def pose(self, t):
        """front axle (x, y) in metres, edge angle alpha, wheel spin, pack shift (m), tug v, body bob (m)"""
        d = t - self.T_REV
        if d < 0:
            v, f, drop, idx = self.tug(t)
            c = f * max(0.0, v)
            alpha = PHI * (1.0 - c)
            s_roll = 0.0
            bob = 0.0
            if drop >= 0:
                k = (idx + 1) / len(LURCHES)
                bob = (0.020 + 0.03 * k) * math.exp(-drop / 0.22) * math.sin(drop * 26.0)
        else:
            c0 = self.climb(self.T_REV - 1e-3)
            e1 = ease_in_out(clamp(d / 0.30))
            alpha = PHI * (1.0 - c0) * (1.0 - e1)
            s_roll = 0.90 * ease_out(clamp((d - 0.30) / 0.75), 2)
            v = 1.0
            bob = 0.035 * math.exp(-max(0.0, d - 0.3) / 0.25) * math.sin(max(0.0, d - 0.3) * 24.0)
        ax = EDGE_D - R * math.sin(alpha) + s_roll
        ay = R * math.cos(alpha)
        spin = (PHI - alpha) + s_roll / R
        return ax, ay, alpha, spin, v, bob

    def body_frame(self, t):
        ax, ay, alpha, spin, v, bob = self.pose(t)
        ang = math.atan2(-(R - ay), WB) - 0.6 * bob / WB * 3.0
        return ax, ay, ang, bob

    def cab_front(self, t):
        """Screen position of the top front corner of the cab (for the reaction measure)."""
        ax, ay, ang, bob = self.body_frame(t)
        lx, ly = -1.18, hy(3.05) + bob
        c, s = math.cos(ang), math.sin(ang)
        return X(ax) + (lx * c - ly * s) * S, Y(ay) + (lx * s + ly * c) * S

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ax, ay, alpha, spin, v, bob = self.pose(t)
        zoom = (1.0 + 0.10 * (1.0 - ease_out(clamp(t / 5.0), 2)) + 0.07 * k ** 2
                + 0.05 * (1 - ease_out(clamp(t / 0.6), 2)))
        shake = 1.5 * k * k + 6.0 * max(0.0, v) * k + (12.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        cx, cy = 470.0, 1200.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_sky(ctx, t, k)
        self.draw_street(ctx, t, k)
        self.draw_truck(ctx, t, k, res["font"], d)
        self.draw_wheel(ctx, ax, ay, spin)
        self.draw_dust(ctx, t, ax, d)
        self.draw_pack(ctx, t, k, ax, v, d)
        ctx.restore()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, HX, 1000, 900, (1.0, 0.95, 0.8), 0.35 * a)
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    def draw_sky(self, ctx, t, k):
        ctx.set_source(lin(0, 0, 0, GY, ((0, mix(hex_rgb("#3F72D6"), hex_rgb("#3B2470"), k)),
                                         (0.6, mix(hex_rgb("#93C4FF"), hex_rgb("#E0607E"), k)),
                                         (1, mix(hex_rgb("#E4F3FF"), hex_rgb("#FFBE78"), k)))))
        ctx.rectangle(-200, -200, W + 400, GY + 210)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 860, 640 + 260 * k, 520, mix((1, 0.95, 0.8), (1, 0.55, 0.3), k), 0.25 + 0.2 * k)
        ctx.restore()
        # skyline: two layers of buildings, windows light up as the evening comes
        for layer, (base, hmax, col, wcol) in enumerate(((GY - 150, 520, hex_rgb("#7E8FB8"), 0.0),
                                                         (GY - 110, 380, hex_rgb("#4F5C82"), 1.0))):
            x = -150.0 + 70 * layer
            i = 0
            while x < W + 150:
                h1 = ((i * 0.618034 + 0.31 * layer) % 1.0)
                bw = 110 + 70 * ((i * 0.381966 + layer * 0.5) % 1.0)
                bh = hmax * (0.45 + 0.55 * h1)
                rect(ctx, x, base - bh, x + bw, base + 200)
                ctx.set_source_rgb(*mix(col, mix(hex_rgb("#3A2E5C"), hex_rgb("#22183A"), layer), 0.75 * k))
                ctx.fill()
                if wcol:
                    for r_ in range(int(bh / 46)):
                        for c_ in range(int((bw - 20) / 30)):
                            lit = ((i * 13 + r_ * 7 + c_ * 3) % 5) < 1 + 3 * k
                            rect(ctx, x + 14 + c_ * 30, base - bh + 18 + r_ * 46, x + 30 + c_ * 30,
                                 base - bh + 40 + r_ * 46)
                            ctx.set_source_rgba(1.0, 0.86, 0.5, (0.85 if lit else 0.18) * (0.25 + 0.75 * k))
                            ctx.fill()
                x += bw + 14
                i += 1

    def draw_street(self, ctx, t, k):
        # sidewalk and curb behind the truck
        ctx.set_source(lin(0, GY - 70, 0, GY - 26, ((0, mix(hex_rgb("#C9C5BC"), hex_rgb("#9A8C88"), k)),
                                                    (1, mix(hex_rgb("#A9A49A"), hex_rgb("#7A6C6C"), k)))))
        rect(ctx, -200, GY - 72, W + 200, GY - 26)
        ctx.fill()
        rect(ctx, -200, GY - 30, W + 200, GY - 22)
        ctx.set_source_rgb(*mix(hex_rgb("#E8E4DA"), hex_rgb("#B8A8A0"), k))
        ctx.fill()
        for i in range(-2, 14):                                            # fire hydrant and lamp posts
            x = i * 150 + 40
            rect(ctx, x, GY - 72, x + 3, GY - 30)
            ctx.set_source_rgba(0, 0, 0, 0.12)
            ctx.fill()
        hx_, hyb = 160.0, GY - 60
        rect(ctx, hx_ - 14, hyb - 50, hx_ + 14, hyb)
        ctx.set_source(lin(hx_ - 14, 0, hx_ + 14, 0, ((0, hex_rgb("#C9A21A")), (0.4, hex_rgb("#FFE066")),
                                                       (1, hex_rgb("#9C7A10")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        ell(ctx, hx_, hyb - 52, 17, 11)
        ctx.set_source_rgb(*hex_rgb("#E5BE2A"))
        ctx.fill_preserve()
        ink(ctx, 3)
        # asphalt
        ctx.set_source(lin(0, GY - 24, 0, H, ((0, mix(hex_rgb("#5E6270"), hex_rgb("#4D4656"), k)),
                                              (1, mix(hex_rgb("#2A2D36"), hex_rgb("#211C28"), k)))))
        rect(ctx, -200, GY - 24, W + 200, H + 250)
        ctx.fill()
        for j in range(40):                                                # grit
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            ell(ctx, -100 + 1300 * h1, GY + 30 + 380 * h2, 5 + 6 * h2, 2 + 2 * h2)
            ctx.set_source_rgba(1, 1, 1, 0.06)
            ctx.fill()
        for i in range(-1, 6):                                             # lane line in the foreground
            x = i * 260 - 40
            rect(ctx, x, GY + 182, x + 150, GY + 196)
            ctx.set_source_rgba(1.0, 0.92, 0.55, 0.85)
            ctx.fill()
        # the pothole under the front wheel: rough far edge, sharp near edge the wheel must climb
        xl, xr, yb = X(-0.78), X(EDGE_D), GY + HOLE * S
        ctx.move_to(xl - 18, GY)
        ctx.line_to(xl - 4, GY + 9)
        ctx.line_to(xl + 6, yb - 4)
        ctx.line_to(xl + 30, yb + 2)
        ctx.line_to(xr - 6, yb + 1)
        ctx.line_to(xr, yb - 6)
        ctx.line_to(xr, GY)
        ctx.close_path()
        ctx.set_source(lin(0, GY, 0, yb + 4, ((0, hex_rgb("#1A1B22")), (1, hex_rgb("#33343E")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        ell(ctx, (xl + xr) / 2 - 20, yb - 2, 60, 5)                        # puddle
        ctx.set_source_rgba(0.55, 0.75, 1.0, 0.35)
        ctx.fill()
        ctx.move_to(xr, GY + 2)                                            # lit lip of the edge
        ctx.line_to(xr + 46, GY + 2)
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(4)
        ctx.stroke()
        for p in ((xr + 6, GY + 4, xr + 40, GY + 26, xr + 70, GY + 30), (xl - 10, GY + 6, xl - 50, GY + 30,
                                                                        xl - 70, GY + 50)):
            ctx.move_to(p[0], p[1])
            ctx.line_to(p[2], p[3])
            ctx.line_to(p[4], p[5])
            ctx.set_source_rgba(0, 0, 0, 0.45)
            ctx.set_line_width(3)
            ctx.stroke()

    # ------------------------------------------------------------ truck (faces left, local metres, y down)
    def draw_truck(self, ctx, t, k, font, d):
        ax, ay, ang, bob = self.body_frame(t)
        # ground shadow
        ell(ctx, X(ax + 3.5), GY + 6, 5.4 * S, 16)
        ctx.set_source_rgba(0, 0, 0, 0.28)
        ctx.fill()
        ctx.save()
        ctx.translate(X(ax), Y(ay))
        ctx.rotate(ang)
        ctx.scale(S, S)
        ctx.translate(0, bob)
        lw = 4.0 / S
        # rear body: compartments
        y0, y1 = hy(2.7), hy(0.72)
        ctx.move_to(1.40, y0)
        ctx.line_to(10.0, y0)
        ctx.line_to(10.0, y1)
        ctx.line_to(1.40, y1)
        ctx.close_path()
        ctx.set_source(lin(0, y0, 0, y1, ((0, RED_HI), (0.25, RED), (1, RED_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for i in range(5):                                                 # roll-up compartment doors
            xa = 1.55 + i * 1.45
            rect(ctx, xa, hy(2.55), xa + 1.30, hy(1.25))
            ctx.set_source(lin(xa, 0, xa + 1.3, 0, ((0, CHROME[1]), (0.35, CHROME[0]), (1, CHROME[2]))))
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
            for j in range(1, 9):
                yy = lerp(hy(2.55), hy(1.25), j / 9)
                ctx.move_to(xa + 0.04, yy)
                ctx.line_to(xa + 1.26, yy)
            ctx.set_source_rgba(0, 0, 0, 0.22)
            ctx.set_line_width(lw * 0.5)
            ctx.stroke()
            rect(ctx, xa + 0.55, hy(1.40), xa + 0.75, hy(1.33))
            ctx.set_source_rgb(*INK)
            ctx.fill()
        rect(ctx, 1.40, hy(1.12), 10.0, hy(0.98))                          # reflective stripe
        ctx.set_source_rgb(*hex_rgb("#FFD23D"))
        ctx.fill()
        # ladder on the roof
        for yy in (hy(2.95), hy(3.22)):
            ctx.move_to(0.3, yy)
            ctx.line_to(10.0, yy)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.10)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*CHROME[1])
            ctx.set_line_width(0.06)
            ctx.stroke()
        for j in range(26):
            xx = 0.5 + j * 0.38
            ctx.move_to(xx, hy(2.95))
            ctx.line_to(xx, hy(3.22))
        ctx.set_source_rgb(*CHROME[2])
        ctx.set_line_width(0.04)
        ctx.stroke()
        for xx in (1.1, 4.5):
            rect(ctx, xx, hy(2.95), xx + 0.12, hy(2.7))
            ctx.set_source_rgb(*CHROME[2])
            ctx.fill()
        # cab
        cab = ((-1.18, hy(0.72)), (-1.18, hy(2.85)), (-1.02, hy(3.05)), (1.40, hy(3.05)), (1.40, hy(0.72)))
        ctx.move_to(*cab[0])
        for p in cab[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.set_source(lin(0, hy(3.05), 0, hy(0.72), ((0, RED_HI), (0.2, RED), (0.85, RED), (1, RED_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-1.10, hy(2.95))                                       # roof highlight
        ctx.line_to(1.30, hy(2.95))
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(0.05)
        ctx.stroke()
        for xa, xb in ((-1.04, -0.12), (0.02, 1.26)):                      # side windows
            rect(ctx, xa, hy(2.80), xb, hy(1.95))
            ctx.set_source(lin(xa, hy(2.8), xb, hy(1.95), ((0, hex_rgb("#E8F6FF")), (0.45, hex_rgb("#8EC2EE")),
                                                              (1, hex_rgb("#3A5F94")))))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
            ctx.move_to(xa + 0.12, hy(2.72))
            ctx.line_to(xa + 0.42, hy(2.03))
            ctx.set_source_rgba(1, 1, 1, 0.5)
            ctx.set_line_width(0.07)
            ctx.stroke()
        ctx.move_to(-0.05, hy(2.85))                                       # door seam and handle
        ctx.line_to(-0.05, hy(0.80))
        ink(ctx, lw * 0.6)
        rect(ctx, 0.12, hy(1.78), 0.34, hy(1.72))
        ctx.set_source_rgb(*CHROME[1])
        ctx.fill()
        rect(ctx, -1.18, hy(1.12), 1.40, hy(0.98))
        ctx.set_source_rgb(*hex_rgb("#FFD23D"))
        ctx.fill()
        font.draw(ctx, "FIRE", 0.62, hy(1.30), 0.40, GOLD, anchor="c", stroke=INK, stroke_w=0.05)
        # headlight and front bumper
        ell(ctx, -1.16, hy(1.05), 0.06, 0.13)
        ctx.set_source_rgb(1.0, 0.97, 0.8)
        ctx.fill()
        for yy in (hy(0.66), hy(0.34)):                                   # steel brackets into the cab frame
            rect(ctx, -1.22, yy - 0.05, -0.85, yy + 0.05)
            ctx.set_source_rgb(*hex_rgb("#2A2D35"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.6)
        rect(ctx, BUMPER, hy(0.74), -1.16, hy(0.24))
        ctx.set_source(lin(0, hy(0.74), 0, hy(0.24), ((0, hex_rgb("#C9D0DA")), (0.35, hex_rgb("#7D8592")),
                                                      (1, hex_rgb("#3A3F49")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for yy in (hy(0.58), hy(0.40)):
            ctx.move_to(BUMPER + 0.02, yy)
            ctx.line_to(-1.18, yy)
        ctx.set_source_rgba(0, 0, 0, 0.3)
        ctx.set_line_width(lw * 0.6)
        ctx.stroke()
        # front wheel well (dark) behind the wheel
        ctx.new_sub_path()
        ctx.arc(0.0, 0.0, R + 0.09, math.pi, TAU)
        ctx.line_to(R + 0.09, hy(0.60))
        ctx.line_to(-R - 0.09, hy(0.60))
        ctx.close_path()
        ctx.set_source_rgb(*hex_rgb("#1B1418"))
        ctx.fill()
        ctx.new_sub_path()
        ctx.arc(0.0, 0.0, R + 0.11, math.pi, TAU)
        ink(ctx, lw * 1.4)
        # light bar: flashes faster as the push builds
        rate = 3.0 + 7.0 * k + (8.0 if d > 0 else 0.0)
        for i in range(6):
            xa = -0.95 + i * 0.32
            on = (math.sin(t * rate * TAU / 2 + i * math.pi) > 0)
            col = (1.0, 0.18, 0.15) if i % 2 == 0 else (1.0, 1.0, 1.0)
            rect(ctx, xa, hy(3.22), xa + 0.28, hy(3.05))
            ctx.set_source_rgb(*mix(col, (0.3, 0.1, 0.1), 0.0 if on else 0.6))
            ctx.fill_preserve()
            ink(ctx, lw * 0.6)
            if on:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, xa + 0.14, hy(3.14), 0.55 + 0.35 * k, col, 0.25 + 0.25 * k)
                ctx.restore()
        # mirror
        ctx.move_to(-1.18, hy(2.2))
        ctx.line_to(-1.40, hy(2.3))
        ink(ctx, 0.05)
        rect(ctx, -1.46, hy(2.55), -1.36, hy(2.05))
        ctx.set_source_rgb(*CHROME[1])
        ctx.fill_preserve()
        ink(ctx, lw * 0.7)
        ctx.restore()

    def draw_wheel(self, ctx, ax, ay, spin):
        x, y, r = X(ax), Y(ay), R * S
        ctx.save()
        ctx.translate(x, y)
        ell(ctx, 0, 0, r, r)
        ctx.set_source(rad(0, 0, r, ((0, hex_rgb("#3A3D46")), (0.62, hex_rgb("#22242B")), (0.9, hex_rgb("#2E3038")),
                                     (1, hex_rgb("#0C0D10"))), -0.2 * r, -0.25 * r))
        ctx.fill_preserve()
        ink(ctx, 4)
        ctx.rotate(spin)
        for j in range(18):                                                # tread blocks show the roll
            a0 = j * TAU / 18
            ctx.move_to(0.88 * r * math.cos(a0), 0.88 * r * math.sin(a0))
            ctx.line_to(0.99 * r * math.cos(a0 + 0.08), 0.99 * r * math.sin(a0 + 0.08))
        ctx.set_source_rgba(0, 0, 0, 0.6)
        ctx.set_line_width(5)
        ctx.stroke()
        ell(ctx, 0, 0, 0.55 * r, 0.55 * r)
        ctx.set_source(rad(0, 0, 0.55 * r, ((0, CHROME[0]), (0.6, CHROME[1]), (1, CHROME[2])), -0.15 * r, -0.2 * r))
        ctx.fill_preserve()
        ink(ctx, 3)
        ell(ctx, 0, 0, 0.22 * r, 0.22 * r)
        ctx.set_source_rgb(*RED)
        ctx.fill_preserve()
        ink(ctx, 3)
        for j in range(8):
            a0 = j * TAU / 8
            ell(ctx, 0.36 * r * math.cos(a0), 0.36 * r * math.sin(a0), 0.05 * r, 0.05 * r)
            ctx.set_source_rgb(*INK)
            ctx.fill()
        ctx.restore()
        ctx.new_sub_path()                                                 # fixed highlight on the tire
        ctx.arc(x, y, 0.93 * r, math.pi * 1.1, math.pi * 1.45)
        ctx.set_source_rgba(1, 1, 1, 0.25)
        ctx.set_line_width(5)
        ctx.stroke()

    def draw_dust(self, ctx, t, ax, d):
        xr = X(EDGE_D)
        for i, t0 in enumerate(LURCHES):
            kk = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.45 / max(0.5, nxt - t0))
            for du, x0, spread, n in ((0.70, xr - 40, 120, 6), (0.80, X(BUMPER) - 160, 200, 8)):
                u = ((t - t0) * sp - du) / 0.55
                if 0 <= u < 1 and t < self.T_REV:
                    for j in range(n):
                        h = ((i * 7 + j) * 0.618034) % 1.0
                        sx = x0 + (2 * (j + 0.5) / n - 1) * spread * (1 + 0.3 * u)
                        ell(ctx, sx, GY + 10 - 50 * u * (0.5 + h), (18 + 46 * u) * (0.7 + h), (10 + 26 * u) * (0.7 + h))
                        ctx.set_source_rgba(0.85, 0.82, 0.76, 0.5 * (1 - u) * (0.5 + 0.5 * kk))
                        ctx.fill()
        if d > 0:
            for j in range(16):
                h = (j * 0.618034) % 1.0
                u = clamp(d / (0.7 + 0.4 * h))
                ell(ctx, xr + (2 * h - 1) * (160 + 220 * u), GY - 60 * u * h, 40 + 80 * u, 20 + 44 * u)
                ctx.set_source_rgba(0.9, 0.86, 0.78, 0.55 * (1 - u))
                ctx.fill()

    # ------------------------------------------------------------ kittens
    def draw_kitten(self, ctx, x, y, s, sl, t, push, skid, won):
        """Kitten seen from the side, facing right (toward the bumper), metres with y down from the paws."""
        coat, light, dark = COATS[sl["coat"]]
        ph = sl["ph"]
        run = math.sin(t * 16.0 + ph)
        lw = max(2.0, 0.014 * s) / s
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(s, s)
        ell(ctx, 0.0, 0.004, 0.16, 0.026)
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.fill()
        if won:
            hop = 0.05 * abs(math.sin(t * 11 + ph))
            ctx.translate(0, -hop)
        ctx.rotate(0.22 * push - 0.18 * skid + 0.03 * run * push)
        for sx, base, lean, phase in ((-0.09, -0.08, -0.07, 1), (-0.06, -0.08, -0.05, -1), (0.07, -0.08, 0.02, -1),
                                      (0.10, -0.08, 0.03, 1)):          # legs: hind legs dig back when pushing
            lift = 0.02 * max(0.0, phase * run) * (1 - skid)
            fx = sx + lean * (0.4 + push) + 0.04 * skid * (1 if sx > 0 else -1)
            ctx.move_to(sx, base)
            ctx.line_to(fx, -lift)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.044 + lw)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*(coat if phase > 0 else mix(coat, dark, 0.35)))
            ctx.set_line_width(0.036)
            ctx.stroke()
        tw = 0.05 * math.sin(t * 5 + ph)
        ctx.move_to(-0.12, -0.12)                                          # tail
        ctx.curve_to(-0.20, -0.14, -0.22 + tw, -0.24, -0.17 + tw, -0.31 + 0.06 * skid)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.048 + lw)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*coat)
        ctx.set_line_width(0.036)
        ctx.stroke()
        ell(ctx, 0.0, -0.125, 0.135, 0.068)                                # body
        ctx.set_source(rad(0.0, -0.125, 0.15, ((0, mix(coat, light, 0.45)), (0.7, coat), (1, dark)), -0.03, -0.04))
        ctx.fill_preserve()
        ink(ctx, lw)
        if sl["coat"] in (0, 1):                                           # tabby stripes
            for q in (-0.07, -0.02, 0.03):
                ctx.move_to(q, -0.19)
                ctx.curve_to(q + 0.02, -0.16, q + 0.01, -0.13, q - 0.01, -0.11)
            ctx.set_source_rgba(*dark, 0.8)
            ctx.set_line_width(0.016)
            ctx.stroke()
        if sl["coat"] == 4:
            ell(ctx, -0.05, -0.15, 0.05, 0.035)
            ctx.set_source_rgb(*hex_rgb("#2B2420"))
            ctx.fill()
        ell(ctx, 0.04, -0.10, 0.07, 0.035)                                 # light belly
        ctx.set_source_rgba(*light, 0.85)
        ctx.fill()
        hx, hy_ = 0.145, -0.17 + 0.035 * push - 0.02 * skid
        for ex in (-0.035, 0.03):                                          # ears
            ctx.move_to(hx + ex - 0.03, hy_ - 0.045)
            ctx.line_to(hx + ex + 0.005, hy_ - 0.125 + 0.02 * skid)
            ctx.line_to(hx + ex + 0.035, hy_ - 0.04)
            ctx.close_path()
            ctx.set_source_rgb(*coat)
            ctx.fill_preserve()
            ink(ctx, lw)
            ctx.move_to(hx + ex - 0.012, hy_ - 0.05)
            ctx.line_to(hx + ex + 0.005, hy_ - 0.10)
            ctx.line_to(hx + ex + 0.02, hy_ - 0.05)
            ctx.close_path()
            ctx.set_source_rgb(*PINK)
            ctx.fill()
        ell(ctx, hx, hy_, 0.075, 0.068)                                    # head
        ctx.set_source(rad(hx, hy_, 0.085, ((0, mix(coat, light, 0.5)), (0.75, coat), (1, dark)), -0.02, -0.03))
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, hx + 0.045, hy_ + 0.025, 0.035, 0.026)                    # muzzle
        ctx.set_source_rgb(*light)
        ctx.fill()
        ex, ey = hx + 0.03, hy_ - 0.008
        if push > 0.55 and not won:                                        # squeezing eyes shut while pushing
            ctx.move_to(ex - 0.022, ey)
            ctx.curve_to(ex - 0.01, ey + 0.012, ex + 0.01, ey + 0.012, ex + 0.022, ey)
            ink(ctx, 0.012)
        else:
            ell(ctx, ex, ey, 0.024, 0.028)
            ctx.set_source_rgb(*hex_rgb("#9BE06A") if sl["coat"] in (2, 3) else hex_rgb("#7EC8F2"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
            ell(ctx, ex + 0.004, ey + 0.002, 0.011, 0.020)
            ctx.set_source_rgb(*INK)
            ctx.fill()
            ell(ctx, ex + 0.010, ey - 0.010, 0.006, 0.006)
            ctx.set_source_rgb(1, 1, 1)
            ctx.fill()
        ell(ctx, hx + 0.074, hy_ + 0.012, 0.011, 0.008)                    # nose
        ctx.set_source_rgb(*PINK)
        ctx.fill()
        if won or push > 0.3:                                              # open mouth: meow / strain
            ell(ctx, hx + 0.06, hy_ + 0.040, 0.012, 0.010 + 0.006 * push)
            ctx.set_source_rgb(0.55, 0.1, 0.2)
            ctx.fill()
        ctx.restore()

    def draw_pack(self, ctx, t, k, ax, v, d):
        push = max(0.0, v)
        skid = max(0.0, -v)
        shift = ax * S - skid * 22.0 + push * 4.0
        if d > 0:
            shift = ax * S
        bx = X(ax + BUMPER)
        for i in self.order:
            sl = self.slots[i]
            age = t - sl["ta"]
            if age < 0:
                continue
            sc = self.depth_scale(sl["y"]) * 1.75
            pop = ease_out_back(clamp(age / 0.25)) if age < 0.25 and sl["ta"] > 0 else 1.0
            x = sl["x"] + shift
            if d > 0:                                                      # tumble forward after the truck
                x += 40.0 * ease_out(clamp(d / 0.6), 2) * (0.5 + 0.5 * ((i * 0.618) % 1.0))
            self.draw_kitten(ctx, x, sl["y"] - sl["lift"], S * sc * pop, sl, t, push * (0.5 + 0.5 * k) if d < 0 else 0.0,
                             skid, d > 0)

    # ------------------------------------------------------------ text
    QY = 262.0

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
        col = mix(CREAM, hex_rgb("#FFC23D"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)) - 0.05 * ramp(d, 0.3, 0.7)
            col = GOLD
        ctx.save()
        ctx.translate(HX, 415)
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
    def meow(rng, k):
        f = 640.0 * 2 ** (0.45 * rng.random() + 0.3 * k)
        a = au.glide(f * 0.85, f * 1.35, 0.07, harm=0.8)
        b = au.glide(f * 1.35, f * 0.75, 0.15, decay=0.09, harm=0.8)
        x = np.concatenate([a, b])
        return x * (1.0 + 0.3 * np.sin(TAU * 38.0 * np.arange(len(x)) / au.SR))

    @staticmethod
    def siren(dur):
        a = au.glide(620, 1240, dur * 0.55, harm=0.5)
        b = au.glide(1240, 760, dur * 0.45, decay=dur * 0.4, harm=0.5)
        return np.concatenate([a, b])

    def audio(self):
        rng = np.random.default_rng(self.seed + 9)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=23, gain=0.5)
        for i, te in enumerate(self.ev_t[:-1]):                        # a meow and a pluck as each group joins
            k = self.progress(te)
            for _ in range(1 + int(1.2 * k) if i % 2 == 0 or k < 0.5 else 0):
                au.place(fx, self.meow(rng, k), te + 0.06 * rng.random(), 0.06 + 0.12 * k, rng.uniform(-0.6, 0.3))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.07 + 0.06 * k, 0.1)
        hits = np.zeros((n + tail, 2))
        duck = np.ones(n + tail)
        for i, t0 in enumerate(LURCHES):                                # creak up the edge, clunk back, paws skid
            k = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.45 / max(0.5, nxt - t0))
            ts = max(0.0, t0)
            au.place(fx, au.glide(150 + 40 * k, 230 + 90 * k, 0.32, decay=0.2, harm=0.95), ts, 0.08 + 0.12 * k, 0.2)
            sq = au.noise(rng, 0.25, 1800, 4200) * np.exp(-np.arange(int(0.25 * sr)) / sr / 0.1)
            au.place(fx, sq, ts + 0.12 / sp, 0.03 + 0.07 * k, 0.25)
            tc = t0 + 0.70 / sp
            au.place(hits, au.boom(rng, 0.4, 170.0, 75.0), tc, 0.22 + 0.40 * k, 0.2)
            au.place(hits, au.noise(rng, 0.08, 1500, 6000) * np.exp(-np.arange(int(0.08 * sr)) / sr / 0.02), tc,
                     0.10 + 0.20 * k, 0.2)
            i0, i1 = int((tc - 0.12) * sr), int(tc * sr)
            if i0 > 0:
                duck[i0:i1] = np.minimum(duck[i0:i1], 0.35 + 0.65 * np.cos(np.linspace(0, np.pi, i1 - i0)) ** 2)
                duck[i1:i1 + int(0.25 * sr)] = np.minimum(duck[i1:i1 + int(0.25 * sr)],
                                                          np.linspace(0.35, 1.0, int(0.25 * sr)))
            sk = au.noise(rng, 0.30, 700, 3000) * np.exp(-np.arange(int(0.30 * sr)) / sr / 0.11)
            au.place(fx, sk, t0 + 0.74 / sp, 0.08 + 0.14 * k, -0.3)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        au.place(fx, au.boom(rng, 0.5, 150.0, 60.0), T + 0.30, 0.22, 0.2)
        au.place(fx, self.siren(0.9), T + 0.05, 0.10, 0.2)
        for j in range(10):
            au.place(fx, self.meow(rng, 1.0), T + 0.12 + 0.06 * j, 0.09, rng.uniform(-0.7, 0.4))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.04 * j, 0.17, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.35), self.T_TOTAL - 0.55 + 0.11 * j, 0.10)
        mix_ = (au.reverb(fx, rng, decay=1.0, wet=0.12) + bed) * duck[:, None] + au.reverb(hits, rng, decay=0.6, wet=0.08)
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Can a Pile of Kittens Get This Fire Truck Unstuck? \U0001F692"
        assert len(title) <= 60
        desc = (
            "More or less than 5,000 kittens? Comment your number \U0001F447\n"
            "The fire engine's front wheels dropped into a pothole 6 inches deep, and kittens are pushing it back out. "
            "A wheel stuck in a hole pivots on the edge, so the push has to beat the weight on that wheel times the "
            "steepness of the climb, not just its rolling resistance. Model: an 18,000 kg (39,700 lb) fire engine with "
            "40% of its weight on the front axle, front tires 1.08 m (42 in) tall, a 6 in (0.152 m) pothole edge, "
            "rolling resistance 0.008 for the rear wheels, and kittens of 1 kg (2.2 lb) whose paws grip dry asphalt "
            "at 0.8, so each one pushes at most 0.8 times its own weight. Ideal case: every kitten pushes at full grip "
            "at the same time and every kitten has its paws on the road, the push acts at axle height, so the "
            "weight on each axle stays the same, the wheel is rigid and the edge is sharp. The small climbs before "
            "the end are for show, not part of the math, and they always roll back. The street shows a sample of the pack, the counter has "
            "every kitten.\n"
            "New How Many? every day.\n"
            "Made by Predixel: a coded simulation. The street, the truck and every meow are drawn and synthesized "
            "from plain math, with no footage, samples or stock media.\n"
            "#simulation #kittens #physics")
        pinned = "Guess the number of kittens \U0001F447 Closest guess gets a \u2705"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt and f"{ANSWER:,}" not in txt
        return dict(
            title=title, description=desc,
            tags=["kittens", "fire truck", "pothole", "how many kittens", "fire engine", "physics",
                  "physics simulation", "prediction", "satisfying", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of kittens and a fire truck, nothing "
                                              "realistic that could be mistaken for real animals or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "fire engine (pumper) 18,000 kg (39,700 lb), 40% on the front axle (7,200 kg), 10,800 kg on the rear",
                f"front tires 315/80R22.5, 1.0755 m tall (R = {R:.3f} m), taken as rigid",
                f"pothole depth 6 in = 0.1524 m with a sharp edge: phi = {math.degrees(PHI):.1f} deg, "
                f"tan(phi) = {TAN_PHI:.3f}",
                "push at the front axle to roll over the edge = front axle weight x tan(phi), rear wheels need "
                "rolling resistance 0.008 x rear axle weight",
                "kitten 1.0 kg (2.2 lb), paw grip on dry asphalt 0.8 (stated simplification), max push = 7.85 N",
                f"kittens = ({PUSH_FRONT:,.0f} N + {PUSH_REAR:,.0f} N) / {KIT_PUSH:.3f} N = {EXACT:,.1f}, rounded up",
                "the small climbs before the end are for show, not part of the math, and they always roll back",
            ],
        )
