"""MUD TRUCK (SCALE family, pulling a bogged truck out of a rut): how many goats pull the cement truck out of the mud?

Side view on a farm track. A loaded cement mixer truck has sunk in a mud hole right up to its wheel hubs. Goats in
harnesses on ropes pull it forward (left) up the lip of the rut. It is already straining on frame 0: the drum turns, the
wheels spin and throw mud. Every surge drags the truck forward a little and tips its nose up, then it slides back into
the hole with a squelch and the goats skid. Only when the whole herd can pull hard enough does it come out (the reveal).

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * pull needed to drag a bogged vehicle up a grade = W x (mud factor x cos(theta) + sin(theta));
  * mud factor 1.0 for a vehicle sunk to the wheel hubs (the usual winching rule of thumb: stuck to the axles takes
    about 100% of the vehicle's weight in pull, before any slope);
  * the rut lip the truck must climb out over is a 10% grade: theta = atan(0.10) = 5.71 deg;
  * loaded mixer truck 30,000 kg (66,100 lb): 12,000 kg truck plus 7.5 m3 of concrete at 2,400 kg/m3;
  * pull = 30,000 x 9.81 x (1.0 x 0.99504 + 0.09950) = 322,124 N (about 72,400 lbf);
  * goat 60 kg (132 lb), hoof grip on dry grass 0.6: the most a goat can pull is 0.6 x its weight = 353.16 N;
  * goats = 322,124 / 353.16 = 912.1 -> ANSWER = 913.
Ideal case: every goat pulls at full grip at the same time, the ropes pull along the grade, the truck's own spinning
wheels add nothing, and no pulleys are used. The bank and the rope angles are drawn steeper for show, the
math puts the goats on level dry grass with the ropes pulling along the 10% rut lip. The herd on screen is thinned (1:1 up to 10, then log-scaled), the counter
shows every goat. The small surges before the end are for show, not part of the math, and they always slide back.
At exactly the answer the truck would only just start to creep, so the climb out at the reveal is sped up for show.
Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene, schedule

G = 9.81
M_EMPTY, V_CONC, RHO_CONC = 12000.0, 7.5, 2400.0
M_TRUCK = M_EMPTY + V_CONC * RHO_CONC
MUD = 1.0
GRADE = 0.10
THETA = math.atan(GRADE)
PULL = M_TRUCK * G * (MUD * math.cos(THETA) + math.sin(THETA))
M_GOAT, MU = 60.0, 0.6
GOAT_PULL = MU * M_GOAT * G
EXACT = PULL / GOAT_PULL
ANSWER = int(math.ceil(EXACT))
PULL_LBF = PULL / 4.44822
assert M_TRUCK == 30000.0 and ANSWER == 913 and round(PULL_LBF, -2) == 72400

T_REVEAL = 23.0
T_TOTAL = 24.0

S = 130.0                        # px per metre
X0 = 557.0                      # front hub x on screen at rest
HUBY = 1470.0                   # hub height on screen at rest (the mud surface)
GY = 1458.0                     # firm ground line
HX = 475.0                      # text center
R = 0.53                        # tire radius, m
REAR_AX = (4.9, 6.25)           # rear tandem axles, m behind the front axle
PIVOT = 5.6                     # the body pitches about the middle of the tandem
BUMPER = -1.32
ONE_TO_ONE = 10
ROWS, COLS = 6, 16
BANK_P0 = (392.0, 1486.0)       # foot of the rising bank in front of the cab (screen px)
BANK_D = (-0.677, -0.736)       # up the bank toward the top left
ROW_OFF = (4.0, -44.0)          # each row further back sits this much higher on the bank top
LURCHES = (-0.10, 2.2, 4.1, 5.6, 7.2, 8.5, 9.9, 11.0, 12.3, 13.2, 14.4, 15.2, 16.2, 17.0, 17.7, 18.5, 19.1, 19.8,
           20.4, 21.1, 21.7, 22.3)
ORANGE_HI, ORANGE, ORANGE_LO = hex_rgb("#FFB347"), hex_rgb("#F07F1A"), hex_rgb("#9A4A08")
DRUM_HI, DRUM, DRUM_LO = hex_rgb("#F4F6FA"), hex_rgb("#C4CAD4"), hex_rgb("#6B7380")
MUD_HI, MUD_C, MUD_LO = hex_rgb("#8A5E3A"), hex_rgb("#5E3B21"), hex_rgb("#352012")
COATS = ((hex_rgb("#F6F2EA"), hex_rgb("#FFFFFF"), hex_rgb("#BDB4A6")),     # white
         (hex_rgb("#A2643A"), hex_rgb("#E3B88E"), hex_rgb("#5C3418")),     # brown
         (hex_rgb("#34323A"), hex_rgb("#7A7682"), hex_rgb("#17161A")),     # black
         (hex_rgb("#D9A86C"), hex_rgb("#F6DDB4"), hex_rgb("#8E6230")),     # tan
         (hex_rgb("#9EA2A8"), hex_rgb("#E4E6EA"), hex_rgb("#5D6168")))     # gray
HORN = hex_rgb("#C9B28E")


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def drawn(c, m):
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


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def ink(ctx, w):
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def tug_shape(u):
    """+1: the herd surges and the truck creeps up the lip. -1: it slides back and the herd skids."""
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
    QUESTION = ("HOW MANY GOATS PULL THE TRUCK OUT?",)
    UNIT = ("GOAT", "GOATS")
    WHY = ("HUB-DEEP MUD HOLDS BACK ITS WHOLE WEIGHT",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 45
    CEILING_DB = -3.9
    EQ = ((50, -16.0), (120, -11.0), (250, -6.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        self.ev_t, self.ev_c = schedule(self.answer, self.T_REV, dt0=0.5, dt1=0.17)
        rng = np.random.default_rng(41)
        slots = []
        for r in range(ROWS):                                              # rows following the slope of the bank
            sc = 0.66 - 0.032 * r
            for j in range(COLS):
                u = 70.0 + j * 0.60 * S * sc + (24.0 if r % 2 else 0.0) + rng.uniform(-4, 4)
                slots.append(dict(u=u, r=r, j=j, sc=sc, ph=TAU * rng.random(), coat=int(rng.integers(0, 5))))
        order = sorted(range(len(slots)), key=lambda i: slots[i]["j"] + 0.35 * slots[i]["r"] + 0.2 * rng.random())
        self.m = len(slots)
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.m, drawn(c, self.m))
            for q, i in enumerate(order[prev:n]):
                slots[i]["ta"] = te + 0.03 * q
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        self.f = [0.25 + 0.68 * (i / (len(LURCHES) - 1)) ** 1.15 for i in range(len(LURCHES))]
        # wheel spin angle: integrated so the spin speeds up in every surge
        self.spin_dt = 1.0 / 240
        ts = np.arange(0, T_TOTAL + 1, self.spin_dt)
        rate = np.array([2.5 + 16.0 * max(0.0, self.tug(t)[0]) * (0.5 + 0.5 * self.progress(t)) for t in ts])
        self.spin_tab = np.cumsum(rate) * self.spin_dt
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        reac = []
        for t0 in LURCHES:
            if 5.0 <= t0 <= 15.0:
                tt = np.linspace(t0, t0 + 1.2, 80)
                pts = [self.cab_corner(t) for t in tt]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                reac.append(round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1))
        self.reactions = reac
        self.stats = self.base_drama(
            truck_kg=M_TRUCK, empty_truck_kg=M_EMPTY, concrete_m3=V_CONC, concrete_kg_m3=RHO_CONC, mud_factor=MUD,
            grade=GRADE, grade_deg=round(math.degrees(THETA), 2), pull_needed_N=round(PULL, 1),
            pull_needed_lbf=round(PULL_LBF, 0), goat_kg=M_GOAT, grip=MU, goat_pull_N=round(GOAT_PULL, 2),
            exact_goats=round(EXACT, 2), pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1),
            goats_drawn_max=self.m, surges_s=list(LURCHES), surge_fraction=[round(v, 2) for v in self.f],
            truck_reaction_px_5_to_15s=reac,
            note="answer = ceil(W (mud cos(theta) + sin(theta)) / (mu m g)); goats thinned on screen, counter exact")

    @staticmethod
    def depth_scale(y):
        return 0.70 + 0.45 * (y - (HUBY - 40)) / 440.0

    # ------------------------------------------------------------ motion
    def tug(self, t):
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

    def spin(self, t):
        i = int(clamp(t / self.spin_dt, 0, len(self.spin_tab) - 1))
        return float(self.spin_tab[i])

    def pose(self, t):
        """forward shift (m, + = toward the goats), lift (m), nose-up pitch (rad), tug v"""
        d = t - self.T_REV
        if d < 0:
            v, f, drop, idx = self.tug(t)
            fwd = f * 0.25 * max(0.0, v) - 0.06 * f * max(0.0, -v)
            pitch = f * 0.095 * max(0.0, v)
            if drop >= 0:                                              # thump and rock as it slides back in
                k = (idx + 1) / len(LURCHES)
                pitch -= (0.012 + 0.02 * k) * math.exp(-drop / 0.25) * math.sin(drop * 22.0)
            lift = 0.10 * f * max(0.0, v)
            return fwd, lift, pitch, v
        f = self.f[-1]
        e = ease_in_out(clamp(d / 0.85))
        fwd = f * 0.25 + 0.55 * e
        lift = 0.10 * f + (R + 0.25 - 0.10 * f) * ease_out(clamp(d / 0.7), 2)
        pitch = 0.12 * ease_out(clamp(d / 0.5), 2) + 0.02 * math.exp(-d / 0.3) * math.sin(d * 20)
        return fwd, lift, pitch, 1.0

    def body_xform(self, ctx, t):
        fwd, lift, pitch, _ = self.pose(t)
        px, py = X0 + (PIVOT - fwd) * S, HUBY - lift * S
        ctx.translate(px, py)
        ctx.rotate(pitch)
        ctx.translate(-PIVOT * S, 0)
        ctx.scale(S, S)

    def to_scr(self, t, lx, ly):
        fwd, lift, pitch, _ = self.pose(t)
        px, py = X0 + (PIVOT - fwd) * S, HUBY - lift * S
        dx, dy = (lx - PIVOT) * S, ly * S
        c, s = math.cos(pitch), math.sin(pitch)
        return px + dx * c - dy * s, py + dx * s + dy * c

    def cab_corner(self, t):
        return self.to_scr(t, -1.12, -2.75)

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        fwd, lift, pitch, v = self.pose(t)
        # hold the opening framing to the reveal (truck stays about 26% of the height), slow push-in on top
        zoom = 1.125 + 0.06 * k ** 2 + 0.04 * (1 - ease_out(clamp(t / 0.4), 2))
        shake = 1.5 * k * k + 6.0 * max(0.0, v) * k + (12.0 * math.exp(-d / 0.25) if d > 0 else 0.0)
        cx, cy = 950.0, 1500.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_sky(ctx, t, k)
        self.draw_field(ctx, t, k)
        self.draw_pit(ctx, t, k)
        self.draw_bank(ctx, t, k)
        self.draw_truck(ctx, t, k, d)
        self.draw_mud_front(ctx, t, k, d)
        self.draw_splash(ctx, t, k, d)
        self.draw_herd(ctx, t, k, v, d, back=False)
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
        ctx.set_source(lin(0, 0, 0, GY - 120, ((0, mix(hex_rgb("#3E86D8"), hex_rgb("#4A2C78"), k)),
                                               (0.6, mix(hex_rgb("#8CC8F5"), hex_rgb("#E8708A"), k)),
                                               (1, mix(hex_rgb("#E6F5FF"), hex_rgb("#FFC27A"), k)))))
        ctx.rectangle(-200, -200, W + 400, GY + 200)
        ctx.fill()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, 820, 700 + 260 * k, 520, mix((1, 0.95, 0.8), (1, 0.55, 0.3), k), 0.25 + 0.2 * k)
        ctx.restore()
        for i in range(5):                                                 # clouds drifting
            h1 = (i * 0.618034) % 1.0
            x = (h1 * 1500 + 12 * t * (0.6 + 0.4 * h1)) % 1500 - 220
            y = 640 + 300 * ((i * 0.381966 + 0.2) % 1.0)
            for ox, rr in ((-0.8, 0.7), (0.0, 1.0), (0.85, 0.75)):
                ell(ctx, x + ox * 110, y, rr * 110, rr * 42)
                ctx.set_source_rgba(1, 1, 1, 0.22)
                ctx.fill()
        # rolling hills, two layers
        for layer, (base, amp, col) in enumerate(((GY - 190, 60, hex_rgb("#7FB86A")), (GY - 130, 45, hex_rgb("#5E9E4C")))):
            ctx.move_to(-200, H)
            for xi in range(-200, W + 220, 20):
                ctx.line_to(xi, base - amp * (0.5 + 0.5 * math.sin(xi / (260 - 60 * layer) + 1.3 * layer)))
            ctx.line_to(W + 220, H)
            ctx.close_path()
            ctx.set_source_rgb(*mix(col, mix(hex_rgb("#6E5A4A"), hex_rgb("#4C3E3A"), layer), 0.55 * k))
            ctx.fill()
        # a barn and a fence far away
        bx, by = 720.0, GY - 150
        poly(ctx, ((bx - 60, by), (bx - 60, by - 70), (bx, by - 115), (bx + 60, by - 70), (bx + 60, by)))
        ctx.set_source(lin(bx - 60, 0, bx + 60, 0, ((0, hex_rgb("#B8322A")), (0.5, hex_rgb("#E0483C")),
                                                     (1, hex_rgb("#8A2018")))))
        ctx.fill_preserve()
        ink(ctx, 3)
        ctx.rectangle(bx - 18, by - 44, 36, 44)
        ctx.set_source_rgb(*hex_rgb("#F3E9D6"))
        ctx.fill_preserve()
        ink(ctx, 2.5)

    def draw_field(self, ctx, t, k):
        ctx.set_source(lin(0, GY - 120, 0, H, ((0, mix(hex_rgb("#6DB356"), hex_rgb("#7E8A4A"), k)),
                                               (1, mix(hex_rgb("#2F6A28"), hex_rgb("#334020"), k)))))
        ctx.rectangle(-200, GY - 120, W + 400, H)
        ctx.fill()
        for i in range(-2, 16):                                            # fence posts on the far edge
            x = i * 80 + 10
            ctx.rectangle(x, GY - 160, 8, 46)
            ctx.set_source_rgb(*hex_rgb("#7A5634"))
            ctx.fill()
        for yy in (GY - 150, GY - 132):
            ctx.rectangle(-200, yy, W + 400, 5)
            ctx.set_source_rgb(*hex_rgb("#8E6A44"))
            ctx.fill()
        for j in range(70):                                                # grass tufts
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            x, y = -60 + 1250 * h1, GY - 100 + 500 * h2
            for q in (-1, 0, 1):
                ctx.move_to(x + 4 * q, y)
                ctx.line_to(x + 8 * q + 2 * math.sin(t * 2 + j), y - 12 - 6 * h2)
            ctx.set_source_rgba(0.15, 0.35, 0.12, 0.5)
            ctx.set_line_width(2.5)
            ctx.stroke()
        # dirt track the goats stand on
        ctx.move_to(-200, GY - 80)
        ctx.line_to(W + 200, GY - 80)
        ctx.line_to(W + 200, GY + 330)
        ctx.line_to(-200, GY + 330)
        ctx.close_path()
        ctx.set_source(lin(0, GY - 80, 0, GY + 330, ((0, mix(hex_rgb("#B99568"), hex_rgb("#9A7A5C"), k)),
                                                     (1, mix(hex_rgb("#8C6A44"), hex_rgb("#6A5040"), k)))))
        ctx.fill()

    def draw_pit(self, ctx, t, k):
        # the mud hole the truck sits in: back bank, dark wet surface, rut lip in front of the front wheel
        x0 = X0 - 1.0 * S - 10
        ctx.move_to(x0, GY - 78)
        ctx.curve_to(x0 + 60, GY - 96, W + 100, GY - 96, W + 200, GY - 90)
        ctx.line_to(W + 200, HUBY + 60)
        ctx.line_to(x0 + 30, HUBY + 60)
        ctx.curve_to(x0 - 20, HUBY + 40, x0 - 30, GY - 40, x0, GY - 78)
        ctx.close_path()
        ctx.set_source(lin(0, GY - 96, 0, HUBY + 60, ((0, MUD_HI), (0.5, MUD_C), (1, MUD_LO))))
        ctx.fill_preserve()
        ink(ctx, 4)
        for j in range(14):                                                # wet shine
            h1 = (j * 0.618034) % 1.0
            h2 = (j * 0.754877) % 1.0
            ell(ctx, x0 + 60 + 700 * h1, GY - 70 + 110 * h2, 26 + 30 * h2, 4 + 3 * h2)
            ctx.set_source_rgba(1, 0.9, 0.75, 0.13)
            ctx.fill()

    # ------------------------------------------------------------ truck (faces left, local metres, y down, origin front hub)
    def draw_truck(self, ctx, t, k, d):
        fwd, lift, pitch, v = self.pose(t)
        ell(ctx, X0 + (3.2 - fwd) * S, HUBY - 6, 4.8 * S, 12)               # shadow on the mud
        ctx.set_source_rgba(0, 0, 0, 0.30)
        ctx.fill()
        ctx.save()
        self.body_xform(ctx, t)
        lw = 4.0 / S
        # chassis rail
        ctx.rectangle(-1.2, -0.68, 8.9, 0.32)
        ctx.set_source(lin(0, -0.68, 0, -0.36, ((0, hex_rgb("#4A4E58")), (1, hex_rgb("#1E2026")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        # drum pedestals
        for xa, h in ((1.6, 1.15), (4.5, 1.6)):
            poly(ctx, ((xa - 0.28, -0.68), (xa - 0.12, -0.68 - h), (xa + 0.12, -0.68 - h), (xa + 0.28, -0.68)))
            ctx.set_source(lin(xa - 0.28, 0, xa + 0.28, 0, ((0, ORANGE_LO), (0.4, ORANGE), (1, ORANGE_LO))))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
        # water tank behind the cab
        ctx.rectangle(1.0, -2.4, 0.42, 1.72)
        ctx.set_source(lin(1.0, 0, 1.42, 0, ((0, DRUM_LO), (0.4, DRUM_HI), (1, DRUM_LO))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        # the drum: tilted, rear end up, with turning spiral stripes
        ctx.save()
        ctx.translate(3.0, -2.05)
        ctx.rotate(-0.16)
        ctx.scale(0.6, 1.0)
        outline = [(-2.75, -0.35), (-1.9, -1.08), (0.6, -1.25), (2.2, -0.95), (3.0, -0.55), (3.0, 0.55),
                   (2.2, 0.95), (0.6, 1.25), (-1.9, 1.08), (-2.75, 0.35)]
        poly(ctx, outline)
        ctx.set_source(lin(0, -1.25, 0, 1.25, ((0, DRUM_HI), (0.25, DRUM), (0.75, DRUM), (1, DRUM_LO))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip_preserve()
        ph = (t * 0.55) % 1.0
        for i in range(-2, 9):
            xs = -3.0 + (i + ph) * 0.85
            ctx.move_to(xs, -1.4)
            ctx.curve_to(xs + 0.35, -0.5, xs + 0.15, 0.5, xs + 0.55, 1.4)
            ctx.set_source_rgba(*ORANGE, 0.85)
            ctx.set_line_width(0.22)
            ctx.stroke()
        ctx.rectangle(-3, -1.3, 6.2, 0.5)                                  # top highlight band
        ctx.set_source_rgba(1, 1, 1, 0.22)
        ctx.fill()
        ctx.restore()
        ctx.new_path()
        poly(ctx, outline)
        ink(ctx, lw)
        ctx.rectangle(3.0, -0.45, 0.25, 0.9)                               # drum mouth
        ctx.set_source_rgb(*hex_rgb("#2A2C33"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ctx.restore()
        # hopper and chute at the back
        poly(ctx, ((6.35, -3.25), (7.05, -3.45), (6.85, -2.75), (6.5, -2.65)))
        ctx.set_source(lin(7.0, 0, 7.8, 0, ((0, ORANGE_LO), (0.5, ORANGE_HI), (1, ORANGE_LO))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        poly(ctx, ((6.55, -2.2), (7.8, -1.55), (7.75, -1.35), (6.5, -1.95)))
        ctx.set_source(lin(0, -2.3, 0, -1.45, ((0, DRUM_HI), (1, DRUM_LO))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        # fenders over the rear wheels
        for xa in REAR_AX:
            ctx.new_sub_path()
            ctx.arc(xa, 0.0, R + 0.12, math.pi, TAU)
            ctx.set_source_rgb(*hex_rgb("#22242A"))
            ctx.set_line_width(0.14)
            ctx.stroke()
        # cab
        cab = ((-1.22, -0.42), (-1.25, -2.30), (-1.0, -2.80), (0.95, -2.80), (0.95, -0.42))
        poly(ctx, cab)
        ctx.set_source(lin(0, -2.8, 0, -0.42, ((0, ORANGE_HI), (0.2, ORANGE), (0.85, ORANGE), (1, ORANGE_LO))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-0.95, -2.70)
        ctx.line_to(0.85, -2.70)
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(0.05)
        ctx.stroke()
        poly(ctx, ((-1.12, -1.75), (-1.12, -2.25), (-0.92, -2.62), (0.0, -2.62), (0.0, -1.75)))   # front window
        ctx.set_source(lin(-1.1, -2.6, 0, -1.75, ((0, hex_rgb("#E8F6FF")), (0.45, hex_rgb("#8EC2EE")),
                                                  (1, hex_rgb("#3A5F94")))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ctx.move_to(-0.85, -2.5)
        ctx.line_to(-0.5, -1.85)
        ctx.set_source_rgba(1, 1, 1, 0.5)
        ctx.set_line_width(0.07)
        ctx.stroke()
        ctx.rectangle(0.14, -2.62, 0.68, 0.87)                             # rear side window
        ctx.set_source(lin(0.1, -2.6, 0.8, -1.75, ((0, hex_rgb("#D8EEFF")), (1, hex_rgb("#3A5F94")))))
        ctx.fill_preserve()
        ink(ctx, lw * 0.8)
        ctx.move_to(0.07, -2.75)                                           # door seam and handle
        ctx.line_to(0.07, -0.5)
        ink(ctx, lw * 0.6)
        ctx.rectangle(-0.3, -1.6, 0.22, 0.06)
        ctx.set_source_rgb(*DRUM)
        ctx.fill()
        ctx.rectangle(-1.25, -1.05, 2.2, 0.12)                             # reflective stripe
        ctx.set_source_rgb(*hex_rgb("#FFF0B8"))
        ctx.fill()
        ell(ctx, -1.22, -0.85, 0.06, 0.12)                                 # headlight
        ctx.set_source_rgb(1.0, 0.97, 0.8)
        ctx.fill()
        ctx.rectangle(BUMPER, -0.62, 0.20, 0.42)                           # bumper and tow hook
        ctx.set_source(lin(0, -0.62, 0, -0.2, ((0, hex_rgb("#D6DCE4")), (1, hex_rgb("#4A505A")))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.new_sub_path()
        ctx.arc(BUMPER - 0.08, -0.40, 0.08, 0, TAU)
        ink(ctx, 0.05)
        # front wheel well
        ctx.new_sub_path()
        ctx.arc(0.0, 0.0, R + 0.12, math.pi, TAU)
        ctx.set_source_rgb(*hex_rgb("#22242A"))
        ctx.set_line_width(0.14)
        ctx.stroke()
        # mud caked on the lower body, thicker as the struggle goes on
        for j in range(9):
            h1 = (j * 0.618034) % 1.0
            ell(ctx, -1.0 + 8.6 * h1, -0.5 - 0.25 * ((j * 0.754877) % 1.0), 0.18 + 0.12 * k, 0.07 + 0.05 * k)
            ctx.set_source_rgba(*MUD_C, 0.85)
            ctx.fill()
        # wheels
        sp = self.spin(t)
        for xa in (0.0,) + REAR_AX:
            self.draw_wheel(ctx, xa, sp)
        ctx.restore()

    def draw_wheel(self, ctx, xa, spin):
        r = R
        ctx.save()
        ctx.translate(xa, 0.0)
        ell(ctx, 0, 0, r, r)
        ctx.set_source(rad(0, 0, r, ((0, hex_rgb("#3A3D46")), (0.62, hex_rgb("#22242B")), (0.9, hex_rgb("#2E3038")),
                                     (1, hex_rgb("#0C0D10"))), -0.2 * r, -0.25 * r))
        ctx.fill_preserve()
        ink(ctx, 4.0 / S)
        ctx.rotate(-spin)                                                  # rolls toward the goats
        for j in range(16):
            a0 = j * TAU / 16
            ctx.move_to(0.86 * r * math.cos(a0), 0.86 * r * math.sin(a0))
            ctx.line_to(0.99 * r * math.cos(a0 + 0.1), 0.99 * r * math.sin(a0 + 0.1))
        ctx.set_source_rgba(0, 0, 0, 0.65)
        ctx.set_line_width(0.06)
        ctx.stroke()
        ell(ctx, 0, 0, 0.55 * r, 0.55 * r)
        ctx.set_source(rad(0, 0, 0.55 * r, ((0, DRUM_HI), (0.6, DRUM), (1, DRUM_LO)), -0.15 * r, -0.2 * r))
        ctx.fill_preserve()
        ink(ctx, 3.0 / S)
        for j in range(6):
            a0 = j * TAU / 6
            ell(ctx, 0.34 * r * math.cos(a0), 0.34 * r * math.sin(a0), 0.05 * r, 0.05 * r)
            ctx.set_source_rgb(*INK)
            ctx.fill()
        ell(ctx, 0, 0, 0.16 * r, 0.16 * r)
        ctx.set_source_rgb(*ORANGE)
        ctx.fill_preserve()
        ink(ctx, 2.5 / S)
        ctx.restore()

    def bank_pt(self, u, r=0):
        return BANK_P0[0] + BANK_D[0] * u + ROW_OFF[0] * r, BANK_P0[1] + BANK_D[1] * u + ROW_OFF[1] * r

    def draw_bank(self, ctx, t, k):
        """The rut lip rising to the left in front of the cab, climbing into a steep grassy bank."""
        e0, e1 = self.bank_pt(-40), self.bank_pt(1000)
        top = [self.bank_pt(u, ROWS + 0.6) for u in (1000, -40)]
        poly(ctx, (e0, e1, top[0], top[1]))                                # the bank top, where the herd stands
        ctx.set_source(lin(0, top[1][1], 0, e0[1], ((0, mix(hex_rgb("#86C46A"), hex_rgb("#6E7A4A"), k)),
                                                   (1, mix(hex_rgb("#5FA04A"), hex_rgb("#4E5A34"), k)))))
        ctx.fill_preserve()
        ink(ctx, 4)
        for q in range(26):                                                # grass tufts on the bank top
            h1 = (q * 0.618034) % 1.0
            h2 = (q * 0.754877) % 1.0
            x, y = self.bank_pt(-20 + 900 * h1, (ROWS + 0.3) * h2)
            for w_ in (-1, 0, 1):
                ctx.move_to(x + 4 * w_, y)
                ctx.line_to(x + 7 * w_, y - 10)
            ctx.set_source_rgba(0.12, 0.3, 0.1, 0.5)
            ctx.set_line_width(2.5)
            ctx.stroke()
        poly(ctx, (e0, e1, (e1[0], 1580), (e0[0] + 40, 1580)))             # earth face of the bank
        ctx.set_source(lin(e1[0], 0, e0[0], 0, ((0, mix(hex_rgb("#7A5636"), hex_rgb("#5A4030"), k)),
                                                (1, mix(hex_rgb("#A57A4C"), hex_rgb("#7A5C44"), k)))))
        ctx.fill_preserve()
        ink(ctx, 4)
        for q in range(9):                                                 # stones and roots in the face
            h1 = (q * 0.618034) % 1.0
            h2 = (q * 0.754877) % 1.0
            x, y = self.bank_pt(30 + 520 * h1)
            ell(ctx, x - 10, y + 40 + 140 * h2, 10 + 6 * h2, 6 + 4 * h2)
            ctx.set_source_rgba(0, 0, 0, 0.18)
            ctx.fill()
        ctx.move_to(*e0)                                                   # wet lip where the mud meets the bank
        ctx.line_to(*self.bank_pt(160))
        ctx.set_source_rgba(*MUD_C, 0.9)
        ctx.set_line_width(16)
        ctx.stroke()

    def draw_mud_front(self, ctx, t, k, d):
        """The mud hole: tires sunk to the hubs with mud bulging round them, then a deep rutted band below."""
        yb = H + 80
        x0 = BANK_P0[0] + 20
        ctx.move_to(-300, yb)
        ctx.line_to(-300, 1548)
        ctx.line_to(x0 - 40, 1540)
        ctx.line_to(x0, HUBY + 2)
        xi = x0
        while xi < W + 220:
            ctx.line_to(xi, HUBY - 4 - 6 * math.sin(xi / 23.0 + 0.7) - 4 * math.sin(xi / 9.0 + t * 1.5))
            xi += 12
        ctx.line_to(W + 220, yb)
        ctx.close_path()
        ctx.set_source(lin(0, HUBY - 10, 0, yb, ((0, MUD_HI), (0.15, MUD_C), (0.6, MUD_LO), (1, hex_rgb("#1E120A")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        ell(ctx, 760, HUBY + 70, 420, 60)                                  # the dark hole under the truck
        ctx.set_source(rad(760, HUBY + 70, 420, ((0, hex_rgb("#1A0F08")), (1, MUD_C))))
        ctx.save()
        ctx.scale(1, 1)
        ctx.fill()
        ctx.restore()
        for q, y0 in enumerate((HUBY + 150, HUBY + 250, HUBY + 340, HUBY + 420)):   # deep ruts toward the camera
            xa = -100 + 60 * q
            ctx.move_to(xa, y0)
            ctx.curve_to(xa + 300, y0 - 22, xa + 700, y0 + 18, W + 200, y0 - 8)
            ctx.set_source_rgba(0.08, 0.04, 0.02, 0.35 + 0.05 * q)
            ctx.set_line_width(24 + 10 * q)
            ctx.stroke()
            ctx.move_to(xa + 10, y0 - 18 - 5 * q)
            ctx.curve_to(xa + 310, y0 - 40 - 5 * q, xa + 710, y0 - 2 - 5 * q, W + 200, y0 - 26 - 5 * q)
            ctx.set_source_rgba(1.0, 0.85, 0.65, 0.13)
            ctx.set_line_width(5)
            ctx.stroke()
        for q in range(7):                                                 # puddles catching the sky
            h1 = (q * 0.618034) % 1.0
            h2 = (q * 0.754877) % 1.0
            x, y = 40 + 980 * h1, HUBY + 110 + 330 * h2
            rx = 50 + 50 * h2
            ell(ctx, x, y, rx, rx * 0.22)
            ctx.set_source(lin(0, y - rx * 0.22, 0, y + rx * 0.22, ((0, mix(hex_rgb("#9CC8F0"), hex_rgb("#E08AA0"), k)),
                                                                     (1, hex_rgb("#3A2A22")))))
            ctx.fill_preserve()
            ctx.set_source_rgba(0, 0, 0, 0.45)
            ctx.set_line_width(3)
            ctx.stroke()
            ctx.move_to(x - rx * 0.5, y - rx * 0.08)
            ctx.line_to(x + rx * 0.1, y - rx * 0.12)
            ctx.set_source_rgba(1, 1, 1, 0.55)
            ctx.set_line_width(3)
            ctx.stroke()
        for j in range(12):                                                # bubbles popping
            h1 = (j * 0.618034) % 1.0
            u = (t * (0.6 + 0.5 * h1) + h1) % 1.0
            yy = HUBY + 20 + 380 * ((j * 0.754877) % 1.0)
            ell(ctx, 80 + 980 * h1, yy, 6 + 9 * u, 3 + 5 * u)
            ctx.set_source_rgba(0.75, 0.55, 0.38, 0.5 * (1 - u))
            ctx.fill()
        # mud bulging round each tire at the mud surface (stays put when the truck climbs out)
        for xa in (0.0,) + REAR_AX:
            wx, _ = self.to_scr(min(t, self.T_REV - 0.001), xa, 0.0)
            if wx > W + 120:
                continue
            rr = R * S
            for side, sz in ((-1, 1.0), (1, 0.8)):
                ell(ctx, wx + side * rr * 0.95, HUBY - 2, rr * 0.55 * sz, 20 * sz)
                ctx.set_source(lin(0, HUBY - 22, 0, HUBY + 18, ((0, MUD_HI), (1, MUD_C))))
                ctx.fill_preserve()
                ink(ctx, 3)
            ell(ctx, wx, HUBY + 8, rr * 1.15, 16)
            ctx.set_source(lin(0, HUBY - 8, 0, HUBY + 24, ((0, MUD_HI), (1, MUD_LO))))
            ctx.fill()

    def draw_splash(self, ctx, t, k, d):
        """Mud flung back by the spinning wheels in every surge, and a big burst on the way out."""
        for i, t0 in enumerate(LURCHES):                                   # big clumps thrown toward the camera
            kk = (i + 1) / len(LURCHES)
            for j in range(5):
                h = ((i * 7 + j * 5) * 0.618034) % 1.0
                u = (t - t0 - 0.08 - 0.06 * j) / 0.9
                if not (0 <= u < 1) or t >= self.T_REV:
                    continue
                x0_, y0_ = 520 + 500 * h, HUBY + 30
                x = x0_ + (60 + 140 * h) * u * (1 if j % 2 else -0.6)
                y = y0_ - (260 + 200 * kk) * u + 620 * u * u
                rr = (14 + 14 * h) * (0.7 + 0.6 * kk) * (1 + 0.6 * u)
                ell(ctx, x, y, rr, rr * 0.8, 0.5 * j)
                ctx.set_source_rgba(*MUD_C, 1 - u ** 4)
                ctx.fill_preserve()
                ctx.set_source_rgba(*INK, 0.7 * (1 - u ** 4))
                ctx.set_line_width(2.5)
                ctx.stroke()
        for i, t0 in enumerate(LURCHES):
            kk = (i + 1) / len(LURCHES)
            for xa in (0.0,) + REAR_AX:
                for j in range(7):
                    h = ((i * 11 + j * 3 + int(xa * 7)) * 0.618034) % 1.0
                    ts = t0 + 0.05 + 0.08 * j
                    u = (t - ts) / 0.7
                    if not (0 <= u < 1) or t >= self.T_REV:
                        continue
                    sx, sy = self.to_scr(ts, xa + 0.3, 0.0)
                    vx = (90 + 160 * h) * (0.6 + 0.6 * kk)
                    vy = (220 + 260 * ((j * 0.754877) % 1.0)) * (0.6 + 0.6 * kk)
                    x = sx + vx * u * 0.7
                    y = sy - vy * u * 0.7 + 0.5 * 900 * (u * 0.7) ** 2
                    rr = (6 + 9 * h) * (1 - 0.4 * u) * (0.8 + 0.5 * kk)
                    ell(ctx, x, y, rr, rr * 0.8)
                    ctx.set_source_rgba(*MUD_C, 0.95 * (1 - u ** 3))
                    ctx.fill_preserve()
                    ctx.set_source_rgba(*INK, 0.6 * (1 - u ** 3))
                    ctx.set_line_width(2)
                    ctx.stroke()
        if d > 0:
            for j in range(26):
                h = (j * 0.618034) % 1.0
                u = clamp(d / (0.75 + 0.3 * h))
                if u >= 1:
                    continue
                sx = X0 + (h * 7.0 - 0.5) * S
                x = sx + (2 * h - 1) * 260 * u
                y = HUBY - (300 + 300 * ((j * 0.754877) % 1.0)) * u + 700 * u * u
                rr = 10 + 12 * ((j * 0.38) % 1.0)
                ell(ctx, x, y, rr, rr * 0.8)
                ctx.set_source_rgba(*MUD_C, 1 - u)
                ctx.fill()

    # ------------------------------------------------------------ goats
    def draw_goat(self, ctx, x, y, s, sl, t, pull, skid, won, slope=0.0):
        """Goat seen from the side, facing left (away from the truck), metres with y down from the hooves."""
        coat, light, dark = COATS[sl["coat"]]
        ph = sl["ph"]
        step = math.sin(t * 14.0 + ph)
        lw = max(2.2, 0.03 * s) / s
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(s, s)
        ell(ctx, 0.0, 0.01, 0.55, 0.06)
        ctx.set_source_rgba(0, 0, 0, 0.28)
        ctx.fill()
        if won:
            ctx.translate(0, -0.10 * abs(math.sin(t * 10 + ph)))
        lean = -0.20 * pull + 0.12 * skid + slope
        ctx.rotate(lean)
        for sx, phase in ((0.30, 1), (0.22, -1), (-0.24, -1), (-0.32, 1)):   # legs: hind legs dig in when pulling
            fx = sx + (0.16 * pull if sx > 0 else -0.12 * pull) + 0.10 * skid
            lift_ = 0.05 * max(0.0, phase * step) * (1 - skid)
            ctx.move_to(sx, -0.48)
            ctx.line_to(sx + 0.5 * (fx - sx), -0.25)
            ctx.line_to(fx, -lift_)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.11 + lw)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*(coat if phase > 0 else mix(coat, dark, 0.35)))
            ctx.set_line_width(0.09)
            ctx.stroke()
            ell(ctx, fx, -lift_ - 0.02, 0.05, 0.03)
            ctx.set_source_rgb(*hex_rgb("#2A2420"))
            ctx.fill()
        ctx.move_to(0.40, -0.66)                                           # tail flicks up
        ctx.line_to(0.50, -0.82 + 0.04 * math.sin(t * 9 + ph))
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.09 + lw)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*coat)
        ctx.set_line_width(0.07)
        ctx.stroke()
        ell(ctx, 0.02, -0.60, 0.44, 0.19)                                  # body
        ctx.set_source(rad(0.0, -0.66, 0.48, ((0, mix(coat, light, 0.5)), (0.7, coat), (1, dark)), -0.08, -0.06))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.rectangle(-0.20, -0.80, 0.10, 0.40)                            # harness strap
        ctx.set_source_rgb(*hex_rgb("#C0392B"))
        ctx.fill_preserve()
        ink(ctx, lw * 0.7)
        # neck and head
        hx, hy = -0.50, -0.86 + 0.06 * pull - 0.03 * skid
        poly(ctx, ((-0.28, -0.72), (-0.40, -0.52), (hx + 0.06, hy + 0.08), (hx + 0.02, hy - 0.06)))
        ctx.set_source_rgb(*coat)
        ctx.fill()
        for ex, rot in ((0.08, 0.6),):                                     # ear
            ell(ctx, hx + ex, hy - 0.02, 0.10, 0.035, rot)
            ctx.set_source_rgb(*mix(coat, dark, 0.3))
            ctx.fill_preserve()
            ink(ctx, lw * 0.8)
        ctx.move_to(hx + 0.02, hy - 0.08)                                  # horns curl back
        ctx.curve_to(hx + 0.05, hy - 0.22, hx + 0.18, hy - 0.26, hx + 0.24, hy - 0.16)
        ctx.set_source_rgb(*INK)
        ctx.set_line_width(0.07 + lw)
        ctx.stroke_preserve()
        ctx.set_source_rgb(*HORN)
        ctx.set_line_width(0.05)
        ctx.stroke()
        ell(ctx, hx - 0.05, hy + 0.01, 0.15, 0.09, 0.45)                   # head, muzzle down-forward
        ctx.set_source(rad(hx - 0.05, hy, 0.17, ((0, mix(coat, light, 0.55)), (0.75, coat), (1, dark)), -0.03, -0.04))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(hx - 0.13, hy + 0.08)                                  # beard
        ctx.line_to(hx - 0.12, hy + 0.20)
        ctx.line_to(hx - 0.06, hy + 0.09)
        ctx.close_path()
        ctx.set_source_rgb(*mix(coat, light, 0.4))
        ctx.fill_preserve()
        ink(ctx, lw * 0.7)
        ex, ey = hx - 0.02, hy - 0.03
        if pull > 0.55 and not won:                                        # squeezed eye while pulling
            ctx.move_to(ex - 0.035, ey)
            ctx.line_to(ex + 0.035, ey - 0.005)
            ink(ctx, 0.02)
        else:
            ell(ctx, ex, ey, 0.035, 0.03)
            ctx.set_source_rgb(*hex_rgb("#F5C542"))
            ctx.fill_preserve()
            ink(ctx, lw * 0.7)
            ctx.rectangle(ex - 0.025, ey - 0.008, 0.05, 0.016)             # goat pupil: a bar
            ctx.set_source_rgb(*INK)
            ctx.fill()
        if won or pull > 0.3:                                              # open mouth: bleat / strain
            ell(ctx, hx - 0.17, hy + 0.06, 0.025, 0.015 + 0.01 * pull)
            ctx.set_source_rgb(0.45, 0.12, 0.15)
            ctx.fill()
        ctx.restore()

    def herd_up(self, t):
        """How far the herd has moved up the bank (px along the slope)."""
        d = t - self.T_REV
        fwd, lift, pitch, v = self.pose(t)
        if d > 0:
            return self.f[-1] * 0.25 * S * 0.8 + 45.0 * ease_out(clamp(d / 0.5), 2)
        return fwd * S * 0.8 - max(0.0, -v) * 10.0

    def draw_herd(self, ctx, t, k, v, d, back):
        """Rows of goats on the bank to the left of the cab, ropes running up-left from the tow hook."""
        pull = max(0.0, v)
        skid = max(0.0, -v)
        up = self.herd_up(t)
        hook = self.to_scr(t, BUMPER - 0.08, -0.40)
        if d < 0:                                                          # the hook jerks as the ropes snap taut
            hook = (hook[0] - 4.0 * pull, hook[1] + 3.0 * math.sin(t * 23.0) * pull + 2.0 * skid)
        live = [o for o in self.slots if t >= o["ta"]]
        for r in reversed(range(ROWS)):                                    # back rows first
            row = sorted([o for o in live if o["r"] == r], key=lambda o: o["u"])
            if not row:
                continue
            sc = row[0]["sc"]
            hh = 0.62 * S * sc
            pts = [hook] + [(self.bank_pt(o["u"] + up, r)[0], self.bank_pt(o["u"] + up, r)[1] - hh) for o in row]
            ctx.move_to(*pts[0])
            for p_ in pts[1:]:
                ctx.line_to(*p_)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(5.0 * sc + 1.5)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*hex_rgb("#E7D2A0"))
            ctx.set_line_width(2.6 * sc + 0.8)
            ctx.stroke()
            for o in reversed(row):
                age = t - o["ta"]
                pop = ease_out_back(clamp(age / 0.25)) if age < 0.25 and o["ta"] > 0 else 1.0
                x, y = self.bank_pt(o["u"] + up, r)
                lean_back = 0.12 * ease_out(clamp(d / 0.4), 2) if d > 0 else 0.0
                self.draw_goat(ctx, x, y, S * sc * pop, o, t, pull * (0.5 + 0.5 * k) if d < 0 else 0.0, skid, d > 0,
                               slope=0.30 + lean_back)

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
    def bleat(rng, k):
        f = 380.0 * 2 ** (0.5 * rng.random() + 0.3 * k)
        dur = 0.32 + 0.12 * rng.random()
        x = au.glide(f, f * 0.86, dur, decay=dur * 0.8, harm=0.9)
        tt = np.arange(len(x)) / au.SR
        return x * (0.55 + 0.45 * np.sin(TAU * 12.0 * tt))

    def audio(self):
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, gain=0.5)
        for i, te in enumerate(self.ev_t[:-1]):                        # a bleat and a pluck as each group joins
            k = self.progress(te)
            if i % 2 == 0 or k > 0.5:
                for _ in range(1 + int(1.2 * k)):
                    au.place(fx, self.bleat(rng, k), te + 0.06 * rng.random(), 0.06 + 0.12 * k, rng.uniform(-0.7, 0.0))
            if i:
                au.place(fx, au.marimba(au.hz(self.ROOT + 12 + (0, 3, 5, 7, 10)[i % 5] + int(6 * k)), 0.2), te,
                         0.07 + 0.06 * k, -0.1)
        hits = np.zeros((n + tail, 2))
        duck = np.ones(n + tail)
        duck2 = np.ones(n + tail)
        for i, t0 in enumerate(LURCHES):                                # wheels spin, chassis creaks, slides back
            k = (i + 1) / len(LURCHES)
            nxt = LURCHES[i + 1] if i + 1 < len(LURCHES) else self.T_REV
            sp = max(1.0, 1.45 / max(0.5, nxt - t0))
            ts = max(0.0, t0)
            ln = 0.55 / sp
            spin = au.noise(rng, ln, 250, 1400) * (0.6 + 0.4 * np.sin(TAU * 18.0 * np.arange(int(ln * sr)) / sr))
            spin *= np.minimum(1, np.arange(len(spin)) / (0.03 * sr)) * np.exp(-np.arange(len(spin)) / sr / (ln * 0.7))
            au.place(fx, spin, ts, 0.10 + 0.14 * k, 0.4)
            au.place(fx, au.glide(160 + 40 * k, 260 + 90 * k, 0.38, decay=0.25, harm=0.95), ts + 0.05, 0.07 + 0.11 * k,
                     0.3)
            tc = t0 + 0.70 / sp
            au.place(hits, au.boom(rng, 0.45, 140.0, 60.0), tc, 0.22 + 0.40 * k, 0.3)
            sq = au.swept_noise(rng, 0.3, 1400, 300) * np.exp(-np.arange(int(0.3 * sr)) / sr / 0.12)
            au.place(hits, sq, tc, 0.18 + 0.25 * k, 0.3)
            i0, i1 = int((tc - 0.12) * sr), int(tc * sr)
            if i0 > 0:
                duck[i0:i1] = np.minimum(duck[i0:i1], 0.06 + 0.94 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)) ** 2)
                duck[i1:i1 + int(0.25 * sr)] = np.minimum(duck[i1:i1 + int(0.25 * sr)],
                                                          np.linspace(0.06, 1.0, int(0.25 * sr)) ** 0.5)
                duck2[i0:i1] = np.minimum(duck2[i0:i1], 0.06 + 0.94 * np.cos(np.linspace(0, np.pi / 2, i1 - i0)) ** 2)
            j0, j1 = int((ts - 0.10) * sr), int(ts * sr)                 # a short hush, then the rope snaps taut
            if j0 > 0 and i:
                for dd in (duck, duck2):
                    dd[j0:j1] = np.minimum(dd[j0:j1], 0.08 + 0.92 * np.cos(np.linspace(0, np.pi / 2, j1 - j0)) ** 2)
                snap = au.noise(rng, 0.09, 900, 5000) * np.exp(-np.arange(int(0.09 * sr)) / sr / 0.02)
                au.place(hits, snap, ts, 0.25 + 0.25 * k, -0.3)
                au.place(hits, au.glide(300, 120, 0.12, decay=0.05, harm=0.6), ts, 0.15 + 0.15 * k, -0.2)
            sk = au.noise(rng, 0.30, 700, 3000) * np.exp(-np.arange(int(0.30 * sr)) / sr / 0.11)
            au.place(fx, sk, t0 + 0.74 / sp, 0.06 + 0.12 * k, -0.4)
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 80.0, 38.0), T, 0.3)
        pop_ = au.swept_noise(rng, 0.6, 2200, 250) * np.exp(-np.arange(int(0.6 * sr)) / sr / 0.25)
        au.place(fx, pop_, T, 0.35, 0.2)
        for j in range(8):
            au.place(fx, self.bleat(rng, 1.0), T + 0.12 + 0.07 * j, 0.09, rng.uniform(-0.7, 0.3))
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.0), T + 0.04 * j, 0.17, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.3), self.T_TOTAL - 0.5 + 0.1 * j, 0.09)
        mix_ = (au.reverb(fx, rng, decay=1.0, wet=0.12) + bed) * duck[:, None] + au.reverb(hits, rng, decay=0.6, wet=0.08) * duck2[:, None]
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "This Cement Truck Is Stuck Up to Its Hubs. Count the Goats."
        assert len(title) <= 60
        desc = (
            "Over or under 500 goats? Comment your number \U0001F447\n"
            "A loaded cement mixer truck has sunk into a mud hole right up to its wheel hubs, and goats on ropes are "
            "pulling it out. Deep mud grips a stuck vehicle hard: the usual winching rule of thumb is that a vehicle "
            "sunk to its axles takes a pull of about its own full weight, before any slope. On top of that the truck "
            "has to climb the lip of the rut, a 10% grade. Pull needed = weight x (mud factor 1.0 x cos(grade) + "
            "sin(grade)). Model: a 30,000 kg (66,100 lb) truck, 12,000 kg of truck plus 7.5 cubic meters of concrete "
            "at 2,400 kg per cubic meter, and g = 9.81 m/s2. That is about 322 kN (72,400 lbf) of pull. Each goat "
            "weighs 60 kg (132 lb) and its hooves grip dry grass at 0.6, so each one can pull at most 0.6 times its "
            "own weight, about 353 N (79 lbf). Ideal case: every goat pulls at full grip at the same time, the ropes "
            "pull along the slope, the truck's spinning wheels add nothing and no pulleys are used. The bank and the "
            "rope angles are drawn steeper for show, the math puts the goats on level dry grass with the ropes "
            "pulling along the 10% rut lip. The little "
            "surges before the end are for show, not part of the math, and they always slide back. At exactly that "
            "many goats the truck would only just start to creep, so the climb out is sped up for show. The picture "
            "shows a sample of the herd, the counter has every goat.\n"
            "New How Many? every day. Tomorrow: TOMORROW_PLACEHOLDER\n"
            "Coded simulation, no footage, samples or stock media.")
        pinned = "More or fewer than 500 goats? Drop your guess \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt
        return dict(
            title=title, description=desc,
            tags=["goats", "cement truck", "stuck in mud", "how many goats", "mud", "physics", "tug of war",
                  "physics simulation", "prediction", "made with code", "simulation", "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon of goats and a cement truck, nothing "
                                              "realistic that could be mistaken for real animals or events.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "pull to drag a bogged vehicle up a grade = W (mud factor cos(theta) + sin(theta))",
                "mud factor 1.0 for a vehicle sunk to the wheel hubs (winching rule of thumb: about 100% of weight)",
                f"rut lip grade 10%: theta = {math.degrees(THETA):.2f} deg",
                "loaded mixer 30,000 kg: 12,000 kg truck + 7.5 m3 concrete x 2,400 kg/m3, g = 9.81 m/s2",
                f"pull = {PULL:,.0f} N ({PULL_LBF:,.0f} lbf)",
                f"goat 60 kg, hoof grip on dry grass 0.6: max pull = {GOAT_PULL:.2f} N",
                f"goats = {PULL:,.0f} / {GOAT_PULL:.2f} = {EXACT:.1f}, rounded up",
                "all goats pull at once at full grip, ropes along the grade, the truck's own drive adds nothing",
                "the bank and the rope angles are drawn steeper for show, the math puts the goats on level dry grass "
                "with the ropes pulling along the 10% rut lip",
                "the small surges before the end are for show, not part of the math, and they always slide back",
                "at exactly the answer the net force is tiny, the climb out at the reveal is sped up for show",
            ],
        )
