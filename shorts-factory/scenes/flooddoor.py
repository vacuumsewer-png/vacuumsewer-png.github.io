"""FLOOD DOOR (SCALE family, hydrostatic push): the water keeps rising, how many firefighters hold the door?

Cutaway of a flood wall, seen from the front and a little above. A steel floodgate door 4 m wide and 3 m tall closes the
opening. Floodwater rises on the outside (left), firefighters line up across the whole width of the door on the dry side
(right) and push it shut. It is already straining on frame 0 (water at knee height). Whenever the next wave of
firefighters is late, the door bows, cracks open with jets of water and the crowd's boots skid, then the wave piles in and
slams it shut. The answer is the crowd that holds it when the water reaches the top of the door (3 m), the reveal.

Physics (constants stated here and in the description, the answer is computed from them, nothing is tuned):
  * hydrostatic push on a vertical rectangular door with water depth h on one side: F = rho g w h^2 / 2
    (pressure rho g y grows with depth y, integrated over the wetted area w x h);
  * fresh water rho = 1,000 kg/m3, g = 9.81 m/s2, door w = 4 m wide, h = 3 m when the water reaches the top
    -> F = 176,580 N (about 177 kN, 39,700 lbf);
  * simplification: plain total force balance. The crowd's total push must match the water's total push, the hinges and
    frame carry no load, the push is spread over the door, and where it acts (mid height for the crowd, 1 m up for the
    water) does not matter for a rigid panel pressed flat;
  * each firefighter is limited by boot grip on wet concrete: friction 0.6 x mass with gear 100 kg (220 lb) x g = 588.6 N;
  * firefighters = 176,580 / 588.6 = 300.0 -> ANSWER = 300.
The counter is honest the whole way: each time firefighters join, the count is exactly what the current depth needs
(rounded up). The cracks happen in the gaps before a late wave and are for show, not part of the math. The crowd on screen
is thinned (1:1 up to 9, then log-scaled), the counter shows every firefighter. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_in_out, ease_out, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G = 9.81
RHO, DOOR_W, DOOR_H = 1000.0, 4.0, 3.0
MU, M_FF = 0.6, 100.0
H0 = 0.5                                            # knee-high water on frame 0, m


def force(h):
    return RHO * G * DOOR_W * h * h / 2.0


FF_PUSH = MU * M_FF * G
F_TOP = force(DOOR_H)
EXACT = F_TOP / FF_PUSH
ANSWER = int(math.ceil(round(EXACT, 6)))
F_LBF = F_TOP / 4.44822
assert ANSWER == 300 and round(F_LBF, -2) == 39700

T_REVEAL = 23.0
T_TOTAL = 24.0
CRACKS = (1.35, 5.3, 8.3, 11.0, 13.6, 16.1, 18.4, 20.4, 22.05)     # last one's wave lands on the reveal
WAVE_DT = 0.95                                                      # late wave arrives this long after a crack starts

S = 230.0                       # px per metre at the front cut plane
GY = 1470.0                     # floor line at the front cut plane (z = 0)
DZX, DZY = 18.0, -60.0          # screen shift per metre of depth (z goes into the screen, up and to the right)
XWO, XWI = 300.0, 392.0         # wall outer and inner face (screen x at z = 0)
XDO = 351.0                     # door outer (wet) face when shut, the dry face is flush with XWI
RIB = 18.0                      # stiffener ribs stick out this far on the dry face
HX = 520.0
ROWS, PER_ROW = 9, 4
ONE_TO_ONE = 9
GAUGE_X = 112.0

STEEL = (hex_rgb("#E3E9F0"), hex_rgb("#93A0B0"), hex_rgb("#4A5563"))
COAT = (hex_rgb("#EBD49C"), hex_rgb("#C9A35A"), hex_rgb("#7A5C2C"))
LIME, SILVER = hex_rgb("#D9F23C"), hex_rgb("#EEF3F6")
HELMETS = (hex_rgb("#F2C230"), hex_rgb("#D8261E"), hex_rgb("#F4F4EE"), hex_rgb("#23262E"), hex_rgb("#F2C230"))
SKINS = (hex_rgb("#F1C7A0"), hex_rgb("#C98E62"), hex_rgb("#8A5A3A"), hex_rgb("#E8B48A"))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def depth(t):
    u = clamp(t / T_REVEAL)
    return H0 + (DOOR_H - H0) * (0.85 * u + 0.15 * u * u)


def need(t):
    return force(depth(t)) / FF_PUSH


def lin(x0, y0, x1, y1, stops):
    g = cairo.LinearGradient(x0, y0, x1, y1)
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


def P(x, ym, z=0.0):
    """screen point for front-plane x (px), height ym (m) and depth z (m)."""
    return x + DZX * z, GY - ym * S + DZY * z


def crack_phase(t):
    """(index, u = seconds since that crack began, intensity) of the latest crack, or (-1, -1, 0)."""
    idx = -1
    for i, c in enumerate(CRACKS):
        if c <= t:
            idx = i
    if idx < 0:
        return -1, -1.0, 0.0
    kk = 0.30 if idx == 0 else 0.45 + 0.55 * (idx - 1) / (len(CRACKS) - 2)
    return idx, t - CRACKS[idx], kk


class Scene(ScaleScene):
    QUESTION = ("HOW MANY FIREFIGHTERS HOLD THE DOOR?",)
    UNIT = ("FIREFIGHTER", "FIREFIGHTERS")
    WHY = ("TWICE AS DEEP PUSHES FOUR TIMES AS HARD",)
    T_TOTAL = T_TOTAL
    T_REV = T_REVEAL
    XFADE = (0.36, 0.05)
    ROOT = 43
    EQ = ((50, -14.0), (120, -9.0), (250, -4.0), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        ts, cs = [0.0], [int(math.ceil(need(0.0)))]
        t = 0.0
        while True:
            t += 0.42 - 0.18 * clamp(t / T_REVEAL)
            if t >= T_REVEAL - 0.05:
                break
            busy = False
            for c in CRACKS:
                if c - 0.02 <= t < c + WAVE_DT + 0.2:
                    busy = True
            if busy:
                continue
            ts.append(t)
        for c in CRACKS[:-1]:
            ts.append(c + WAVE_DT)
        ts = sorted(ts)
        for te in ts[1:]:
            cs.append(min(ANSWER - 1, max(cs[-1] + 1, int(math.ceil(need(te) - 1e-9)))))
        ts.append(T_REVEAL)
        cs.append(ANSWER)
        self.ev_t, self.ev_c = ts, cs
        self.max_drawn = ROWS * PER_ROW
        slots = []
        for r in range(ROWS):
            for j in range(PER_ROW):
                slots.append(dict(r=r, j=j, helm=(r * 3 + j * 2) % 5, skin=(r + 3 * j) % 4,
                                  ph=TAU * ((r * 7 + j * 3) * 0.618034 % 1.0)))
        prev = 0
        for te, c in zip(self.ev_t, self.ev_c):
            n = min(self.max_drawn, self.drawn(c))
            for q, i in enumerate(range(prev, n)):
                slots[i]["ta"] = te + 0.04 * q if te > 0 else -1.0
            prev = max(prev, n)
        for sl in slots:
            sl.setdefault("ta", 1e9)
        self.slots = slots
        # how far the door's front edge moves at hand height during each crack between 5 s and 15 s
        reac = []
        for c in CRACKS:
            if 5.0 <= c <= 15.0:
                xs = [self.disp(tt, 1.2) for tt in np.linspace(c, c + 1.4, 60)]
                reac.append(round(max(xs) - min(xs), 1))
        self.reactions = reac
        pre = [c for t, c in zip(self.ev_t, self.ev_c) if t < self.T_REV]
        self.stats = self.base_drama(
            water_density=RHO, g=G, door_width_m=DOOR_W, door_height_m=DOOR_H, start_depth_m=H0,
            force_at_top_N=round(F_TOP, 1), force_at_top_lbf=round(F_LBF, 0), friction=MU, firefighter_kg=M_FF,
            firefighter_push_N=round(FF_PUSH, 2), exact_firefighters=round(EXACT, 3),
            pack_before_reveal_pct=round(100 * pre[-1] / EXACT, 1), cracks_s=list(CRACKS),
            door_reaction_px_5_to_15s=reac, drawn_max=self.max_drawn,
            note="answer = ceil(rho g w h^2 / 2 / (mu m g)), total force balance, counter = ceil(F(depth)/push)")

    def count_f(self, t):
        if self.event_index(t) <= 0:
            return float(self.ev_c[0])
        return super().count_f(t)

    def drawn(self, c):
        if c <= ONE_TO_ONE:
            return int(c)
        return int(ONE_TO_ONE + (self.max_drawn - ONE_TO_ONE) * math.log(c / ONE_TO_ONE) / math.log(ANSWER / ONE_TO_ONE))

    # ------------------------------------------------------------ door motion (for show, the math is above)
    def door_state(self, t):
        """(gap m, bow m, skid 0..1, push 0..1, slam pulse) of the door and crowd at time t."""
        idx, u, kk = crack_phase(t)
        gap = bow = skid = slam = 0.0
        push = 0.75
        if idx >= 0:
            gmax = 0.08 + 0.22 * kk
            bmax = 0.04 + 0.08 * kk
            if u < 0.5:
                bow = bmax * ease_in_out(u / 0.5)
                push = 0.75 + 0.25 * ease_out(u / 0.5)
            elif u < WAVE_DT:
                bow = bmax
                g = ease_out(clamp((u - 0.45) / 0.30), 2)
                gap = gmax * g * (1.0 + 0.06 * math.sin(u * 47.0))
                skid = g
                push = 1.0 - 0.4 * g
            elif u < WAVE_DT + 0.18:
                e = ease_in(clamp((u - WAVE_DT) / 0.16), 2)
                bow = bmax * (1 - e)
                gap = gmax * (1 - e)
                skid = 1.0 - e
                push = 1.0
            elif u < WAVE_DT + 0.75:
                v = u - WAVE_DT - 0.18
                slam = math.exp(-v / 0.12)
                gap = -0.025 * kk * math.exp(-v / 0.10) * math.cos(v * 30.0)
                bow = 0.012 * kk * math.exp(-v / 0.2) * math.sin(v * 24.0)
                push = 1.0 - 0.25 * ramp(v, 0.0, 0.5)
        k = self.progress(t)
        bow += 0.004 * (0.4 + k) * math.sin(t * 37.0) + 0.006 * k * math.sin(t * 5.3)
        if t >= self.T_REV:
            d = t - self.T_REV
            gap = -0.02 * math.exp(-d / 0.1) * math.cos(d * 30)
            bow, skid, push = 0.0, 0.0, 0.3
        return gap, bow, skid, push, slam

    def disp(self, t, ym):
        """screen px the dry face of the door has moved toward the crowd at height ym."""
        gap, bow, _, _, _ = self.door_state(t)
        return (gap * (0.35 + 0.65 * (1 - ym / DOOR_H)) + bow * math.sin(math.pi * clamp(ym / DOOR_H))) * S

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        gap, bow, skid, push, slam = self.door_state(t)
        h = depth(t)
        zoom = 1.0 + 0.11 * ease_in_out(clamp(t / self.T_REV)) + 0.10 * (1 - ease_out(clamp(t / 0.9), 2))
        shake = 1.0 + 3.0 * k * k + 7.0 * skid * k + 16.0 * slam * (0.4 + k) + (14.0 * math.exp(-d / 0.25) if d > 0 else 0)
        cx, cy = 500.0, 1150.0
        ctx.save()
        ctx.translate(cx + shake * math.sin(t * 53.0), cy + shake * math.cos(t * 41.0))
        ctx.scale(zoom, zoom)
        ctx.translate(-cx, -cy)
        self.draw_outside(ctx, t, k, h)
        self.draw_inside(ctx, t, k)
        self.draw_water(ctx, t, k, h, gap)
        self.draw_wall(ctx, t, k)
        self.draw_door(ctx, t, k, h, gap)
        self.draw_crowd(ctx, t, k, skid, push, d)
        self.draw_jets(ctx, t, k, h, gap, skid)
        self.draw_slab(ctx, k)
        self.draw_gauge(ctx, t, k, h)
        ctx.restore()
        a = 0.16 * k ** 2.2 * (0.75 + 0.25 * math.sin(t * 7.0))          # alarm-red wash builds
        if a > 0.003:
            ctx.set_source_rgba(0.85, 0.05, 0.02, a)
            ctx.paint()
        if d >= 0:
            a = math.exp(-d / 0.14)
            if a > 0.01:
                ctx.save()
                ctx.set_operator(cairo.OPERATOR_ADD)
                glow(ctx, 430, 1000, 950, (1.0, 0.95, 0.85), 0.9 * a)
                ctx.set_source_rgba(1.0, 0.97, 0.92, 0.28 * math.exp(-d / 0.06))
                ctx.paint()
                ctx.restore()
        self.draw_text(ctx, res["font"], t, d)
        self.draw_count(ctx, res["font"], t, d)

    # ------------------------------------------------------------ backdrop
    def draw_outside(self, ctx, t, k, h):
        ctx.set_source(lin(0, 0, 0, GY, ((0, mix(hex_rgb("#1E2B40"), hex_rgb("#2A0E16"), k)),
                                         (0.55, mix(hex_rgb("#4C6584"), hex_rgb("#6A1E22"), k)),
                                         (1, mix(hex_rgb("#8FA6BE"), hex_rgb("#B8483A"), k)))))
        ctx.rectangle(-200, -200, XWO + 300, GY + 300)
        ctx.fill()
        for i in range(5):                                                   # storm clouds rolling by
            h1 = (i * 0.618034) % 1.0
            x = (h1 * 700 + 22 * t * (0.5 + h1)) % 760 - 230
            y = 560 + 420 * ((i * 0.381966) % 1.0)
            for ox, rr in ((-70, 90), (0, 130), (80, 100)):
                g = cairo.RadialGradient(x + ox, y, 0, x + ox, y, rr)
                g.add_color_stop_rgba(0, *mix((0.75, 0.8, 0.88), (0.6, 0.3, 0.3), k), 0.30)
                g.add_color_stop_rgba(1, 0.5, 0.5, 0.6, 0.0)
                ctx.set_source(g)
                ell(ctx, x + ox, y, rr, rr * 0.45)
                ctx.fill()
        ctx.set_line_width(2.2)                                              # rain, heavier as it goes
        n = int(40 + 50 * k)
        for i in range(n):
            h1 = (i * 0.618034) % 1.0
            h2 = (i * 0.754877) % 1.0
            x = h1 * (XWO + 100) - 60
            y = ((h2 * 1500 + t * (1300 + 400 * h1)) % 1500) + 100
            ctx.move_to(x, y)
            ctx.line_to(x - 9, y + 34)
            ctx.set_source_rgba(0.85, 0.9, 1.0, 0.28)
            ctx.stroke()

    def draw_inside(self, ctx, t, k):
        xb, yb = XWI + 4 * DZX, GY + 4 * DZY
        # back wall of the room (z = 4)
        ctx.set_source(lin(0, 0, 0, yb, ((0, mix(hex_rgb("#3A4452"), hex_rgb("#3A1E22"), k)),
                                         (1, mix(hex_rgb("#7F8B99"), hex_rgb("#7A4A44"), k)))))
        ctx.rectangle(XWI, -200, W + 300, yb + 200)
        ctx.fill()
        for i in range(8):                                                   # panel joints
            x = xb + 40 + i * 150
            ctx.move_to(x, -100)
            ctx.line_to(x, yb)
        for y in (320.0, 700.0, 1060.0):
            ctx.move_to(xb, y)
            ctx.line_to(W + 200, y)
        ctx.set_source_rgba(0, 0, 0, 0.18)
        ctx.set_line_width(3)
        ctx.stroke()
        for y, r_ in ((860.0, 16), (905.0, 10)):                             # pipes along the back wall
            ctx.set_source(lin(0, y - r_, 0, y + r_, ((0, STEEL[0]), (0.5, STEEL[1]), (1, STEEL[2]))))
            ctx.rectangle(xb, y - r_, W + 300, 2 * r_)
            ctx.fill_preserve()
            ink(ctx, 3)
        # alarm beacon: cool white at first, turns into a spinning red light
        bx, by = 860.0, 640.0
        ctx.rectangle(bx - 30, by + 18, 60, 22)
        ctx.set_source_rgb(*STEEL[2])
        ctx.fill_preserve()
        ink(ctx, 3)
        on = mix((0.8, 0.9, 1.0), (1.0, 0.12, 0.08), clamp((k - 0.2) / 0.4))
        ell(ctx, bx, by, 30, 26)
        ctx.set_source_rgb(*on)
        ctx.fill_preserve()
        ink(ctx, 3)
        spin = math.sin(t * (4.0 + 9.0 * k))
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, bx, by, 160 + 380 * k * (0.5 + 0.5 * spin), on, 0.15 + 0.45 * k * (0.5 + 0.5 * spin))
        ctx.restore()
        # floor of the room (dry side): parallelogram from z = 0 to z = 4
        ctx.move_to(XWI - 2, GY)
        ctx.line_to(W + 300, GY)
        ctx.line_to(W + 300, yb)
        ctx.line_to(xb, yb)
        ctx.close_path()
        ctx.set_source(lin(0, yb, 0, GY, ((0, mix(hex_rgb("#5F6670"), hex_rgb("#5A3E3C"), k)),
                                          (1, mix(hex_rgb("#9AA2AC"), hex_rgb("#8E6660"), k)))))
        ctx.fill()
        wet = sum(1 for c in CRACKS if c + 0.6 < t) / len(CRACKS)            # water spreading on the floor
        if wet > 0:
            ctx.move_to(XWI, GY - 2)
            ctx.line_to(XWI + 420 * wet + 120, GY - 2)
            ctx.line_to(xb + 520 * wet + 160, yb + 4)
            ctx.line_to(xb, yb + 4)
            ctx.close_path()
            ctx.set_source_rgba(0.55, 0.75, 0.95, 0.28)
            ctx.fill()

    # ------------------------------------------------------------ water (outside), wall, door
    def draw_water(self, ctx, t, k, h, gap):
        def wave(x, z):
            return 7 * math.sin(x * 0.02 + t * 3.1 + z) + 4 * math.sin(x * 0.047 - t * 4.7) * (0.6 + k)
        xd = XDO + max(0.0, gap) * S
        yl = GY - h * S
        # top surface, seen from above (z from 0 to 4)
        ctx.move_to(-200, yl)
        for x in range(-200, int(xd) + 1, 20):
            ctx.line_to(x, yl + wave(x, 0))
        ctx.line_to(xd + 4 * DZX, yl + 4 * DZY)
        ctx.line_to(-200 + 4 * DZX, yl + 4 * DZY)
        ctx.close_path()
        ctx.set_source(lin(0, yl + 4 * DZY, 0, yl, ((0, mix(hex_rgb("#5D7E9C"), hex_rgb("#6E4048"), k)),
                                                     (1, mix(hex_rgb("#9CC6E2"), hex_rgb("#C07A6A"), k)))))
        ctx.fill()
        for i in range(10):                                                  # foam streaks on the surface
            h1 = (i * 0.618034) % 1.0
            z = 0.4 + 3.2 * ((i * 0.381966) % 1.0)
            x = (h1 * 420 + 60 * t * (0.4 + h1)) % 420 - 120
            x0, y0 = P(x, h, z)
            ctx.move_to(x0, y0)
            ctx.line_to(x0 + 50 + 30 * h1, y0 - 3)
            ctx.set_source_rgba(1, 1, 1, 0.35)
            ctx.set_line_width(4)
            ctx.stroke()
        # front cut face of the water
        ctx.move_to(-200, GY + 2)
        for x in range(-200, int(xd) + 1, 20):
            ctx.line_to(x, yl + wave(x, 0))
        ctx.line_to(xd, yl + wave(xd, 0))
        ctx.line_to(xd, GY + 2)
        ctx.close_path()
        ctx.set_source(lin(0, yl, 0, GY, ((0, mix(hex_rgb("#3F86B8"), hex_rgb("#7A3A4A"), k)),
                                          (0.25, mix(hex_rgb("#245C8C"), hex_rgb("#4A2234"), k)),
                                          (1, mix(hex_rgb("#0B2340"), hex_rgb("#1A0A16"), k)))))
        ctx.fill()
        for i in range(14):                                                  # bubbles and caustic glints
            h1 = (i * 0.618034) % 1.0
            h2 = (i * 0.754877 + t * (0.08 + 0.05 * h1)) % 1.0
            x = -40 + h1 * (xd + 20)
            y = GY - 10 - h2 * (GY - yl - 20)
            ell(ctx, x, y, 4 + 3 * h1, 4 + 3 * h1)
            ctx.set_source_rgba(0.8, 0.9, 1.0, 0.25)
            ctx.fill()
        ctx.move_to(-200, yl + wave(-200, 0))
        for x in range(-200, int(xd) + 1, 20):
            ctx.line_to(x, yl + wave(x, 0))
        ctx.set_source_rgba(0.9, 0.97, 1.0, 0.8)
        ctx.set_line_width(5)
        ctx.stroke()
        ctx.save()                                                           # surge slapping the door
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, xd - 20, yl, 90 + 60 * k, (0.7, 0.85, 1.0), 0.18 + 0.15 * abs(math.sin(t * 2.3)))
        ctx.restore()

    def draw_wall(self, ctx, t, k):
        ytop = GY - DOOR_H * S
        # inner face of the wall above the door (faces the room, z = 0..4)
        poly(ctx, ((XWI, ytop), (XWI + 4 * DZX, ytop + 4 * DZY), (XWI + 4 * DZX, -300), (XWI, -300)))
        ctx.set_source(lin(XWI, 0, XWI + 4 * DZX, 0, ((0, mix(hex_rgb("#8C949E"), hex_rgb("#8A5E58"), k)),
                                                      (1, mix(hex_rgb("#5A626C"), hex_rgb("#5A3634"), k)))))
        ctx.fill_preserve()
        ink(ctx, 3)
        # cut section of the wall (front plane): hatched concrete
        ctx.rectangle(XWO, -300, XWI - XWO, ytop + 300)
        ctx.set_source(lin(XWO, 0, XWI, 0, ((0, mix(hex_rgb("#B7BDC4"), hex_rgb("#B08A82"), k)),
                                            (1, mix(hex_rgb("#8D949C"), hex_rgb("#8A645E"), k)))))
        ctx.fill_preserve()
        ctx.save()
        ctx.clip()
        for i in range(-10, 60):
            y = i * 26.0
            ctx.move_to(XWO - 10, y + 100)
            ctx.line_to(XWI + 10, y)
        ctx.set_source_rgba(0, 0, 0, 0.16)
        ctx.set_line_width(3)
        ctx.stroke()
        for i in range(30):
            h1 = (i * 0.618034) % 1.0
            h2 = (i * 0.754877) % 1.0
            ell(ctx, XWO + 10 + h1 * 72, ytop - 20 - h2 * 760, 4 + 4 * h2, 3 + 3 * h1)
            ctx.set_source_rgba(0.3, 0.3, 0.32, 0.35)
            ctx.fill()
        ctx.restore()
        ctx.rectangle(XWO, -300, XWI - XWO, ytop + 300)
        ink(ctx, 5)
        # danger chevron at the top of the door (graphic marker, no text)
        cx, cy = XWO - 6, ytop
        poly(ctx, ((cx, cy), (cx - 34, cy - 20), (cx - 34, cy + 20)))
        ctx.set_source_rgb(*hex_rgb("#FF3B2F"))
        ctx.fill_preserve()
        ink(ctx, 3)

    def door_outline(self, t, inner_off):
        """front cut section of the door as two edges (wet face, dry face) sampled over the height."""
        wet, dry = [], []
        for i in range(13):
            ym = DOOR_H * i / 12
            dx = self.disp(t, ym)
            y = GY - ym * S
            wet.append((XDO + dx, y))
            dry.append((XWI + dx + inner_off, y))
        return wet, dry

    def draw_door(self, ctx, t, k, h, gap):
        ytop = GY - DOOR_H * S
        # steel frame lip on the wet side (the seal the door sits against)
        for ym0, ym1 in ((DOOR_H - 0.12, DOOR_H), (0.0, 0.1)):
            ctx.rectangle(XDO - 14, GY - ym1 * S, 14, (ym1 - ym0) * S)
            ctx.set_source_rgb(*STEEL[2])
            ctx.fill_preserve()
            ink(ctx, 3)
        # dry face of the door (x = dry face, z = 0..4), bowing toward the crowd
        wet, dry = self.door_outline(t, 0.0)
        top = [(x + 4 * DZX, y + 4 * DZY) for x, y in dry]
        poly(ctx, dry + top[::-1])
        ctx.set_source(lin(XWI, ytop + 4 * DZY, XWI + 4 * DZX + 60, GY,
                           ((0, mix(STEEL[0], hex_rgb("#F0C0B0"), 0.5 * k)), (0.45, STEEL[1]), (1, STEEL[2]))))
        ctx.fill_preserve()
        ink(ctx, 4)
        for i in range(1, 8):                                                # vertical panel seams
            z = 4.0 * i / 8
            ctx.move_to(*[(x + z * DZX, y + z * DZY) for x, y in dry][0])
            for x, y in dry[1:]:
                ctx.line_to(x + z * DZX, y + z * DZY)
        ctx.set_source_rgba(0, 0, 0, 0.12)
        ctx.set_line_width(2)
        ctx.stroke()
        for ym in (0.45, 1.2, 1.95, 2.7):                                    # stiffener ribs across the width
            dx = self.disp(t, ym)
            x0, y0 = XWI + dx, GY - ym * S
            poly(ctx, ((x0, y0 - 9), (x0 + RIB, y0 - 9), (x0 + RIB + 4 * DZX, y0 - 9 + 4 * DZY),
                       (x0 + 4 * DZX, y0 - 9 + 4 * DZY)))
            ctx.set_source(lin(0, y0 - 9 + 4 * DZY, 0, y0 + 9, ((0, STEEL[0]), (1, STEEL[1]))))
            ctx.fill_preserve()
            ink(ctx, 2.5)
            ctx.rectangle(x0, y0 - 9, RIB, 18)
            ctx.set_source_rgb(*STEEL[2])
            ctx.fill_preserve()
            ink(ctx, 2.5)
            for q in range(8):                                               # rivets
                z = 0.25 + q * 0.5
                ell(ctx, x0 + RIB * 0.5 + z * DZX, y0 + 13 + z * DZY, 3, 3)
                ctx.set_source_rgba(0.15, 0.17, 0.2, 0.8)
                ctx.fill()
        for ym in (0.6, 2.4):                                                # hinges on the far edge
            dx = self.disp(t, ym)
            x0, y0 = XWI + dx + 4 * DZX, GY - ym * S + 4 * DZY
            ctx.rectangle(x0 - 6, y0 - 34, 16, 68)
            ctx.set_source(lin(x0 - 6, 0, x0 + 10, 0, ((0, STEEL[0]), (1, STEEL[2]))))
            ctx.fill_preserve()
            ink(ctx, 3)
        # front cut section of the door: thick steel slab
        poly(ctx, wet + dry[::-1])
        ctx.set_source(lin(XDO, 0, XWI, 0, ((0, STEEL[2]), (0.35, STEEL[0]), (1, STEEL[1]))))
        ctx.fill_preserve()
        ink(ctx, 5)
        ctx.move_to(wet[0][0] + 10, wet[0][1])                               # highlight down the slab
        for x, y in wet[1:]:
            ctx.line_to(x + 10, y)
        ctx.set_source_rgba(1, 1, 1, 0.35)
        ctx.set_line_width(4)
        ctx.stroke()
        # latch bar on the near edge, strained red when the door cracks
        dx = self.disp(t, 1.3)
        lx, ly = XWI + dx + RIB, GY - 1.3 * S
        ctx.rectangle(lx - 4, ly - 22, 26, 44)
        ctx.set_source_rgb(*mix(STEEL[1], hex_rgb("#FF5040"), clamp(gap / 0.2)))
        ctx.fill_preserve()
        ink(ctx, 3)

    # ------------------------------------------------------------ crowd
    def pose(self, push, skid):
        th = 0.52 + 0.14 * push - 0.22 * skid
        hip = (0.14 + 0.06 * push + 0.06 * skid, -0.92 + 0.07 * push)
        dv = (-math.sin(th), -math.cos(th))
        sh = (hip[0] + 0.60 * dv[0], hip[1] + 0.60 * dv[1])
        hands = (sh[0] - 0.50, sh[1] + 0.08)
        return th, hip, dv, sh, hands

    def draw_ff(self, ctx, x, y, s, sl, t, push, skid, dark, slip):
        th, hip, dv, sh, hands = self.pose(push, skid)
        nv = (math.cos(th), -math.sin(th))                                   # toward the back
        fog = mix((0.25, 0.28, 0.33), (0.35, 0.12, 0.12), self.progress(t))

        def c(col, extra=0.0):
            return mix(col, fog, min(0.7, dark + extra))
        lw = max(2.2, 0.012 * s) / s
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(s, s)
        ell(ctx, 0.2, 0.01, 0.55, 0.05)
        ctx.set_source_rgba(0, 0, 0, 0.28)
        ctx.fill()
        run = math.sin(t * 13.0 + sl["ph"])
        bf = (0.62 + 0.10 * push + 0.10 * skid + 0.02 * run * push, 0.0)
        ff = (-0.12 - 0.06 * skid, 0.0)
        kn = (-0.10 - 0.05 * push, -0.47)
        kb = ((hip[0] + bf[0]) / 2 + 0.03, (hip[1] + bf[1]) / 2 + 0.02)

        def limb(pts, w, col):
            ctx.move_to(*pts[0])
            for p in pts[1:]:
                ctx.line_to(*p)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(w + 2 * lw)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*col)
            ctx.set_line_width(w)
            ctx.stroke()

        def boot(p):
            ctx.save()
            ctx.translate(p[0], p[1])
            ctx.move_to(-0.15, 0.0)
            ctx.curve_to(-0.16, -0.08, -0.06, -0.12, 0.08, -0.12)
            ctx.line_to(0.08, 0.0)
            ctx.close_path()
            ctx.set_source_rgb(*c(hex_rgb("#1C1D22")))
            ctx.fill_preserve()
            ink(ctx, lw)
            ctx.rectangle(-0.15, -0.035, 0.23, 0.02)
            ctx.set_source_rgb(*c(LIME, 0.1))
            ctx.fill()
            ctx.restore()
        limb((hip, kb, (bf[0], bf[1] - 0.1)), 0.15, c(COAT[2], 0.12))          # far leg
        boot(bf)
        limb((sh, (hands[0] + 0.05, hands[1] + 0.02)), 0.11, c(COAT[2], 0.15))  # far arm
        tc = ((hip[0] + sh[0]) / 2 + 0.16 * nv[0] + 0.04 * dv[0], (hip[1] + sh[1]) / 2 + 0.16 * nv[1] + 0.04 * dv[1])
        ctx.save()                                                           # air tank on the back
        ctx.translate(*tc)
        ctx.rotate(-th)
        ctx.rectangle(-0.075, -0.26, 0.15, 0.50)
        ctx.set_source(lin(-0.075, 0, 0.075, 0, ((0, c(STEEL[2])), (0.4, c(STEEL[0])), (1, c(STEEL[1])))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.restore()
        quad = ((hip[0] - 0.14 * nv[0], hip[1] - 0.14 * nv[1]), (hip[0] + 0.13 * nv[0], hip[1] + 0.13 * nv[1]),
                (sh[0] + 0.12 * nv[0], sh[1] + 0.12 * nv[1]), (sh[0] - 0.13 * nv[0], sh[1] - 0.13 * nv[1]))
        poly(ctx, quad)                                                      # turnout coat
        ctx.set_source(lin(quad[3][0], quad[3][1], quad[1][0], quad[1][1],
                           ((0, c(COAT[0])), (0.5, c(COAT[1])), (1, c(COAT[2])))))
        ctx.fill_preserve()
        ink(ctx, lw)
        for f in (0.18, 0.62):                                               # reflective bands
            px, py = hip[0] + (sh[0] - hip[0]) * f, hip[1] + (sh[1] - hip[1]) * f
            ctx.move_to(px - 0.135 * nv[0], py - 0.135 * nv[1])
            ctx.line_to(px + 0.125 * nv[0], py + 0.125 * nv[1])
            ctx.set_source_rgb(*c(LIME))
            ctx.set_line_width(0.055)
            ctx.stroke_preserve()
            ctx.set_source_rgb(*c(SILVER))
            ctx.set_line_width(0.016)
            ctx.stroke()
        limb((hip, kn, (ff[0] + 0.02, ff[1] - 0.1)), 0.16, c(COAT[1], 0.05))    # near leg
        boot(ff)
        hc = (sh[0] + 0.20 * dv[0] - 0.035, sh[1] + 0.20 * dv[1])
        ell(ctx, hc[0], hc[1], 0.095, 0.10)                                  # head
        ctx.set_source_rgb(*c(SKINS[sl["skin"]]))
        ctx.fill_preserve()
        ink(ctx, lw)
        ell(ctx, hc[0] - 0.05, hc[1] - 0.005, 0.012, 0.016 if push < 0.9 else 0.006)
        ctx.set_source_rgb(*INK)
        ctx.fill()
        hel = HELMETS[sl["helm"]]                                            # helmet: dome and long back brim
        ctx.save()
        ctx.translate(hc[0], hc[1] - 0.02)
        ctx.rotate(-th * 0.6)
        ctx.move_to(-0.13, 0.0)
        ctx.curve_to(-0.13, -0.17, 0.12, -0.17, 0.12, 0.0)
        ctx.line_to(0.24, 0.05)
        ctx.line_to(0.22, 0.08)
        ctx.line_to(-0.14, 0.03)
        ctx.close_path()
        ctx.set_source(lin(0, -0.15, 0, 0.08, ((0, c(mix(hel, (1, 1, 1), 0.45))), (0.5, c(hel)),
                                                (1, c(mix(hel, INK, 0.45))))))
        ctx.fill_preserve()
        ink(ctx, lw)
        ctx.move_to(-0.06, -0.13)
        ctx.curve_to(0.0, -0.15, 0.06, -0.13, 0.09, -0.09)
        ctx.set_source_rgba(1, 1, 1, 0.45)
        ctx.set_line_width(0.02)
        ctx.stroke()
        ctx.restore()
        el = ((sh[0] + hands[0]) / 2 + 0.02, (sh[1] + hands[1]) / 2 + 0.07 + 0.05 * skid)
        limb((sh, el, hands), 0.12, c(COAT[1]))                              # near arm
        ell(ctx, hands[0], hands[1], 0.06, 0.055)
        ctx.set_source_rgb(*c(hex_rgb("#2A2420")))
        ctx.fill_preserve()
        ink(ctx, lw)
        if slip > 0.05:                                                      # boots skidding on wet concrete
            for q in range(5):
                h1 = (q * 0.618034 + sl["ph"]) % 1.0
                ell(ctx, ff[0] - 0.1 - 0.25 * h1 * slip, -0.03 - 0.12 * h1 * slip, 0.03, 0.02)
                ell(ctx, bf[0] + 0.1 + 0.3 * h1 * slip, -0.03 - 0.14 * h1 * slip, 0.03, 0.02)
            ctx.set_source_rgba(0.85, 0.93, 1.0, 0.7 * slip)
            ctx.fill()
        ctx.restore()

    def draw_crowd(self, ctx, t, k, skid, push, d):
        th, hip, dv, sh, hands = self.pose(push, skid)
        spacing = 0.50 + 0.23 * math.cos(th) + 0.02
        for r in range(ROWS - 1, -1, -1):
            z = 0.3 + r * 0.42
            sc = 1.0 - 0.055 * z
            s = S * sc
            hand_h = -hands[1] * sc
            face = XWI + RIB + self.disp(t, hand_h) + z * DZX
            fy = GY + z * DZY
            for j in range(PER_ROW):
                sl = self.slots[r * PER_ROW + j]
                age = t - sl["ta"]
                if age < 0:
                    continue
                x = face - hands[0] * s + j * spacing * s
                p, sk = push, skid
                if 0 <= age < 0.35:                                          # runs in from the right and joins
                    e = ease_out(age / 0.35, 2)
                    x += 220 * (1 - e)
                    p = lerp(0.2, push, e)
                if d > 0:
                    p = lerp(push, 0.1, ease_out(clamp(d / 0.4)))
                self.draw_ff(ctx, x, fy, s, sl, t, p, sk, 0.07 * r, skid)

    def draw_jets(self, ctx, t, k, h, gap, skid):
        if gap <= 0.005:
            return
        g = clamp(gap / 0.25)
        for ym in (0.12, 0.45, 0.85, 1.3):                                   # through the gap at the near edge
            if ym > h - 0.15:
                continue
            v = math.sqrt(2 * G * (h - ym))                                  # jet speed from the depth above it
            x0, y0 = XWI + self.disp(t, ym) + 6, GY - ym * S
            pts = []
            for q in range(16):
                tt = q * 0.035
                pts.append((x0 + v * tt * S * 0.55 * (0.6 + 0.4 * g), y0 + 0.5 * G * tt * tt * S * 0.6))
            for wdt, a in ((26 * g + 6, 0.25), (12 * g + 3, 0.55), (4, 0.9)):
                ctx.move_to(*pts[0])
                for p in pts[1:]:
                    ctx.line_to(*p)
                ctx.set_source_rgba(0.85, 0.94, 1.0, a)
                ctx.set_line_width(wdt * (1.0 + 0.5 * (1 - ym / 3)))
                ctx.stroke()
            for q in range(10):                                              # spray droplets
                h1 = (q * 0.618034 + t * 3.0) % 1.0
                px, py = pts[min(15, int(h1 * 16))]
                ell(ctx, px + 30 * math.sin(q * 3.1 + t * 9), py + 20 * math.cos(q * 2.3 + t * 7), 5, 4)
                ctx.set_source_rgba(0.9, 0.96, 1.0, 0.7)
                ctx.fill()
        ctx.move_to(XWI, GY - 4)                                             # sheet along the floor
        ctx.line_to(XWI + 600 * g, GY - 2)
        ctx.set_source_rgba(0.8, 0.92, 1.0, 0.55)
        ctx.set_line_width(14 * g + 2)
        ctx.stroke()

    def draw_slab(self, ctx, k):
        ctx.rectangle(-200, GY, W + 400, H + 300)                            # cut floor slab (front plane)
        ctx.set_source(lin(0, GY, 0, H, ((0, mix(hex_rgb("#8E959D"), hex_rgb("#7E5E58"), k)),
                                         (1, mix(hex_rgb("#4A5058"), hex_rgb("#3A2624"), k)))))
        ctx.fill()
        ctx.save()
        ctx.rectangle(-200, GY, W + 400, H + 300)
        ctx.clip()
        for i in range(-10, 80):
            x = i * 30.0
            ctx.move_to(x, GY + 500)
            ctx.line_to(x + 500, GY)
        ctx.set_source_rgba(0, 0, 0, 0.10)
        ctx.set_line_width(3)
        ctx.stroke()
        ctx.restore()
        ctx.move_to(-200, GY)
        ctx.line_to(W + 200, GY)
        ink(ctx, 5)

    def draw_gauge(self, ctx, t, k, h):
        """flood depth board standing in the water: ticks only, the danger band at the top."""
        x0, x1 = GAUGE_X, GAUGE_X + 70
        ytop = GY - 3.3 * S
        ctx.rectangle(x0, ytop, x1 - x0, GY - ytop)
        ctx.set_source(lin(x0, 0, x1, 0, ((0, hex_rgb("#FFFFFF")), (1, hex_rgb("#C9CFD6")))))
        ctx.fill_preserve()
        ink(ctx, 4)
        for i in range(33):
            ym = i * 0.1
            y = GY - ym * S
            col = hex_rgb("#1A1D24") if ym < 2.0 else (hex_rgb("#E8A317") if ym < 2.5 else hex_rgb("#E02A20"))
            wdt = 60 if i % 10 == 0 else (42 if i % 5 == 0 else 24)
            ctx.rectangle(x0 + 4, y - (7 if i % 5 == 0 else 4), wdt, 7 if i % 5 == 0 else 4)
            ctx.set_source_rgb(*col)
            ctx.fill()
        ctx.rectangle(x0 + 4, GY - DOOR_H * S - 4, x1 - x0 - 8, 8)            # line at the top of the door
        ctx.set_source_rgb(*hex_rgb("#E02A20"))
        ctx.fill()
        yl = GY - h * S                                                      # water over the submerged part
        ctx.rectangle(x0 - 3, yl, x1 - x0 + 6, GY - yl)
        ctx.set_source_rgba(0.05, 0.2, 0.38, 0.55 + 0.1 * k)
        ctx.fill()
        ctx.move_to(x0 - 14, yl)                                             # bright waterline marker on the board
        ctx.line_to(x1 + 14, yl)
        ctx.set_source_rgb(*mix(hex_rgb("#9FE3FF"), hex_rgb("#FF6A50"), k))
        ctx.set_line_width(7)
        ctx.stroke()
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, (x0 + x1) / 2, yl, 90, mix((0.5, 0.8, 1.0), (1.0, 0.4, 0.25), k), 0.35)
        ctx.restore()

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
        col = mix(CREAM, hex_rgb("#FF7A4A"), ease_out(k, 2))
        if d >= 0:
            pop = 1.0 + 0.2 * ease_out(clamp(d / 0.3), 2) - 0.05 * ramp(d, 0.3, 0.7)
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
    def audio(self):
        rng = np.random.default_rng(self.seed + 11)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx = np.zeros((n + tail, 2))
        bed = np.zeros((n + tail, 2))
        bed[:n] = au.tension_bed(self.dur, T_REVEAL, root=self.ROOT, seed=29, gain=0.5)
        tt = np.arange(n) / sr
        kk = np.clip(tt / T_REVEAL, 0, 1)
        env = (0.25 + 0.75 * kk ** 1.3) * (tt < T_REVEAL - 0.05)
        rush = au.noise(rng, self.dur, 120, 900) * env                       # floodwater roar, rising
        rain = au.noise(rng, self.dur, 2500, 8000) * (0.5 + 0.5 * kk) * (tt < T_REVEAL - 0.05)
        for x, g, pan in ((rush, 0.16, -0.5), (rain, 0.035, -0.6)):
            au.place(fx, x / max(1e-9, np.abs(x).max()) * 3.0, 0.0, g, pan)
        for i, te in enumerate(self.ev_t[1:-1], start=1):                    # boots and a radio tick as each group joins
            k = self.progress(te)
            au.place(fx, au.kick(0.18), te, 0.10 + 0.10 * k, 0.4)
            au.place(fx, au.tick(1400 * 2 ** (1.2 * k), 0.05), te + 0.01, 0.05 + 0.05 * k, 0.3)
        hits = np.zeros((n + tail, 2))
        duck = np.ones(n + tail)
        for i, c in enumerate(CRACKS):
            _, _, kk_ = crack_phase(c + 1e-3)
            au.place(fx, au.glide(95 + 30 * kk_, 150 + 70 * kk_, 0.55, decay=0.4, harm=0.95), c, 0.12 + 0.16 * kk_, 0.0)
            au.place(fx, au.glide(230, 180, 0.4, decay=0.3, harm=0.9), c + 0.25, 0.06 + 0.08 * kk_, -0.2)
            jl = WAVE_DT - 0.40
            jet = au.noise(rng, jl + 0.15, 1200, 6500) * np.minimum(1, np.arange(int((jl + 0.15) * sr)) / (0.05 * sr))
            jet *= np.exp(-np.maximum(0, np.arange(len(jet)) / sr - jl) / 0.05)
            au.place(fx, jet, c + 0.42, 0.10 + 0.14 * kk_, -0.1)
            sq = au.noise(rng, 0.3, 2200, 5200) * np.exp(-np.arange(int(0.3 * sr)) / sr / 0.1)
            au.place(fx, sq, c + 0.47, 0.05 + 0.08 * kk_, 0.35)
            ts = c + WAVE_DT + 0.16
            if i < len(CRACKS) - 1:
                au.place(hits, au.boom(rng, 0.5, 150.0, 60.0), ts, 0.25 + 0.35 * kk_, 0.0)
                au.place(hits, au.bell(au.hz(self.ROOT + 12), 0.6), ts, 0.05 + 0.06 * kk_, -0.1)
            i0, i1 = int((ts - 0.12) * sr), int(ts * sr)
            if i0 > 0 and i < len(CRACKS) - 1:
                duck[i0:i1] = np.minimum(duck[i0:i1], 0.4 + 0.6 * np.cos(np.linspace(0, np.pi, i1 - i0)) ** 2)
                duck[i1:i1 + int(0.25 * sr)] = np.minimum(duck[i1:i1 + int(0.25 * sr)],
                                                          np.linspace(0.4, 1.0, int(0.25 * sr)))
        T = T_REVEAL
        au.place(fx, au.boom(rng, 1.2, 85.0, 36.0), T, 0.32)
        au.place(fx, au.bell(au.hz(self.ROOT + 7), 1.4), T, 0.10, -0.2)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.0), T + 0.04 * j, 0.16, 0.2 * (j - 2))
        for j, m_ in enumerate((60, 64, 67, 72)):
            au.place(fx, au.marimba(au.hz(m_ + self.ROOT - 45), 0.3), self.T_TOTAL - 0.5 + 0.1 * j, 0.09)
        mix_ = (au.reverb(fx, rng, decay=1.0, wet=0.12) + bed) * duck[:, None] + au.reverb(hits, rng, decay=0.7, wet=0.1)
        out = mix_[:n].copy()
        out[:tail] += mix_[n:]
        out = au.eq(out, self.EQ)
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        pk = np.abs(out).max()
        return np.tanh(out * (3.0 / max(1e-9, pk)))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "The Water Keeps Rising… How Many Firefighters Hold the Door?"
        desc = (
            "Over or under 200 firefighters? Comment your number \U0001F447\n"
            "Floodwater is rising against a steel floodgate door 4 m (13 ft) wide and 3 m (10 ft) tall, and "
            "firefighters push from the dry side to hold it shut. Water pushes harder the deeper it gets, so the total "
            "push on the door grows with the depth squared: twice as deep pushes four times as hard. Total push = "
            "water density x g x door width x depth squared / 2, with fresh water at 1,000 kg per cubic meter and "
            "g = 9.81 m/s2. With the water at the top of the door that is about 177 kN (39,700 lbf). Each firefighter "
            "weighs 100 kg (220 lb) with gear, and boots grip wet concrete at 0.6, so each one can push at most 0.6 "
            "times their own weight, about 589 N (132 lbf). Ideal case: plain force balance, the whole crowd pushes "
            "at full grip at the same time, the hinges and frame only keep the door from tipping and take none of the push, and the door is a rigid "
            "panel. Each time firefighters join, the counter shows exactly how many the current depth needs. The "
            "cracks and leaks before a late group arrives are for show, not part of the math. The picture shows a "
            "sample of the crowd, the counter has every firefighter.\n"
            "New How Many? every day. Tomorrow: TOMORROW_PLACEHOLDER\n"
            "Coded simulation, no footage, samples or stock media.")
        pinned = "How many firefighters does it take? Drop your guess \U0001F447"
        for txt in (title, desc, pinned):
            assert ";" not in txt and str(ANSWER) not in txt
        return dict(
            title=title, description=desc,
            tags=["firefighters", "flood", "floodgate", "how many firefighters", "water pressure", "physics",
                  "hydrostatic pressure", "physics simulation", "prediction", "made with code", "simulation",
                  "scale comparison"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon cutaway of a flood door and firefighters, "
                                              "nothing realistic that could be mistaken for a real event.",
            answer=ANSWER, seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                "hydrostatic push on a vertical rectangular door: F = rho g w h^2 / 2",
                "fresh water 1,000 kg/m3, g = 9.81 m/s2, door 4 m wide and 3 m tall, water at the top: "
                f"F = {F_TOP:,.0f} N",
                "total force balance: hinges and frame carry no load, door is a rigid panel, where the pushes act "
                "does not matter",
                f"firefighter 100 kg with gear, boot grip on wet concrete 0.6: max push = {FF_PUSH:.1f} N",
                f"firefighters = {F_TOP:,.0f} / {FF_PUSH:.1f} = {EXACT:.1f}, rounded up",
                "the counter shows ceil(F(depth)/push) each time firefighters join, the cracks are for show",
            ],
        )
