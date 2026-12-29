"""HIPPO FLING (TRIES family, trebuchet): how many hippos must drop to fling a grand piano over a 60 ft castle wall?

Side view, the throw goes left. One more hippo jumps into the counterweight basket before every try. One hippo only drags
the piano. Two toss it backward. Three throw it so high that it comes down on its own launcher. Four hit the battlements. Five clear the wall.

Physics (constants stated here and in the description, the video plays in real time):
  * trebuchet with a hinged basket and a sling, solved as three linked angles (beam, basket, sling): pivot 5.6 m up, arms
    6.0 m and 2.35 m, 800 kg uniform beam, sling 3.4 m, basket hangs 1.8 m (hinge to center of mass), empty basket 300 kg;
  * each hippo 1,200 kg, the center of mass of the basket is taken as fixed whatever the number of hippos;
  * grand piano 480 kg, slides on the ground (friction 0.3) until the sling lifts it, air drag Cd x area 2.5 m2 in flight;
  * the sling opens when it is 22 deg short of lining up with the beam, the same hook for every try;
  * wall: outer face 9 m from the pivot, 60 ft (18.29 m) tall, 3 m thick.
A flying piano that comes within 0.8 m of the swinging beam smashes on it. The kick this gives the beam is left out.
The spin of the flying piano, the bending of the beam and the way the piano breaks are drawn, not solved. The pivot has no
friction. Deterministic, the seed changes nothing.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, ease_in, ease_out, ease_out_back, glow, hex_rgb, lerp, mix, ramp
from engine.scale import CREAM, GOLD, INK, H, W, ScaleScene

G, FT = 9.81, 0.3048
HP, L1, L2, L3, L4 = 5.6, 6.0, 2.35, 3.4, 1.8
MH, MC, MB, MP = 1200.0, 300.0, 800.0, 480.0
HOOK, CDA, MU, Y0, TIP0 = math.radians(22), 2.5, 0.3, 0.65, 0.4
WALL_X, WALL_D, WALL_H = 9.0, 3.0, 60 * FT
MOAT = (4.9, 9.0)
R_PIANO = 0.8                                # clearance needed under the center of the piano
HZ, SUB = 240, 8
N = (1, 2, 3, 4, 5)
R_BEAM = 0.22
LOAD = (0.40, 0.74, 0.74, 0.74, 0.74)        # rewind, a hippo jumps in, then the trigger
TAILS = (0.0, 0.55, 0.85, 0.72, 0.0)
SHOW1 = 1.95                                 # try 1 is cut here, the full run ends in a feeble flop backward (x = -9.8 m)
A0 = math.pi + math.asin((HP - TIP0) / L1)
Q0 = math.asin((Y0 - TIP0) / L3)

S0, HX, GYS = 48.0, 516.0, 1530.0
WOOD = (hex_rgb("#E9B872"), hex_rgb("#B87A3C"), hex_rgb("#6E4220"))
STONE = (hex_rgb("#F2E6CF"), hex_rgb("#C9B797"), hex_rgb("#8C7A62"))
HIP = (hex_rgb("#C9A6C4"), hex_rgb("#9A7399"), hex_rgb("#5E4163"))
PINK, RED = hex_rgb("#F2A9B8"), hex_rgb("#E2483D")
NIGHT = hex_rgb("#15161F")


def accel(a, b, q, u, v, w, M, mp, ground):
    """Angular accelerations of beam, basket and sling (all angles from +x). Returns (accelerations, ground force)."""
    s, c = math.sin, math.cos
    ib = MB * ((L1 + L2) ** 2 / 12 + ((L1 - L2) / 2) ** 2)
    m00, m11, m22 = M * L2 * L2 + mp * L1 * L1 + ib, M * L4 * L4, mp * L3 * L3
    m01, m02 = -M * L2 * L4 * c(a - b), mp * L1 * L3 * c(a - q)
    f0 = (M * (L2 * G * c(a) - L2 * L4 * v * v * s(b - a)) + mp * (-G * L1 * c(a) + L1 * L3 * w * w * s(q - a))
          - MB * G * (L1 - L2) / 2 * c(a))
    f1 = M * (-G * L4 * c(b) - L2 * L4 * u * u * s(a - b))
    f2 = mp * (-G * L3 * c(q) + L1 * L3 * u * u * s(a - q))
    det = m00 - m01 * m01 / m11 - m02 * m02 / m22

    def sol(x, y, z):
        f = (x - m01 * y / m11 - m02 * z / m22) / det
        return f, (y - m01 * f) / m11, (z - m02 * f) / m22
    A = sol(f0, f1, f2)
    if not ground:
        return A, 0.0
    vx = -L1 * s(a) * u - L3 * s(q) * w
    sg = (vx > 1e-3) - (vx < -1e-3)
    j0, j2 = L1 * c(a), L3 * c(q)
    F = sol(j0 + MU * sg * L1 * s(a), 0.0, j2 + MU * sg * L3 * s(q))
    rhs = (L1 * s(a) * u * u + L3 * s(q) * w * w - 20 * (j0 * u + j2 * w) - 100 * (HP + L1 * s(a) + L3 * s(q) - Y0))
    n = (rhs - j0 * A[0] - j2 * A[2]) / (j0 * F[0] + j2 * F[2])
    return tuple(x + y * n for x, y in zip(A, F)), n


def simulate(n, t_end=6.0):
    """One throw. Rows at HZ: t, beam, basket, sling, piano x, y, turn, beam speed. Events: lift, release, end of flight."""
    M, mp = MC + n * MH, MP
    a, b, q, u, v, w = A0, -math.pi / 2, Q0, 0.0, 0.0, 0.0
    dt, ground, rel = 1 / HZ / SUB, True, None
    ev = dict(n=n, lift=None, release=None, land=None, wall=None, top=0.0)
    px, py, turn = L1 * math.cos(a) + L3 * math.cos(q), Y0, 0.0
    vx = vy = spin = 0.0
    out = []
    for k in range(int(t_end * HZ * SUB)):
        t = k * dt
        if k % SUB == 0:
            out.append((t, a, b, q, px, py, turn, u))
        A, nf = accel(a, b, q, u, v, w, M, mp, ground)
        if ground and nf < 0:
            ground, ev["lift"] = False, t
            A, _ = accel(a, b, q, u, v, w, M, mp, False)
        u, v, w = u + A[0] * dt, v + A[1] * dt, w + A[2] * dt
        a, b, q = a + u * dt, b + v * dt, q + w * dt
        if rel is None:
            px, py = L1 * math.cos(a) + L3 * math.cos(q), HP + L1 * math.sin(a) + L3 * math.sin(q)
            turn = 0.0 if ground else turn + w * dt
            if not ground and q - a <= -TAU + HOOK:
                rel = t
                vx = -L1 * math.sin(a) * u - L3 * math.sin(q) * w
                vy = L1 * math.cos(a) * u + L3 * math.cos(q) * w
                ev["release"] = dict(t=t, x=px, y=py, speed=math.hypot(vx, vy), deg=math.degrees(math.atan2(vy, vx)))
                spin = clamp(w, -3.2, 3.2)
                mp = 12.0                                            # only the empty pouch is left on the sling
        elif ev["land"] is None:
            kd = 0.6 * CDA * math.hypot(vx, vy) / MP
            vx, vy = vx - kd * vx * dt, vy - (G + kd * vy) * dt
            x0 = px
            px, py, turn = px + vx * dt, py + vy * dt, turn + spin * dt
            ev["top"] = max(ev["top"], py)
            sb = clamp(px * math.cos(a) + (py - HP) * math.sin(a), -L2, L1)
            gap = math.hypot(px - sb * math.cos(a), py - HP - sb * math.sin(a)) - R_BEAM
            if t > rel + 0.25:
                ev["gap"] = min(ev.get("gap", 99.0), gap)
                if gap < R_PIANO:
                    ev["land"] = (t, px, py, vx, vy, "arm")
                    continue
            if x0 < WALL_X - 0.6 <= px:
                ev["wall"] = (t, py)
                if py - R_PIANO < WALL_H:                             # it meets the wall
                    ev["land"] = (t, px, py, vx, vy, "wall")
            if WALL_X - 0.6 <= px <= WALL_X + WALL_D + 0.6:
                ev["low"] = min(ev.get("low", 99.0), py - WALL_H)
            if ev["land"] is None and py <= 0.5 and px < WALL_X:
                ev["land"] = (t, px, py, vx, vy, "moat" if MOAT[0] < px else "ground")
            if ev["land"] is None and px > WALL_X + WALL_D + 0.6 and "clear" not in ev:
                ev["clear"] = t
    return np.array(out), ev


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=N[-1])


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


def ell(ctx, x, y, rx, ry):
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(rx, ry)
    ctx.new_sub_path()
    ctx.arc(0, 0, 1, 0, TAU)
    ctx.restore()


def fill(ctx, c, a=1.0):
    ctx.set_source_rgba(*c, a)
    ctx.fill()


def inked(ctx, c, w=0.07):
    """Fill the path (color or pattern) and outline it."""
    if isinstance(c, cairo.Pattern):
        ctx.set_source(c)
    else:
        ctx.set_source_rgb(*c)
    ctx.fill_preserve()
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(w)
    ctx.stroke()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def bar(ctx, x0, y0, x1, y1, w, c=None):
    for ww, col in ((w + 0.12, INK), (w, c or WOOD[1]), (w * 0.35, mix(c or WOOD[1], WOOD[0], 0.6))):
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.set_source_rgb(*col)
        ctx.set_line_width(ww)
        ctx.stroke()


SLOTS = ((0.0, 0.10), (-1.12, 0.06), (1.12, 0.06), (-0.58, 1.12), (0.58, 1.12))


class Scene(ScaleScene):
    QUESTION = ("HOW MANY HIPPOS", "FLING THE PIANO OVER?")
    WHY = ("HEAVIER DROP,", "HARDER SWING")
    ROOT = 43
    XFADE = (0.34, 0.05)
    EQ = ((50, -13.0), (120, -8.0), (250, -3.5), (500, 0.0), (900, 0.5), (3000, 1.0), (8000, 0.5), (14000, -6.0))

    def __init__(self, seed):
        self.runs, self.evs = zip(*[simulate(n, 3.4 if n == 1 else 6.0) for n in N])
        kinds = [e["land"][5] if e["land"] else ("over" if "clear" in e else "stall") for e in self.evs]
        assert kinds == ["stall", "ground", "arm", "wall", "over"], kinds
        assert self.evs[4]["low"] > R_PIANO + 0.4, self.evs[4]["low"]
        assert all(self.evs[i]["gap"] > 1.3 for i in (1, 3, 4)), [e.get("gap") for e in self.evs]
        self.kinds = kinds
        self.start, self.go, self.cut, t = [], [], [], 0.0
        for i, e in enumerate(self.evs):
            self.start.append(t)
            self.go.append(t + LOAD[i])
            if i < 4:
                t = self.go[i] + (SHOW1 if i == 0 else e["land"][0] + TAILS[i])
                t = round(t * 30) / 30
                self.cut.append(t)
        self.T_REV = round((self.go[4] + self.evs[4]["clear"]) * 30) / 30
        self.T_TOTAL = max(24.1, round((self.T_REV + 1.25) * 30) / 30)
        self.cut.append(self.T_TOTAL + 1)
        super().__init__(seed, N[-1])
        self.hit = [None if e["land"] is None else self.go[i] + e["land"][0] for i, e in enumerate(self.evs)]
        self.pieces = {i: self.shatter(i) for i in (1, 2, 3)}
        k, self.cam, prev = np.hanning(61), [], None                  # camera focus, smoothed inside each try
        for i in range(5):
            ts = np.arange(self.start[i], min(self.cut[i], self.T_TOTAL + 0.1), 1 / 60)
            f = np.convolve(np.pad([self.focus(t) for t in ts], 30, mode="edge"), k / k.sum(), "valid")
            if i:
                m = np.array([ease_out(clamp(q / 27), 2) for q in range(len(f))])
                f = prev * (1 - m) + f * m
            prev = f[-1]
            self.cam.append(f)
        rel = [e["release"] for e in self.evs]
        self.stats = dict(
            seed=seed, score=1.0, valid=True, winner="5 hippos", answer=N[-1], reveal_s=self.T_REV, tries_hippos=list(N),
            outcomes=kinds, wall_ft=60, drop_weight_kg=[MC + n * MH for n in N],
            release_mph=[r and round(r["speed"] / 0.44704, 1) for r in rel],
            release_deg=[r and round(r["deg"], 1) for r in rel],
            top_of_flight_ft=[round(e["top"] / FT, 1) for e in self.evs],
            lands_or_hits_x_m=[e["land"] and round(e["land"][1], 2) for e in self.evs],
            closest_to_beam_m=[e.get("gap") and round(e["gap"], 2) for e in self.evs],
            hit_height_ft=round(self.evs[3]["land"][2] / FT, 1),
            clearance_center_over_wall_ft=round(self.evs[4]["low"] / FT, 2),
            hits_at_s=[h and round(h, 2) for h in self.hit], cuts_at_s=[round(c, 2) for c in self.cut[:-1]],
            note="answer = first number of hippos whose throw carries the center of the piano at least 0.8 m over the wall")

    # ------------------------------------------------------------ timeline
    def which(self, t):
        return next(i for i, c in enumerate(self.cut) if t < c)

    def row(self, i, u):
        a = self.runs[i]
        u = clamp(u, 0, a[-1, 0])
        return [float(np.interp(u, a[:, 0], a[:, c])) for c in range(1, 8)]

    def focus(self, t):
        i = self.which(t)
        u = t - self.go[i]
        r = self.evs[i]["release"]
        f = 2.0
        if r and u > r["t"] - 0.45:
            x = self.row(i, min(u, self.evs[i]["land"][0] if self.evs[i]["land"] else 9))[3]
            f = -4.3 if self.kinds[i] == "ground" else lerp(2.0, 3.2, clamp((x + 2) / 8))
        return f

    def pose(self, t):
        """beam, basket, sling angles, beam speed, run, time since the trigger"""
        i = self.which(t)
        u = t - self.go[i]
        a, b, q, *_, om = self.row(i, u)
        if i and u < 0:                                             # winched back after the last throw
            k = ease_out(clamp((t - self.start[i]) / 0.34), 2)
            a1, b1, q1, *_, _ = self.row(i - 1, self.cut[i - 1] - self.go[i - 1])
            wrap = lambda d: (d + math.pi) % TAU - math.pi
            a, b, q = (e - wrap(e - s) * (1 - k) for s, e in ((a1, a), (b1, b), (q1, q)))
            om = 0.0
        return a, b, q, om, i, u

    def shatter(self, i):
        """Free paths of the broken pieces: (kind, x, y, vx, vy, spin, landing time, rest y)."""
        rng = np.random.default_rng(50 + i)
        t, x, y, vx, vy, kind = self.evs[i]["land"]
        out = []
        for m in range(34):
            kd = ("lid", "leg", "leg", "leg", "body", "body", "string", "string")[m] if m < 8 else ("white", "black")[m % 3 == 0]
            wx, wy = rng.normal(0, 3.4), abs(rng.normal(5.5, 2.4))
            if kind == "wall":
                wx, wy = -abs(rng.normal(2.6, 1.8)) + 0.4, rng.normal(2.0, 2.6)
            if kind == "arm":
                wx, wy = rng.normal(1.2, 2.8), rng.normal(4.0, 2.4)
            x0, y0 = x + rng.uniform(-0.5, 0.2), y + rng.uniform(-0.3, 0.4)
            rest = 0.12
            T = (wy + math.sqrt(wy * wy + 2 * G * (y0 - rest))) / G
            xe = x0 + wx * T
            if xe > WALL_X - 0.4:
                wx = (WALL_X - 0.4 - x0) / T
                xe = WALL_X - 0.4
            if MOAT[0] < xe:
                rest = -0.32
                T = (wy + math.sqrt(wy * wy + 2 * G * (y0 - rest))) / G
            out.append((kd, x0, y0, wx, wy, rng.uniform(-9, 9), T, rest, rng.uniform(0, 6)))
        return out

    # ------------------------------------------------------------ frame
    def draw(self, ctx, t, res):
        font = res["font"]
        d = t - self.T_REV
        k = self.progress(t)
        ctx.set_operator(cairo.OPERATOR_OVER)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        i = self.which(t)
        fx = float(np.interp((t - self.start[i]) * 60, np.arange(len(self.cam[i])), self.cam[i]))
        s = S0 * (1 + 0.04 * (1 - ease_out(clamp(t / 0.9), 2)) + 0.03 * k)
        shake = sum(a * math.exp(-(t - h) / 0.13) for h, a in zip(self.hit, (0, 15, 9, 20, 0)) if h and 0 <= t - h < 1)
        ox, oy = HX + fx * s + shake * math.sin(t * 61), GYS + shake * math.cos(t * 47)
        self.draw_sky2(ctx, t, k, fx)
        P = self.pose(t)
        i, u = P[4], P[5]
        ctx.save()
        ctx.translate(ox, oy)
        ctx.scale(-s, -s)                                           # world metres: x to the left, y up
        self.draw_land(ctx, t, k)
        self.draw_castle(ctx, t, i, u)
        self.draw_frame(ctx, back=True)
        self.draw_debris(ctx, t, i, front=False)
        self.draw_machine(ctx, t, P)
        self.draw_frame(ctx, back=False)
        self.draw_piano_now(ctx, t, i, u)
        self.draw_water(ctx, t)
        self.draw_debris(ctx, t, i, front=True)
        self.draw_fx(ctx, t, i, u, d)
        ctx.restore()
        font.draw(ctx, "60 FT", ox - (WALL_X + 1.62) * s, oy - 11.2 * s, 46, CREAM, anchor="c", stroke=INK, stroke_w=8)
        if 0 <= d < 0.8:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_ADD)
            glow(ctx, ox - 11 * s, oy - 20 * s, 760, (1.0, 0.95, 0.8), 0.5 * math.exp(-d / 0.14))
            ctx.restore()
        self.draw_text(ctx, font, t, d)
        self.draw_count(ctx, font, t, d, i, u)

    def draw_sky2(self, ctx, t, k, fx):
        ctx.set_source(lin(0, 0, 0, GYS, ((0, mix(hex_rgb("#1C8FA8"), hex_rgb("#C2513A"), k)),
                                          (0.6, mix(hex_rgb("#7FD3CF"), hex_rgb("#F59B4C"), k)),
                                          (1, mix(hex_rgb("#F4F3CF"), hex_rgb("#FFE09A"), k)))))
        ctx.rectangle(0, 0, W, H)
        ctx.fill()
        sx, sy = 640 + 6 * fx, 640 + 380 * k
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, sx, sy, 420, (1.0, 0.85, 0.5), 0.45)
        ctx.restore()
        ell(ctx, sx, sy, 74, 74)
        fill(ctx, hex_rgb("#FFF3C0"))
        for q in range(5):                                          # clouds
            x = (q * 317 + 14 * t + 7 * fx * (1 + q % 2)) % 1400 - 160
            y = 640 + (q * 173) % 420
            for dx, r in ((-58, 30), (-16, 46), (36, 38), (76, 24)):
                ell(ctx, x + dx, y, r * 1.2, r * 0.8)
                fill(ctx, mix((1, 1, 1), hex_rgb("#FFD9B0"), k), 0.5)
        for m, (c0, c1, y0, am) in enumerate((("#5FAE9A", "#B5654A", 1250, 70), ("#4B9A72", "#8E5A3E", 1350, 50))):
            ctx.move_to(-20, H)
            for x in range(-20, W + 41, 20):
                xx = x - fx * (12 + 14 * m)
                ctx.line_to(x, y0 + am * math.sin(xx / 150 + m * 2) + 0.4 * am * math.sin(xx / 57 + m))
            ctx.line_to(W + 20, H)
            ctx.close_path()
            fill(ctx, mix(hex_rgb(c0), hex_rgb(c1), k * 0.8))

    def draw_land(self, ctx, t, k):
        ctx.rectangle(-30, -14, 60, 14)
        ctx.set_source(lin(0, 0, 0, -9, ((0, mix(hex_rgb("#7CC25A"), hex_rgb("#B79A3E"), k * 0.7)),
                                         (0.12, mix(hex_rgb("#4F8F45"), hex_rgb("#7A6A34"), k * 0.7)),
                                         (1, hex_rgb("#22331F")))))
        ctx.fill()
        for q in range(70):
            h1, h2 = (q * 0.618034) % 1, (q * 0.754877) % 1
            x, y = -16 + 20.5 * h1, -0.5 - 7.5 * h2
            for m in (-1, 0, 1):
                ctx.move_to(x, y)
                ctx.line_to(x + 0.16 * m, y + 0.34)
            ctx.set_source_rgba(0.9, 1, 0.6, 0.20)
            ctx.set_line_width(0.07)
            ctx.stroke()
        ctx.rectangle(-9.0, -0.02, 13.0, 0.12)                       # plank the piano slides on
        inked(ctx, WOOD[1], 0.05)
        poly(ctx, ((MOAT[0], 0.0), (MOAT[0] + 0.5, -2.6), (MOAT[1] + 6, -2.6), (MOAT[1] + 6, 0.0)))
        fill(ctx, hex_rgb("#5A4630"))

    def draw_water(self, ctx, t):
        x0, x1 = MOAT[0] + 0.08, MOAT[1]
        amp = 0.05
        ctx.move_to(x0 + 0.45, -2.5)
        for q in range(25):
            x = lerp(x0, x1, q / 24)
            ctx.line_to(x, -0.35 + amp * math.sin(x * 3.1 + t * 5))
        ctx.line_to(x1, -2.5)
        ctx.close_path()
        ctx.set_source(cairo.LinearGradient(0, -0.3, 0, -2.5))
        g = cairo.LinearGradient(0, -0.3, 0, -2.5)
        g.add_color_stop_rgba(0, *hex_rgb("#5FE0EE"), 0.88)
        g.add_color_stop_rgba(1, *hex_rgb("#12607F"), 0.97)
        ctx.set_source(g)
        ctx.fill()

    def draw_castle(self, ctx, t, i, u):
        x0, x1 = WALL_X, WALL_X + 9
        top = WALL_H - 1.25
        ctx.rectangle(x0, -2.6, x1 - x0, top + 2.6)
        inked(ctx, lin(x0, 0, x0 + 4.5, 0, ((0, STONE[0]), (0.35, STONE[1]), (1, STONE[2]))), 0.11)
        ctx.save()
        ctx.rectangle(x0, 0, x1 - x0, top)
        ctx.clip()
        for r in range(17):                                          # stone courses
            y = r * 1.05
            ctx.move_to(x0, y)
            ctx.line_to(x1, y)
            for c in range(6):
                x = x0 + 1.7 * c + (0.85 if r % 2 else 0)
                ctx.move_to(x, y)
                ctx.line_to(x, y + 1.05)
        ctx.set_source_rgba(*hex_rgb("#6B5A46"), 0.42)
        ctx.set_line_width(0.06)
        ctx.stroke()
        ctx.restore()
        for y in (4.5, 14.6):                                        # arrow slits
            ctx.rectangle(x0 + 1.45, y, 0.34, 1.3)
            inked(ctx, NIGHT, 0.06)
        sway = 0.10 * math.sin(t * 2.6)                              # banner with the height on it
        poly(ctx, ((x0 + 0.55, 13.4), (x0 + 2.7, 13.4), (x0 + 2.7 + sway, 9.6), (x0 + 1.62 + sway, 8.7), (x0 + 0.55 + sway, 9.6)))
        inked(ctx, hex_rgb("#2F5FA8"), 0.08)
        ctx.save()
        ctx.rectangle(x0 - 1, top, 12, 9)                            # he ducks behind the wall
        ctx.clip()
        self.draw_knight(ctx, t, i, u, x0 + 1.75, top)
        ctx.restore()
        h3 = self.hit[3]
        for m in range(4):                                           # battlements
            x = x0 - 0.12 + 2.05 * m
            ctx.save()
            if m == 0 and t >= h3:
                ctx.translate(x, top)
                ctx.rotate(-0.05 * (1 - math.exp(-(t - h3) / 0.05)))
                ctx.translate(-x, -top)
            ctx.rectangle(x, top - 0.1, 1.15, 1.35)
            inked(ctx, lin(x, 0, x + 1.15, 0, ((0, STONE[0]), (1, STONE[1]))), 0.11)
            if m == 0 and t >= h3:                                   # it is cracked but it holds
                for pts in (((0, 0.75), (0.35, 0.55), (0.5, 0.8), (0.85, 0.45)), ((0.35, 0.55), (0.3, 0.2), (0.55, 0.0))):
                    ctx.move_to(x + pts[0][0], top + pts[0][1])
                    for p in pts[1:]:
                        ctx.line_to(x + p[0], top + p[1])
                ctx.set_source_rgb(*INK)
                ctx.set_line_width(0.08)
                ctx.stroke()
            ctx.restore()

    def draw_knight(self, ctx, t, i, u, x, y):
        """The guard waves until a piano comes his way, then he ducks."""
        duck = 0.0
        if i >= 3:
            th = self.evs[i]["wall"][0]
            duck = ramp(u, th - 0.75, th - 0.35) * (1 - (ramp(u, th + 0.42, th + 0.62) if i == 4 else 0))
        cheer = i == 4 and u > self.evs[4]["wall"][0] + 0.5
        jump = 0.35 * abs(math.sin(t * 9)) if cheer else 0.0
        ctx.save()
        ctx.translate(x, y - 1.25 * duck + jump)
        wave = 0.5 * math.sin(t * 10)
        for sg in ((1, -1) if cheer else (1,)):
            ctx.move_to(0.38 * sg, 0.95)
            ctx.line_to((0.85 + 0.12 * wave) * sg, 1.65)
            ctx.set_source_rgb(*INK)
            ctx.set_line_width(0.34)
            ctx.stroke_preserve()
            ctx.set_source_rgb(0.72, 0.78, 0.86)
            ctx.set_line_width(0.20)
            ctx.stroke()
        ctx.rectangle(-0.5, -0.2, 1.0, 1.35)
        inked(ctx, RED, 0.08)
        ell(ctx, 0, 1.62, 0.52, 0.58)
        inked(ctx, lin(-0.5, 0, 0.5, 0, ((0, (0.95, 0.97, 1)), (1, (0.55, 0.61, 0.7)))), 0.08)
        ctx.rectangle(-0.42, 1.52, 0.78, 0.24)
        fill(ctx, NIGHT)
        look = 0.12 * math.sin(t * 2)
        for dx in (-0.2, 0.14):
            ell(ctx, dx + look, 1.64, 0.09, 0.09)
            fill(ctx, (1, 1, 1))
        ctx.move_to(0, 2.18)
        ctx.curve_to(0.1, 2.9, 0.7, 2.8 + 0.1 * wave, 0.8, 2.3)
        ctx.set_source_rgb(*hex_rgb("#FFC23D"))
        ctx.set_line_width(0.2)
        ctx.stroke()
        ctx.restore()

    def draw_frame(self, ctx, back):
        if back:
            bar(ctx, -2.9, 0.18, 0.0, HP, 0.30, WOOD[2])
            bar(ctx, 2.9, 0.18, 0.0, HP, 0.30, WOOD[2])
            return
        bar(ctx, -3.3, 0.16, 3.3, 0.16, 0.34)
        ell(ctx, 0, HP, 0.40, 0.40)
        inked(ctx, hex_rgb("#5A6478"), 0.08)
        ell(ctx, 0, HP, 0.14, 0.14)
        fill(ctx, hex_rgb("#C9D2E0"))

    def draw_machine(self, ctx, t, P):
        a, b, q, om, i, u = P
        n = N[i]
        ut = (math.cos(a), math.sin(a))
        nn = (-ut[1], ut[0])
        tip = (L1 * ut[0], HP + L1 * ut[1])
        stub = (-L2 * ut[0], HP - L2 * ut[1])
        rel = self.evs[i]["release"]
        busy = 0 <= u and (not rel or u < rel["t"])
        # the loaded beam bows, more with every hippo (drawn, not solved)
        bow = (0.09 * n * ease_out(clamp(u / 0.25), 2) if busy else
               0.09 * n * math.exp(-(u - rel["t"]) / 0.25) * math.cos(30 * (u - rel["t"])) if rel and u >= rel["t"] else 0.0)
        if i == 2 and t >= self.hit[2]:                              # the piano lands on it
            e = t - self.hit[2]
            bow -= 0.55 * math.exp(-e / 0.22) * math.cos(24 * e)
        # sling
        px, py = tip[0] + L3 * math.cos(q), tip[1] + L3 * math.sin(q)
        slack = 0.0 if u >= 0 else 0.25
        for w, c in ((0.17, INK), (0.09, hex_rgb("#F1D9A6"))):
            ctx.move_to(*tip)
            mx, my = (tip[0] + px) / 2, (tip[1] + py) / 2 - slack
            ctx.curve_to(mx, my, mx, my, px, py)
            ctx.set_source_rgb(*c)
            ctx.set_line_width(w)
            ctx.stroke()
        if rel and u >= rel["t"]:
            ell(ctx, px, py, 0.22, 0.16)
            inked(ctx, WOOD[2], 0.05)
        # basket with hippos
        ctx.save()
        ctx.translate(*stub)
        ctx.rotate(b + math.pi / 2)
        for sg in (-1, 1):
            bar(ctx, 0, 0, 1.62 * sg, -L4 - 0.25, 0.13, hex_rgb("#8A93A6"))
        ctx.translate(0, -L4)
        drop = u + LOAD[i]
        t_in = 0.36 if i else 0.26
        fall = clamp(drop / t_in) if i == 0 else clamp((drop - 0.16) / t_in)
        land = drop - (t_in if i == 0 else t_in + 0.16)
        squash = 0.16 * math.exp(-land / 0.12) * math.cos(land * 26) if land > 0 else 0.0
        scare = clamp(abs(om) / 1.2) if u >= 0 else 0.0
        order = sorted(range(n), key=lambda m: -SLOTS[m][1])
        for m in order:
            x, y = SLOTS[m]
            if m == n - 1 and fall < 1:
                if i and drop < 0.16:
                    continue
                x, y = x, y + 4.6 * (1 - fall ** 2) + (0.0 if i else 0.0)
                self.hippo(ctx, x, y, 0.0, 1.0, t, m)
            else:
                self.hippo(ctx, x, y - 0.5 * abs(squash), squash, scare, t, m)
        ctx.save()
        ctx.translate(0, -1.15)
        ctx.scale(1, 1 - 0.4 * abs(squash))
        poly(ctx, ((-1.95, 0.92), (1.95, 0.92), (1.65, 0.0), (-1.65, 0.0)))
        inked(ctx, lin(0, 0.9, 0, 0, ((0, WOOD[0]), (0.5, WOOD[1]), (1, WOOD[2]))), 0.10)
        for yy in (0.3, 0.6):
            ctx.move_to(-1.72, yy)
            ctx.line_to(1.72, yy)
        ctx.set_source_rgba(*INK, 0.55)
        ctx.set_line_width(0.05)
        ctx.stroke()
        for xx in (-1.1, 0, 1.1):
            ctx.rectangle(xx - 0.09, 0.02, 0.18, 0.88)
            inked(ctx, hex_rgb("#5A6478"), 0.05)
        ctx.restore()
        ctx.restore()
        # beam
        mid = (0.5 * tip[0] + bow * nn[0] * 2, 0.5 * (HP + tip[1]) + bow * nn[1] * 2)
        for w, c in ((0.58, INK), (0.44, WOOD[1]), (0.15, WOOD[0])):
            ctx.move_to(*stub)
            ctx.line_to(0, HP)
            ctx.curve_to(*mid, *mid, *tip)
            ctx.set_source_rgb(*c)
            ctx.set_line_width(w)
            ctx.stroke()
        for f in (0.22, 0.42, 0.62, 0.82):                           # rope bindings
            bx = 2 * f * (1 - f) * mid[0] + f * f * tip[0]
            by = (1 - f) ** 2 * HP + 2 * f * (1 - f) * mid[1] + f * f * tip[1]
            ctx.move_to(bx - 0.24 * nn[0], by - 0.24 * nn[1])
            ctx.line_to(bx + 0.24 * nn[0], by + 0.24 * nn[1])
            ctx.set_source_rgb(*hex_rgb("#F1D9A6"))
            ctx.set_line_width(0.15)
            ctx.stroke()

    def hippo(self, ctx, x, y, squash, scare, t, m):
        ctx.save()
        ctx.translate(x, y)
        ctx.scale(1.30 + squash, 1.30 - squash)
        ell(ctx, 0, -0.42, 0.66, 0.52)                               # shoulders
        inked(ctx, HIP[1], 0.06)
        for sg in (-1, 1):
            ell(ctx, 0.36 * sg, 0.52, 0.13, 0.15)
            inked(ctx, HIP[1], 0.06)
            ell(ctx, 0.36 * sg, 0.52, 0.06, 0.08)
            fill(ctx, PINK)
        ell(ctx, 0, 0.18, 0.47, 0.42)
        inked(ctx, rad(0, 0.18, 0.6, ((0, HIP[0]), (1, HIP[1])), 0.1, 0.2), 0.06)
        for sg in (-1, 1):
            ell(ctx, 0.21 * sg, 0.32, 0.11 + 0.05 * scare, 0.12 + 0.06 * scare)
            inked(ctx, (1, 1, 1), 0.04)
            ell(ctx, 0.21 * sg + 0.03 * math.sin(t * 5 + m), 0.32, 0.055, 0.065)
            fill(ctx, INK)
        mo = 0.05 + 0.20 * scare
        if scare > 0.05:                                             # mouth opens on the way down
            ell(ctx, 0, -0.24, 0.40, 0.14 + mo)
            inked(ctx, hex_rgb("#8E2F48"), 0.06)
            for sg in (-1, 1):
                ctx.rectangle(0.19 * sg - 0.06, -0.24 - mo, 0.12, 0.15)
                inked(ctx, (1, 1, 1), 0.03)
        ell(ctx, 0, -0.10, 0.55, 0.26)
        inked(ctx, rad(0, -0.1, 0.6, ((0, mix(HIP[0], PINK, 0.4)), (1, HIP[0])), 0.1, 0.1), 0.06)
        for sg in (-1, 1):
            ell(ctx, 0.20 * sg, 0.0, 0.06, 0.045)
            fill(ctx, HIP[2])
        ctx.restore()

    def draw_piano_now(self, ctx, t, i, u):
        h = self.hit[i]
        if h and t >= h:
            return
        z = 1.0
        if i and u < 0:
            z = ease_out_back(clamp((t - self.start[i] - 0.05) / 0.25))
            if z <= 0.01:
                return
        x, y, turn = self.row(i, u)[3:6]
        if i == 4 and x > WALL_X + WALL_D + 5:
            return
        rel = self.evs[i]["release"]
        if rel and u > rel["t"]:                                     # path so far
            for m in range(1, 16):
                q = self.row(i, max(rel["t"], u - 0.035 * m))
                ell(ctx, q[3], q[4], 0.34 * (1 - m / 17), 0.34 * (1 - m / 17))
                fill(ctx, (1, 1, 1), 0.34 * (1 - m / 16))
        self.piano(ctx, x, y, turn, z)

    def piano(self, ctx, x, y, turn, z=1.0):
        ctx.save()
        ctx.translate(x, y - 0.55 * (1 - z))
        ctx.rotate(turn)
        ctx.scale(1.22 * z, 1.22 * z)
        for lx in (-0.66, 0.0, 0.66):
            ctx.rectangle(lx - 0.06, -0.60, 0.12, 0.45)
            inked(ctx, NIGHT, 0.04)
        poly(ctx, ((-0.92, 0.18), (0.70, 0.18), (0.94, 0.86), (-0.35, 0.92)))   # raised lid
        inked(ctx, lin(0, 0.9, 0, 0.1, ((0, hex_rgb("#4A5170")), (1, NIGHT))), 0.05)
        ctx.move_to(0.55, 0.2)
        ctx.line_to(0.62, 0.8)
        ctx.set_source_rgb(*GOLD)
        ctx.set_line_width(0.05)
        ctx.stroke()
        ctx.rectangle(-0.95, -0.20, 1.90, 0.42)
        inked(ctx, lin(0, 0.22, 0, -0.2, ((0, hex_rgb("#3B4160")), (0.4, NIGHT), (1, hex_rgb("#08090F")))), 0.05)
        ctx.rectangle(-0.82, -0.11, 1.64, 0.20)
        inked(ctx, (1, 1, 0.97), 0.03)
        for m in range(11):
            ctx.rectangle(-0.72 + 0.14 * m, -0.02, 0.07, 0.11)
        fill(ctx, INK)
        ctx.restore()

    def draw_debris(self, ctx, t, i, front):
        for r, ps in self.pieces.items():
            e = t - self.hit[r]
            if e < 0:
                continue
            for m, (kd, x, y, vx, vy, sp, T, rest, ph) in enumerate(ps):
                q = min(e, T)
                X, Y = x + vx * q, y + vy * q - 0.5 * G * q * q
                an = ph + sp * q
                wet = rest < 0 and e >= T
                if front != (e < T):
                    continue
                if wet:
                    if kd in ("body", "string"):
                        continue
                    Y = rest + 0.06 * math.sin(t * 4 + ph)
                    an = 0.25 * math.sin(t * 2 + ph)
                elif e >= T and kd in ("lid", "body"):
                    Y, an = 0.24, 0.12 * math.sin(ph)
                elif e >= T:
                    an = round(an / math.pi) * math.pi + 0.15 * math.sin(ph)
                ctx.save()
                ctx.translate(X, Y)
                ctx.rotate(an)
                if kd == "lid":
                    poly(ctx, ((-0.8, -0.1), (0.7, -0.1), (0.85, 0.3), (-0.3, 0.45)))
                    inked(ctx, hex_rgb("#3B4160"), 0.05)
                elif kd == "body":
                    poly(ctx, ((-0.45, -0.2), (0.4, -0.2), (0.3, 0.2), (0.0, 0.05), (-0.4, 0.24)))
                    inked(ctx, NIGHT, 0.05)
                elif kd == "leg":
                    ctx.rectangle(-0.3, -0.07, 0.6, 0.14)
                    inked(ctx, NIGHT, 0.04)
                elif kd == "string":
                    ctx.arc(0, 0, 0.2, 0, 5)
                    ctx.set_source_rgb(*GOLD)
                    ctx.set_line_width(0.06)
                    ctx.stroke()
                else:
                    ctx.rectangle(-0.24, -0.06, 0.48, 0.13)
                    inked(ctx, (1, 1, 0.97) if kd == "white" else INK, 0.035)
                ctx.restore()

    def draw_fx(self, ctx, t, i, u, d):
        if 0 <= u:                                                    # dust while the piano scrapes along
            e = self.evs[i]
            t_l = e["lift"] or 9.0
            for m in range(10):
                q = u - 0.06 * m
                if 0.25 < q < t_l:
                    x = self.row(i, q)[3]
                    ell(ctx, x + 0.3, 0.22 + 0.05 * m, 0.10 + 0.035 * m, 0.08 + 0.03 * m)
                    fill(ctx, hex_rgb("#F3E3BE"), 0.45 * (1 - m / 10))
        for r in (1, 2, 3):
            q = t - self.hit[r]
            if not 0 <= q < 1.0:
                continue
            _, x, y, _, _, kind = self.evs[r]["land"]
            c = STONE[0] if kind == "wall" else hex_rgb("#F3E3BE")
            uu = q
            for m in range(14):
                a = m * TAU / 14 + r
                rr = (0.8 + 2.3 * ((m * 0.618) % 1)) * ease_out(uu, 2)
                X = x + rr * math.cos(a) - (0.8 * uu if kind == "wall" else 0)
                ell(ctx, min(X, WALL_X + 0.6), max(0.2, y + 0.7 * rr * math.sin(a)), 0.35 + 0.8 * uu, 0.3 + 0.65 * uu)
                fill(ctx, c, 0.5 * (1 - uu))
        if d > 0:                                                     # confetti from the battlements
            for m in range(64):
                h1, h2 = (m * 0.618034) % 1, (m * 0.754877) % 1
                vx, vy = -9 * h1 + 1.5, 4 + 9 * h2
                x, y = WALL_X + 1.2 + vx * d, WALL_H + vy * d - 0.5 * G * d * d
                ctx.save()
                ctx.translate(x, y)
                ctx.rotate(m + 7 * d)
                ctx.rectangle(-0.17, -0.08, 0.34, 0.16)
                fill(ctx, (GOLD, RED, CREAM, hex_rgb("#5FE0EE"), HIP[0])[m % 5])
                ctx.restore()

    # ------------------------------------------------------------ text
    def tail(self, t):
        return 1.0 - ramp(t, self.T_TOTAL - 0.32, self.T_TOTAL - 0.14)

    def draw_text(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.07) if d > 0 else 1.0
        if aq > 0.01:
            for m, line in enumerate(self.QUESTION):
                z = min(92.0, 92.0 * 840 / font.width(line, 92))
                font.draw(ctx, line, HX, 250 + 100 * m, z, (CREAM, GOLD)[m], anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                          shadow=7)
        if d > 0:
            a = ramp(d, 0.06, 0.14) * self.tail(t)
            sc = 1.1 - 0.1 * ease_out(clamp(d / 0.2), 2)
            ctx.save()
            ctx.translate(HX, 300)
            ctx.scale(sc, sc)
            for m, line in enumerate(self.WHY):
                font.draw(ctx, line, 0, -50 + 100 * m, 92, (CREAM, GOLD)[m], anchor="c", alpha=a, stroke=INK, stroke_w=14,
                          shadow=7)
            ctx.restore()

    def draw_count(self, ctx, font, t, d, i, u):
        ta = self.tail(t) if d > 0 else 1.0
        if ta <= 0.003:
            return
        land = self.go[i] - (0.14 if i == 0 else 0.22)
        n = N[i] if (t >= land or i == 0) else N[i] - 1
        pop = 1 + (0.24 * math.exp(-(t - land) / 0.12) if t >= land else 0)
        col = mix(CREAM, hex_rgb("#FFC23D"), i / 5)
        if d >= 0:
            pop, col = 1.0 + 0.2 * ease_out_back(clamp(d / 0.3)), GOLD
        ctx.save()
        ctx.translate(HX, 482)
        ctx.scale(pop, pop)
        font.draw(ctx, f"{n} HIPPO" + ("S" if n > 1 else ""), 0, 0, 104, col, anchor="c", alpha=ta, stroke=INK, stroke_w=15,
                  shadow=8)
        ctx.restore()

    # ------------------------------------------------------------ sound
    def audio(self):
        rng = np.random.default_rng(self.seed + 9)
        sr = au.SR
        n, tail = int(self.dur * sr), 3 * sr
        fx, bed, hits = (np.zeros((n + tail, 2)) for _ in range(3))
        bed[:n] = au.tension_bed(self.dur, self.T_REV, root=self.ROOT, seed=31, gain=0.5)
        marks = []
        env = lambda x, d: x * np.exp(-np.arange(len(x)) / sr / d)
        for i, e in enumerate(self.evs):
            g, lv = self.go[i], 0.7 + 0.08 * i
            th = g - (0.14 if i == 0 else 0.22)                       # the hippo lands in the basket
            au.place(fx, au.glide(620 + 60 * i, 240, 0.25, harm=0.3), max(0, th - 0.26), 0.10, 0.2)
            au.place(hits, au.boom(rng, 0.35, 210, 85), th, 0.55 * lv, 0.2)
            au.place(hits, au.glide(190 - 8 * i, 95, 0.22, decay=0.1, harm=0.8), th + 0.02, 0.35, 0.2)
            marks.append(th)
            if i:                                                    # the winch
                for m in range(6):
                    au.place(fx, au.tick(900 + 90 * m), self.start[i] + 0.05 * m, 0.24, 0.3)
            au.place(hits, env(au.noise(rng, 0.12, 700, 4000), 0.03), g, 0.35)   # trigger
            t_s = e["lift"] or SHOW1                                  # scraping piano and creaking beam
            m_ = int(t_s * sr)
            au.place(fx, au.noise(rng, t_s, 250, 1500)[:m_] * np.linspace(0.3, 1, m_), g, 0.12)
            q = 0.15
            while q < min(t_s, 1.4):
                au.place(fx, au.glide(260 + 30 * i, 330 + 45 * i, 0.12, decay=0.05, harm=0.9), g + q, 0.13, 0.2)
                q += 0.21 - 0.02 * i
            r = e["release"]
            if r:
                au.place(fx, au.swept_noise(rng, 0.75, 300, 2600 + 500 * i), g + r["t"] - 0.6, 0.36, 0.1)
                au.place(hits, env(au.noise(rng, 0.14, 1500, 7000), 0.03), g + r["t"], 0.35)
                end = e["land"][0] if e["land"] else e["clear"]
                ts = np.arange(0, end - r["t"], 1 / sr)               # whistle follows the height of the piano
                yy = np.interp(ts + r["t"], self.runs[i][:, 0], self.runs[i][:, 5])
                f = 420 + 42 * yy
                wh = np.sin(TAU * np.cumsum(f) / sr) * np.minimum(1, ts / 0.1) * np.minimum(1, (ts[-1] - ts) / 0.03 + 0.05)
                au.place(fx, wh, g + r["t"], 0.055, -0.2)
            if e["land"]:                                             # a piano goes to pieces
                h, kind = self.hit[i], e["land"][5]
                marks.append(h)
                loud = dict(ground=0.85, arm=0.9, wall=1.0)[kind]
                au.place(hits, au.boom(rng, 0.8, 150, 48), h, 0.8 * loud, -0.1)
                au.place(hits, env(au.noise(rng, 0.5, 700, 6500), 0.09), h, 0.6 * loud, -0.1)
                for m, k in enumerate((36, 43, 49, 54, 61, 66, 73, 78, 85)):   # jangling strings
                    au.place(hits, au.pluck(au.hz(k), 1.1), h + 0.012 * m, 0.20 * loud, 0.1 * (m - 4))
                for m in range(9):
                    au.place(fx, au.marimba(au.hz(70 + int(rng.integers(0, 22))), 0.25), h + 0.12 + 0.05 * m, 0.13, 0.4)
        T = self.T_REV
        for j in range(12):                                           # a piano run up as it sails over
            au.place(fx, au.pluck(au.hz(self.ROOT + 24 + (0, 4, 7, 12)[j % 4] + 12 * (j // 4)), 0.8), T - 0.42 + 0.035 * j, 0.16,
                     -0.4 + 0.07 * j)
        au.place(fx, au.boom(rng, 1.0, 85.0, 40.0), T, 0.3)
        for j, off in enumerate((0, 4, 7, 12, 16)):
            au.place(fx, au.pluck(au.hz(self.ROOT + 12 + off), 1.2), T + 0.03 * j, 0.20, 0.2 * (j - 2))
        duck = np.ones(n + tail)
        for m in marks:                                               # a short dip so each hit stands out
            i0, i1, i2 = int((m - 0.10) * sr), int(m * sr), int((m + 0.25) * sr)
            if i0 > 0:
                duck[i0:i1] = np.minimum(duck[i0:i1], np.linspace(1, 0.3, i1 - i0))
                duck[i1:i2] = np.minimum(duck[i1:i2], np.linspace(0.3, 1, i2 - i1))
        out_ = (au.reverb(fx, rng, decay=0.9, wet=0.12) + 1.5 * bed) * duck[:, None] + au.reverb(hits, rng, decay=0.6, wet=0.08)
        out = out_[:n].copy()
        out[:tail] += out_[n:]
        out = au.eq(out, self.EQ)
        out *= np.interp(np.arange(n) / sr, (0, 0.6 * self.T_REV, 0.9 * self.T_REV), (1.55, 1.3, 1.0))[:, None]   # not too quiet early on
        out[:int(0.03 * sr)] *= np.linspace(0, 1, int(0.03 * sr))[:, None]
        out[-int(0.2 * sr):] *= np.linspace(1, 0, int(0.2 * sr))[:, None]
        return np.tanh(out * (2.6 / max(1e-9, np.abs(out).max())))

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "One More Hippo Every Throw\u2026 Can the Piano Clear the Castle? \U0001F99B"
        desc = (
            "How many hippos will it take? Comment your number \U0001F447\n"
            "A trebuchet has no engine. The only push comes from the basket falling, so every hippo that climbs in makes the "
            "arm swing harder. My favorite throw is the third one, because the piano comes right back down on the machine that threw it.\n"
            "The wall is 60 ft tall. The first throw that carries the whole piano over it wins. The first "
            "throw is cut short because one hippo mostly drags the piano and never sends it toward the castle. A new piano is loaded after each crash, and nothing else on the machine changes between throws.\n"
            "Numbers used: 1,200 kg (2,650 lb) per hippo, 480 kg (1,060 lb) grand piano, 300 kg basket, 800 kg beam with arms "
            "of 6.0 m and 2.35 m on a pivot 5.6 m up, a 3.4 m sling and a castle face 9 m from the pivot. The piano rubs "
            "along the ground (friction 0.3) and feels air drag in flight (2.5 m\u00b2 drag area). The sling always lets go at the "
            "same angle to the beam. A piano that comes within 0.8 m of the arm smashes on it. Simplified: the pivot has no friction, the center of the basket load stays put as "
            "hippos are added, a crash does not slow the arm or damage the machine, and the bending wood, the tumbling and the flying piano parts are drawn for show.\n"
            "The swing equations, the castle and each piano smash were built from scratch by Predixel: no footage, samples or stock media. "
            "No hippos were flung, only pianos.\n"
            "#trebuchet #physics #hippo")
        pinned = "Which piano had the worst day: the backward one, the one that hit its own launcher or the castle one? \U0001F3B9"
        for txt in (title, desc, pinned):
            assert ";" not in txt
        for txt in (title, desc):
            assert "five" not in txt.lower() and "5 hippo" not in txt.lower()
        return dict(
            title=title, description=desc,
            tags=["trebuchet", "hippo", "piano", "castle", "how many", "physics", "physics simulation", "prediction",
                  "satisfying", "made with code", "simulation"],
            pinned_comment=pinned, made_for_kids=False, synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D cartoon simulation, nothing realistic.",
            answer=N[-1], seed=self.seed, duration_seconds=round(self.nframes / self.FPS, 2), drama=self.stats,
            assumptions=[
                f"pivot {HP} m, long arm {L1} m, short arm {L2} m, sling {L3} m, basket hangs {L4} m, beam {MB:.0f} kg, basket {MC:.0f} kg",
                f"hippo {MH:.0f} kg each, piano {MP:.0f} kg, friction {MU}, drag area {CDA} m2, air 1.2 kg/m3",
                "sling opens 22 deg short of lining up with the beam",
                "wall face 9 m from the pivot, 60 ft = 18.29 m tall, 3 m thick, piano needs 0.8 m under its center",
                "a piano within 0.8 m of the beam smashes on it, the kick to the beam is left out",
                "frictionless pivot, fixed basket center of mass, spin after release and break-up are drawn",
            ])
