"""BEACH BALL PUMP (SCALE family): how many pumps until a beach ball pops?

A classic striped vinyl beach ball sits on the sand, half full, hooked by a hose to a big hand pump with a pressure
gauge on it. Each push of the pump adds 2 L of air; the pushes start slow and get faster. The ball rounds out, then
its vinyl stretches: bigger, thinner, glossier, the seams strain, the gauge needle creeps up. It bursts only when the
honest membrane-stress model says the seams give way (the reveal).

Physics (constants stated here, the answer is computed from them, nothing is tuned to a target):
  * the ball: a 51 cm (20 in) vinyl beach ball, R0 = 0.254 m, so V0 = 68.6 L when it is just round and slack;
  * the vinyl: plasticized PVC film t0 = 0.20 mm thick, stiffness E = 20 MPa (20 MPa of stress per 100% stretch);
    the heat-welded seams give way at 8 MPa;
  * the ball starts half full (34.3 L of air at 1 atm), slack, so the gauge reads zero until it is round;
  * the pump: a large hand pump that pushes 2.0 L of outside air (1 atm, 20 C) per stroke;
  * once round, the skin stretches: radius r = lambda R0, the skin thins as t = t0 / lambda^2 (vinyl keeps its
    volume), hoop stress sigma = E (lambda - 1), and the thin-walled sphere gives the overpressure
    dP = 2 sigma t / r (that is sigma = dP r / (2 t));
  * burst when sigma reaches the seam strength: lambda_b = 1 + 8 / 20 = 1.40, so r = 35.6 cm (71 cm across),
    V = 188 L, t = 0.10 mm, dP = 4.6 kPa (0.67 psi);
  * air needed (Boyle, isothermal): (1 atm + dP) x V_b = 196.9 atm-L; minus the 34.3 atm-L already inside, divided
    by 2.0 L per stroke = 81.3 strokes -> the 82nd stroke pops it (ANSWER, computed below).
The seed only changes cosmetics (shred shapes, sand specks). Deterministic.
"""
import math

import cairo
import numpy as np

from engine import audio as au
from engine.gfx import TAU, clamp, darken, ease_in, ease_out, ease_out_back, glow, hex_rgb, lighten, mix, ramp
from engine.scale import CREAM, AMBER, GOLD, INK, H, W, ScaleScene

# ---------------------------------------------------------------------- physics
P_ATM = 101325.0            # Pa
R0 = 0.254                  # m, round radius of the slack ball (51 cm across)
V0 = 4.0 / 3.0 * math.pi * R0 ** 3 * 1000.0                  # L, 68.6
T0 = 0.20e-3                # m, vinyl thickness
E_VINYL = 20e6              # Pa per unit stretch
SEAM = 8e6                  # Pa, seam strength
STROKE_L = 2.0              # L of 1-atm air per pump stroke
FILL0 = 0.5                 # the ball starts half full
A0 = FILL0 * V0             # atm-L of air at the start
LAM_B = 1.0 + SEAM / E_VINYL


def over_p(lam):
    """Overpressure (Pa) of the stretched ball at stretch lam >= 1 (thin-walled sphere, membrane thinning)."""
    if lam <= 1.0:
        return 0.0
    sigma = E_VINYL * (lam - 1.0)
    return 2.0 * sigma * (T0 / lam ** 2) / (R0 * lam)


def air_atmL(lam):
    """Air content (litres of 1-atm air) of the round ball at stretch lam (Boyle, isothermal)."""
    return (1.0 + over_p(lam) / P_ATM) * V0 * lam ** 3


A_BURST = air_atmL(LAM_B)
ANSWER = int(math.ceil((A_BURST - A0) / STROKE_L))
DP_BURST = over_p(LAM_B)
PSI = 6894.757
_LAMS = np.linspace(1.0, LAM_B + 0.02, 600)
_AIRS = np.array([air_atmL(x) for x in _LAMS])


def state_from_air(a):
    """(fill fraction <= 1, stretch lam >= 1) for a given air content in atm-L."""
    if a <= V0:
        return a / V0, 1.0
    return 1.0, float(np.interp(a, _AIRS, _LAMS))


def score_seed(seed):
    return dict(seed=seed, score=1.0, answer=ANSWER)


def hash1(a, b=0.0):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


# ---------------------------------------------------------------------- look
PANELS = [hex_rgb(c) for c in ("#F7F5EE", "#1F6FE0", "#F7F5EE", "#E8262E", "#FFD21F", "#1F6FE0")]
# (the front shows white, red, yellow and blue panels)
PUMP_X = -0.30              # m, pump stands in front-left of the ball
BUCKET_X = 0.20             # m, toy sand bucket in front-right (scale reference, 18 cm tall)
PUMP_H = 0.40
BALL_X = 0.025
TILT = 0.62                 # ball pole tipped toward the viewer
YAW = 0.35


def _basis():
    a = np.array([math.sin(YAW) * math.cos(TILT), math.cos(TILT) * math.cos(YAW), math.sin(TILT)])
    a /= np.linalg.norm(a)
    e1 = np.cross(a, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return a, e1, e2


AX_, E1_, E2_ = _basis()


def sphere_pts(lat, lon):
    """Unit-sphere points (x right, y up, z toward viewer); back-facing points are pushed onto the limb."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    p = (np.cos(lat) * np.cos(lon))[..., None] * E1_ + (np.cos(lat) * np.sin(lon))[..., None] * E2_ \
        + np.sin(lat)[..., None] * AX_
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    r = np.hypot(x, y)
    back = z < 0
    x = np.where(back, x / np.maximum(r, 1e-6), x)
    y = np.where(back, y / np.maximum(r, 1e-6), y)
    return x, y, z


NG = len(PANELS)
_LAT = np.linspace(-math.pi / 2 + 0.30, math.pi / 2 - 0.30, 26)
GORES = []
for _i in range(NG):
    l0, l1 = TAU * _i / NG, TAU * (_i + 1) / NG
    xa, ya, _ = sphere_pts(_LAT, np.full_like(_LAT, l0))
    xb, yb, _ = sphere_pts(_LAT[::-1], np.full_like(_LAT, l1))
    GORES.append((np.concatenate([xa, xb]), np.concatenate([ya, yb])))
SEAMS = [sphere_pts(_LAT, np.full_like(_LAT, TAU * i / NG)) for i in range(NG)]
_CL = np.linspace(0, TAU, 40)
CAPS = [sphere_pts(np.full_like(_CL, s * (math.pi / 2 - 0.30)), _CL) for s in (1, -1)]
# valve: on a left-facing spot of the ball, low on the side
_VL = sphere_pts(np.array([-0.15]), np.array([TAU * 2.55 / NG]))


class Scene(ScaleScene):
    QUESTION = ("HOW MANY PUMPS", "UNTIL IT POPS?")
    UNIT = ("PUMP", "PUMPS")
    WHY = ("Bigger ball, thinner skin,", "more stress every pump")
    T_TOTAL = 25.0
    T_REV = 22.4
    GY = 1500.0
    AX = 549.0
    TOP_PX = 770.0
    S0, DRIFT = 1240.0, 0.004
    INTRO_ZOOM = 0.06
    DT0 = 0.46
    ROOT = 47
    SKY_COOL = (hex_rgb("#4F9FE6"), hex_rgb("#CDEBFA"))
    SKY_WARM = (hex_rgb("#E5704A"), hex_rgb("#FFD8A0"))
    EQ = ((50, -9.0), (120, -4.5), (300, -1.0), (900, 0.0), (3000, 2.0), (8000, 1.0), (16000, -4.0))

    def __init__(self, seed):
        super().__init__(seed, ANSWER)
        n_iv = ANSWER - 1
        lo, hi = 0.90, 1.0
        for _ in range(60):                                   # ratio so that n_iv intervals from DT0 sum to T_REV
            r = 0.5 * (lo + hi)
            if self.DT0 * (1 - r ** n_iv) / (1 - r) > self.T_REV:
                hi = r
            else:
                lo = r
        dts = self.DT0 * r ** np.arange(n_iv)
        self.ev_t = [0.0] + list(np.cumsum(dts) * self.T_REV / dts.sum())
        self.ev_t[-1] = self.T_REV
        self.ev_c = list(range(1, ANSWER + 1))
        rng = np.random.default_rng(seed * 11 + 5)
        n = 34
        self.sh_ang = rng.uniform(0, TAU, n)
        self.sh_rad = rng.uniform(0.3, 1.0, n)
        self.sh_v = rng.uniform(2.2, 5.5, n)
        self.sh_sz = rng.uniform(0.06, 0.15, n)
        self.sh_col = rng.integers(0, NG, n)
        self.sh_spin = rng.uniform(-9, 9, n)
        self.sh_flap = rng.uniform(9, 20, n)
        self.sh_ph = rng.uniform(0, TAU, n)
        self.speck = rng.uniform(0, 1, (160, 3))
        self.stats = self.base_drama(
            stroke_L=STROKE_L, start_air_atmL=round(A0, 1), slack_volume_L=round(V0, 1),
            burst_stretch=round(LAM_B, 3), burst_diameter_cm=round(200 * R0 * LAM_B, 1),
            burst_volume_L=round(V0 * LAM_B ** 3, 1), burst_overpressure_kPa=round(DP_BURST / 1000, 2),
            burst_overpressure_psi=round(DP_BURST / PSI, 2), burst_skin_mm=round(1000 * T0 / LAM_B ** 2, 3),
            air_at_burst_atmL=round(A_BURST, 1), exact_strokes=round((A_BURST - A0) / STROKE_L, 2))

    # ------------------------------------------------------------ state
    def handle(self, t):
        """Pump state: (strokes of air delivered, handle height 0..1, push speed 0..1)."""
        p = float(np.interp(min(t, self.T_REV), self.ev_t, self.ev_c))
        base = math.floor(p)
        fr = p - base
        if t >= self.T_REV:
            return float(self.answer), 0.0, 0.0
        # each stroke: push down (air in) over the first 65%, pull up over the rest
        if fr < 0.65:
            u = fr / 0.65
            h = 1.0 - ease_in(u, 1.6) if u < 1 else 0.0
            air = base - 1 + u
            push = math.sin(math.pi * u)
        else:
            u = (fr - 0.65) / 0.35
            h = ease_out(u, 2)
            air = base
            push = 0.0
        return max(0.0, air), h, push

    def ball(self, t):
        """(fill, lam, overpressure Pa) at time t (before the burst)."""
        air, _, _ = self.handle(t)
        f, lam = state_from_air(A0 + STROKE_L * air)
        return f, lam, over_p(lam)

    def ball_dims(self, t):
        f, lam, _ = self.ball(min(t, self.T_REV - 1e-4))
        rx = R0 * lam * (1.0 + 0.16 * (1.0 - f))
        ry = R0 * lam * (0.50 + 0.50 * f)
        return f, lam, rx, ry

    def world_height(self, t):
        _, _, _, ry = self.ball_dims(min(t, self.T_REV - 1e-4))
        return 2 * ry + 0.07

    def draw(self, ctx, t, res):
        """Strain shake: as the seams near their limit the whole beach scene trembles (text stays put)."""
        base = self.AX
        if t < self.T_REV:
            _, lam, _ = self.ball(t)
            q = clamp(((lam - 1.0) / (LAM_B - 1.0) - 0.35) / 0.65) ** 1.5
            self.AX = base + 7.0 * q * (math.sin(t * 71.0) + 0.6 * math.sin(t * 43.0 + 2.0))
        try:
            super().draw(ctx, t, res)
        finally:
            self.AX = base

    # ------------------------------------------------------------ backdrop: sea + sand
    def draw_ground(self, ctx, t, s):
        k = self.warmth(t)
        gy = self.GY
        hz = gy - 250
        g = cairo.LinearGradient(0, hz, 0, gy)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#2C7FB8"), hex_rgb("#C9774F"), 0.75 * k))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#5FC3D6"), hex_rgb("#E8A66A"), 0.75 * k))
        ctx.set_source(g)
        ctx.rectangle(0, hz, W, gy - hz)
        ctx.fill()
        # sun glitter on the water, drifting
        ctx.set_source_rgba(1, 0.97, 0.85, 0.35 + 0.25 * k)
        for i in range(26):
            h1, h2 = hash1(i, 4.0), hash1(i, 5.0)
            x = (h1 * 1300 + (30 * t + 40 * t * k) * (0.5 + h2)) % 1300 - 100
            y = hz + 12 + h2 * 200
            ctx.rectangle(x, y, 20 + 40 * h1, 3)
        ctx.fill()
        # wave line where water meets sand
        ctx.set_source_rgba(1, 1, 1, 0.55)
        ctx.set_line_width(5)
        for x in range(0, W + 40, 40):
            y = gy - 30 + 6 * math.sin(x * 0.02 + 1.6 * t)
            if x == 0:
                ctx.move_to(x, y)
            else:
                ctx.line_to(x, y)
        ctx.stroke()
        g = cairo.LinearGradient(0, gy - 26, 0, H)
        g.add_color_stop_rgb(0, *mix(hex_rgb("#F0D9A8"), hex_rgb("#F2C98E"), k))
        g.add_color_stop_rgb(1, *mix(hex_rgb("#C9A66B"), hex_rgb("#B98A55"), k))
        ctx.set_source(g)
        ctx.move_to(0, gy - 26)
        for x in range(0, W + 40, 40):
            ctx.line_to(x, gy - 22 + 5 * math.sin(x * 0.013 + 0.5))
        ctx.line_to(W, H)
        ctx.line_to(0, H)
        ctx.close_path()
        ctx.fill()
        ctx.set_source_rgba(0.55, 0.40, 0.22, 0.35)
        for a, b, c in self.speck:
            ctx.arc(a * W, gy + b * (H - gy), 2 + 3 * c, 0, TAU)
            ctx.fill()

    def draw_flash(self, ctx, t, s, d):
        a = math.exp(-d / 0.10)
        if a < 0.01:
            return
        _, _, _, ry = self.ball_dims(self.T_REV)
        x, y = self.to_screen(BALL_X, ry, s)
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_ADD)
        glow(ctx, x, y, 900, (1.0, 0.95, 0.82), 0.8 * a)
        ctx.set_source_rgba(1.0, 0.97, 0.90, 0.28 * math.exp(-d / 0.05))
        ctx.paint()
        ctx.restore()

    # ------------------------------------------------------------ objects
    def draw_bucket(self, ctx, s):
        x, y = self.to_screen(BUCKET_X, 0, s)
        u = s
        ctx.save()
        ctx.translate(x, y)
        # sand inside, body (tapered), rim, handle
        g = cairo.LinearGradient(-0.09 * u, 0, 0.09 * u, 0)
        g.add_color_stop_rgb(0, 0.10, 0.62, 0.55)
        g.add_color_stop_rgb(0.5, 0.25, 0.82, 0.74)
        g.add_color_stop_rgb(1, 0.06, 0.45, 0.42)
        ctx.move_to(-0.065 * u, 0)
        ctx.line_to(-0.085 * u, -0.17 * u)
        ctx.line_to(0.085 * u, -0.17 * u)
        ctx.line_to(0.065 * u, 0)
        ctx.close_path()
        ctx.set_source(g)
        ctx.fill()
        ctx.save()
        ctx.translate(0, -0.17 * u)
        ctx.scale(0.088 * u, 0.022 * u)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgb(0.85, 0.70, 0.45)
        ctx.fill()
        ctx.set_source_rgb(0.05, 0.40, 0.37)
        ctx.set_line_width(0.008 * u)
        ctx.save()
        ctx.translate(0, -0.17 * u)
        ctx.scale(0.088 * u, 0.022 * u)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.stroke()
        ctx.set_line_width(0.006 * u)
        ctx.arc(0, -0.16 * u, 0.085 * u, math.pi * 1.05, math.pi * 1.95)
        ctx.stroke()
        ctx.restore()
        # spade stuck in the sand behind it
        x2, y2 = self.to_screen(BUCKET_X - 0.13, 0, s)
        ctx.save()
        ctx.translate(x2, y2)
        ctx.rotate(-0.25)
        ctx.set_source_rgb(0.95, 0.45, 0.15)
        ctx.rectangle(-0.008 * u, -0.20 * u, 0.016 * u, 0.15 * u)
        ctx.fill()
        ctx.move_to(-0.035 * u, -0.06 * u)
        ctx.line_to(0.035 * u, -0.06 * u)
        ctx.line_to(0.02 * u, 0.0)
        ctx.line_to(-0.02 * u, 0.0)
        ctx.close_path()
        ctx.fill()
        ctx.restore()

    def pump_geom(self, s):
        bx, by = self.to_screen(PUMP_X, 0, s)
        return bx, by, s

    def draw_pump(self, ctx, t, s, dp):
        bx, by, u = self.pump_geom(s)
        _, h, push = self.handle(t)
        ctx.save()
        ctx.translate(bx, by)
        # foot plate
        g = cairo.LinearGradient(0, -0.02 * u, 0, 0)
        g.add_color_stop_rgb(0, 0.30, 0.32, 0.36)
        g.add_color_stop_rgb(1, 0.12, 0.13, 0.15)
        ctx.rectangle(-0.11 * u, -0.022 * u, 0.22 * u, 0.022 * u)
        ctx.set_source(g)
        ctx.fill()
        # rod + T-handle (behind the barrel top)
        top = PUMP_H * 0.78
        hy = top + 0.03 + 0.17 * h
        ctx.set_source_rgb(0.78, 0.80, 0.84)
        ctx.rectangle(-0.008 * u, -hy * u, 0.016 * u, (hy - top + 0.02) * u)
        ctx.fill()
        g = cairo.LinearGradient(0, -(hy + 0.03) * u, 0, -hy * u)
        g.add_color_stop_rgb(0, 0.15, 0.15, 0.18)
        g.add_color_stop_rgb(1, 0.05, 0.05, 0.07)
        ctx.set_source(g)
        rr = 0.016 * u
        x0, y0, w_, h_ = -0.10 * u, -(hy + 0.032) * u, 0.20 * u, 0.034 * u
        ctx.new_path()
        ctx.arc(x0 + rr, y0 + rr, rr, math.pi, 1.5 * math.pi)
        ctx.arc(x0 + w_ - rr, y0 + rr, rr, 1.5 * math.pi, 0)
        ctx.arc(x0 + w_ - rr, y0 + h_ - rr, rr, 0, 0.5 * math.pi)
        ctx.arc(x0 + rr, y0 + h_ - rr, rr, 0.5 * math.pi, math.pi)
        ctx.close_path()
        ctx.fill()
        # barrel
        g = cairo.LinearGradient(-0.045 * u, 0, 0.045 * u, 0)
        g.add_color_stop_rgb(0, 0.05, 0.38, 0.62)
        g.add_color_stop_rgb(0.35, 0.35, 0.70, 0.95)
        g.add_color_stop_rgb(1, 0.03, 0.25, 0.45)
        ctx.rectangle(-0.045 * u, -top * u, 0.09 * u, (top - 0.02) * u)
        ctx.set_source(g)
        ctx.fill()
        ctx.set_source_rgb(0.04, 0.18, 0.32)
        ctx.rectangle(-0.05 * u, -(top + 0.012) * u, 0.10 * u, 0.02 * u)
        ctx.fill()
        # gauge (a physical dial on the barrel)
        gy_ = -0.18 * u
        R = 0.062 * u
        ctx.arc(0, gy_, R * 1.12, 0, TAU)
        ctx.set_source_rgb(0.15, 0.16, 0.18)
        ctx.fill()
        ctx.arc(0, gy_, R, 0, TAU)
        ctx.set_source_rgb(0.98, 0.97, 0.94)
        ctx.fill()
        a0, a1 = math.radians(140), math.radians(400)          # 0 .. 1 psi sweep
        ctx.set_line_width(0.14 * R)
        ctx.set_source_rgb(0.90, 0.18, 0.15)
        ctx.arc(0, gy_, R * 0.80, a0 + (a1 - a0) * 0.6, a1)
        ctx.stroke()
        ctx.set_source_rgb(0.1, 0.1, 0.12)
        ctx.set_line_width(0.05 * R)
        for i in range(11):
            a = a0 + (a1 - a0) * i / 10
            l = 0.72 if i % 5 == 0 else 0.80
            ctx.move_to(R * l * math.cos(a), gy_ + R * l * math.sin(a))
            ctx.line_to(R * 0.93 * math.cos(a), gy_ + R * 0.93 * math.sin(a))
        ctx.stroke()
        v = dp / PSI + 0.012 * push * (1 if dp > 0 else 0.3)
        a = a0 + (a1 - a0) * clamp(v)
        ctx.set_source_rgb(0.85, 0.10, 0.08)
        ctx.set_line_width(0.07 * R)
        ctx.move_to(-0.15 * R * math.cos(a), gy_ - 0.15 * R * math.sin(a))
        ctx.line_to(0.86 * R * math.cos(a), gy_ + 0.86 * R * math.sin(a))
        ctx.stroke()
        ctx.arc(0, gy_, 0.10 * R, 0, TAU)
        ctx.fill()
        ctx.arc(-0.3 * R, gy_ - 0.35 * R, 0.5 * R, 0, TAU)
        ctx.set_source_rgba(1, 1, 1, 0.18)
        ctx.fill()
        ctx.restore()

    def hose(self, ctx, s, vx, vy, slack):
        bx, by, u = self.pump_geom(s)
        x0, y0 = bx + 0.05 * u, by - 0.035 * u
        ctx.move_to(x0, y0)
        ctx.curve_to(x0 + 0.10 * u, y0 + 0.03 * u, vx - 0.10 * u, vy + (0.06 + slack) * u, vx, vy)
        ctx.set_source_rgb(0.08, 0.08, 0.10)
        ctx.set_line_width(0.024 * u)
        ctx.stroke_preserve()
        ctx.set_source_rgba(1, 1, 1, 0.22)
        ctx.set_line_width(0.007 * u)
        ctx.stroke()

    def draw_ball(self, ctx, t, s):
        f, lam, rx, ry = self.ball_dims(t)
        k = self.progress(t)
        _, _, push = self.handle(t)
        strain = clamp((lam - 1.0) / (LAM_B - 1.0))
        thin = strain
        # breathing pulse as each push of air lands, tremor near the end
        pulse = 1.0 + (0.010 + 0.012 * strain) * push
        trem = 0.0
        if strain > 0.55:
            q = (strain - 0.55) / 0.45
            trem = 0.006 * q * math.sin(t * 61.0) + 0.004 * q * math.sin(t * 37.0 + 1.0)
        rxs = rx * s * (pulse + trem)
        rys = ry * s * (pulse - trem) * 0.985
        cx, cy = self.to_screen(BALL_X, ry * 0.985 * pulse, s)
        # soft shadow
        g = cairo.RadialGradient(cx + 0.15 * rxs, self.GY, 0, cx + 0.15 * rxs, self.GY, 1.2 * rxs)
        g.add_color_stop_rgba(0, 0, 0, 0, 0.38)
        g.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.save()
        ctx.translate(cx + 0.15 * rxs, self.GY)
        ctx.scale(1.0, 0.16)
        ctx.translate(-(cx + 0.15 * rxs), -self.GY)
        ctx.set_source(g)
        ctx.arc(cx + 0.15 * rxs, self.GY, 1.2 * rxs, 0, TAU)
        ctx.fill()
        ctx.restore()
        # body
        ctx.save()
        ctx.translate(cx, cy)
        ctx.save()
        ctx.scale(rxs, rys)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.clip()
        ctx.set_source_rgb(0.9, 0.9, 0.9)
        ctx.paint()
        sag = 0.12 * (1.0 - f)                                   # slack ball: panels droop a little
        for i, (xs, ys) in enumerate(GORES):
            col = PANELS[i]
            col = lighten(col, 0.10 + 0.22 * thin) if col[2] < 0.9 or col[0] < 0.9 else col
            ctx.new_path()
            for j, (x, y) in enumerate(zip(xs, ys)):
                X, Y = x * rxs, -(y - sag * (1 - y * y)) * rys
                if j == 0:
                    ctx.move_to(X, Y)
                else:
                    ctx.line_to(X, Y)
            ctx.close_path()
            ctx.set_source_rgb(*col)
            ctx.fill()
        for (xs, ys, zs) in CAPS:
            ctx.new_path()
            for j, (x, y) in enumerate(zip(xs, ys)):
                X, Y = x * rxs, -(y - sag * (1 - y * y)) * rys
                ctx.move_to(X, Y) if j == 0 else ctx.line_to(X, Y)
            ctx.close_path()
            ctx.set_source_rgb(0.97, 0.96, 0.92)
            ctx.fill()
        # seams: darker welds that turn pale and strained as the skin stretches
        for (xs, ys, zs) in SEAMS:
            ctx.new_path()
            first = True
            for x, y, z in zip(xs, ys, zs):
                if z < 0:
                    first = True
                    continue
                X, Y = x * rxs, -(y - sag * (1 - y * y)) * rys
                if first:
                    ctx.move_to(X, Y)
                    first = False
                else:
                    ctx.line_to(X, Y)
            ctx.set_source_rgba(*mix((0.25, 0.22, 0.2), (1.0, 0.95, 0.9), strain), 0.45 + 0.35 * strain)
            ctx.set_line_width(max(1.5, (0.004 + 0.004 * strain) * s))
            ctx.stroke()
        # wrinkles while slack
        if f < 0.999:
            a = 0.5 * (1.0 - f) / (1.0 - FILL0)
            ctx.set_source_rgba(0.1, 0.08, 0.06, 0.35 * a)
            ctx.set_line_width(max(1.5, 0.006 * s))
            for j in range(7):
                h1 = hash1(j, 9.0)
                yy = (-0.2 + 0.9 * h1) * rys
                xx = (-0.7 + 1.4 * hash1(j, 3.0)) * rxs
                ctx.move_to(xx - 0.18 * rxs, yy)
                ctx.curve_to(xx - 0.05 * rxs, yy - 0.06 * rys, xx + 0.05 * rxs, yy + 0.06 * rys, xx + 0.18 * rxs, yy)
            ctx.stroke()
        # pseudo-3D shading: dark rim lower right, warm rim light, glossy highlight (sharper as it stretches)
        g = cairo.RadialGradient(-0.30 * rxs, -0.35 * rys, 0.05 * rxs, 0, 0, 1.05 * max(rxs, rys))
        g.add_color_stop_rgba(0, 0, 0, 0, 0.0)
        g.add_color_stop_rgba(0.62, 0, 0, 0, 0.05)
        g.add_color_stop_rgba(1.0, 0.05, 0.02, 0.10, 0.48)
        ctx.set_source(g)
        ctx.paint()
        kw = self.warmth(t)
        g = cairo.RadialGradient(0.75 * rxs, -0.2 * rys, 0.0, 0.75 * rxs, -0.2 * rys, 0.6 * rxs)
        g.add_color_stop_rgba(0, 1.0, 0.8, 0.5, 0.10 + 0.22 * kw)
        g.add_color_stop_rgba(1, 1.0, 0.8, 0.5, 0.0)
        ctx.set_source(g)
        ctx.paint()
        hl = 0.45 + 0.45 * strain
        ctx.save()
        ctx.translate(-0.36 * rxs, -0.48 * rys)
        ctx.rotate(-0.55)
        ctx.scale(0.30 * rxs * (1 - 0.25 * strain), 0.13 * rys * (1 - 0.3 * strain))
        g = cairo.RadialGradient(0, 0, 0, 0, 0, 1)
        g.add_color_stop_rgba(0, 1, 1, 1, hl)
        g.add_color_stop_rgba(0.5 - 0.25 * strain, 1, 1, 1, hl * 0.8)
        g.add_color_stop_rgba(1, 1, 1, 1, 0)
        ctx.set_source(g)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.fill()
        ctx.restore()
        ctx.arc(-0.12 * rxs, -0.70 * rys, 0.05 * rxs, 0, TAU)
        ctx.set_source_rgba(1, 1, 1, 0.35 + 0.5 * strain)
        ctx.fill()
        ctx.restore()
        # outline
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(rxs, rys)
        ctx.arc(0, 0, 1, 0, TAU)
        ctx.restore()
        ctx.set_source_rgba(0.1, 0.05, 0.05, 0.45)
        ctx.set_line_width(max(1.5, 0.004 * s))
        ctx.stroke()
        # valve on the left side
        vx = cx - 0.90 * rxs
        vy = cy + 0.32 * rys
        return vx, vy, cx, cy, rxs, rys

    def draw_burst(self, ctx, t, s, d):
        _, lam, rx, ry = self.ball_dims(self.T_REV)
        cx, cy = BALL_X, ry
        # air blast ring
        if d < 0.6:
            sx, sy = self.to_screen(cx, cy, s)
            rr = (rx + 2.5 * ease_out(d / 0.6, 2)) * s
            ctx.set_source_rgba(1, 1, 1, 0.55 * (1 - d / 0.6))
            ctx.set_line_width(max(3.0, 0.05 * s * (1 - d / 0.6)))
            ctx.arc(sx, sy, rr, 0, TAU)
            ctx.stroke()
            g = cairo.RadialGradient(sx, sy, 0, sx, sy, rr)
            g.add_color_stop_rgba(0, 1, 1, 1, 0.0)
            g.add_color_stop_rgba(0.85, 1, 1, 1, 0.20 * (1 - d / 0.6))
            g.add_color_stop_rgba(1, 1, 1, 1, 0.0)
            ctx.set_source(g)
            ctx.arc(sx, sy, rr, 0, TAU)
            ctx.fill()
        # sand kicked up by the blast
        if d < 1.2:
            for i in range(40):
                h1, h2, h3 = hash1(i, 1.0), hash1(i, 2.0), hash1(i, 3.0)
                side = -1 if i % 2 else 1
                x = cx + side * (rx * (0.3 + 0.7 * h1) + (0.6 + 1.6 * h2) * ease_out(d / 1.2, 2))
                y = max(0.0, (1.2 + 1.5 * h3) * d - 4.9 * d * d)
                px, py = self.to_screen(x, y, s)
                ctx.arc(px, py, max(1.5, (0.006 + 0.008 * h3) * s), 0, TAU)
                ctx.set_source_rgba(0.80, 0.62, 0.38, 0.9 * (1 - d / 1.2))
                ctx.fill()
        # flapping vinyl shreds
        kd = 2.6
        for i in range(len(self.sh_ang)):
            a = self.sh_ang[i]
            x0 = cx + rx * self.sh_rad[i] * math.cos(a)
            y0 = cy + ry * self.sh_rad[i] * math.sin(a)
            v = self.sh_v[i]
            vx, vy = v * math.cos(a), v * math.sin(a) + 1.2
            e = 1 - math.exp(-kd * d)
            x = x0 + vx * e / kd
            y = y0 + vy * e / kd - (9.8 / kd) * (d - e / kd)
            landed = y <= 0.004
            y = max(0.004, y)
            px, py = self.to_screen(x, y, s)
            sz = self.sh_sz[i] * s
            ctx.save()
            ctx.translate(px, py)
            if landed:
                ctx.rotate(self.sh_ph[i])
                ctx.scale(1.0, 0.25)
            else:
                ctx.rotate(self.sh_ph[i] + self.sh_spin[i] * d)
                ctx.scale(1.0, 0.25 + 0.75 * abs(math.cos(self.sh_flap[i] * d + self.sh_ph[i])))
            ctx.move_to(-0.5 * sz, -0.3 * sz)
            ctx.curve_to(-0.1 * sz, -0.5 * sz, 0.2 * sz, -0.2 * sz, 0.55 * sz, -0.35 * sz)
            ctx.line_to(0.45 * sz, 0.3 * sz)
            ctx.curve_to(0.1 * sz, 0.45 * sz, -0.2 * sz, 0.15 * sz, -0.5 * sz, 0.35 * sz)
            ctx.close_path()
            ctx.set_source_rgb(*lighten(PANELS[self.sh_col[i]], 0.15))
            ctx.fill_preserve()
            ctx.set_source_rgba(0, 0, 0, 0.35)
            ctx.set_line_width(max(1.0, 0.003 * s))
            ctx.stroke()
            ctx.restore()

    def draw_world(self, ctx, t, s, res):
        d = t - self.T_REV
        if d < 0:
            _, _, dp = self.ball(t)
            vx, vy, cx, cy, rxs, rys = self.draw_ball(ctx, t, s)
            self.hose(ctx, s, vx, vy, 0.0)
            ctx.arc(vx, vy, max(3.0, 0.013 * s), 0, TAU)
            ctx.set_source_rgb(0.95, 0.95, 0.92)
            ctx.fill()
        else:
            dp = 0.0
            _, _, rx, ry = self.ball_dims(self.T_REV)
            # hose end whips and drops to the sand
            q = ease_out(clamp(d / 0.5), 2)
            ex = BALL_X - rx * 0.9 + 0.08 * math.sin(d * 18) * math.exp(-d * 3)
            ey = ry * 0.6 * (1 - q) + 0.01
            vx, vy = self.to_screen(ex, ey, s)
            self.hose(ctx, s, vx, vy, 0.0)
            self.draw_burst(ctx, t, s, d)
        self.draw_bucket(ctx, s)
        self.draw_pump(ctx, t, s, dp)

    # ------------------------------------------------------------ text: question fades as the ball pops, "why" lands with it
    def draw_question(self, ctx, font, t, d):
        aq = 1.0 - ramp(d, 0.0, 0.07) if d > 0 else 1.0
        if aq > 0.01:
            sz = self._fit(font, self.QUESTION, 880.0, 104.0)
            font.draw(ctx, self.QUESTION[0], self.HX, 250, sz, CREAM, anchor="c", alpha=aq, stroke=INK, stroke_w=14,
                      shadow=7)
            font.draw(ctx, self.QUESTION[1], self.HX, 250 + sz * 1.08, sz, AMBER, anchor="c", alpha=aq, stroke=INK,
                      stroke_w=14, shadow=7)
        if d > 0.07:
            a = ramp(d, 0.07, 0.22)
            sz = self._fit(font, self.WHY, 900.0, 80.0)
            k = 0.9 + 0.1 * ease_out_back(ramp(d, 0.05, 0.35))
            ctx.save()
            ctx.translate(self.HX, 250)
            ctx.scale(k, k)
            font.draw(ctx, self.WHY[0], 0, 0, sz, CREAM, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            font.draw(ctx, self.WHY[1], 0, sz * 1.15, sz, GOLD, anchor="c", alpha=a, stroke=INK, stroke_w=12, shadow=6)
            ctx.restore()

    # ------------------------------------------------------------ sound
    def event_sound(self, i, t, k, rng):
        """Pump whoosh (rising pitch and level), plunger click, and a vinyl creak that grows with the stretch."""
        n_new = self.ev_c[i] - self.ev_c[i - 1]
        dt = self.ev_t[i] - self.ev_t[i - 1]
        _, lam, _ = self.ball(t - 0.01)
        strain = clamp((lam - 1.0) / (LAM_B - 1.0))
        out = []
        for j in range(n_new):
            t0 = -dt + dt * (j / n_new)                     # this stroke's push, ending at the event
            dur = max(0.07, 0.65 * dt / n_new)
            f0 = 700.0 * 2 ** (1.5 * k)
            wh = au.swept_noise(rng, dur, f0, f0 * 2.2, width=0.5)
            wh *= np.sin(np.linspace(0, math.pi, len(wh))) ** 1.5
            out.append((wh, 0.55 + 0.45 * k, -0.25, t0))
        out.append((au.tick(1500 + 1500 * k, 0.05), 0.10 + 0.06 * k, -0.3, 0.0))
        if strain > 0.05:
            f = 140.0 + 160.0 * strain + 30 * hash1(i)
            cr = au.glide(f, f * 0.82, 0.22, decay=0.12, harm=0.9)
            tt = np.arange(len(cr)) / au.SR
            cr *= 1 + 0.6 * np.sin(TAU * (24 + 20 * strain) * tt)
            out.append((cr, 0.06 + 0.22 * strain ** 1.3, 0.2, 0.0))
        return out

    def reveal_sound(self, fx, rng):
        T = self.T_REV
        sr = au.SR
        pop = au.noise(rng, 0.35, 200, 9000) * np.exp(-np.arange(int(0.35 * sr)) / sr / 0.045)
        au.place(fx, pop, T, 1.1)
        au.place(fx, au.boom(rng, 1.2, 110.0, 40.0), T, 0.65)
        wh = au.swept_noise(rng, 1.4, 3500, 300) * np.exp(-np.arange(int(1.4 * sr)) / sr / 0.4)
        au.place(fx, wh, T + 0.02, 0.45)
        for j in range(10):                                  # flapping vinyl
            au.place(fx, au.noise(rng, 0.04, 800, 4000) * np.hanning(int(0.04 * sr)), T + 0.15 + 0.09 * j
                     + 0.03 * hash1(j), 0.14 * (1 - j / 12), 0.6 * (hash1(j, 2) - 0.5))
        for j, m_ in enumerate((69, 74, 78, 81)):           # bright chord as the "why" line lands
            au.place(fx, au.bell(au.hz(m_), 1.6), T + 0.15 + 0.05 * j, 0.10)

    # ------------------------------------------------------------ metadata
    def metadata(self):
        title = "Every Pump Stretches This Beach Ball... When Does It Pop? \U0001F3D6️"
        assert len(title) <= 62 and str(ANSWER) not in title
        guess = 75
        assert guess != ANSWER and abs(guess - ANSWER) <= 10
        d_cm = 200 * R0 * LAM_B
        desc = (
            f"Over or under {guess} pumps? Comment your guess \U0001F447\n"
            "A classic striped beach ball sits on the sand, half full, hooked up to a big hand pump with a pressure "
            "gauge. Every push adds more air, slow at first, then faster and faster. The ball rounds out, then the "
            "vinyl starts to stretch: bigger, thinner, shinier, and the seams strain until it bursts. The counter "
            "shows every push of the pump.\n"
            "The physics: the ball is 51 cm across when it is just round, made of 0.20 mm vinyl, and it starts with "
            f"{A0:.1f} L of air in it. Each push adds 2.0 L of outside air. Once the ball is round, the skin "
            "stretches: the stress in it grows 20 MPa per 100% stretch, the skin gets thinner as it stretches "
            "(thickness / stretch squared), and the air pressure inside is set by the thin-walled sphere formula, "
            "stress = pressure x radius / (2 x thickness). The welded seams give way at 8 MPa, so the ball bursts at "
            f"{LAM_B:.2f}x its size, {d_cm:.0f} cm across, with {V0 * LAM_B ** 3:.0f} L inside at "
            f"{DP_BURST / 1000:.1f} kPa over outside air and a skin only {1000 * T0 / LAM_B ** 2:.2f} mm thick. "
            "Count the air it holds then (Boyle's law), take away what was in it at the start, and divide by 2 L per "
            "push: that is the number on the counter at the pop.\n"
            "Made by Predixel: a coded 2D physics simulation. No footage, samples or stock media.\n"
            "#simulation #satisfying #physics")
        return dict(
            title=title,
            description=desc,
            tags=["beach ball", "beach ball pop", "air pump", "how many pumps", "inflating", "popping", "pressure",
                  "hoop stress", "boyles law", "physics simulation", "prediction", "satisfying", "made with code",
                  "simulation", "physics"],
            pinned_comment=f"Over or under {guess} pumps? \U0001F447 Drop your exact number too: how many pumps "
                           "until the beach ball pops?",
            made_for_kids=False,
            synthetic_media_disclosure=False,
            synthetic_media_disclosure_reason="Clearly stylized 2D animation of a cartoon beach ball and pump; "
                                              "nothing realistic that could be mistaken for real people, places or "
                                              "events.",
            seed=self.seed,
            duration_seconds=round(self.nframes / self.FPS, 2),
            drama=self.stats,
        )
