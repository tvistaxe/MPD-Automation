import tkinter as tk
from tkinter import ttk
import csv
import math
from datetime import datetime

# -----------------------------
# Units and thresholds
# -----------------------------
ATM_PA = 101325.0
PSI_PER_ATM = 14.6959488
PA_PER_PSI = 6894.757293168

RATED_PSI = 7000.0
MAWP_PSI  = 12000.0

RATED_ATM = RATED_PSI / PSI_PER_ATM      # ~476.3 atm
MAWP_ATM  = MAWP_PSI  / PSI_PER_ATM      # ~816.6 atm

# marker line on plot (elapsed 10 seconds)
T_MARK = 10.0

# -----------------------------
# Pipe / control volume
# -----------------------------
D_INCH = 3.0
D_M = D_INCH * 0.0254
AREA = math.pi * (D_M ** 2) / 4.0

# Effective length representing "well + surface loop" lumped volume
L_EFF = 1100.0  # m  (gives Ve ~ 5 m^3 for 3" ID)
VE_PHYS = AREA * L_EFF

# -----------------------------
# Physical model parameters
# -----------------------------
PARAMS = {
    "Ee": 1e9,          # effective bulk modulus (Pa)
    "Ve": VE_PHYS,      # effective control volume (m^3)
    "Tq": 2.0,          # flow time constant (s)
    "rho": 1200.0,      # density (kg/m^3)
    "g": 9.81,          # m/s^2
    "H": 3000.0,        # m (hydrostatic reference height)
    "Cmax": 1.0e-4,     # Cd*A (m^2) choke capacity coefficient (tune)
    "j": 2.0,           # choke nonlinearity exponent
    "Pchoke": ATM_PA,   # downstream pressure (Pa) ~ atmospheric

    # failure / event coefficients
    "Cleak_burst": 5.0e-3,   # m^2, big "hole to atmosphere" if choke bursts
    "Closs_frac":  2.0e-4,   # m^2, formation loss coefficient (tune)
    "Cinflux_coll": 2.0e-4,  # m^2, formation influx coefficient (tune)
}

# Initial conditions (we plot CHOKE-UPSTREAM pressure = surface backpressure)
X0_P = 5e6     # Pa
X0_Q = 0.02    # m^3/s

# Simulation setup
T_END = 50.0
DT = 0.05
T_START_CHANGE = 10.0  # when changes begin (s) for both pump and choke

# -----------------------------
# Helper math (no numpy)
# -----------------------------
def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x

def lerp(a, b, s):
    return a + (b - a) * s

def ramp_value(t, t0, duration, v_before, v_after):
    """
    Linear ramp v_before -> v_after starting at t0 over 'duration' seconds.
    duration=0 => step.
    """
    if t < t0:
        return v_before
    if duration <= 1e-9:
        return v_after
    s = (t - t0) / duration
    s = clamp(s, 0.0, 1.0)
    return lerp(v_before, v_after, s)

# -----------------------------
# Reference pressures (hydrostatic / thresholds)
# -----------------------------
def hydrostatic_pa(params):
    rho = params["rho"]
    g = params["g"]
    H = params["H"]
    return ATM_PA + rho * g * H

def thresholds_pa(params):
    Ph = hydrostatic_pa(params)
    Pcoll = 0.7 * Ph
    Pfrac = 1.3 * Ph
    return Ph, Pcoll, Pfrac

# -----------------------------
# Plant dynamics: x = [p, Q]
# p is choke-upstream pressure (surface backpressure proxy)
# -----------------------------
def derivatives(t, p, Q, z_before, z_after, Qp_before, Qp_after, t_choke, t_pump, params,
                burst=False):
    Ee = params["Ee"]
    Ve = params["Ve"]
    Tq = params["Tq"]
    rho = params["rho"]
    Cmax = params["Cmax"]
    j = params["j"]
    Pdown = params["Pchoke"]

    Cleak_burst = params["Cleak_burst"]
    Closs_frac = params["Closs_frac"]
    Cinflux_coll = params["Cinflux_coll"]

    Ph, Pcoll, Pfrac = thresholds_pa(params)

    # commands with ramps
    z = ramp_value(t, T_START_CHANGE, t_choke, z_before, z_after)
    Qp_cmd = ramp_value(t, T_START_CHANGE, t_pump, Qp_before, Qp_after)

    # choke outflow (orifice-type) with explicit density
    dP = p - Pdown
    if dP < 0.0:
        dP = 0.0

    z_eff = clamp(z, 0.0, 1.0)
    Q_out = Cmax * (z_eff ** j) * (math.sqrt(2.0 * dP / rho) if rho > 0 else 0.0)

    # --- Formation interaction around hydrostatic thresholds ---
    # If p > Pfrac => losses to formation (brings p down toward Ph)
    Q_loss = 0.0
    if p > Pfrac:
        dP_loss = p - Ph
        if dP_loss < 0.0:
            dP_loss = 0.0
        Q_loss = Closs_frac * (math.sqrt(2.0 * dP_loss / rho) if rho > 0 else 0.0)

    # If p < Pcoll => influx from formation (pushes p up toward Ph)
    Q_influx = 0.0
    if p < Pcoll:
        dP_in = Ph - p
        if dP_in < 0.0:
            dP_in = 0.0
        Q_influx = Cinflux_coll * (math.sqrt(2.0 * dP_in / rho) if rho > 0 else 0.0)

    # --- Choke burst (MAWP) -> leak to atmosphere ---
    Q_burst = 0.0
    if burst:
        dP_b = p - ATM_PA
        if dP_b < 0.0:
            dP_b = 0.0
        Q_burst = Cleak_burst * (math.sqrt(2.0 * dP_b / rho) if rho > 0 else 0.0)

    # pressure accumulation: dp/dt = (Ee/Ve) * (Q + Qinflux - Qout - Qloss - Qburst)
    dpdt = (Ee / Ve) * (Q + Q_influx - Q_out - Q_loss - Q_burst)

    # flow inertia: Q tracks pump command
    dQdt = (Qp_cmd - Q) / Tq

    return dpdt, dQdt, Q_out, Qp_cmd, Q_loss, Q_influx, Ph, Pcoll, Pfrac


def rk4_step(t, p, Q, dt, *args, burst=False):
    k1p, k1Q, *_ = derivatives(t, p, Q, *args, burst=burst)

    k2p, k2Q, *_ = derivatives(t + dt/2, p + k1p*dt/2, Q + k1Q*dt/2, *args, burst=burst)
    k3p, k3Q, *_ = derivatives(t + dt/2, p + k2p*dt/2, Q + k2Q*dt/2, *args, burst=burst)
    k4p, k4Q, *_ = derivatives(t + dt,   p + k3p*dt,   Q + k3Q*dt,   *args, burst=burst)

    p_next = p + (dt/6) * (k1p + 2*k2p + 2*k3p + k4p)
    Q_next = Q + (dt/6) * (k1Q + 2*k2Q + 2*k3Q + k4Q)
    return p_next, Q_next


def simulate(z_before, z_after, Qp_before, Qp_after, t_choke, t_pump):
    t = 0.0
    p = X0_P
    Q = X0_Q

    ts = []
    ps_atm = []

    # event info
    burst = False
    burst_time = None
    max_p_atm = -1e9

    # for UI diagnostics
    last_diag = {
        "Ph_atm": hydrostatic_pa(PARAMS) / ATM_PA,
        "Pcoll_atm": thresholds_pa(PARAMS)[1] / ATM_PA,
        "Pfrac_atm": thresholds_pa(PARAMS)[2] / ATM_PA,
        "Qout": 0.0,
        "Qp": 0.0,
        "Qloss": 0.0,
        "Qinflux": 0.0,
    }

    steps = int(T_END / DT)
    for _ in range(steps + 1):
        p_atm = p / ATM_PA
        ts.append(t)
        ps_atm.append(p_atm)

        if p_atm > max_p_atm:
            max_p_atm = p_atm

        # Trigger choke burst at MAWP
        if (not burst) and (p_atm >= MAWP_ATM):
            burst = True
            burst_time = t

        # update diagnostics once per step (cheap)
        dpdt, dQdt, Qout, Qp_cmd, Qloss, Qinflux, Ph, Pcoll, Pfrac = derivatives(
            t, p, Q,
            z_before, z_after,
            Qp_before, Qp_after,
            t_choke, t_pump,
            PARAMS,
            burst=burst
        )
        last_diag["Ph_atm"] = Ph / ATM_PA
        last_diag["Pcoll_atm"] = Pcoll / ATM_PA
        last_diag["Pfrac_atm"] = Pfrac / ATM_PA
        last_diag["Qout"] = Qout
        last_diag["Qp"] = Qp_cmd
        last_diag["Qloss"] = Qloss
        last_diag["Qinflux"] = Qinflux

        # integrate
        p, Q = rk4_step(
            t, p, Q, DT,
            z_before, z_after,
            Qp_before, Qp_after,
            t_choke, t_pump,
            PARAMS,
            burst=burst
        )
        t += DT

        # numerical guard (avoid NaN runaway)
        if p != p or abs(p) > 1e12:
            break

    return ts, ps_atm, burst, burst_time, max_p_atm, last_diag


# -----------------------------
# Plot on Tk Canvas (zoom/pan + colored line + thresholds)
# -----------------------------
class PlotCanvas(tk.Canvas):
    def __init__(self, master, width=780, height=520):
        super().__init__(master, width=width, height=height, bg='light green',
                         highlightthickness=2, highlightbackground="#ccc")
        self.width = width
        self.height = height

        # view window
        self.xmin = 0.0
        self.xmax = 50.0
        self.ymin = 0.0
        self.ymax = 100.0

        self._xs = []
        self._ys = []

        # thresholds for drawing
        self._ph = None
        self._pcoll = None
        self._pfrac = None

        # warning icon
        self.warning_mode = False
        self.warning_visible = False

        # pan/zoom
        self._dragging = False
        self._last_px = None
        self._last_py = None

        self.bind("<MouseWheel>", self._on_wheel)      # Windows
        self.bind("<Button-4>", self._on_wheel_linux)  # Linux up
        self.bind("<Button-5>", self._on_wheel_linux)  # Linux down
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set_thresholds(self, ph_atm, pcoll_atm, pfrac_atm):
        self._ph = ph_atm
        self._pcoll = pcoll_atm
        self._pfrac = pfrac_atm

    def set_warning(self, mode, visible=True):
        self.warning_mode = mode
        self.warning_visible = visible
        self.draw()

    def set_data(self, xs, ys):
        self._xs = xs
        self._ys = ys

        if xs and ys:
            x_min = xs[0]
            x_max = xs[-1]
            y_min = min(ys)
            y_max = max(ys)

            if x_max <= x_min:
                x_max = x_min + 1.0
            if y_max <= y_min:
                y_max = y_min + 1.0

            pad_x = 0.05 * (x_max - x_min)
            pad_y = 0.12 * (y_max - y_min)

            self.xmin = x_min - pad_x
            self.xmax = x_max + pad_x
            self.ymin = y_min - pad_y
            self.ymax = y_max + pad_y

        self.draw()

    def _data_to_px(self, x, y):
        left, right, top, bottom = 60, 20, 20, 50
        w = self.width - left - right
        h = self.height - top - bottom

        xr = (self.xmax - self.xmin) if (self.xmax - self.xmin) != 0 else 1.0
        yr = (self.ymax - self.ymin) if (self.ymax - self.ymin) != 0 else 1.0

        xn = (x - self.xmin) / xr
        yn = (y - self.ymin) / yr

        px = left + xn * w
        py = top + h - yn * h
        return px, py

    def _px_to_data(self, px, py):
        left, right, top, bottom = 60, 20, 20, 50
        w = self.width - left - right
        h = self.height - top - bottom

        xr = (self.xmax - self.xmin) if (self.xmax - self.xmin) != 0 else 1.0
        yr = (self.ymax - self.ymin) if (self.ymax - self.ymin) != 0 else 1.0

        xn = (px - left) / w
        yn = (top + h - py) / h

        x = self.xmin + xn * xr
        y = self.ymin + yn * yr
        return x, y

    def _zoom(self, factor, anchor_px, anchor_py):
        ax, ay = self._px_to_data(anchor_px, anchor_py)

        new_xmin = ax + (self.xmin - ax) * factor
        new_xmax = ax + (self.xmax - ax) * factor
        new_ymin = ay + (self.ymin - ay) * factor
        new_ymax = ay + (self.ymax - ay) * factor

        if (new_xmax - new_xmin) < 1e-6 or (new_ymax - new_ymin) < 1e-6:
            return

        self.xmin, self.xmax = new_xmin, new_xmax
        self.ymin, self.ymax = new_ymin, new_ymax
        self.draw()

    def _on_wheel(self, event):
        factor = 0.9 if event.delta > 0 else 1.1
        self._zoom(factor, event.x, event.y)

    def _on_wheel_linux(self, event):
        factor = 0.9 if event.num == 4 else 1.1
        self._zoom(factor, event.x, event.y)

    def _on_press(self, event):
        self._dragging = True
        self._last_px = event.x
        self._last_py = event.y

    def _on_drag(self, event):
        if not self._dragging:
            return
        dx = event.x - self._last_px
        dy = event.y - self._last_py
        self._last_px, self._last_py = event.x, event.y

        x0, y0 = self._px_to_data(0, 0)
        x1, y1 = self._px_to_data(dx, dy)
        ddx = x0 - x1
        ddy = y0 - y1

        self.xmin += ddx
        self.xmax += ddx
        self.ymin += ddy
        self.ymax += ddy
        self.draw()

    def _on_release(self, event):
        self._dragging = False

    def _hline(self, y_val, color, label=None, dash=(6, 4)):
        if y_val is None:
            return
        if not (self.ymin <= y_val <= self.ymax):
            return
        left, right, top, bottom = 60, 20, 20, 50
        w = self.width - left - right
        xL, ypx = self._data_to_px(self.xmin, y_val)
        xR, _ = self._data_to_px(self.xmax, y_val)
        self.create_line(xL, ypx, xR, ypx, fill=color, dash=dash, width=2)
        if label:
            self.create_text(left + w - 5, ypx - 8, text=label, fill=color, anchor="e")

    def draw(self):
        self.delete("all")

        left, right, top, bottom = 60, 20, 20, 50
        w = self.width - left - right
        h = self.height - top - bottom

        # axes
        self.create_line(left, top, left, top + h, fill="black")
        self.create_line(left, top + h, left + w, top + h, fill="black")

        self.create_text(left + w/2, self.height - 20, text="Time (s)")
        self.create_text(20, top + h/2, text="Pressure (atm)", angle=90)

        if not self._xs or not self._ys:
            self.create_text(self.width/2, self.height/2, text="No data", fill="red")
            return

        # grid
        for i in range(6):
            yy = top + h - (h * i / 5)
            y_val = self.ymin + (self.ymax - self.ymin) * i / 5
            self.create_line(left, yy, left + w, yy, fill="#eee")
            self.create_text(left - 10, yy, text=f"{y_val:.1f}", anchor="e")

            xx = left + (w * i / 5)
            x_val = self.xmin + (self.xmax - self.xmin) * i / 5
            self.create_line(xx, top, xx, top + h, fill="#eee")
            self.create_text(xx, top + h + 15, text=f"{x_val:.0f}", anchor="n")

        # marker at t=10s (vertical dashed)
        if self.xmin <= T_MARK <= self.xmax:
            mx, _ = self._data_to_px(T_MARK, self.ymin)
            self.create_line(mx, top, mx, top + h, fill="white", dash=(6, 6), width=2)

        # Threshold lines
        self._hline(RATED_ATM, "red", f"Rated {RATED_PSI:.0f} psi")
        self._hline(MAWP_ATM, "black", f"MAWP {MAWP_PSI:.0f} psi")

        # Hydrostatic & collapse/fracture band (subtle)
        self._hline(self._ph, "#444", "Hydrostatic", dash=(2, 6))
        self._hline(self._pcoll, "#b36b00", "Collapse", dash=(2, 6))
        self._hline(self._pfrac, "#b36b00", "Fracture", dash=(2, 6))

        # curve: colored segments above rated
        for i in range(1, len(self._xs)):
            x0, y0 = self._xs[i-1], self._ys[i-1]
            x1, y1 = self._xs[i], self._ys[i]

            px0, py0 = self._data_to_px(x0, y0)
            px1, py1 = self._data_to_px(x1, y1)

            color = "red" if (y0 >= RATED_ATM or y1 >= RATED_ATM) else "#1f77b4"
            self.create_line(px0, py0, px1, py1, fill=color, width=2)

        # info text
        self.create_text(
            left + w - 5, top + 10,
            text=f"wheel=zoom, drag=pan | max={max(self._ys):.1f} atm",
            anchor="ne"
        )

        # warning triangle (blinking)
        if self.warning_mode and self.warning_visible:
            x = left + w - 65
            y = top + 45
            self.create_polygon(
                x, y,
                x + 34, y,
                x + 17, y - 30,
                fill="yellow", outline="black", width=2
            )
            self.create_text(x + 17, y - 13, text="!", fill="black", font=("Segoe UI", 14, "bold"))


# -----------------------------
# GUI
# -----------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MPD BHP Interactive Panel (no external libs)")
        self.geometry("1120x620")

        # jobs
        self._live_job = None
        self._live_active = False
        self._warn_job = None
        self._warn_visible = False

        # left controls
        ctrl = ttk.Frame(self, padding=10)
        ctrl.pack(side="left", fill="y")

        # plot
        self.plot = PlotCanvas(self, width=820, height=560)
        self.plot.pack(side="right", padx=10, pady=10)

        # Variables
        self.z_before = tk.DoubleVar(value=0.3)
        self.z_after = tk.DoubleVar(value=0.7)
        self.qp_before = tk.DoubleVar(value=0.03)
        self.qp_after = tk.DoubleVar(value=0.03)
        self.t_choke = tk.DoubleVar(value=2.0)
        self.t_pump = tk.DoubleVar(value=2.0)

        # Grouped UI
        choke_frame = ttk.LabelFrame(ctrl, text="Choke", padding=8)
        choke_frame.pack(fill="x", pady=6)

        pump_frame = ttk.LabelFrame(ctrl, text="Pump", padding=8)
        pump_frame.pack(fill="x", pady=6)

        sys_frame = ttk.LabelFrame(ctrl, text="Status / Export", padding=8)
        sys_frame.pack(fill="x", pady=6)

        # Sliders
        self._slider(choke_frame, "z_before (0..1)", self.z_before, 0.0, 1.0, 0.01)
        self._slider(choke_frame, "z_after (0..1)", self.z_after, 0.0, 1.0, 0.01)
        self._slider(choke_frame, "t_switch1 (choke ramp), s", self.t_choke, 0.0, 30.0, 0.5)

        self._slider(pump_frame, "Qp_before (m³/s)", self.qp_before, 0.0, 0.08, 0.001)
        self._slider(pump_frame, "Qp_after (m³/s)", self.qp_after, 0.0, 0.08, 0.001)
        self._slider(pump_frame, "t_switch2 (pump ramp), s", self.t_pump, 0.0, 30.0, 0.5)

        # Status labels
        self.bhp_label = ttk.Label(sys_frame, text="Choke pressure = -- atm", font=("Segoe UI", 12, "bold"))
        self.bhp_label.pack(anchor="w", pady=(0, 6))

        self.state_label = ttk.Label(sys_frame, text="State: OK", font=("Segoe UI", 10))
        self.state_label.pack(anchor="w", pady=(0, 8))

        ttk.Label(sys_frame, text=f"Rated: {RATED_PSI:.0f} psi | MAWP: {MAWP_PSI:.0f} psi\nHydrostatic-based limits: ±30%").pack(anchor="w")

        ttk.Button(sys_frame, text="Run / Update", command=self.update_plot).pack(fill="x", pady=(10, 6))
        ttk.Button(sys_frame, text="Export CSV", command=self.export_csv).pack(fill="x", pady=4)

        # keep last data for export
        self._last_xs = []
        self._last_ys = []

        self.update_plot()

    def _slider(self, parent, label, var, vmin, vmax, step):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=4)
        ttk.Label(frame, text=label).pack(anchor="w")

        scale = tk.Scale(
            frame, variable=var, from_=vmin, to=vmax,
            resolution=step, orient="horizontal", length=260
        )
        scale.pack(fill="x")

        # 30 FPS while interacting
        scale.bind("<ButtonPress-1>", self._start_live_update)
        scale.bind("<ButtonRelease-1>", self._stop_live_update)

    # ---------------- live update + warning blink ----------------
    def _start_live_update(self, event=None):
        self._live_active = True
        self._live_loop()

    def _stop_live_update(self, event=None):
        self._live_active = False
        if self._live_job is not None:
            self.after_cancel(self._live_job)
            self._live_job = None
        self.update_plot()

    def _live_loop(self):
        if not self._live_active:
            return
        self.update_plot()
        self._live_job = self.after(33, self._live_loop)

    def _start_warning_blink(self):
        if self._warn_job is not None:
            return
        self._warn_visible = True
        self._warn_loop()

    def _stop_warning_blink(self):
        if self._warn_job is not None:
            self.after_cancel(self._warn_job)
            self._warn_job = None
        self._warn_visible = False
        self.plot.set_warning(False, False)

    def _warn_loop(self):
        self._warn_visible = not self._warn_visible
        self.plot.set_warning(True, self._warn_visible)
        self._warn_job = self.after(300, self._warn_loop)

    # ---------------- core update ----------------
    def update_plot(self):
        xs, ys, burst, burst_time, max_p_atm, diag = simulate(
            self.z_before.get(), self.z_after.get(),
            self.qp_before.get(), self.qp_after.get(),
            self.t_choke.get(), self.t_pump.get()
        )

        self._last_xs = xs
        self._last_ys = ys

        # set thresholds for drawing
        self.plot.set_thresholds(diag["Ph_atm"], diag["Pcoll_atm"], diag["Pfrac_atm"])
        self.plot.set_data(xs, ys)

        current = ys[-1] if ys else 0.0
        self.bhp_label.config(text=f"Choke pressure = {current:.2f} atm")

        # determine state
        state = "OK"
        if burst:
            state = f"CHOKE BURST at MAWP ({MAWP_PSI:.0f} psi) → depressurization"
        else:
            if current >= diag["Pfrac_atm"]:
                state = "FRACTURE: losses to formation (p > 1.3*Phydro)"
            elif current <= diag["Pcoll_atm"]:
                state = "COLLAPSE/UNDERBALANCE: influx tendency (p < 0.7*Phydro)"
            elif current >= RATED_ATM:
                state = "WARNING: above Rated pressure"

        self.state_label.config(text=f"State: {state}")

        # blink triangle when above Rated but not burst
        if (current >= RATED_ATM) and (not burst):
            self._start_warning_blink()
        else:
            self._stop_warning_blink()

    def export_csv(self):
        if not self._last_xs or not self._last_ys:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"bhp_export_{ts}.csv"
        with open(filename, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "choke_pressure_atm"])
            for x, y in zip(self._last_xs, self._last_ys):
                w.writerow([f"{x:.4f}", f"{y:.6f}"])


if __name__ == "__main__":
    App().mainloop()
