#!/usr/bin/env python3
"""Re-run of the single-room offline line-following test (report Section 7.2.2/7.2.3), traceable.

Uses tools/offline_route_sim.py (synthetic wrist camera + planar-base model) with the TESTED
line_follower.LineFollower.on_image, unchanged, on the single-room route of hospital.sdf.

    python3 tools/offline_singleroom_test.py      # writes results/offline_singleroom/
Cases: nominal start, start offset 4 cm sideways and 9 deg in heading, return trip from the
patient stop; then the nominal case at 10 / 5 / 4 / 2.5 Hz camera rate.
Off-path distance = distance of joint1 (the robot's reference point) from the tape centreline.
"""
import csv, math, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import offline_route_sim as S                       # noqa: E402
OUT = os.path.join(ROOT, 'results', 'offline_singleroom')

def centreline():
    pts = [(x, 0.0) for x in np.linspace(-0.22, 1.2, 300)]
    pts += [(1.2 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)) for a in np.linspace(-math.pi / 2, 0, 200)]
    pts += [(1.7, y) for y in np.linspace(0.5, 1.75, 300)]
    return np.array(pts)
CL = centreline()
def offpath(x, y): return float(np.min(np.hypot(CL[:, 0] - x, CL[:, 1] - y)))

def run(start, rate_hz=4.0, timeout=120.0):
    S.FRAME_DT = 1.0 / rate_hz
    sim = S.Sim(S.old_floor(), start, 0.0, S.CAM_AHEAD)
    f = types.SimpleNamespace(a=S.follower_args(), result=None, prev_t=None, prev_err=0.0, lost_since=None,
                              red_frames=0, frames=0, t_start=None, last_debug=1e18)
    f.stamp = lambda m: m.t
    f.analyse = lambda bgr: S.lf.LineFollower.analyse(f, bgr)
    f.steer = lambda ang, t, speed=None: S.lf.LineFollower.steer(f, ang, t, speed)
    f.send = lambda vx=0.0, wz=0.0: sim.base.send(vx, 0.0, wz)
    f.get_logger = lambda: types.SimpleNamespace(info=lambda m: None, warn=lambda m: None, error=lambda m: None)
    trace = []
    while f.result is None and sim.t < timeout:
        sim.advance_to_frame()
        trace.append((sim.t, sim.base.x, sim.base.y, offpath(sim.base.x, sim.base.y)))
        rgb = S.cv2.cvtColor(sim.frame(), S.cv2.COLOR_BGR2RGB)
        msg = types.SimpleNamespace(data=rgb.tobytes(), encoding='rgb8', height=S.L.IMG_H, width=S.L.IMG_W,
                                    step=S.L.IMG_W * 3, t=sim.t)
        S.lf.LineFollower.on_image(f, msg)
    for _ in range(3): sim.base.step()
    return f.result, (sim.base.x, sim.base.y, math.degrees(sim.base.yaw)), sim.t, trace

def main():
    os.makedirs(OUT, exist_ok=True)
    # offset start: 4 cm to the left (+y) and 9 deg to the left, at the start pose
    cases = [('Nominal start', (0.0, 0.0, 0.0)), ('Start offset 4 cm, 9 deg', (0.0, 0.04, math.radians(9))),
             ('Return trip', (1.6993, 1.4729, math.radians(-90.31)))]
    rows, traces = [], {}
    for name, st in cases:
        res, fin, t, tr = run(st)
        # max off-path after the first 1 s (the offset start begins off the path)
        dev = max(d for (tt, x, y, d) in tr)
        rows.append([name, res, '%.1f' % t, '%.1f' % (100 * dev), '%.4f' % fin[0], '%.4f' % fin[1], '%.2f' % fin[2]])
        traces[name] = tr; print(rows[-1], flush=True)
    with open(os.path.join(OUT, 'cases.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['case', 'result', 'time_to_stop_s', 'max_offpath_cm', 'stop_x', 'stop_y', 'stop_yaw_deg']); w.writerows(rows)
    for name, tr in traces.items():
        with open(os.path.join(OUT, 'trace_%s.csv' % name.split()[0].lower()), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['t_s', 'x', 'y', 'offpath_m']); w.writerows(tr)
    rrows = []
    for hz in (10.0, 5.0, 4.0, 2.5):
        res, fin, t, tr = run((0.0, 0.0, 0.0), rate_hz=hz)
        rrows.append(['%.1f' % hz, res, '%.1f' % t, '%.1f' % (100 * max(d for *_, d in tr)), '%.4f' % fin[1]])
        print(rrows[-1], flush=True)
    with open(os.path.join(OUT, 'frame_rate.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['camera_hz', 'result', 'time_to_stop_s', 'max_offpath_cm', 'stop_y']); w.writerows(rrows)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot(CL[:, 0], CL[:, 1], color='#1f77b4', lw=6, alpha=0.25, label='Blue tape (centreline)')
    for (name, tr), c in zip(traces.items(), ['#0E3B43', '#E07A2E', '#138A8A']):
        a = np.array(tr); ax[0].plot(a[:, 1], a[:, 2], color=c, lw=1.4, label=name)
        ax[1].plot(a[:, 0], 100 * a[:, 3], color=c, lw=1.4, label=name)
    ax[0].set_aspect('equal'); ax[0].set_xlabel('x (m)'); ax[0].set_ylabel('y (m)'); ax[0].set_title('Robot path'); ax[0].legend(fontsize=7, loc='upper left')
    ax[1].set_xlabel('Simulated time (s)'); ax[1].set_ylabel('Distance from tape centre (cm)'); ax[1].set_title('Distance from the path'); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_7_1_offline_paths.png'), dpi=200)
    fig, ax = plt.subplots(figsize=(6, 3.4)); hz = [float(r[0]) for r in rrows]
    ax.plot(hz, [float(r[3]) for r in rrows], 'o-', color='#0E3B43', label='Max distance from path (cm)')
    ax.plot(hz, [100 * (float(r[4]) - float(rrows[0][4])) for r in rrows], 's-', color='#E07A2E', label='Extra stopping distance vs 10 Hz (cm)')
    ax.set_xlabel('Camera frame rate (Hz)'); ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_7_2_frame_rate.png'), dpi=200)

if __name__ == '__main__':
    main()
