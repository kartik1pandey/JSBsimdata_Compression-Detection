"""Replay one real test flight in FlightGear, with the detector's live status on screen (2026-11-30).
The aircraft is driven from the logged JSBSim state (position, attitude) of the flight; FlightGear only draws it
(--fdm=null). Every 3 s the on-screen message shows the CUSUM value of the best model; a yellow message marks the
fault onset (the detector is not told), and a red ALARM message repeats after the alarm. Scores and threshold are the
saved ones (weights/ckpt_ftj0bm, results/calibration), exactly as in make_demo_anim.py.

    py fg_replay.py PC1833                       starts FlightGear itself, then replays (2x speed)
    py fg_replay.py PC1833 --speed 4 --no-launch     FlightGear already running with --telnet=5401 --fdm=null
    options: --aircraft c172p (default; install 747-8i from the FlightGear launcher and pass --aircraft 747-8i)
             --view 0..8 (0 cockpit, 1 helicopter, 2 chase, 6 fly-by; default 1)
             --origin LAT LON (default 63.55 -21.95, SW Iceland: scenery tile already downloaded)
             --terrasync (allow scenery download; off by default so start-up is fast)
             --alt-offset FT (e.g. -27000: fly low over the scenery so climbs/dives are visible; shape unchanged)
showcase_fg.py builds on this module (camera moves, screen recording, figures)."""
import argparse
import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r'C:\Users\karti\IISc_data\qcd_pure')
FGFS = r'C:\Program Files\FlightGear 2024.1\bin\fgfs.exe'
TAG = 'cae_etf_qtf_k8_lam0.8_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2_ft_b1_m0.5_e10_last'
T0, HZ, PORT = 40, 4, 5401


class Props:
    """FlightGear property server (telnet) client."""

    def __init__(self, port=PORT, tries=240):
        for _ in range(tries):
            try:
                self.s = socket.create_connection(('127.0.0.1', port), timeout=5)
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit('FlightGear telnet port not reachable')
        self.s.sendall(b'data\r\n')
        self.s.settimeout(30)
        self.f = self.s.makefile('r')
        self.draining = False

    def get(self, path):
        self.s.sendall(f'get {path}\r\n'.encode())
        try:
            return self.f.readline().strip()
        except OSError:
            return ''

    def wait_ready(self):
        print('waiting for FlightGear to finish loading scenery ...', flush=True)
        while self.get('/sim/sceneryloaded') not in ('true', '1'):
            time.sleep(2)
        time.sleep(3)
        self.draining = True
        threading.Thread(target=self._drain, daemon=True).start()   # discard replies so the socket never fills up

    def _drain(self):
        try:
            while self.s.recv(65536):
                pass
        except OSError:
            pass

    def set(self, path, val):
        self.s.sendall(f'set {path} {val}\r\n'.encode())

    def run(self, command):
        self.s.sendall(f'run {command}\r\n'.encode())

    def msg(self, colour, text):
        self.s.sendall(f'set /sim/screen/{colour} {text}\r\n'.encode())


def load_flight(fid, origin=(63.55, -21.95), alt_offset=0.0):
    """Logged state, per-step score s, CUSUM W, alarm step, change point and threshold for one test flight."""
    role = i = meta = None
    for r in ('test_change', 'test_normal'):
        m = dict(np.load(DATA / f'{r}_meta.npz', allow_pickle=True))
        ids = list(m['flight_id'].astype(str))
        if fid in ids:
            role, i = r, ids.index(fid)
            meta = {k: v[i] for k, v in m.items()}
    if role is None:
        raise SystemExit('flight not in test_change / test_normal')
    z = np.load(DATA / 'cache' / f'{fid}.npz', allow_pickle=True)
    cols = list(z['cols'].astype(str))
    x = z['x'][0]
    col = lambda c: x[:, cols.index(c)].astype(float)
    F = dict(lat=col('position/lat-geod-deg'), lon=col('position/long-gc-deg'), alt=col('position/h-sl-ft'),
             phi=col('attitude/phi-deg'), theta=col('attitude/theta-deg'), psi=col('attitude/psi-deg'),
             kts=col('velocities/vc-kts'), hdot=col('velocities/h-dot-fps'), x=x, cols=cols)
    F['lon'] = origin[1] + (F['lon'] - F['lon'][0]) * np.cos(np.radians(F['lat'][0])) / np.cos(np.radians(origin[0]))
    F['lat'] = origin[0] + (F['lat'] - F['lat'][0])
    F['alt_vis'] = F['alt'] + alt_offset                # altitude drawn in FlightGear (shape unchanged)
    F['alt_offset'] = alt_offset
    s = np.load(ROOT / 'weights' / 'ckpt_ftj0bm' / f'{TAG}_llr.npz')[role][i]
    h = json.loads((ROOT / 'results' / 'calibration' / 'calib_ckpt_ftj0bm.json').read_text())[f'ckpt_ftj0bm/{TAG}']['0.05']['h']['h']
    n = len(x)
    W = np.zeros(n)                                     # W[j] = CUSUM after observing sample j
    w, stop = 0.0, -1
    for t in range(T0 + 1, len(s)):                     # s[t] scores sample t + 1
        w = max(0.0, w + s[t])
        W[min(t + 1, n - 1)] = w
        if stop < 0 and w >= h:
            stop = t + 1
    nu = int(meta['change_point']) if role == 'test_change' else None
    what = 'NORMAL flight' if nu is None else f"{meta['anomaly_type']} on {meta['variable']}"
    F.update(fid=fid, role=role, meta=meta, s=s, W=W, h=h, stop=stop, nu=nu, what=what, n=n)
    return F


def launch(F, aircraft='c172p', view=1, terrasync=False):
    return subprocess.Popen([FGFS, f'--aircraft={aircraft}', '--fdm=null', f'--telnet={PORT}',
                             f"--lat={F['lat'][0]}", f"--lon={F['lon'][0]}", f"--altitude={F['alt_vis'][0]}",
                             f"--heading={F['psi'][0]}", '--in-air', '--timeofday=noon', '--disable-ai-traffic',
                             '--disable-real-weather-fetch', '--geometry=1280x720',
                             '--enable-terrasync' if terrasync else '--disable-terrasync', '--disable-clouds3d',
                             f'--prop:/sim/current-view/view-number={view}'])


def replay(p, F, speed=2.0, fps=20, on_tick=None, log=None):
    """Drive the aircraft along the logged flight. on_tick(flight_time_s, F) is called every frame (camera moves).
    Returns wall-clock time at which flight time 0 was shown."""
    n, nu, stop, h, W = F['n'], F['nu'], F['stop'], F['h'], F['W']
    p.msg('white', f"Replay {F['fid']}: {F['what']}. Detector: d = 8 compression, threshold h = {h:.0f}")
    time.sleep(4)
    start = time.time()
    if log is not None:
        log['replay_start_wall'] = start
    last_sec, shown_fault, shown_alarm, alarm_txt = -1, False, False, ''
    while True:
        tt = (time.time() - start) * speed
        if tt >= (n - 1) / HZ:
            break
        k = tt * HZ
        j = int(k)
        f = k - j
        j1 = min(j + 1, n - 1)
        lerp = lambda v: v[j] + f * (v[j1] - v[j])
        dpsi = (F['psi'][j1] - F['psi'][j] + 180) % 360 - 180
        p.set('/position/latitude-deg', f"{lerp(F['lat']):.8f}")
        p.set('/position/longitude-deg', f"{lerp(F['lon']):.8f}")
        p.set('/position/altitude-ft', f"{lerp(F['alt_vis']):.2f}")
        p.set('/orientation/roll-deg', f"{lerp(F['phi']):.3f}")
        p.set('/orientation/pitch-deg', f"{lerp(F['theta']):.3f}")
        p.set('/orientation/heading-deg', f"{(F['psi'][j] + f * dpsi) % 360:.3f}")
        p.set('/velocities/airspeed-kt', f"{lerp(F['kts']):.1f}")
        if on_tick:
            on_tick(tt, F)
        if nu is not None and j >= nu and not shown_fault:
            p.msg('yellow', f"FAULT STARTS at {nu / HZ:.1f} s ({F['what']}) - the detector is not told")
            print(f'fault at flight time {nu / HZ:.1f} s', flush=True)
            shown_fault = True
        if stop > 0 and j >= stop and not shown_alarm:
            d = '' if nu is None else f' - delay {(stop - nu) / HZ:.1f} s after the fault'
            alarm_txt = f'ALARM at {stop / HZ:.1f} s{d}'
            p.msg('red', alarm_txt)
            print(alarm_txt, flush=True)
            shown_alarm = True
        elif int(tt) != last_sec and int(tt) % 3 == 0:
            if shown_alarm:
                p.msg('red', f'{alarm_txt}   (t = {tt:.0f} s, CUSUM {W[j]:.0f} / {h:.0f})')
            else:
                p.msg('white', f't = {tt:.0f} s   CUSUM {W[j]:.0f} / {h:.0f}' + ('   fault active' if shown_fault else ''))
        last_sec = int(tt)
        time.sleep(1 / fps)
    p.msg('green', 'Replay finished')
    print('done; alarm sample', stop, 'change point', nu, flush=True)
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('flight')
    ap.add_argument('--speed', type=float, default=2.0)
    ap.add_argument('--aircraft', default='c172p')
    ap.add_argument('--view', type=int, default=1)
    ap.add_argument('--no-launch', action='store_true')
    ap.add_argument('--terrasync', action='store_true')
    ap.add_argument('--origin', type=float, nargs=2, default=[63.55, -21.95])
    ap.add_argument('--alt-offset', type=float, default=0.0, help='draw the aircraft this many ft higher/lower')
    a = ap.parse_args()
    F = load_flight(a.flight, a.origin, a.alt_offset)
    if not a.no_launch:
        launch(F, a.aircraft, a.view, a.terrasync)
        print('waiting for FlightGear (first start can take a few minutes) ...', flush=True)
    p = Props()
    p.wait_ready()
    p.set('/sim/current-view/view-number', a.view)
    print('replay started', flush=True)
    replay(p, F, a.speed)


if __name__ == '__main__':
    main()
