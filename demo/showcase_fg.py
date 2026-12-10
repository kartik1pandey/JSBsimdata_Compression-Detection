"""FlightGear showcase of one test flight (2026-11-30): camera moves + screen recording + synced graphs + figures.

    py showcase_fg.py PC1833                 (FlightGear started automatically if it is not running)
    py showcase_fg.py PC1833 --speed 3 --no-record
Output in demo/showcase/<flight>/:
    fg_raw.mp4          FlightGear 3-D view, recorded by FlightGear's own video encoder (video-start / video-stop)
    showcase.mp4        FlightGear | live score + CUSUM graphs, synced, with title and result panels
    report.png          after-run figures: altitude, attitude, top-down track coloured by CUSUM, CUSUM vs h
    results.json        fault, change point, alarm, delay, visible changes (all from the logged flight + saved scores)
    events.json         wall-clock log: recording start, replay start, camera switches
Camera plan (flight time): side view in normal flight, chase view, side view from just before the fault (climb/dive
visible), cockpit view at the alarm (horizon), fly-by, then side/chase alternating."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import fg_replay as R

D = Path(__file__).resolve().parent
FF = imageio_ffmpeg.get_ffmpeg_exe()
HZ = R.HZ

TOPMOST_PS = r'''Add-Type @'
using System; using System.Runtime.InteropServices;
public struct RECT { public int L, T, R, B; }
public class W { [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr a, int x, int y, int cx, int cy, uint f);
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr h, ref POINT p);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware(); }
public struct POINT { public int X, Y; }
'@
[W]::SetProcessDPIAware() | Out-Null
$p = Get-Process fgfs | Select-Object -First 1
[W]::ShowWindow($p.MainWindowHandle, 9) | Out-Null; Start-Sleep -Milliseconds 500
[W]::SetWindowPos($p.MainWindowHandle, [IntPtr](-1), 0, 0, 1616, 940, 0x0040) | Out-Null
Start-Sleep -Milliseconds 500
$r = New-Object RECT; [W]::GetClientRect($p.MainWindowHandle, [ref]$r) | Out-Null
$o = New-Object POINT; [W]::ClientToScreen($p.MainWindowHandle, [ref]$o) | Out-Null
Write-Output "$($o.X) $($o.Y) $($r.R) $($r.B)"'''


def fg_running():
    return 'fgfs.exe' in subprocess.run(['tasklist'], capture_output=True, text=True).stdout


def camera_plan(F):
    nu, stop, end = F['nu'], F['stop'], (F['n'] - 1) / HZ
    side = dict(view=1, hdg=90, pitch=-4)
    if nu is None:
        cuts = [(0, side), (40, dict(view=2)), (90, dict(view=0)), (130, dict(view=6)), (190, side), (250, dict(view=2))]
    else:
        tn, ts = nu / HZ, (stop / HZ if stop > 0 else None)
        cuts = [(0, side), (max(5, tn - 20), dict(view=2)), (max(8, tn - 4), side)]
        if ts is not None:
            cuts += [(ts, dict(view=0)), (ts + 15, dict(view=6)), (ts + 35, dict(view=1, hdg=135, pitch=-8)),
                     (ts + 75, side), (ts + 135, dict(view=2))]
        cuts += [(t, side if k % 2 == 0 else dict(view=2)) for k, t in enumerate(range(int(cuts[-1][0]) + 40, int(end) - 10, 40))]
    return sorted((c for c in cuts if c[0] < end - 5), key=lambda c: c[0])


def report(F, out):
    t = np.arange(F['n']) / HZ
    nu, stop, h = F['nu'], F['stop'], F['h']
    fig, ax = plt.subplots(2, 2, figsize=(15, 8.5))
    marks = lambda a: ([a.axvline(nu / HZ, color='#f59e0b', lw=2, label='fault starts')] if nu is not None else []) + \
                      ([a.axvline(stop / HZ, color='#dc2626', lw=2, label='alarm')] if stop > 0 else [])
    ax[0, 0].plot(t, F['alt'], color='#1d4ed8')
    ax[0, 0].set_title('Altitude (ft)')
    marks(ax[0, 0])
    ax[0, 0].legend(loc='best', fontsize=9)
    ax[0, 1].plot(t, F['theta'], color='#7c3aed', label='pitch')
    ax[0, 1].plot(t, F['phi'], color='#0d9488', label='roll')
    ax[0, 1].set_title('Attitude (deg)')
    marks(ax[0, 1])
    ax[0, 1].legend(loc='best', fontsize=9)
    e = (F['lon'] - F['lon'][0]) * 111.32 * np.cos(np.radians(F['lat'][0]))
    nn = (F['lat'] - F['lat'][0]) * 110.57
    sc = ax[1, 0].scatter(e, nn, c=np.clip(F['W'] / h, 0, 2), cmap='RdYlGn_r', s=4, vmin=0, vmax=2)
    for k, c, lab in ((nu, '#f59e0b', 'fault'), (stop, '#dc2626', 'alarm')):
        if k is not None and k > 0:
            ax[1, 0].plot(e[k], nn[k], 'o', color=c, ms=11, mec='k', label=lab)
    ax[1, 0].plot(e[0], nn[0], 'k^', ms=9, label='start')
    ax[1, 0].set_aspect('equal', 'datalim')
    ax[1, 0].set_xlabel('east (km)')
    ax[1, 0].set_ylabel('north (km)')
    ax[1, 0].set_title('Track seen from above, coloured by CUSUM / h')
    ax[1, 0].legend(fontsize=9)
    plt.colorbar(sc, ax=ax[1, 0], label='W / h  (1 = alarm)')
    ax[1, 1].plot(t, F['W'], color='#059669', lw=2)
    ax[1, 1].axhline(h, color='#dc2626', ls='--', label=f'threshold h = {h:.0f}')
    ax[1, 1].set_ylim(0, 3 * h)
    ax[1, 1].set_title('CUSUM of the score (d = 8 code)')
    marks(ax[1, 1])
    ax[1, 1].legend(fontsize=9)
    for a in ax.flat:
        a.grid(alpha=.3)
        if a is not ax[1, 0]:
            a.set_xlabel('flight time (s)')
    title = f"{F['fid']}: {F['what']}"
    if nu is not None and stop > 0:
        title += f'  |  fault at {nu / HZ:.1f} s, alarm at {stop / HZ:.1f} s, delay {(stop - nu) / HZ:.1f} s'
    elif nu is None:
        title += '  |  ' + ('no alarm' if stop < 0 else f'false alarm at {stop / HZ:.1f} s')
    fig.suptitle(title, fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / 'report.png', dpi=110)
    plt.close(fig)
    pre = slice(0, nu) if nu else slice(0, F['n'])
    post = slice(nu, None) if nu else slice(0, 0)
    res = dict(flight=F['fid'], what=F['what'], severity=float(F['meta'].get('severity', np.nan)) if nu is not None else None,
               change_point_s=None if nu is None else nu / HZ, alarm_s=None if stop < 0 else stop / HZ,
               delay_s=None if (nu is None or stop < 0) else (stop - nu) / HZ, threshold_h=h,
               cusum_at_end=float(F['W'][-1]))
    if nu is not None:
        for k in ('alt', 'theta', 'phi', 'kts'):
            res[f'{k}_pre_range'] = float(np.ptp(F[k][pre]))
            res[f'{k}_post_max_dev_from_pre_mean'] = float(np.abs(F[k][post] - F[k][pre].mean()).max())
    (out / 'results.json').write_text(json.dumps(res, indent=1))
    return res


VIEW_NAME = {0: 'cockpit', 1: 'side', 2: 'chase', 6: 'fly-by'}
FG_BOX = (16, 118, 1248, 702)                            # x, y, w, h of the FlightGear picture on the 1920x1080 canvas
AN_BOX = (1280, 118, 624, 351)                           # live graphs (make_demo_anim, 16:9)


def banner(F, res, out, speed, plan=None):
    W_, H_ = 1920, 1080
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor='white')
    tx = lambda x, y, s, **k: fig.text(x / W_, 1 - y / H_, s, va='top', **k)
    tx(16, 14, f"FlightGear replay of test flight {F['fid']}: {F['what'].replace('_', ' ')}", fontsize=26, fontweight='bold')
    tx(16, 62, f"Aircraft driven by the logged JSBSim state at {speed:g}x speed.  Detector: 297 channels compressed to d = 8, "
       f"q0/q1 score, CUSUM, threshold h = {F['h']:.0f} (5 % false-alarm budget).", fontsize=14, color='0.3')
    tx(16, 88, 'The detector only sees the compressed telemetry; it is not told when the fault starts.', fontsize=13, color='0.45')
    x0 = AN_BOX[0]
    y = AN_BOX[1] + AN_BOX[3] + 26
    tx(x0, y, 'Result of this run', fontsize=18, fontweight='bold')
    rows = []
    if res.get('change_point_s') is not None:
        rows.append((f"Fault starts:   {res['change_point_s']:.1f} s", '#b45309'))
        if res['alarm_s'] is not None:
            rows.append((f"ALARM:          {res['alarm_s']:.1f} s", '#b91c1c'))
            rows.append((f"Detection delay: {res['delay_s']:.1f} s", '#b91c1c'))
        else:
            rows.append(('Missed (no alarm)', '#b91c1c'))
        rows.append((f"Pitch change:  up to {res['theta_post_max_dev_from_pre_mean']:.1f} deg", '#111827'))
        rows.append((f"Height change: up to {res['alt_post_max_dev_from_pre_mean']:.0f} ft", '#111827'))
        rows.append((f"Before the fault: pitch within {res['theta_pre_range']:.1f} deg, height within {res['alt_pre_range']:.0f} ft",
                     '0.4'))
    else:
        rows.append(('Normal flight: ' + ('no alarm' if res['alarm_s'] is None else f"false alarm at {res['alarm_s']:.1f} s"),
                     '#111827'))
    for k, (s, c) in enumerate(rows):
        tx(x0, y + 40 + 38 * k, s, fontsize=16 if k < 5 else 12, color=c, family='monospace' if k < 3 else None,
           fontweight='bold' if k in (1, 2) else 'normal')
    yb = FG_BOX[1] + FG_BOX[3] + 18
    if plan:
        cams = '  ->  '.join(f"{VIEW_NAME.get(c['view'], c['view'])} ({t_:.0f} s)" for t_, c in plan)
        tx(16, yb, 'Camera (flight time):  ' + cams, fontsize=12, color='0.3', wrap=True)
    if F.get('alt_offset'):
        tx(16, yb + 30, f"Drawn {abs(F['alt_offset']):,.0f} ft lower than flown, over SW Iceland, so climbs and dives show "
           "against the ground; the trajectory shape is unchanged. Aircraft model: Cessna (no airliner installed).",
           fontsize=12, color='0.45')
    tx(16, yb + 58, 'Right panel, top to bottom: logged telemetry (3 channels), score s_t = log q1 - log q0, CUSUM W_t with '
       'threshold h.', fontsize=12, color='0.45')
    fig.savefig(out / 'banner.png', dpi=100)
    plt.close(fig)


def compose(F, out, ev, speed):
    anim = D / f"replay_{F['fid']}.mp4"
    log = D / f"anim_{F['fid']}.log"
    for _ in range(180):                                 # animation may still be rendering in another process
        if not log.exists() or 'ok ' in log.read_text(errors='ignore'):
            break
        time.sleep(5)
    if not anim.exists():
        subprocess.run([sys.executable, str(D / 'make_demo_anim.py'), F['fid']], check=True)
    flight_len = (F['n'] - 1) / HZ
    factor = (flight_len / speed) / 15.0                 # make_demo_anim: whole flight in 15 s
    off = max(0.0, ev['replay_start_wall'] - ev['rec_start_wall'])
    fx, fy, fw, fh = FG_BOX
    ax_, ay, aw, ah = AN_BOX
    fc = (f"[1:v]scale={fw}:{fh}[fg];"
          f"[2:v]trim=0:15,setpts=(PTS-STARTPTS)*{factor:.5f},tpad=start_duration={off:.2f}:start_mode=clone,"
          f"scale={aw}:{ah}[an];"
          f"[0:v][fg]overlay={fx}:{fy}[b1];[b1][an]overlay={ax_}:{ay}:shortest=0[v]")
    subprocess.run([FF, '-y', '-loop', '1', '-i', str(out / 'banner.png'), '-i', str(out / 'fg_raw.mp4'), '-i', str(anim),
                    '-filter_complex', fc, '-map', '[v]', '-t', f'{ev["rec_stop_wall"] - ev["rec_start_wall"]:.2f}',
                    '-r', '30', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(out / 'showcase.mp4')],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('flight')
    ap.add_argument('--speed', type=float, default=2.0)
    ap.add_argument('--no-record', action='store_true')
    ap.add_argument('--aircraft', default='c172p')
    ap.add_argument('--origin', type=float, nargs=2, default=[63.62, -22.9])
    ap.add_argument('--alt-offset', type=float, default=-26000.0)
    ap.add_argument('--compose-only', action='store_true', help='rebuild showcase.mp4 + figures from a saved run')
    a = ap.parse_args()
    out = D / 'showcase' / a.flight
    out.mkdir(parents=True, exist_ok=True)
    if a.compose_only:
        F = R.load_flight(a.flight, a.origin, a.alt_offset)
        ev = json.loads((out / 'events.json').read_text())
        res = report(F, out)
        banner(F, res, out, a.speed, ev.get('plan'))
        compose(F, out, ev, a.speed)
        print('ok', out, flush=True)
        return
    F = R.load_flight(a.flight, a.origin, a.alt_offset)
    if not fg_running():
        R.launch(F, a.aircraft)
        print('starting FlightGear ...', flush=True)
    p = R.Props()
    p.wait_ready()
    p.set('/sim/freeze/clock', 'false')
    plan = camera_plan(F)
    ev = {'plan': plan, 'cuts': []}
    rec = None
    if not a.no_record:                                  # FlightGear's own encoder: records the 3-D view, not the screen
        rec = set(D.glob('fgvideo-*.mp4'))
        p.set('/sim/video/codec', 'libx265')            # libx264 failed to reopen in FlightGear 2024.1
        p.run('video-start')
    ev['rec_start_wall'] = time.time()
    state = {'k': 0}

    def on_tick(tt, F_):
        while state['k'] < len(plan) and tt >= plan[state['k']][0]:
            c = plan[state['k']][1]
            p.set('/sim/current-view/view-number', c['view'])
            time.sleep(0.05)
            p.set('/sim/current-view/heading-offset-deg', c.get('hdg', 0))
            p.set('/sim/current-view/pitch-offset-deg', c.get('pitch', 0))
            ev['cuts'].append([round(tt, 2), c])
            print(f'camera at flight time {tt:6.1f} s -> view {c["view"]}', flush=True)
            state['k'] += 1

    print('replay started', flush=True)
    R.replay(p, F, a.speed, on_tick=on_tick, log=ev)
    time.sleep(2)
    ev['rec_stop_wall'] = time.time()
    if rec is not None:
        p.run('video-stop')
        time.sleep(3)
        new_files = sorted((f for f in set(D.glob('fgvideo-*.mp4')) - rec if f.stat().st_size > 0),
                           key=lambda f: f.stat().st_size)
        if not new_files:
            raise SystemExit('FlightGear wrote no video file')
        (out / 'events.json').write_text(json.dumps(ev, indent=1))
        shutil.copyfile(new_files[-1], out / 'fg_raw.mp4')   # FlightGear keeps its file open, so copy
    (out / 'events.json').write_text(json.dumps(ev, indent=1))
    res = report(F, out)
    banner(F, res, out, a.speed, plan)
    if rec is not None:
        compose(F, out, ev, a.speed)
    print('ok', out, json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
