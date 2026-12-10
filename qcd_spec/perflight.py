"""per-flight evidence on test abnormal flights for k=8 runs (seeds 0-2) of the 3 sweep models + raw."""
import glob, json, re, numpy as np, os
H = os.path.expanduser('~/qcd')
pat = {'mog': r'cae_etf_qtf_k8_lam([\d.]+)_s([012])_hmog4r8_olin_llr', 'tcn': r'cae_etcn_qtcn_k8_lam([\d.]+)_s([012])_llr',
       'gru': r'cae_egru_qtcn_k8_lam([\d.]+)_s([012])_llr'}
out = {}
for st in ('ckpt', 'ckpt_srv', 'ckpt_mog', 'ckpt_lam'):
    for p in glob.glob(f'{H}/{st}/*_llr.npz'):
        n = os.path.basename(p)[:-4]
        for mod, rx in pat.items():
            m = re.fullmatch(rx, n)
            if not m: continue
            key = f'{mod}|{float(m.group(1)):g}|{m.group(2)}'
            if key in out: continue
            z = np.load(p); a = z['test_abnormal'][:, 41:]; o = z['test_normal'][:, 41:]
            fm = a.mean(1)  # mean evidence per abnormal flight
            out[key] = dict(mean=float(fm.mean()), median=float(np.median(fm)), pos=float((fm > 0).mean()),
                            top10_share=float(np.sort(np.clip(fm, 0, None))[::-1][:max(1, len(fm)//10)].sum() / max(np.clip(fm, 0, None).sum(), 1e-12)),
                            normal_sd=float(o.sum(1).std()))
print(json.dumps(out))
