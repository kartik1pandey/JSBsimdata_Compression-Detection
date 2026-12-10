"""Table of srv4 results (fine-tune v2 + extra seeds). Run in code_sup/results or pass the results dir."""
import glob
import json
import re
import sys
from pathlib import Path

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
files = sorted(glob.glob(str(R / 'ft2_j0bm' / '*.json'))) + sorted(glob.glob(str(R / 'j0bm_grid' / '*_s[12]_*.json')))
for f in files:
    m = json.loads(Path(f).read_text())
    t = m['tag']
    k = re.search(r'_k(\d+)_', t).group(1)
    lam = re.search(r'lam([\d.]+)', t).group(1)
    s = re.search(r'_s(\d)_', t).group(1)
    v = 'F3' if 'hard' in t else 'F2' if '_p1w' in t else 'F1' if 'ft2' in t else 'train'
    kp = m.get('kept', {})
    sc = kp.get('score')
    d = m['detect']
    print(f"{v:5s} d{k:3s} lam{lam:5s} s{s} ep {str(kp.get('epoch', '-')):>3s} "
          f"valDR {100 * sc if sc is not None else float('nan'):5.1f} testDR {100 * d['DR']:5.1f} "
          f"delay {d['ADD_median_s'] or 0:5.1f} FAR {100 * m['FA_test_normal']:5.1f} Alg1 {m['val']['E0s']:+.2f} "
          f"h {m['h']:7.1f} MSE {m.get('D_test_normal', 0):.3f}")
