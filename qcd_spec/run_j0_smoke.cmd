@echo off
cd /d D:\IISc\flightgear\cruise_lab\qcd_spec
set PYTHONUTF8=1
set QCD_RES=results\j0_smoke
set QCD_CKPT=C:\Users\karti\IISc_data\qcd_spec_ckpt_j0smoke
set QCD_DATA=C:\Users\karti\IISc_data\qcd_pure
..\..\.venv\Scripts\python.exe -u -W ignore spec_run.py --pipeline cae --enc tf --q tf --k 8 --lam 0.5 --seed 0 --e0 1 --e1 1 --e2 2 --e3 1 --head mog --mix 4 --rank 8 --enc-out bn --jcap 5 --stable --dropout 0.1 --wd 0.01 --sel sep --j0term > results\j0_smoke\smoke.log 2>&1
