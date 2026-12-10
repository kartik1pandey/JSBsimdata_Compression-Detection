@echo off
REM Regularisation pilot (2026-11-22): d = 8, lambda = 0.5, dropout 0.1, AdamW wd 0.01, epoch kept by validation
REM separation. Runs as its own process so it survives the Claude session. Then the two calibrations.
cd /d D:\IISc\flightgear\cruise_lab\qcd_spec
set PYTHONUTF8=1
set QCD_RES=results/reg
set QCD_CKPT=C:\Users\karti\IISc_data\qcd_spec_ckpt_reg
..\..\.venv\Scripts\python.exe -u -W ignore spec_run.py --pipeline cae --enc tf --q tf --k 8 --lam 0.5 --seed 0 --e0 6 --e1 6 --e2 12 --e3 5 --head mog --mix 4 --rank 8 --enc-out bn --jcap 5 --stable --dropout 0.1 --wd 0.01 --sel sep > results\reg\logs\k8_lam0.5_reg.log 2>&1
set QCD_DATA=C:\Users\karti\IISc_data\qcd_pure
py calib.py --stores C:\Users\karti\IISc_data\qcd_spec_ckpt_reg --out results/calib/calib.json > results\reg\logs\calib2.log 2>&1
py calib_centered.py C:\Users\karti\IISc_data\qcd_spec_ckpt_reg >> results\reg\logs\calib2.log 2>&1
echo DONE > results\reg\logs\DONE2.txt
