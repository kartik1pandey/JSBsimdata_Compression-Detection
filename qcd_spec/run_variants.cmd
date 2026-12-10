@echo off
cd /d D:\IISc\flightgear\cruise_lab\qcd_spec
..\..\.venv\Scripts\python.exe -u run_variants.py > results\ft_var_driver.log 2>&1
