@echo off
cd /d D:\IISc\flightgear\cruise_lab\qcd_spec
..\..\.venv\Scripts\python.exe -u run_reg_grid.py > results\reg_grid_driver.log 2>&1
