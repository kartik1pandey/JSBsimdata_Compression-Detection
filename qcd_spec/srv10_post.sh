#!/bin/bash
# Rebuild the settled-sweep report every 2 h while srv10 runs, then once more at the end (2026-12-16).
cd ~/qcd/code_sup
L=results/srv10_logs
rep() { PYTHONUTF8=1 ~/qcd/venv/bin/python make_settled.py results results/settled_report > $L/report.out 2>&1; \
        echo "$(date '+%m-%d %H:%M') report rc=$? runs=$(ls results/settled/*.json 2>/dev/null | wc -l) ft2=$(ls results/ft2_settled/*.json 2>/dev/null | wc -l)" >> $L/post.txt; }
while [ ! -f $L/DONE.txt ]; do
  [ -d results/settled ] && rep
  sleep 7200
done
rep
echo "$(date '+%m-%d %H:%M') FINAL" >> $L/post.txt
touch $L/POST_DONE.txt
