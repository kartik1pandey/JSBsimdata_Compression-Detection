#!/bin/bash
# 2026-11-26: wait for srv2 to finish, then srv3, then srv_post. Started in tmux 'chain'.
cd ~/qcd/code_sup
export QCD_DATA=$HOME/qcd/data/qcd_pure
while [ ! -f results/srv2_logs/DONE.txt ]; do sleep 120; done
$HOME/qcd/venv/bin/python srv3.py 5 > results/srv3.log 2>&1
$HOME/qcd/venv/bin/python srv_post.py > results/srv_post.log 2>&1
echo done > results/CHAIN_DONE.txt
