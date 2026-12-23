#!/bin/bash
# Every 10 min copy results/logs/checkpoints from each RunPod pod listed in results/runpod/pods.txt (lam ip port).
cd ~/qcd/code_sup/results/runpod
while true; do
  while read -r L IP PORT; do
    [ -z "$L" ] && continue
    mkdir -p lam$L
    ssh -n -i ~/.ssh/runpod_ed25519 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -p $PORT root@$IP \
      "cd /workspace && tar cf - res ft ck ftck log_*.txt job.out DONE* 2>/dev/null" 2>/dev/null | tar xf - -C lam$L 2>/dev/null
    echo "$(date '+%m-%d %H:%M') lam$L $(ls lam$L/res/*.json lam$L/ft/*.json 2>/dev/null | wc -l) json $(ls lam$L/DONE* 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')" >> pull.txt
  done < pods.txt
  sleep 600
done
