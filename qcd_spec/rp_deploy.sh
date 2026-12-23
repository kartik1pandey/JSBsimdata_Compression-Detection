#!/bin/bash
# Push code + data from the IISc server to one RunPod pod and start runpod_job.sh there.  rp_deploy.sh LAM IP PORT
LAM=$1; IP=$2; PORT=$3
S="ssh -i $HOME/.ssh/runpod_ed25519 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -p $PORT root@$IP"
cd ~/qcd/code_sup
$S "mkdir -p /workspace/code /workspace/data" || exit 1
tar cf - spec_run.py models.py finetune_q2.py runpod_job.sh | $S "tar xf - -C /workspace/code" || exit 1
tar cf - -C ~/qcd/data/qcd_pure . | gzip -1 | $S "gunzip | tar xf - -C /workspace/data" || exit 1
$S "cd /workspace && ls data | wc -l && nohup bash code/runpod_job.sh $LAM > /workspace/job.out 2>&1 < /dev/null & sleep 5; pgrep -fc spec_run.py"
echo "deployed lam $LAM $(date +%H:%M)"
