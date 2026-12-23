#!/bin/bash
# One RunPod pod = one lambda: 10 q steps and baseline side by side (2026-12-18).
# S2: constant lr, >= 150 epochs, then until the 30-epoch trend of train AND val loss is flat (> -0.01 / 10 ep),
# max 400 epochs, S2 wall-clock limit 6.5 h; then S3, evaluation, F2.     bash runpod_job.sh LAM
LAM=$1
cd /workspace/code
export PYTHONUTF8=1 QCD_DATA=/workspace/data QCD_RES=/workspace/res QCD_CKPT=/workspace/ck \
       QCD_RES_FT=/workspace/ft QCD_CKPT_FT=/workspace/ftck
B="--pipeline cae --enc tf --q tf --e0 10 --e1 10 --e3 10 --bnmix --head mog --mix 4 --rank 8 --enc-out bn --stable
   --dropout 0.1 --wd 0.01 --sel sep --jcap 5 --j0term --k 8 --seed 0 --e2 400 --trend-min 150 --trend-w 30
   --trend-tol 0.01 --s2-hours 6.5 --lam $LAM"
STEM=/workspace/res/cae_etf_qtf_k8_lam${LAM}_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2
one() {
  M=$1; X=$2; SUF=$3
  python -u -W ignore spec_run.py $B $X > /workspace/log_$M.txt 2>&1
  echo "TRAIN_EXIT $?" >> /workspace/log_$M.txt
  python -u -W ignore finetune_q2.py --src ${STEM}${SUF}_tm150m400.json --ckpt /workspace/ck --epochs 20 \
         --keep valdr --peak 1 --win 200 >> /workspace/log_$M.txt 2>&1
  echo "FT_EXIT $?" >> /workspace/log_$M.txt
  touch /workspace/DONE_$M
}
one 10q "--inner 10" _in10 &
one base "" "" &
wait
touch /workspace/DONE
