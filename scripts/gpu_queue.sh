#!/bin/bash
# Simple GPU queue: start the next nnU-Net training whenever one of the allowed GPUs is free.
# Jobs: one per line in QUEUE/jobs.txt, "DATASET CONFIG FOLD TRAINER PLANS"; lines are taken from the top, so
# jobs can be inserted or appended while the queue runs. Started jobs move to QUEUE/started.txt.
# A GPU is free if no nnUNetv2_train process of ours is on it (started by this queue or not), it has
# >= MIN_FREE MiB free and is < 50% busy (left-over resources only). Each run gets 12 data-augmentation workers
# (nnUNet_n_proc_DA; 5 runs on 64 CPU threads). Usage: scripts/gpu_queue.sh QUEUE_DIR "1 2 3 4 5" [MIN_FREE_MIB]
set -u
cd "$(dirname "$0")/.."
source env.sh
Q=$1; GPUS=$2; MIN_FREE=${3:-14000}
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-12} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOGDIR=results/train_logs; mkdir -p $LOGDIR; chmod 700 $LOGDIR
declare -A PID
log() { echo "$(date '+%F %T') $*" >> $Q/queue.log; }
ours_on() {   # prints the pids of our nnU-Net trainings on GPU $1
  local bus=$(nvidia-smi -i $1 --query-gpu=pci.bus_id --format=csv,noheader)
  nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader | tr -d ' ' | while IFS=, read p b; do
    [ "$b" = "$bus" ] && ps -o user=,args= -p $p 2>/dev/null | grep -q "^$USER .*nnUNetv2_train" && echo $p
  done
}
log "queue started on GPUs $GPUS"
while true; do
  for g in $GPUS; do   # forget finished runs
    if [ -n "${PID[$g]:-}" ] && ! kill -0 ${PID[$g]} 2>/dev/null; then wait ${PID[$g]}; log "GPU $g: pid ${PID[$g]} ended (exit $?)"; unset PID[$g]; fi
  done
  job=$(grep -m1 -v '^\s*\(#\|$\)' $Q/jobs.txt 2>/dev/null)
  if [ -z "$job" ]; then
    [ ${#PID[@]} -eq 0 ] && { log "queue empty, all runs ended"; exit 0; }
  else
    for g in $GPUS; do
      [ -n "${PID[$g]:-}" ] && continue
      [ -n "$(ours_on $g)" ] && continue
      read used total util < <(nvidia-smi -i $g --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
      if [ $((total-used)) -ge $MIN_FREE ] && [ $util -lt 50 ]; then
        read ds cfg fold tr pl <<< "$job"
        lf=$LOGDIR/${tr}__${pl}__${cfg}__ds${ds}__fold${fold}.log
        CUDA_VISIBLE_DEVICES=$g nohup nnUNetv2_train $ds $cfg $fold -tr $tr -p $pl > $lf 2>&1 &
        PID[$g]=$!
        log "GPU $g: started '$job' pid ${PID[$g]} log $lf"
        echo "$job" >> $Q/started.txt
        grep -vxF "$job" $Q/jobs.txt > $Q/jobs.tmp; mv $Q/jobs.tmp $Q/jobs.txt
        sleep 90   # let it allocate memory before judging the next GPU
        break
      fi
    done
  fi
  sleep 60
done
