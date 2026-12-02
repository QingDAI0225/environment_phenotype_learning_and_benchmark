#!/usr/bin/env bash
# Map a Slurm array task to one depth, outer fold and training subset.
case "$DEPTH_SET" in
  2000) task_count=6 ;;
  low9) task_count=540 ;;
  *) echo "DEPTH_SET must be 2000 or low9" >&2; return 2 ;;
esac
if ! [[ $SLURM_ARRAY_TASK_ID =~ ^[1-9][0-9]*$ ]] || (( SLURM_ARRAY_TASK_ID > task_count )); then
  echo "DEPTH_SET=$DEPTH_SET requires an array task between 1 and $task_count" >&2
  return 2
fi

if [[ $DEPTH_SET == 2000 ]]; then
  DEPTH=2000
  FOLD=$SLURM_ARRAY_TASK_ID
  TRAIN_REP=1
else
  depths=(5 10 20 50 100 300 500 1000 1500)
  task_index=$((SLURM_ARRAY_TASK_ID - 1))
  DEPTH=${depths[task_index / 60]}
  FOLD=$((task_index / 10 % 6 + 1))
  TRAIN_REP=$((task_index % 10 + 1))
fi
