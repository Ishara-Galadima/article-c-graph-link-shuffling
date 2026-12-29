#!/bin/bash
# waits for the embeddings of each cohort, then scores it. usage: run_cells.sh DIR SRC COHORTS...
export PYTHONPATH=/root/pd2:/root/ph/stub OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
D=$1; S=$2; shift 2
for c in "$@"; do while [ ! -f $D/c${c}_real.npy ] || [ ! -f $D/c${c}_rewired.npy ]; do sleep 5; done; sleep 3; python3 /mnt/project-files/thesis/article_C/revision/cells.py $S:$c $D/c$c $D/r$c.npz $MODE > $D/r$c.log 2>&1; done
