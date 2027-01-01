#!/bin/bash
# four at a time; finished files are skipped. Order: seed, set, cohort.
export PYTHONPATH=/root/pd2:/root/ph/stub OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore O=/root/rt; mkdir -p $O; R=/mnt/project-files/thesis/article_C/repeat_training; mkdir -p $R/scores
one(){ f=s$1_t$2_c$3; [ -f $R/scores/$f.npz ] || { python3 $R/run.py $1 $2 $3 $O/$f.npz > $O/$f.log 2>&1 && cp $O/$f.npz $R/scores/$f.npz; }; }; export -f one; export R
for s in 1 2 3 4; do for t in 3 2; do for c in 1 2 3 4 5 6 7 8; do echo $t $s $c; done; done; done | xargs -P 4 -L 1 bash -c 'one "$@"' _
touch $O/ALLDONE
