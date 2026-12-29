#!/bin/bash
# usage: run_embed.sh LIST  (lines: SOURCE VARIANT OUT); four at a time, finished files are skipped
export PYTHONPATH=/root/pd2:/root/ph/stub OMP_NUM_THREADS=1
one(){ [ -f "$3" ] || python3 /mnt/project-files/thesis/article_C/revision/embed.py "$1" "$2" "$3" >> /root/rc/embed.log 2>&1; }; export -f one
xargs -P 4 -L 1 bash -c 'one "$@"' _ < $1
