#!/bin/bash
# starts go.sh again (finished files are skipped) until all 64 files exist
R=/mnt/project-files/thesis/article_C/repeat_training; while pgrep -f "bash go.sh" >/dev/null; do sleep 5; done
for i in 1 2 3; do [ $(ls $R/scores/*.npz | wc -l) -ge 64 ] && break; bash $R/go.sh; done; touch /root/rt/ALLDONE2
