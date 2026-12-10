#!/bin/sh
# usage: sh src/r38_runq.sh jobs.txt NPROC   -- runs each line as `python src/r38_exp.py <line>`, skipping done markers
cd /home/claude/kt
mkdir -p results_r38/logs
cat "$1" | xargs -P "$2" -I{} sh -c 'k=$(echo "{}" | tr " " "_"); [ -f results_r38/logs/$k.done ] && exit 0; python src/r38_exp.py {} > results_r38/logs/$k.log 2>&1 && touch results_r38/logs/$k.done'
