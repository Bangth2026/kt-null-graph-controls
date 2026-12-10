#!/bin/sh
# usage: sh src/r38_runq2.sh jobs.txt NPROC  -- each line: <script> <args>; done markers in results_r38/logs
cd /home/claude/kt
mkdir -p results_r38/logs
cat "$1" | xargs -P "$2" -I{} sh -c 'k=$(echo "{}" | tr " " "_" | tr "/" "-"); [ -f results_r38/logs/$k.done ] && exit 0; python src/{} > results_r38/logs/$k.log 2>&1 && touch results_r38/logs/$k.done'
