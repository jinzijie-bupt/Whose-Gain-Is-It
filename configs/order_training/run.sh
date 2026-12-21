#!/bin/bash
set -e
cd "$(dirname "$0")"
bash o3_prepare.sh
for seed in 1 2 3; do
  for order in VF QF MIX; do
    bash o3_train.sh sft "$order" "$seed" "" zero3
    bash o3_train.sh grpo "$order" "$seed" "" zero3+fast+prefix
  done
done
