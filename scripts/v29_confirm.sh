#!/bin/bash
# after v28 candidate collection: length curves for v20, v22, slow, dev, then the report
set -e
while systemctl --user is-active -q v28-scand || systemctl --user is-active -q v28-recon; do sleep 5; done
for s in v20 v22 slow dev; do
  d="scand sacson tartan recon"; [ $s = slow ] && d="scand sacson tartan"
  $HOME/venvs/trnwm/bin/python -m trnwm.fuse curves $s $d
done
$HOME/venvs/trnwm/bin/python -m trnwm.fuse report
