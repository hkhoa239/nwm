#!/bin/bash
set -e
$HOME/venvs/trnwm/bin/python -m trnwm.itemcache scand recon sacson tartan go_stanford --items-dir runs/v30_test/items --out-dir runs/v30_test/itemcache
$HOME/venvs/trnwm/bin/python -m trnwm.final_v30 run new500 scand recon sacson tartan go_stanford
$HOME/venvs/trnwm/bin/python -m trnwm.final_v30 report new500
