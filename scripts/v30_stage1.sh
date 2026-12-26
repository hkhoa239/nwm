#!/bin/bash
$HOME/venvs/trnwm/bin/python -m trnwm.goalspeed train --name goal --fold 0 > runs/v30/goal_f0.log 2>&1 & A=$!
$HOME/venvs/trnwm/bin/python -m trnwm.goalspeed train --name nogoal --fold 0 --nogoal > runs/v30/nogoal_f0.log 2>&1 & B=$!
wait $A && wait $B && $HOME/venvs/trnwm/bin/python -m trnwm.goalspeed check goal nogoal > runs/v30/check.log 2>&1
