#!/usr/bin/env bash
# v3 pipeline (detached): speed tables -> [prior retrain with speed input || tune+eval with v2 prior] -> tune+eval with
# speed prior -> choose on validation -> report. All selection on validation items; NWM test sets = development set.
# Launch:  setsid nohup scripts/v3_pipeline.sh > runs/v3/pipeline.out 2>&1 < /dev/null &
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs
O=$R/v3
mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
filt() { grep -v -E "Warn|enc = nn|warn"; }

log "waiting for speed tables"
while pgrep -f "trnwm.speed_table" > /dev/null; do sleep 30; done
n=$(grep -c "speed-calib" $O/speed_table.log)
if [ "$n" -lt 4 ]; then log "speed tables incomplete ($n/4) - abort"; exit 1; fi
log "speed tables done; waiting for Stage A diagnostics to free the GPU"
while pgrep -f "trnwm.diag_selection" > /dev/null; do sleep 30; done

export TRNWM_MMAP=1
log "start: prior retrain with speed input (background)"
$PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --val-every 2500 --out $O/prior_speed > $O/train_prior_speed.log 2>&1 &
PRIOR=$!

log "start: tune with v2 prior"
$PY -m trnwm.tune_v3 --residual $R/v2/residual/residual.pt --prior $R/v2/prior/prior.pt --out $O/tune_v2prior.json 2>&1 | filt > $O/tune_v2prior.log
log "start: eval (development set) with v2 prior"
$PY -m trnwm.eval_v3 $O/tune_v2prior.json --out $O/eval_v2prior.json 2>&1 | filt > $O/eval_v2prior.log

wait $PRIOR
log "prior retrain finished: $(grep VAL $O/train_prior_speed.log | tail -1 | cut -c1-200)"
log "start: tune with speed prior"
$PY -m trnwm.tune_v3 --residual $R/v2/residual/residual.pt --prior $O/prior_speed/prior.pt --out $O/tune_speedprior.json 2>&1 | filt > $O/tune_speedprior.log
log "start: eval (development set) with speed prior"
$PY -m trnwm.eval_v3 $O/tune_speedprior.json --out $O/eval_speedprior.json 2>&1 | filt > $O/eval_speedprior.log

log "choose variant on validation (common reference: v2 prior, v2 config)"
$PY - <<'EOF' | tee -a $O/pipeline.log
import json
O = "${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v3"
a = json.load(open(f"{O}/tune_v2prior.json")); ref = a["reference_ate"]
crit = {}
for tag in ("v2prior", "speedprior"):
    try:
        t = json.load(open(f"{O}/tune_{tag}.json"))
    except FileNotFoundError:
        continue
    s = t["selected"]
    rec = [r for r in t["records"] if r["cfg"] == s["cfg"] and r["speed"] == s["speed"]][-1]
    crit[tag] = sum(rec["ate"][d] / ref[d] for d in ref) / len(ref)
chosen = min(crit, key=crit.get)
json.dump({"chosen": chosen, "crit_common_reference": crit}, open(f"{O}/SELECTED.json", "w"), indent=1)
print("chosen on validation:", chosen, crit)
EOF
$PY -m trnwm.report_v3 2>&1 | filt | tee -a $O/pipeline.log
log "V3 PIPELINE DONE"
echo "V3 PIPELINE DONE $(date '+%F %T')" > $O/DONE
