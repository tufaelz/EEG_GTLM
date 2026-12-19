
#!/bin/bash
# Usage:  nohup bash run_gtlm_vg.sh > /dev/null 2>&1 &
# Optional: bash run_gtlm_vg.sh 1.0   (argument = --selftest_tol, default 1.0)
cd /work/npg5522/projects || exit 1
export HF_HOME=/work/npg5522/hf_cache
TOL=${1:-1.0}
OUT=results_gtlm_vg
mkdir -p "$OUT"
COMMON="--graph_dir data/graphs_mumtaz_3to12 --splits splits_mumtaz_3to12.json --out_dir $OUT --unit node --folds 15 --epochs 3 --selftest_tol $TOL"
 
python gtlm_eeg.py $COMMON --node_feats power --bias none         > "$OUT/log_power_none.txt"      2>&1
python gtlm_eeg.py $COMMON --node_feats vg    --bias none         > "$OUT/log_vg_none.txt"         2>&1
python gtlm_eeg.py $COMMON --node_feats vg    --bias vg_js        > "$OUT/log_vg_js.txt"           2>&1
python gtlm_eeg.py $COMMON --node_feats vg    --bias vg_js_shuffled > "$OUT/log_vg_js_shuffled.txt" 2>&1
echo "done $(date)" > "$OUT/DONE.txt"
 