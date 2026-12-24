#!/usr/bin/env bash
# Rebuild all tables, numbers and figures of the paper.
#   bash run_all.sh        -> from the cached results (minutes)
#   bash run_all.sh full   -> recompute every simulation and every fit first (hours, 2 cores)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:-cache}"
OUT="$ROOT/outputs"; mkdir -p "$OUT"
export DATACAR_CSV="${DATACAR_CSV:-$ROOT/data/DataCar.csv}"

echo "=== Sections 2-5: Table 2 and numerical remarks"
cd "$ROOT/sec2-5_theory"
for s in table2_chibar_weights remark_effective_n remark_conditioning remark_variance_gap; do
  python3 "$s.py" | tee "$OUT/$s.txt"
done

echo "=== Section 6: Monte Carlo"
cd "$ROOT/sec6_simulation"
if [ "$MODE" = full ]; then
  for d in results resultsA; do [ -d "$d" ] && mv "$d" "${d}_cache_$(date +%s)"; done
  python3 cr_tables.py
  python3 run.py 1000 25                      # Scheme B, all scenarios, R=1000
  python3 simA.py 1000 S3,S5,S6               # Scheme A benchmark, R=1000
  (cd lowfreq_schemeA && for sc in 0 1 2; do for m in 10000 47500; do python3 run.py $sc $m 1000; done; done)
fi
python3 build.py && cp sec6_new.tex "$OUT/"
(cd lowfreq_schemeA && python3 agg.py) | tee "$OUT/table11_lowfreq_schemeA.txt"
python3 scale_invariance.py | tee "$OUT/scale_invariance.txt"

echo "=== Section 7: dataCar"
cd "$ROOT/sec7_datacar"
if [ "$MODE" = full ]; then
  python3 step1.py; python3 step2.py; python3 step2b.py
  python3 ml_run.py
  python3 ex1.py const; python3 ex1.py
  python3 ex2.py -1,1; python3 ex2.py 0,2
  python3 evalm.py; python3 evalx.py; python3 evalt.py
  python3 shap.py; python3 eval2.py; python3 llpair.py
  python3 tp_ridge.py
  mkdir -p cv semisyn
  python3 cv10.py $(seq 1 20)
  mkdir -p cv_sev && python3 sev_exposure.py cv $(seq 1 20)
  python3 semisyn.py 0 250; python3 semisyn.py 250 1000
fi
python3 newrows.py > "$OUT/newrows.txt"
python3 cv_agg.py | tee "$OUT/cv_agg.txt"
python3 sev_exposure.py agg | tee "$OUT/table20_severity_exposure.txt"
python3 sev_exposure.py wald | tee "$OUT/table15_wald.txt"
python3 wald_k1.py | tee -a "$OUT/table15_wald.txt"
python3 semisyn_agg.py | tee "$OUT/semisyn_agg.txt"
python3 build7.py && python3 gen_add.py && cp sec7_new.tex sec7_boost_addendum.tex "$OUT/"
python3 tables_revision.py > /dev/null && echo "wrote outputs/tables_revision.tex"
python3 fig_lorenz2.py && cp Lorenz_curve_revised.pdf Lorenz_curve_revised.png "$OUT/"
echo "=== done: see $OUT"
