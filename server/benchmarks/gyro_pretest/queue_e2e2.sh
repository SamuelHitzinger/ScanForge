#!/bin/bash
# End-to-end arms: the production pipeline (evaluate_job, current code) on each injected scene solve, scored
# against the duck reference like the suite's stationary cases.  Usage: queue_e2e.sh rec arm [arm ...]
W=/c/Users/samue/ScanForgeServer/data/experiments/gyro-pretest-20261210
SRV=/c/Users/samue/.t3/worktrees/ScanForge/t3-c425aece-13703fa66abf0cf9/server
P=/c/Users/samue/ScanForgeServer/venv/Scripts/python.exe
PC=/c/Users/samue/ScanForgeServer/tools/da3/venv/Scripts/python.exe
R=C:/Users/samue/ScanForgeServer/data/experiments/recon-20261110
REF=C:/Users/samue/ScanForgeServer/data/reference_duck/2026-11-09-stationary-121357/reference_with_bottom/duck_reference_neutral.glb
rec=$1; shift
case $rec in
 cap8) JOB=$R/jobs/20261110-192619-9ed4c1; SRC=$R/work/focus_cap8;;
 statbase) JOB=$R/jobs/20261111-100744-8e6670; SRC=$R/work/stationary_baseline;;
esac
for arm in "$@"; do
  out=$W/$rec/e2e${SUFFIX}/$arm
  [ -f $out/done ] && continue
  rm -rf $out
  case $arm in
    control) model="";;
    A_*|B_*) model=$W/$rec/ba/models/$arm;;
    *) model=$W/$rec/text/$arm; $PC $W/export_text.py $W/$rec/$arm $model > /dev/null;;
  esac
  $P $SRV/benchmarks/gyro_pretest/inject_scene_solve.py --source $SRC --job $JOB --out $out ${model:+--model $model} || continue
  s=$(date +%s)
  PYTHONUNBUFFERED=1 $P $SRV/benchmarks/gyro_pretest/evaluate_injected.py --scene-npz $out/injected_scene.npz -- $JOB $out/result --mvs-views 120 ${EXTRA} > $out/evaluate.log 2>&1; rc=$?
  $P $SRV/scripts/recon/compare_models.py $out/result/surface_object.ply $REF --out $out/result/reference_comparison.json > $out/compare.log 2>&1
  e=$(date +%s); echo "$rec $arm exit=$rc seconds=$((e - s))" | tee -a $W/e2e${SUFFIX}.log
  touch $out/done
done
