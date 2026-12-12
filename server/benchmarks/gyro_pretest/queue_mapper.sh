#!/bin/bash
# Mapper runs for the gyro pre-test: repeatability of the exhaustive solve, and solves from gyro-chosen pairs.
W=/c/Users/samue/ScanForgeServer/data/experiments/gyro-pretest-20261210
COLMAP=/c/Users/samue/ScanForgeServer/tools/colmap/bin/colmap.exe
declare -A IMG=([cap8]=C:/Users/samue/ScanForgeServer/data/experiments/recon-20261110/work/focus_cap8/sfm/scene/images [statbase]=C:/Users/samue/ScanForgeServer/data/experiments/recon-20261110/work/stationary_baseline/sfm/scene/images)
for rec in cap8 statbase; do
 for job in full:1 full:2 full:3 gyro_k15_t5:1 gyro_k15_t5:2 gyro_k30_t10:1 gyro_k30_t10:2; do
  db=${job%:*}; n=${job#*:}; out=$W/$rec/${db}_run$n
  [ -f $out/done ] && continue
  rm -rf $out; mkdir -p $out/sparse; cp $W/$rec/$db.db $out/db.db
  s=$(date +%s)
  $COLMAP mapper --database_path $out/db.db --image_path ${IMG[$rec]} --output_path $out/sparse --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0 --Mapper.min_num_matches 15 --Mapper.init_min_tri_angle 8.0 --Mapper.multiple_models 1 --default_random_seed 1 > $out/mapper.log 2>&1
  rc=$?; e=$(date +%s); echo "$rec $db $n exit=$rc seconds=$((e - s))" | tee -a $W/queue.log
  rm -f $out/db.db; touch $out/done
 done
done
echo ALL_DONE >> $W/queue.log
