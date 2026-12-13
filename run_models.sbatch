#!/bin/bash
# plant->disease models on v4.4. One array task per split (0=random, 1=plant, 2=disease); runs on CPU, no GPU needed.
#SBATCH --job-name=v44_models
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
##SBATCH --partition=<EDIT: any partition>
set -e
cd "$SLURM_SUBMIT_DIR"
test -f data/np_unimol3_v44.npz || { echo "run run_encode.sbatch first"; exit 1; }
SPLITS=(random plant disease); S=${SPLITS[$SLURM_ARRAY_TASK_ID]}
SPLIT=$S FEATS=unimol3 INFER=none SEEDS=0,1,2,3,4 NTHREADS=8 TAG=${S}_unimol3_none python code/plant_model.py > models_$S.log 2>&1
