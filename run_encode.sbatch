#!/bin/bash
# Uni-Mol3 encoding of the 3,070 v4.4 natural products that have no vector yet (resumable: just sbatch it again).
#SBATCH --job-name=v44_encode
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
##SBATCH --partition=<EDIT: your GPU partition>      # remove one '#' and fill in if your queue needs it
set -e
cd "$SLURM_SUBMIT_DIR"
nvidia-smi -L | head -n 1
test -f weights/unimol3/molecule/checkpoint.pt -a -f weights/unimol3/tokenizer/checkpoint.pt -a -f weights/unimol3/vocab.pt || { echo "weights missing: see README"; exit 1; }
for k in 0 1; do
  python code/encode_np.py encode --device cuda --shard $k --nshard 2 --threads 4 --save-every 100 --out-dir data/features/np_unimol3 > enc_shard$k.log 2>&1 &
done
wait
python code/encode_np.py merge --out-dir data/features/np_unimol3
python code/merge_features.py
