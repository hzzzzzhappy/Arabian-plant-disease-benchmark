# Plant -> disease ranking benchmark on the v4.4 Arabian Peninsula medicinal-plant graph

A sourced knowledge graph of 669 Arabian Peninsula medicinal plants (v4.4: 31,614 nodes, 101,262 edges), 2,741 plant-disease labels
(455 plants, 376 diseases), three leakage-aware splits (random pairs, unseen plants, unseen diseases) with filtered ranking metrics,
four learned reference models (MLP, GAT with the plant as a node, hypergraph read-out, hypergraph read-out + GAT) and four baselines.
Author: Hanzhe Liang (MBZUAI, Department of Computational Biology).

## Contents
- `data/graph_v44/` - node and edge tables of the v4.4 graph (31,614 nodes, 101,262 edges).
- `data/np_structures.json` - the 3,070 natural-product structures that still need a Uni-Mol3 vector.
- `data/np_unimol3_existing.npz` - 10,492 Uni-Mol3 vectors (256-d) already computed.
- `data/sapbert_cache.pkl` - SapBERT vectors (768-d) of all non-plant, non-compound nodes (a Python pickle: load only if you trust this repository).
- `code/` - `encode_np.py` (Uni-Mol3 encoder, resumable), `merge_features.py`, `plant_model.py` (models, baselines, splits, metrics), Uni-Mol3 feature code; `vendor/` - vendored Uni-Mol3 runtime (MIT, see `vendor/unimol3_runtime/LICENSE`).
- `run_encode.sbatch`, `run_models.sbatch` - Slurm jobs.
- `results/` - per-seed test results of the runs below, summary and paired-difference tables, `fig_results.png` and the script that draws it.
- `weights/` - empty; the Uni-Mol3 weights (about 2.9 GB) are not included (see `weights/unimol3/PUT_WEIGHTS_HERE.txt`).

## Results (FEATS=unimol3, INFER=none, seeds 0-4; mean ± SD over seeds)
| Method | Random MRR | Random H@10 | Random AUROC | Plant MRR | Plant H@10 | Plant AUROC | Disease MRR | Disease H@10 | Disease AUROC |
|---|---|---|---|---|---|---|---|---|---|
| Popularity | 0.187 ± 0.019 | 0.340 ± 0.021 | 0.953 ± 0.004 | 0.159 ± 0.016 | 0.310 ± 0.024 | 0.949 ± 0.006 | 0.023 ± 0.004 | 0.032 ± 0.012 | 0.506 ± 0.026 |
| Chem-kNN | 0.130 ± 0.015 | 0.240 ± 0.020 | 0.739 ± 0.014 | 0.121 ± 0.013 | 0.244 ± 0.031 | 0.751 ± 0.005 | n/a | n/a | n/a |
| Disease-kNN | n/a | n/a | n/a | n/a | n/a | n/a | 0.086 ± 0.017 | 0.185 ± 0.031 | 0.601 ± 0.020 |
| Target-overlap | 0.005 ± 0.002 | 0.006 ± 0.003 | 0.648 ± 0.013 | 0.006 ± 0.003 | 0.005 ± 0.003 | 0.658 ± 0.013 | 0.035 ± 0.025 | 0.065 ± 0.063 | 0.607 ± 0.075 |
| MLP | 0.167 ± 0.010 | 0.289 ± 0.028 | 0.956 ± 0.010 | 0.148 ± 0.020 | 0.269 ± 0.033 | 0.952 ± 0.018 | 0.100 ± 0.017 | 0.248 ± 0.053 | 0.874 ± 0.046 |
| GAT (plant as node) | 0.162 ± 0.019 | 0.267 ± 0.046 | 0.946 ± 0.019 | 0.146 ± 0.025 | 0.254 ± 0.065 | 0.942 ± 0.018 | 0.126 ± 0.045 | 0.340 ± 0.112 | 0.871 ± 0.050 |
| Hypergraph | 0.117 ± 0.018 | 0.230 ± 0.075 | 0.950 ± 0.013 | 0.100 ± 0.026 | 0.234 ± 0.077 | 0.955 ± 0.003 | 0.098 ± 0.025 | 0.323 ± 0.101 | 0.846 ± 0.066 |
| Hypergraph + GAT | 0.160 ± 0.019 | 0.292 ± 0.024 | 0.958 ± 0.008 | 0.082 ± 0.061 | 0.158 ± 0.130 | 0.883 ± 0.105 | 0.118 ± 0.054 | 0.332 ± 0.140 | 0.854 ± 0.074 |

The disease split ranks 251 candidates and the other two 2,503, so MRR and Hits@10 are not comparable across splits. On the random and plant splits no
learned model beats a ranking by disease frequency (Popularity); on the disease split the learned models are well above the baselines in AUROC and
Hits@100 but cannot be ordered among themselves. Hypergraph + GAT failed on two of five seeds in the plant split. Per-seed values: `results/by_seed_*.csv`.
Not run: frequency-binned evaluation, the ablation with the inferred compound-protein layer, target-coverage analysis, case study.

![results](results/fig_results.png)

## Data sources and licences
The graph combines public sources (LOTUS, NPASS, ChEMBL, BindingDB, PrimeKG, Mondo, HPO, WCVP/GBIF, NCBI Taxonomy, PubMed/Europe PMC/Crossref records).
Each source keeps its own licence and terms; check them before reusing or redistributing the tables. Versions and retrieval dates:
LOTUS (Wikidata) and NPASS 3.0 retrieved 2026-12-06 to 2026-12-08; ChEMBL_37; BindingDB_All_202612; Mondo 2026-12-01; HPO 2026-09-01; WCVP via GBIF 2026-06-04.
No licence file has been chosen for the code and the compiled tables yet.

## Environment
Python 3.10-3.12; PyTorch (a CUDA build matching the node; the encoder needs a GPU, the models do not); Uni-Core (install from its repository with `pip install --no-build-isolation`); rdkit 2022.09.5; numpy, pandas, scipy, scikit-learn, numba, vector_quantize_pytorch, transformers.
Use the `cu126` PyTorch wheel on nodes with a recent NVIDIA driver (the RTX 5000 Ada node used for the 20-molecule check).

## Run (always through Slurm, never on a login node)
```bash
cd <this folder>              # sbatch must be run from here (the scripts cd to $SLURM_SUBMIT_DIR)
# 0. put the weights in weights/unimol3/ ; edit the #SBATCH partition line if your queue needs it
# 0b. quick check on a GPU node (expected: 20 records, 14 encoded, 6 excluded for failed 3D conformers)
srun --partition=<gpu partition> --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=00:20:00 \
  python code/encode_np.py encode --device cuda --limit 20 --out-dir data/features/check
sbatch run_encode.sbatch      # encodes 3,070 structures, merges -> data/np_unimol3_v44.npz
sbatch run_models.sbatch      # array of 3 (random, plant, disease split), seeds 0-4; results in results_v44/
```
`encode_np.py` is resumable: if the job stops, submit `run_encode.sbatch` again. Excluded structures (no 3D conformer) get a zero vector; per-structure status is in `data/features/np_unimol3/np_unimol3_coverage.csv`.

## Outputs of the model run
`results_v44/model_performance_by_seed_{split}_unimol3_none.csv`, `model_performance_{split}_unimol3_none.csv`, `model_config_*.json`; logs `enc_shard*.log`, `models_*.log`.
Headline setting: `FEATS=unimol3 INFER=none SEEDS=0,1,2,3,4` (the inferred compound-protein edges are not used for training).

## Notes
- Test performance is a mean ± SD over seeds (each seed fixes the split and the initialisation); it is not a confidence interval.
- `results/by_seed_*.csv` were copied from `results_v44/model_performance_by_seed_*_unimol3_none.csv` of the cluster run; `results/make_fig_results.py` redraws `fig_results.png`.
