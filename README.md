## Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance (AAAI 2027)

<p align="center">
  <img src="assets/overview.png" width="900" alt="Overview of LPR-Diff">
</p>

## Abstract

Learning Path Recommendation (LPR) is a central task in online education that aims to provide sequences of learning items tailored to each learner's knowledge state and goals. Existing methods construct learning paths step by step in a fixed left-to-right order. This autoregressive nature cannot prioritize pedagogically important positions and causes errors to accumulate over the path. To address these limitations, we propose **LPR-Diff**, a novel self-correcting discrete diffusion framework that formulates LPR as a sequence infilling problem, enabling flexible generation order and revision of earlier decisions. Building on this framework, we introduce two components for educationally appropriate paths: pedagogical structure-aware training incorporates conceptual similarity and prerequisite relations among learning items, and guidance sampling favors generation toward concepts that improve mastery of the target goals and match each learner's current mastery. Extensive experiments on two educational datasets demonstrate that LPR-Diff consistently outperforms existing methods, validating the effectiveness of self-correction and pedagogically aware guidance.

## Getting Started

Install: `pip install -r requirements.txt`. Steps below use Junyi (L=20); swap
`--dataset`/`--L` for ASSIST09 or other path lengths.

## 1. Preprocess
Download the raw file into `raw/`:
- **Junyi**: `junyi_ProblemLog_for_PSLC.txt` from the [Junyi Academy dataset on PSLC DataShop](https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198).
- **ASSIST09**: `skill_builder_data.csv` from the [ASSISTments 2009-2010 skill-builder data page](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010).

Then run (student split → length-L episodes → KC graph):
```bash
python preprocess/run.py --dataset junyi    --raw raw/junyi_ProblemLog_for_PSLC.txt --L 20
python preprocess/run.py --dataset assist09 --raw raw/skill_builder_data.csv        --L 20
```
This writes `data/processed/<dataset>_L20_seed42/`.

## 2. Train the DKT student simulator
```bash
python preprocess/train_dkt.py --processed data/processed/junyi_L20_seed42 \
       --out data/processed/junyi_L20_seed42/dkt_s0 --seed 0
```

## 3. Train LPR-Diff
```bash
python train.py --processed_dir data/processed/junyi_L20_seed42 \
       --dkt_dir data/processed/junyi_L20_seed42/dkt_s0 \
       --out outputs/junyi_L20/s0 --use_graph_emb --prereq_beta 10
```
Pedagogical structure-aware training is controlled by two options (both on by default, see `configs/default.yaml`):
- `--use_graph_emb`: initializes token embeddings with KC-graph structural embeddings. Disable with `--no-use_graph_emb`.
- `--prereq_beta`: weight of the prerequisite loss, which penalizes paths that place a concept before its prerequisites. Set `--prereq_beta 0` to disable.

## 4. Sample & evaluate
```bash
python generate.py --model_dir outputs/junyi_L20/s0 --config configs/default.yaml \
       --eta 10 --gamma 20
```
Personalized guidance sampling is controlled by two options (defaults in `configs/default.yaml`):
- `--eta`: strength of ZPD guidance, which favors concepts whose predicted mastery lies in the learner's ZPD (`--zpd_low 0.65`, `--zpd_high 0.85`). Set `--eta 0` to disable.
- `--gamma`: strength of goal-oriented guidance, which favors concepts that improve mastery of the target goals. Set `--gamma 0` to disable.

Prints and writes E_p / ZPD-Cov / Prereq-Aware.

## Citation

```bibtex
@inproceedings{jeong2027lprdiff,
  title     = {Learning Path Recommendation via Self-Corrective Discrete Diffusion with Pedagogically Aware Guidance},
  author    = {Jeong, Jiwon and Sim, Kyuil and Kang, Hyeongyu and Han, Donghee and Lee, Jaewoo and Yun, Taeyoung and Yi, Mun Yong and Park, Jinkyoo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
