# Conformal risk control for drone thermal inspection of solar panels

Code and data for the paper *"Conformal Risk Control for Drone Thermal Inspection of Solar Panels: An Evaluation Across Unseen Plants"* (IEEE-ICCA 2026).

The paper tests whether conformal risk control (CRC) can clear healthy-looking solar panels from drone thermal images while keeping the share of faulty panels cleared by mistake below a chosen target, and what happens at a plant that contributed no calibration images.

## What is here

| Path | Contents |
|---|---|
| `data/pvf10_plant_labels.csv` | The plant of every PVF-10 image, recovered from the coordinates stored in the original image files, with its source drone photograph and flight date. PVF-10 ships no plant labels; this file is what makes the leave-one-plant-out evaluation possible |
| `notebooks/` | Every script used for the results in the paper, numbered in the order they run |
| `results/tuning_all_plants.csv` | Validation accuracy of each classifier under each of the four training settings |
| `results/tuning_per_split.csv` | Validation accuracy of each setting for every held-out plant and similar-data seed, from `15_reselect_settings.py` |
| `results/reselect_summary.csv` | The setting chosen for each classifier and split (Table I of the paper) |
| `requirements.txt` | Package versions used |

The images themselves are not included. Download them from their sources (below) under their own licences.

## Data

| Dataset | Source | Place it in |
|---|---|---|
| PVF-10 (Wang et al., *Applied Energy* 2024) | https://github.com/wangbobby1026/PVF-Dataset | `data/raw/PVF-10/` |
| InfraredSolarModules (Millendorf et al., 2020) | https://github.com/RaptorMaps/InfraredSolarModules | `data/raw/InfraredSolarModules/` |
| Schaefer sUAS thermal set | https://doi.org/10.5281/zenodo.20860870 | `data/raw/Schaefer-sUAS/` |

PVF-10 is licensed for non-commercial research only; please respect its terms.

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Then run the scripts in `notebooks/` in numerical order. The main steps:

| Script | What it does |
|---|---|
| `03_fair_split_accuracy.py` | Accuracy with a random split versus a photograph-level split |
| `04_classifier_comparison.py train --stage photo`, then `--stage lopo` | Trains the five classifiers (similar-data and leave-one-plant-out runs) and saves their class probabilities |
| `04_classifier_comparison.py analyse` | Clearing rules on the saved probabilities |
| `05_gap_analyses.py` | Fault groups, label budget at a new plant, weighted cut-off |
| `07`–`12` | Checks and additional analyses requested in review |
| `02_second_dataset.py` | InfraredSolarModules to Schaefer transfer |
| `14_camera_ready_analyses.py` | Fault-rate sensitivity and confidence intervals |
| `15_reselect_settings.py` | Chooses each classifier's training setting for every held-out plant using only the other seven plants |
| `06_paper_figures.py`, `13_pipeline_figure.py` | Figures |

Training uses a GPU or Apple-silicon (MPS) device if available. Everything after training reads the saved probabilities and needs no GPU.

## Citation

If you use the code or the plant labels, please cite the paper (citation details to be added after publication) and the PVF-10 dataset paper.

## Licence

The code is released under the MIT licence (see `LICENSE`). The plant labels in `data/pvf10_plant_labels.csv` are derived from PVF-10 and follow its non-commercial research terms.
