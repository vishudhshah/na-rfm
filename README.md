# Reproducing NA-RFM on CIFAR-10: Noise Alignment, RFM Activation Steering, and Label Accuracy

**Author:** Vishudh Shah, DSC 180A Section D32, UC San Diego, Fall 2026<br>
**Mentor:** Prof. Yusu Wang

## Overview

This repository holds my Quarter 1 capstone work for DSC 180A.
It is a copy of the paper's code ([NA-RFM](https://github.com/isotrivial/na-rfm)), with the course starter, my replication driver scripts, and my experiments and report added on top.

What I did:
- Ran the paper's starter notebook end to end for cars: noise alignment's two Gaussian denoisers, the RFM direction, the paper's smoke test, and 64 cars with accuracy, FID and time.
- Built the offline parts for all ten classes: 1,000 class-conditional PCA directions plus one full-data PCA per class, and one RFM direction per class from block 9 activations at noise level t = 93 (fit AUCs 0.858 to 0.955).
- Replicated five rows of the paper's Table 2 at 256 images per class.
- Evaluated the NA-only guidance strength at λ of 3 and 8.
- Evaluated every row with a frozen ConvNeXt-Tiny classifier (accuracy) and per-class FID against the class's 6,000 CIFAR-10 training images.

Beyond the starter notebook, which demonstrates the method on 64 car images, I wrote the two resumable driver scripts that generalize it to all ten classes and every setting in Table 2.
The replication covers the paper's full 2,048-image NA-RFM row (95.8% accuracy, FID 45.5, against the paper's 96.6% and 41.4) and a denser noise-alignment sweep.
The sweep adds λ of 1, 2 and 4 on top of the Table 2 rows at 3 and 8; accuracy climbs from 10.0% unguided to 79.8% at λ of 8 while FID bottoms out at 91.0 near λ of 3.
The report also goes past the headline numbers: it decomposes the noise-alignment gain per class against RFM direction quality and examines the FID sample-count effect.

The report is at [`report/report.pdf`](report/report.pdf).

## Repository structure

| Path | Contents |
| :--- | :--- |
| `dsc180-d32-narfm-cifar10-starter/` | The course starter notebook and its README |
| `report/` | LaTeX source `report.tex`, figures, tables, bibliography, style files and the compiled `report.pdf` |
| `section5_driver.py` | Resumable driver for all offline parts, the five 256-image rows, evaluation and timing |
| `section5_extra.py` | Resumable driver for the 2,048-image NA-RFM row and the λ sweep |
| `AI_USE.md` | How AI tools were used |
| `na_rfm/`, `pca/`, `repro/`, `configs/`, `tests/`, ... | The paper's original code, unchanged |

## Setup

I ran everything on UCSD's DSMLP in the default environment.
Any recent Python with `torch`, `torchvision`, `numpy`, `matplotlib` and `scipy` should also work; the starter notebook installs the rest with pip.

| Job | Hardware | Time (GTX 1080 Ti) |
| :--- | :--- | :--- |
| Offline parts (filters and RFM directions, ten classes) | GPU | under an hour |
| Five 256-image rows with evaluation | GPU | about 4 hours |
| 2,048-image NA-RFM row plus the λ sweep | GPU | about 4 hours |

Sampling is the bottleneck: NA-only takes about 0.192 s per image and NA-RFM about 0.325 s per image at batch size 64.
Both driver scripts are resumable: they write every class and evaluation to disk as they go and skip outputs that already exist.
This survived a pod preemption mid-run; the replacement pod resumed without losing a single completed class.

## Data

| What | Source | Used by |
| :--- | :--- | :--- |
| Pretrained unconditional CIFAR-10 diffusion model (`openai_cifar10.pt`) | [Training-Free Guidance](https://github.com/YWolfeee/Training-Free-Guidance), as set up by the paper's repo | all sampling |
| CIFAR-10 training images, one directory per class (6,000 each) | the starter notebook's download | FID references |
| Frozen ConvNeXt-Tiny classifier | Hugging Face, loaded by the evaluation code | accuracy |

## Reproducing figures and tables

The driver scripts expect the paper's repo at `~/private/dsc180-starter/na-rfm` on the DSMLP pod, next to `cifar10/train_by_class`.
To run the starter, open `dsc180-d32-narfm-cifar10-starter/narfm_cifar10_starter.ipynb` and run all cells.

| Report item | How to produce it | Output |
| :--- | :--- | :--- |
| Table 2 rows at 256 images per class | `python section5_driver.py` | `results_section5/summary.json`, `report/table/main_results.tex` |
| Timing comparison | `python section5_driver.py` | `results_section5/timing.json`, `report/table/timing.tex` |
| Per-class accuracy and FID | `python section5_driver.py` | `report/table/per_class_acc.tex`, `report/table/per_class_fid.tex` |
| NA-RFM at 2,048 images per class and the λ sweep | `python section5_extra.py` | `results_section5/na_rfm_2048/`, `results_section5/na_only_lam1/` to `na_only_lam4/` |
| Sample grids | produced by both scripts | `report/figure/grid_*.png` |
| λ sweep figure | `python section5_extra.py` | `report/figure/lambda_sweep.png` |

To rebuild the report, run `latexmk -lualatex report.tex` inside `report/`.

## A note on FID

Every FID in this project uses 256 or 2,048 generated images per class against that class's 6,000 CIFAR-10 training images, so the values are much higher than the paper's Table 2.
I only compare runs at equal sample counts.

## AI use

I used [Hermes Agent](https://github.com/NousResearch/hermes-agent) with GLM 5.3 Flash to help me understand the NA-RFM paper and code, adapt and debug the driver scripts, recover from pod preemptions on DSMLP, build the report's tables and figures from the saved results, and polish the report's language from my own drafts.
I made the experimental design, the first drafts, the result interpretations and all final decisions myself.
See [`AI_USE.md`](AI_USE.md) for the full summary, representative prompts and how results were validated.

## Credits and license

The NA-RFM code is by the paper's authors (Wang, Belkin and Wang, ICML 2026), released under the MIT license (see [`LICENSE`](LICENSE)).
The CIFAR-10 starter notebook is DSC 180A course material.
The diffusion checkpoints and baseline Training-Free Guidance setup are provided by the [TFG project](https://github.com/YWolfeee/Training-Free-Guidance).
