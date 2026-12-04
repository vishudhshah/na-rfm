# DSC 180 · D32 · Replicating our paper's CIFAR-10 experiment: the starter

One notebook, `narfm_cifar10_starter.ipynb`. It installs our paper's code (na-rfm, with the TFG code it builds on),
downloads the CIFAR-10 diffusion model and CIFAR-10, and runs every step of the method once, for cars:
1. noise alignment's two Gaussian denoisers
2. the RFM direction
3. the paper's smoke test
4. 64 cars, unguided and with NA-RFM, with accuracy, FID and time

Its last section lists the replication, which is the assignment.

## Coding assignment, due Friday, November 13

First, finish your checkpoint, due this Friday, November 6. Then run the notebook on a GPU (DSMLP or Colab) and do
the replication in its section 5:
- the offline parts for all ten classes
- five rows of the paper's Table 2 at 256 images per class
- a table next to Table 2, sample grids, and a paragraph on what matches and what does not

`Nov_4_assignment.pdf` has the rest of the assignment, for this week and next, and what to submit.

## Run

Open the notebook on a GPU and run all cells. On Colab nothing else is needed. Elsewhere it needs Python 3.10 or
later with `torch`, `torchvision`, `numpy`, `matplotlib` and `git`; the first cell installs the rest with pip.
