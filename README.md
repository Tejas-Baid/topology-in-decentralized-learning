# Topology in Decentralized Learning

This project studies how the communication graph (the *topology*) affects decentralized
training. Workers train a shared model, each on its own mini-batches, and after every step
they average parameters with their neighbours through a gossip matrix. The question is how
the topology and the number of workers change the best learning rate and how fast training
converges.

The code builds on the reference implementation of the paper
[*Beyond spectral gap: The role of the topology in decentralized learning*](https://arxiv.org/abs/2206.03093)
(Vogels, Hendrikx, Jaggi, NeurIPS 2022), from
[epfml/topology-in-decentralized-learning](https://github.com/epfml/topology-in-decentralized-learning).
The paper argues that the spectral gap of a graph does not predict how well it performs in
learning. It shows that collaboration lets workers use *larger* learning rates than training
alone, and it measures topologies by their *effective number of neighbours* instead.

## What is in this repository

### From the original paper

| File | Purpose |
| --- | --- |
| [topologies.py](topologies.py) | Topologies (ring, star, torus, binary tree, hypercube, time-varying exponential, fully connected, …) and their gossip matrices. `scheme_for_string(name, num_workers)` builds one by name. |
| [random_walks.py](random_walks.py) | `effective_number_of_neighbors(scheme, gamma)`, the paper's measure of how well a topology averages. |
| [random_isotropic_quadratics.py](random_isotropic_quadratics.py) | Predicted convergence rate on the random quadratic toy problem (`random_quadratic_rate`). |
| [utils.py](utils.py) | Linear-algebra helpers (top eigenvalue, discrete Lyapunov solver). |
| [demo.py](demo.py) | Plots predicted convergence rate against learning rate for several topologies with 32 workers. |
| [deep-learning-experiments/](deep-learning-experiments/) | Decentralized SGD on CIFAR-10 (VGG-11, ResNet-20) and Fashion-MNIST (MLP). `train.py` is the training loop; `experiments/` holds the original grid-search launch scripts. |

### Added in this project

| File | Purpose |
| --- | --- |
| [ring_topology_example.py](ring_topology_example.py) | Walks through a ring topology with 8 workers: neighbours, gossip matrix, eigenvalues and spectral gap, effective neighbours, convergence rate, and comparison with other topologies. Produces [ring_topology_analysis.png](ring_topology_analysis.png). |
| [topology_analysis_guide.py](topology_analysis_guide.py) | `TopologyAnalyzer`, which runs the same seven-step analysis for any topology that `scheme_for_string` knows. |
| [topology_analysis_summary.md](topology_analysis_summary.md) | Written guide to that analysis procedure, with the ring results worked out. |
| [deep-learning-experiments/trial.py](deep-learning-experiments/trial.py) | Version of `train.py` that uses `torch.func.functional_call` and `torch.autograd` instead of the `pax` and `pyexr` libraries, so it runs on current PyTorch. |
| [deep-learning-experiments/train.py](deep-learning-experiments/train.py) | Original training loop, with comments explaining each step. The default config is VGG-11 on CIFAR-10. |
| `*.csv` | Training-loss logs from learning-rate sweeps (see [Data](#data)). |
| [analysis.ipynb](analysis.ipynb), [analysis2.ipynb](analysis2.ipynb), [analysis3.ipynb](analysis3.ipynb) | Analysis of the loss logs (see [Notebooks](#notebooks)). |

## Setup

Python 3.10 or newer is needed (the code uses `tuple[...]` type hints).

```bash
pip install -r requirements.txt            # torch, numpy, scipy, networkx, matplotlib
pip install torchvision pandas jupyter     # for the training script and the notebooks
```

## Usage

Theory and topology analysis, run from the repository root:

```bash
python demo.py                      # convergence rate vs learning rate, 6 topologies
python ring_topology_example.py     # full ring-topology walkthrough
python topology_analysis_guide.py   # step-by-step analysis procedure
```

From Python:

```python
from topologies import scheme_for_string
from random_walks import effective_number_of_neighbors
from random_isotropic_quadratics import random_quadratic_rate

scheme = scheme_for_string("Ring", num_workers=16)
print(effective_number_of_neighbors(scheme, gamma=0.9))
print(random_quadratic_rate(scheme, zeta=50, learning_rate=0.1))
```

Decentralized training. Settings are in the `config` dictionary at the top of the script
(model, task, topology, number of workers, learning rate, epochs):

```bash
cd deep-learning-experiments
python trial.py
```

Datasets download into `$DATA/data`. The script creates one CUDA stream per worker, so it
needs a GPU. The launch scripts in `experiments/` rely on EPFL's internal `jobmonitor` and
MongoDB setup and do not run as they are.

## Data

Every CSV has the columns `avg_loss`, `learning_rate` and `num_workers`, plus either `epoch`
or `step number`. Learning rates are spaced logarithmically from 0.01 to 1.0. The scripts
that produced these logs are not in this repository.

| File | Worker counts | Length |
| --- | --- | --- |
| `avg_loss_log-2.csv` | 1, 2 | 10 epochs |
| `avg_loss_log3.csv` | 2, 4 | 10 epochs |
| `avg_loss_log5.csv` | 4, 8 | 10 epochs |
| `avg_loss_log6-2.csv` | 16, 32 | 10 epochs (extra learning rates between 0.01 and 0.02) |
| `combined_avg_loss_logs.csv` | 2, 4, 8, 16, 32 | 10 epochs |
| `combined_avg_loss_logs2.csv` | 1, 2, 4, 8 | 10 epochs |
| `avg_loss_log_long1.csv` | 2, 4, 8, 16, 32 | up to 56,200 steps, logged every 100 steps |

## Notebooks

The notebooks read the CSVs from the repository root, so start Jupyter there.

- **analysis.ipynb** looks at the 10-epoch sweeps: the minimum loss for each
  (workers, learning rate) pair, the best learning rate per epoch and worker count, loss
  curves, and how many steps each worker count needs to reach a loss threshold.
- **analysis2.ipynb** uses the long run (`avg_loss_log_long1.csv`) for 2, 4, 8 and 16 workers.
  It plots loss against learning rate at fixed steps (500 to 7,000) and gives tables of steps
  needed to reach losses of 0.4, 0.3 and 0.25.
- **analysis3.ipynb** is the same analysis for 2, 4 and 8 workers, extended to 14,000 steps.

### Result so far

In `combined_avg_loss_logs.csv`, at the last logged epoch, the learning rate with the lowest
loss grows as workers are added:

| Workers | Best learning rate | Loss |
| --- | --- | --- |
| 2 | 0.046 | 0.168 |
| 4 | 0.129 | 0.175 |
| 8 | 0.215 | 0.201 |
| 16 | 0.215 | 0.227 |
| 32 | 0.215 | 0.287 |

This matches the paper: collaboration allows larger learning rates. Within 10 epochs the
lowest loss is reached with fewer workers.

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{vogels2022beyond,
  author    = {Thijs Vogels and Hadrien Hendrikx and Martin Jaggi},
  title     = {Beyond spectral gap: The role of the topology in decentralized learning},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022},
  eprint    = {2206.03093},
  archivePrefix = {arXiv},
}
```
