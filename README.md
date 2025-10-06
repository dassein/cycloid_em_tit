This repository contains the code used for reproducing the experimental results in our manuscript submitted to IEEE Transactions on Information Theory.


### Setup

Required libraries: [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/)

Clone the repository:

```sh
git clone https://github.com/dassein/cycloid_em_tit.git
cd cycloid_em_tit/code
```

## Experiments

Detailed instructions on how to reproduce the experiments from the paper.

### Experiment 1: Cycloid Trajectory of EM Iterations

To validate the Cycloid trajectories of EM iterations when $d=2, 3, 50$, use the following commands:

```sh
python trajectory_dim2.py
python trajectory_dim3.py
python trajectory_dimhigh.py
```

The results are shown in the figure below.

<p align="center">
  <img src="trajectory_dim2.png" alt="d=2" width="35%">
  <img src="trajectory_dim3.png" alt="d=3" width="25.4%">
  <img src="trajectory_dimhigh.png" alt="d=50" width="35%">
</p>

### Experiment 2: Superlinear Convergence for 2 Mixtures

To show the super-linear convergence under high SNR regimes, use the following command:

```sh
python superlinear.py
```

The convergence curves are shown below. The slopes of lines at different SNR values consistently hover around 2 when the sub-optimality angle is large enough. 
![superlinear](superlinear.png)

### Experiment 3: Error of Mixing Weights and Angle

To demonstrate the linear correlation between the error of mixing weights and the angle, use the following command:

```sh
python mixingweight.py
```

The experimental results are depicted in the following figure.
![mixingweight](mixingweight.png)

### Experiment 4: Comparison with Different Mixing Weights

To show that the EM update for regression parameters is independent of the true mixing weights, and that the final error in mixing weights depends on the error in regression parameters and true mixing weights, use the following command:

```sh
python plot_iters.py
```

The experimental results align with our theoretical analysis, see the figure below.
![dists](dists.png)
