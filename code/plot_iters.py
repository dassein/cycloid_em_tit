"""
Plotting convergence of EM iterations.

This module provides visualization of convergence of regression parameters and mixing weights in EM iterations,
including distance calculations, error tracking.
"""

from EM_update import generate_theta, generate_data, EM_update, generate_pi,\
    justify_params, calc_error
import numpy as np
from numpy import sin, cos, array
from typing import List, Tuple
import matplotlib.pyplot as plt


def specify_theta(phi: float, theta_star: List[float], seed: int) -> List[float]:
    """Specify initial theta with given angle phi from theta_star.
    
    Args:
        phi: Desired angle from theta_star.
        theta_star: True parameter vector.
        seed: Random seed for reproducibility.
        
    Returns:
        Initial theta vector with specified angle.
    """
    d, e1 = len(theta_star), theta_star / np.linalg.norm(theta_star)
    theta0 = generate_theta(d, seed)
    theta0 -= (theta0.T @ e1)*e1
    theta0 /= np.linalg.norm(theta0)
    return sin(phi)*theta_star + cos(phi)*theta0


def run_experiment(pi_star: float) -> Tuple[List, List]:
    """Run parameter convergence experiment.
    
    Args:
        pi_star: True mixing weight parameter.
        
    Returns:
        Tuple of (average theta distances, average pi errors) across iterations.
    """
    # generating data samples
    num_sample = 5000
    dimension = 50
    theta_star= generate_theta(dimension, seed_theta=100)
    theta_star /= np.linalg.norm(theta_star)
    norm_star, SNR = np.linalg.norm(theta_star), 1e6
    sigma = norm_star/SNR # almost no noise, SNR -> inf
    seed_data, seed_latent, seed_noise = 0, 0, 0
    X, Y = generate_data(num_sample, sigma,
                  seed_data, seed_latent, seed_noise,
                  theta_star, pi_star)
    # specify the initial phi for theta0
    varphi0 = 0.3
    # EM trials with different initial theta0, pi0
    num_init = 50
    T = 10 # number of iterations
    lists_dists_theta, lists_errs_pi = [], []
    for i in range(num_init):
        # Generate different seed for each iteration using random
        np.random.seed(i)
        seed = np.random.randint(0, 2**32)
        theta0 = specify_theta(varphi0, theta_star, seed)
        pi0 = generate_pi(seed)
        # EM update
        list_theta, list_pi = EM_update(X, Y, sigma, T,
                                        theta0,pi0)
        list_theta, list_pi = justify_params(list_theta, list_pi, theta_star)
        dists_theta, errs_pi = calc_error(list_theta, list_pi, theta_star, pi_star)
        lists_dists_theta.append(array(dists_theta))
        lists_errs_pi.append(array(errs_pi))
    return sum(lists_dists_theta)/num_init, sum(lists_errs_pi)/num_init


def draw_thetas(list_theta: List, theta: List[float]) -> None:
    """Draw 2D scatter plot of theta trajectory.
    
    Args:
        list_theta: List of theta parameter updates.
        theta: True parameter vector for reference.
    """
    x_values, y_values = [t[0] for t in list_theta],\
                        [t[1] for t in list_theta]
    # Create the scatter plot
    plt.xlim([-1.1, 1.1])
    plt.ylim([-1.1, 1.1])
    plt.scatter(theta[0], theta[1], c='red', marker='o', s=50)
    plt.scatter(x_values, y_values)
    plt.axis('equal')
    # Link adjecent points with lines
    for i in range(len(x_values)-1):
        plt.plot([x_values[i], x_values[i+1]], [y_values[i], y_values[i+1]], c='blue')
    # Set the axis labels and title
    plt.xlabel(r'1st component of $\theta\in \mathbb{R}^d$')
    plt.ylabel(r'2nd component of $\theta\in \mathbb{R}^d$')
    plt.title(r'Scatter plot with $\theta^t$ and $\theta^*$')
    plt.grid()
    # Show the plot
    plt.show()


def save_plot(ax1, ax2) -> None:
    """Save the iteration convergence plot.
    
    Args:
        ax1: First subplot for theta errors.
        ax2: Second subplot for pi errors.
    """
    ax1.set_title(r"Iterations vs Errors $||\theta^t-\theta^*||_2$ and $||\pi^t-\pi^*||_1$")
    ax1.set_ylim([pow(0.1, 8), 2.5])
    ax1.set_yscale('log')
    ax1.set_ylabel(r'$||\theta^t-\theta^*||_2$')
    ax1.legend(loc='lower left')
    ax1.grid()
    ax2.set_ylim([pow(0.1, 8), 1])
    ax2.set_yscale('log')
    ax2.set_xlabel(r'iteration $t$')
    ax2.set_ylabel(r'$||\pi^t-\pi^*||_1$')
    ax2.legend(loc='lower left')
    ax2.grid()
    plt.savefig("dists.png", bbox_inches='tight', dpi=600)
    plt.show()


if __name__ == "__main__":
    colors = ["#99ccff", "#3399ff", "#0066cc", "#004c99"] #["#aab7e3", "#7990db", "#4064d9"]
    markers = ["s", "v", "^","o"]
    fig = plt.figure()
    ax1 = plt.subplot(2, 1, 1)
    ax2 = plt.subplot(2, 1, 2)
    for pi_star, c, m in list(zip([0.5, 0.7, 0.8, 1-1e-6],colors,markers)):
        dists_theta, errs_pi = run_experiment(pi_star)
        ax1.plot(range(len(dists_theta)),
                 dists_theta, "--", color=c, marker=m,
                 label=r"$\pi^\star=[{},{}]$"
                 .format(round(pi_star, 1), round(1.-pi_star,2)))
        ax2.plot(range(len(errs_pi)),
                 errs_pi, "--", color=c, marker=m,
                 label=r"$\pi^\star=[{},{}]$"
                 .format(round(pi_star, 1), round(1.-pi_star,2)))
    save_plot(ax1, ax2)
