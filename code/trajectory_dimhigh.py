"""
High-Dimensional Trajectory Visualization for Cycloid trajectory of EM iterations.

This module provides trajectory visualization for high-dimensional cases of the
cycloid trajectory of EM iterations, including theoretical trajectory curves and empirical
trajectory plotting in projected 2D space.

The theoretical analysis shows that (x^t, y^t) converges to the cycloid curve
of radius 1/pi, where e_1 is determined by theta^* and e_2 is determined by
each different theta^0. We project theta^t / |theta^*| on the plane 
span{theta^*, theta^t} and express the projected vector as x^t e_1 + y^t e_2.
"""

from EM_update import generate_theta, generate_data, EM_update, generate_pi
from typing import List
import numpy as np
from numpy import pi
from numpy import linspace
import matplotlib.pyplot as plt


def draw_trajectory_theoretical() -> None:
    """Draw theoretical trajectory curve for high-dimensional case using parametric cycloid equations."""
    # Parametric cycloid equations:
    # x = 1 - (1/π)(phi - sin phi)
    # y = (1/π)(1 - cos phi)
    # where phi is the parameter
    
    # Define the parameter range for phi
    phi = linspace(0, 2*pi, num=1000, endpoint=True)
    
    # Compute the cycloid coordinates
    x_cycloid = 1 - (1/pi) * (phi - np.sin(phi))
    y_cycloid = (1/pi) * (1 - np.cos(phi))
    
    # Plot the cycloid
    plt.plot(x_cycloid, y_cycloid, color='#FF6666', linewidth=2, 
             label=r'theoretical trajectory of $\theta^t$')
    
    # Plot the true parameter values
    plt.scatter(1, 0, facecolors='none', edgecolors='#FF0000', marker='*', s=60, zorder=2, \
        label=r'true value $\theta^*, -\theta^*$')
    plt.scatter(-1, 0, facecolors='none', edgecolors='#FF0000', marker='*', s=60, zorder=2)
    plt.axis('equal')
    plt.xlabel(r'horizontal component of $\theta^0$ ($\parallel \theta^*$)')
    plt.ylabel(r'vertical component of $\theta^0$ ($\perp \theta^*$)')


def draw_trajectory_empirical(list_theta: List, theta_star: List[float],
                              with_label: bool) -> None:
    """Draw empirical trajectory from EM iterations in projected 2D space.
    
    Args:
        list_theta: List of theta parameter updates.
        theta_star: True parameter vector.
        with_label: Whether to include labels in the plot.
    """
    norm_star = np.linalg.norm(theta_star)
    e1 = theta_star / norm_star
    e2 = list_theta[0] - (e1.T@list_theta[0])*e1
    e2 /= np.linalg.norm(e2)
    x_values, y_values = [], []
    for theta in list_theta:
        x = e1.T@theta / norm_star
        y = e2.T@theta / norm_star
        x_values.append(x)
        y_values.append(y)
    # Link adjecent points with lines
    label_init = r'initial value $\theta^0$' if with_label else None
    plt.scatter(x_values[0], y_values[0], facecolors='none', edgecolors='#3399FF', marker='o', s=30, label=label_init)
    for i in range(len(x_values)-1):
        label = r'empirical trajectory of $\theta^t$' if ((i == 0) and with_label) else None
        _ = plt.plot([x_values[i], x_values[i+1]], [y_values[i], y_values[i+1]], c='#99ccff',zorder=1, label=label)


def save_plot() -> None:
    """Save the high-dimensional trajectory plot."""
    plt.title(r'Trajectories of $\theta^t$ and $\theta^*$')
    plt.grid(color='gray', linestyle='dashed')
    plt.ylim([0, None])
    plt.legend(loc='upper left')
    plt.savefig('trajectory_dimhigh.png', bbox_inches='tight', dpi=300)
    plt.show()


if __name__ == "__main__":
    # generating data samples
    num_sample = 5000
    dimension = 50
    theta_star, pi_star = generate_theta(dimension, seed_theta=100),\
                            generate_pi(seed_pi=100)
    SNR, norm_star = 1e8, np.linalg.norm(theta_star)
    sigma = norm_star/SNR # almost no noise, SNR -> inf
    seed_data, seed_latent, seed_noise = 0, 0, 0
    X, Y = generate_data(num_sample, sigma,
                  seed_data, seed_latent, seed_noise,
                  theta_star, pi_star)
    # EM trials with different initial points theta0, pi0
    num_init = 60
    T = 100
    for i in range(num_init):
        # Generate different seed for each iteration using random
        np.random.seed(i)
        seed = np.random.randint(0, 2**32)
        with_label = (i == 0)
        theta0 = generate_theta(dimension, seed)
        pi0 = generate_pi(seed)
        # EM update
        list_theta, list_pi = EM_update(X, Y, sigma, T,
                                        theta0,pi0)
        draw_trajectory_empirical(list_theta, theta_star, with_label)
    draw_trajectory_theoretical()
    save_plot()
