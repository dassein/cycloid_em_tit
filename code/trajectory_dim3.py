"""
3D Trajectory Visualization for Cycloid trajectory of EM iterations.

This module provides 3D trajectory visualization for the cycloid trajectory of EM iterations,
including cycloid surface plotting and empirical trajectory visualization in 3D space.

The theoretical analysis shows that (x^t, y^t) converges to the cycloid curve
of radius 1/pi, where e_1 is determined by theta^* and e_2 is determined by
each different theta^0. We project theta^t / |theta^*| on the plane 
span{theta^*, theta^t} and express the projected vector as x^t e_1 + y^t e_2.
"""

from EM_update import generate_theta, generate_data, EM_update,generate_pi
from typing import List
import numpy as np
from numpy import sin, cos, mgrid
import matplotlib.pyplot as plt


def draw_trajectory_theoretical() -> None:
    """Draw theoretical cycloid surface for 3D case."""
    ax = plt.gca()
    ax.view_init(20, 145) 
    plot_cycloid(ax)
    plot_cube(ax)


def plot_cycloid(ax) -> None:
    """Plot the theoretical cycloid surface.
    
    Args:
        ax: 3D axes object for plotting.
    """
    r = 1/np.pi #radius
    u, v = mgrid[0:2*np.pi:80j, 0:2*np.pi:40j]
    x = 1 - r * (u- sin(u))
    y = r * (1- cos(u)) * cos(v)
    z = r * (1- cos(u)) * sin(v)
    cs = ax.plot_surface(x, y, z, color='#FF6666', alpha=0.3, linewidth=2, antialiased=False, rstride=1, cstride=1,
                         label=r'theoretical trajectory of $\theta^t$')
    cs._facecolors2d = cs._facecolor3d
    cs._edgecolors2d = cs._edgecolor3d
    ax.set_xlabel(r'horizontal component of $\theta^0$ ($\parallel \theta^*$)')
    ax.set_zlabel(r'vertical component of $\theta^0$ ($\perp \theta^*$)')


def plot_cube(ax) -> None:
    """Plot reference points and set up 3D cube boundaries.
    
    Args:
        ax: 3D axes object for plotting.
    """
    # draw theta^\star
    ax.scatter([1], [0], [0],facecolors='none', edgecolors='#FF0000', marker='*', s=60,zorder=2, \
       label=r'true value $\theta^*, -\theta^*$')
    ax.scatter([-1], [0], [0], facecolors='none', edgecolors='#FF0000', marker='*', s=60,zorder=2)
    # draw cube
    range_x, range_y, range_z = [-1, 1], [-1, 1], [-1, 1.5]
    ax.set_xlim(range_x)
    ax.set_ylim(range_y)
    ax.set_zlim(range_z)
    ax.set_ylabel(None)
    ax.set_box_aspect(aspect=(
        range_x[1]-range_x[0], 
        range_y[1]-range_y[0], 
        range_z[1]-range_z[0]))
    ax.set_xticks(np.arange(range_x[0], range_x[1]+0.1, 0.5))
    ax.set_yticks(np.arange(range_y[0], range_y[1]+0.1, 0.5))
    ax.set_zticks(np.arange(range_z[0], range_z[1]+0.1, 0.5))
    
def draw_trajectory_empirical(list_theta: List, theta_star: List[float],
                              with_label: bool) -> None:
    """Draw empirical 3D trajectory from EM iterations.
    
    Args:
        list_theta: List of theta parameter updates.
        theta_star: True parameter vector.
        with_label: Whether to include labels in the plot.
    """
    norm_star = np.linalg.norm(theta_star)
    e1 = theta_star / norm_star
    e2 = list_theta[0] - (e1.T@list_theta[0])*e1
    e2 /= np.linalg.norm(e2)
    x_values, y_values, z_values = [], [], []
    for theta in list_theta:
        x = e1.T@theta / norm_star
        z = e2.T@theta / norm_star
        y = np.linalg.norm(theta/norm_star - x*e1 - z*e2)
        x_values.append(x)
        y_values.append(y)
        z_values.append(z)
    ax = plt.gca()
    label_init = r'initial value $\theta^0$' if with_label else None
    ax.scatter([x_values[0]], [y_values[0]], [z_values[0]], facecolors='none', edgecolors='#3399FF', marker='o', s=30, label=label_init)
    label = r'empirical trajectory of $\theta^t$' if with_label else None
    _ = ax.plot(x_values, y_values, z_values, c='#99ccff',zorder=1, label=label) 

def save_plot() -> None:
    """Save the 3D trajectory plot."""
    plt.title(r'Trajectories of $\theta^t$ and $\theta^*$')
    plt.grid(color='gray', linestyle='dashed')
    plt.legend(loc='upper right')
    plt.savefig('trajectory_dim3.png', bbox_inches='tight', dpi=1200)
    plt.show()


if __name__ == "__main__":
    # generating data samples
    num_sample = 5000
    dimension = 3
    theta_star, pi_star = generate_theta(dimension, seed_theta=100),\
                            generate_pi(seed_pi=100)
    theta_star /= np.linalg.norm(theta_star)
    SNR, norm_star = 1e8, np.linalg.norm(theta_star)
    sigma = norm_star/SNR # almost no noise, SNR -> inf
    seed_data, seed_latent, seed_noise = 0, 0, 0
    X, Y = generate_data(num_sample, sigma,
                  seed_data, seed_latent, seed_noise,
                  theta_star, pi_star)
    # EM trials with different initial theta0, pi0
    num_init = 10
    T = 100
    plt.axes(projection='3d')
    for i in range(num_init):
        # Generate different seed for each iteration using random
        np.random.seed(i)
        seed = np.random.randint(0, 2**32)
        with_label = (i == 0)
        theta0 = generate_theta(dimension, seed)
        theta0 /= np.linalg.norm(theta0)
        pi0 = generate_pi(seed)
        # EM update
        list_theta, list_pi = EM_update(X, Y, sigma, T,
                                        theta0,pi0)
        draw_trajectory_empirical(list_theta, theta_star, with_label)
    draw_trajectory_theoretical()
    save_plot()
