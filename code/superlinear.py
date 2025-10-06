"""
Superlinear Convergence Analysis for Sub-optimality Angle phi.

This module analyzes the superlinear convergence properties of the sub-optimality angle phi,
which is defined as the two times the angle between the current parameter vector theta^t and the true parameter vector theta^*,
i.e., phi^t = 2*arccos(abs(angle(theta^t, theta^*))).
"""

from EM_update import generate_theta, generate_data, EM_update, generate_pi
from typing import List, Tuple
import numpy as np
from numpy import arccos, pi
from numpy import sin, cos, square, array
import matplotlib.pyplot as plt


def angle(vec1: List[float], vec2: List[float]) -> float:
    """Calculate the cosine of the angle between two vectors.
    
    Args:
        vec1: First vector.
        vec2: Second vector.
        
    Returns:
        The cosine of the angle between the vectors.
    """
    norm1, norm2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
    return vec1.T@vec2 / (norm1*norm2)


def get_varphi(theta: List[float], theta_star: List[float]) -> float:
    """Calculate the angle varphi between theta and theta_star.
    
    Args:
        theta: Current parameter vector.
        theta_star: True parameter vector.
        
    Returns:
        The angle varphi in radians.
    """
    return pi/2 - arccos(abs(angle(theta, theta_star)))

def get_phi(theta: List[float], theta_star: List[float]) -> float:
    """Calculate the angle phi between theta and theta_star.
    
    Args:
        theta: Current parameter vector.
        theta_star: True parameter vector.
        
    Returns:
        The angle phi in radians.
    """
    return 2*arccos(abs(angle(theta, theta_star)))



def specify_theta(varphi: float, theta_star: List[float], seed: int) -> List[float]:
    """Specify initial theta with given angle varphi from theta_star.
    
    Args:
        varphi: Desired angle from theta_star.
        theta_star: True parameter vector.
        seed: Random seed for reproducibility.
        
    Returns:
        Initial theta vector with specified angle.
    """
    d, e1 = len(theta_star), theta_star / np.linalg.norm(theta_star)
    theta0 = generate_theta(d, seed)
    theta0 -= (theta0.T @ e1)*e1
    theta0 /= np.linalg.norm(theta0)
    return sin(varphi)*theta_star + cos(varphi)*theta0


def superlinear_theta(list_theta: List, theta_star: List[float]) -> List[float]:
    """Map theta trajectory to superlinear convergence space.
    
    Args:
        list_theta: List of theta parameter updates.
        theta_star: True parameter vector.
        
    Returns:
        List of mapped varphi values for superlinear analysis.
    """
    list_map = []
    for theta in list_theta:
        phi = get_phi(theta, theta_star)
        list_map.append(phi/pi)
    return array(list_map)
    

def run_experiment(SNR: float) -> Tuple[List, List]:
    """Run superlinear convergence experiment.
    
    Args:
        SNR: Signal-to-noise ratio for the experiment.
        
    Returns:
        Average mapped varphi values across multiple initializations.
    """
    # generating data samples
    num_sample = 5000
    dimension = 50
    theta_star, pi_star = generate_theta(dimension, seed_theta=100),\
                            generate_pi(seed_pi=100)
    theta_star /= np.linalg.norm(theta_star)
    norm_star = np.linalg.norm(theta_star)
    sigma = norm_star/SNR # almost no noise, SNR -> inf
    seed_data, seed_latent, seed_noise = 0, 0, 0
    X, Y = generate_data(num_sample, sigma,
                  seed_data, seed_latent, seed_noise,
                  theta_star, pi_star)
    # specify the initial varphi for theta0
    varphi0 = (pi - 1.4)/2
    # EM trials with different initial theta0, pi0
    num_init = 50
    T = 4 # number of iterations
    lists_map = []
    for i in range(num_init):
        # Generate different seed for each iteration using random
        np.random.seed(i)
        seed = np.random.randint(0, 2**32)
        theta0 = specify_theta(varphi0, theta_star, seed)
        pi0 = generate_pi(seed)
        # EM update
        list_theta, _ = EM_update(X, Y, sigma, T,
                                        theta0,pi0)
        lists_map.append(superlinear_theta(list_theta, theta_star))
    return sum(lists_map)/len(lists_map)
    
def show_theory() -> None:
    """Display theoretical lower bound for superlinear convergence."""
    plt.plot(np.linspace(1e-4,1.,num=10+1), 
             square(np.linspace(1e-4,1.,num=10+1)), color='#FF6666', 
             label=r'SNR$\to\infty$: theoretical population-level bound')
    
def save_plot() -> None:
    """Save the superlinear convergence plot."""
    plt.xlim([pow(0.1, 3), 1])
    plt.ylim([pow(0.1, 6), 1])
    plt.xscale('log')
    plt.yscale('log')
    plt.ylabel(r'$\phi^t/\pi$')
    plt.xlabel(r'$\phi^{t-1}/\pi$')
    plt.grid(color='gray', linestyle='dashed')
    plt.legend(loc='upper left')
    plt.savefig('superlinear.png', bbox_inches='tight', dpi=300)
    plt.show()


if __name__ == "__main__":
    colors = ["#aab7e3", "#7990db", "#4064d9"]
    markers = ["v","^", "o"]
    for lgSNR, c, m in list(zip(range(4, 6+1),colors,markers)):
        SNR = pow(10., lgSNR)
        list_map = run_experiment(SNR)
        plt.plot(list_map[:-1],list_map[1:], "--", color=c, marker=m,
                 label=r"SNR=$10^{}$".format(lgSNR))
    show_theory()
    save_plot()
