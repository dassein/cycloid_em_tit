"""
Mixing Weight Analysis for EM iterations of 2MLR.

This module analyzes the convergence behavior of mixing weights in
EM algorithm for 2MLR, including angle calculations, trajectory specification, and
experimental visualization.
"""

from EM_update import generate_theta, generate_data, EM_update, generate_pi
from typing import List, Tuple
import numpy as np
from numpy import arccos, pi
from numpy import sin, cos, array
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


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


def get_phi(theta: List[float], theta_star: List[float]) -> float:
    """Calculate the angle phi between theta and theta_star.
    
    Args:
        theta: Current parameter vector.
        theta_star: True parameter vector.
        
    Returns:
        The angle phi in radians.
    """
    return pi/2 - arccos(abs(angle(theta, theta_star)))
    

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
    """Run mixing weight convergence experiment.
    
    Args:
        pi_star: True mixing weight parameter.
        
    Returns:
        Tuple of (average phi angles, average pi values) across iterations.
    """
    # generating data samples
    num_sample = 5000
    dimension = 50
    theta_star= generate_theta(dimension, seed_theta=100)
    theta_star /= np.linalg.norm(theta_star)
    norm_star, SNR = np.linalg.norm(theta_star), 1e8
    sigma = norm_star/SNR # almost no noise, SNR -> inf
    seed_data, seed_latent, seed_noise = 0, 0, 0
    X, Y = generate_data(num_sample, sigma,
                  seed_data, seed_latent, seed_noise,
                  theta_star, pi_star)
    # specify the initial phi for theta0
    varphi0 = 0.3 
    # EM trials with different initial theta0, pi0
    num_init = 50
    T = 6 # number of iterations
    lists_phi, lists_pi = [], []
    f = lambda x: get_phi(x, theta_star)
    for i in range(num_init):
        # Generate different seed for each iteration using random
        np.random.seed(i)
        seed = np.random.randint(0, 2**32)
        theta0 = specify_theta(varphi0, theta_star, seed)
        pi0 = generate_pi(seed)
        # EM update
        list_theta, list_pi = EM_update(X, Y, sigma, T,
                                        theta0,pi0)
        lists_phi.append(array(list(map(f, list_theta))))
        lists_pi.append(array(list_pi))
    return sum(lists_phi)/num_init, sum(lists_pi)/num_init


def show_theory() -> None:
    """Display theoretical convergence line for infinite SNR."""
    plt.plot(np.linspace(0.,1.,num=10+1), 
             np.linspace(0.,1.,num=10+1), color='#FF6666', 
             label=r'SNR$\to\infty$: theoretical error of $||\pi^t-\pi^*||_1$')


def save_plot() -> None:
    """Save the mixing weight convergence plot."""
    plt.xlim([pow(0.1, 4), 1])
    plt.ylim([pow(0.1, 4), 1])
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'$\frac{\phi^{t-1}}{\pi}\cdot||\pi^*-\frac{1}{2}||_1$')
    plt.ylabel(r'$||\pi^t-\pi^*||_1$')
    plt.grid(color='gray', linestyle='dashed')
    plt.legend(loc='upper left')
    plt.savefig('mixingweight.png', bbox_inches='tight', dpi=300)
    plt.show()


if __name__ == "__main__":
    colors = ["#aab7e3", "#7990db", "#4064d9"]
    markers = ["v","^", "o"]
    for pi_star, c, m in list(zip(np.linspace(0.6, 1., num=3),colors,markers)):
        list_phi, list_pi = run_experiment(pi_star)
        plt.plot(np.abs((1/2-pi_star)*(1-list_phi[:-1]*2/pi)),
                 np.abs(list_pi[1:]-pi_star), "--", color=c, marker=m,
                 label=r"$\pi^\star=[{},{}]$"
                 .format(round(pi_star, 1), round(1.-pi_star,1)))
    show_theory()
    save_plot()
