"""
EM Update Rules of EM Algorithm for Two-component Symmetric Mixed Linear Regression (2MLR).

This module implements the Expectation-Maximization (EM) update rules for the
EM algorithm for 2MLR, including data generation, parameter updates, and error
calculation functions.
"""

import numpy as np
from typing import List, Tuple


def generate_pi(seed_pi: int) -> float:
    """Generate a random mixing weight parameter.
    
    Args:
        seed_pi: Random seed for reproducibility.
        
    Returns:
        A random float between 0 and 1 representing the mixing weight.
    """
    np.random.seed(seed_pi)
    return np.random.uniform(low=0, high=1)


def generate_theta2d(seed_theta: int, dimension: int = 2, bound: float = 5) -> List:
    """Generate a 2D theta parameter vector.
    
    Args:
        seed_theta: Random seed for reproducibility.
        dimension: Dimension of the parameter vector (default: 2).
        bound: Bound for uniform distribution sampling (default: 5).
        
    Returns:
        A list of random floats sampled from uniform distribution.
    """
    np.random.seed(seed_theta)
    return np.random.uniform(low=-bound, high=bound, size=dimension)


def generate_theta(d: int, seed_theta: int) -> List[float]:
    """Generate a high-dimensional theta parameter vector.
    
    Args:
        d: Dimension of the parameter vector.
        seed_theta: Random seed for reproducibility.
        
    Returns:
        A list of random floats sampled from multivariate normal distribution.
    """
    Mu = np.zeros(d)
    Sigma = np.eye(d)
    np.random.seed(seed_theta)
    theta = np.random.multivariate_normal(Mu, Sigma)
    return theta


def generate_data(N: int, sigma: float,
                  seed_data: int, seed_latent: int, seed_noise: int,
                  theta: List, pi: float) -> Tuple[List, List]:
    """Generate synthetic data for the EM algorithm.
    
    Args:
        N: Number of data samples to generate.
        sigma: Noise standard deviation.
        seed_data: Random seed for data generation.
        seed_latent: Random seed for latent variable generation.
        seed_noise: Random seed for noise generation.
        theta: True parameter vector.
        pi: True mixing weight.
        
    Returns:
        A tuple containing (X, Y) where X is the input data and Y is the output.
    """
    d = len(theta)
    Mu = np.zeros(d)
    Sigma = np.eye(d)
    # generate X
    np.random.seed(seed_data)
    X = np.random.multivariate_normal(Mu, Sigma, size=N)
    # generate e
    np.random.seed(seed_noise)
    e = np.random.normal(0, sigma, N)
    # generate z
    np.random.seed(seed_latent)
    z = np.sign(pi - np.random.rand(N))
    return X, z * (X @ theta) + e 


def EM_update(X: List, Y: List, 
              sigma: float,
              T: int,
              theta0: List[float],
              pi0: float) -> Tuple[List, List]:
    """Perform EM algorithm updates for T iterations.
    
    Args:
        X: Input data matrix.
        Y: Output data vector.
        sigma: Noise standard deviation.
        T: Number of EM iterations.
        theta0: Initial parameter vector.
        pi0: Initial mixing weight.
        
    Returns:
        A tuple containing (list_theta, list_pi) with parameter updates.
    """
    N = len(X)
    # inverse covariance of X
    H = np.linalg.inv(np.einsum('ij,ik->jk', X, X)/N)
    sq = sigma * sigma
    # update rule for theta, pi
    def update_theta(X, Y, theta, pi, sq, H) -> List[float]:
        """Update theta parameter using EM rule."""
        pi = np.clip(pi, np.finfo(float).eps, 1.-np.finfo(float).eps)
        v = np.arctanh(2*pi-1)
        vecs =  [(np.tanh((x.T@theta)*y/sq + v)*y)*x for x, y in zip(X, Y)]
        return H @ sum(vecs)/len(vecs)
    def update_pi(X, Y, theta, pi, sq) -> float:
        """Update pi parameter using EM rule."""
        pi = np.clip(pi, np.finfo(float).eps, 1.-np.finfo(float).eps)
        v = np.arctanh(2*pi-1)
        return 0.5 + 0.5 * np.mean([np.tanh((x.T@theta)*y/sq + v) for x, y in zip(X, Y)])
    # EM update
    list_theta, list_pi = [theta0], [pi0]
    for _ in range(T):
        theta, pi = list_theta[-1], list_pi[-1]
        list_theta.append(update_theta(X, Y, theta, pi, sq, H))
        list_pi.append(update_pi(X, Y, theta, pi, sq))
    return list_theta, list_pi
    
    
def justify_params(list_theta: List, list_pi: List, 
                   theta: List[float]) -> Tuple[List, List]:
    """Justify parameter signs to ensure consistent orientation.
    
    Args:
        list_theta: List of theta parameter updates.
        list_pi: List of pi parameter updates.
        theta: True parameter vector for reference.
        
    Returns:
        A tuple containing justified (list_theta, list_pi).
    """
    if theta.T@list_theta[-1] < 0:
        return [-t for t in list_theta], [1-p for p in list_pi]
    return list_theta, list_pi


def calc_error(list_theta: List, list_pi: List, 
               theta: List[float], pi: float) -> Tuple[List[float], List[float]]:
    """Calculate parameter estimation errors.
    
    Args:
        list_theta: List of theta parameter updates.
        list_pi: List of pi parameter updates.
        theta: True parameter vector.
        pi: True mixing weight.
        
    Returns:
        A tuple containing (theta_errors, pi_errors).
    """
    return [np.linalg.norm(t-theta) for t in list_theta], \
            [np.abs(p-pi) for p in list_pi]
