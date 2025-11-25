# Optimization for Engineers - Dr.Johannes Hild
# Wolfe-Powell line search

# Purpose: Find t to satisfy f(x+t*d)<=f(x) + t*sigma*gradf(x).T@d
# and gradf(x+t*d).T@d >= rho*gradf(x).T@d

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# x: column vector in R ** n(domain point)
# d: column vector in R ** n(search direction)
# sigma: value in (0, 1 / 2), marks quality of decrease. Default value: 1.0e-3
# rho: value in (sigma, 1), marks quality of steepness. Default value: 1.0e-2
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# t: t is set, such that t satisfies both Wolfe - Powell conditions

# Required files:
# < none >

# Test cases:
# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# x = np.array([[-1.01], [1]])
# d = np.array([[1], [1]])
# sigma = 1.0e-3
# rho = 1.0e-2
# t = WolfePowellSearch(myObjective, x, d, sigma, rho, 1)
# should return t=1

# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# x = np.array([[-1.2], [1]])
# d = np.array([[0.1], [1]])
# sigma = 1.0e-3
# rho = 1.0e-2
# t = WolfePowellSearch(myObjective, x, d, sigma, rho, 1)
# should return t=16

# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# x = np.array([[-0.2], [1]])
# d = np.array([[1], [1]])
# sigma = 1.0e-3
# rho = 1.0e-2
# t = WolfePowellSearch(myObjective, x, d, sigma, rho, 1)
# should return t=0.25

import numpy as np


def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def WolfePowellSearch(f, x: np.array, d: np.array, sigma=1.0e-3, rho=1.0e-2, verbose=0):
    fx = f.objective(x) # store objective
    f.gradx = f.gradient(x) # store gradient
    descent = f.gradx.T @ d # store descent value

    if descent >= 0: # if not a descent direction
        raise TypeError('descent direction check failed!')

    if sigma <= 0 or sigma >= 0.5: # if sigma is out of range
        raise TypeError('range of sigma is wrong!')

    if rho <= sigma or rho >= 1: # if rho does not fit to sigma
        raise TypeError('range of rho is wrong!')

    if verbose: # print information
        print('Start WolfePowellSearch...') # print start

    def W1(t):                                        
        return f.objective(x + t * d) <= f.objective(x) + sigma * t * f.gradient(x).T @ d

    def W2(t): # Curvature condition
        return f.gradient(x + t * d).T @ d >= rho * f.gradient(x).T @ d

    t = 1    # Initial step size

    if not W1(t): # If W1 fails, start backtracking
        t = t / 2
        while not W1(t):
            t = t / 2
        t_minus = t     # Lower bound of valid interval
        t_plus = 2 * t  # Upper bound just outside valid range

    elif W2(t):    # If both W1 and W2 hold, accept t
        return t

    else:  # Otherwise expand t until W1 fails
        t = 2 * t
        while W1(t):
            t = 2 * t
        t_minus = t / 2
        t_plus = t

    t = t_minus     # Begin bisection between t− and t+
    while not W2(t):
        t = (t_minus + t_plus) / 2     # Midpoint
        if W1(t):
            t_minus = t   # Satisfies W1,increase lower bound
        else:
            t_plus = t   # Fails W1,decrease upper bound
    t = t_minus

    # INCOMPLETE CODE ENDS

    if verbose:   # print information
        xt = x + t * d   # store solution point
        fxt = f.objective(xt) # get its objective
        gradxt = f.gradient(xt) # get its gradient
        print('WolfePowellSearch terminated with t=', t) # print terminatin and step size
        print('Wolfe-Powell: ', fxt, '<=', fx+t*sigma*descent, ' and ', gradxt.T @ d, '>=', rho*descent) # print Wolfe-Powell checks

    return t
