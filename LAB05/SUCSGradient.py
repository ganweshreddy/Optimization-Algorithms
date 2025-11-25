# Optimization for Engineers - Dr.Johannes Hild
# scaled unit central simplex gradient

# Purpose: Approximates gradient of f on a scaled unit central simplex

# Input Definition:
# f: objective class with methods .objective()
# x: column vector in R ** n(domain point)
# h: simplex edge length
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# grad_f_h: simplex gradient
# stenFail: 0 by default, but 1 if stencil failure shows up

# Required files:
# < none >

# Test cases:
# myObjective = multidimensionalObjective()
# x = np.array([[1.02614],[0],[0],[0],[0],[0],[0],[0]], dtype=float)
# h = 1.0e-6
# myGradient = SUCSGradient(myObjective, x, h)
# should return
# myGradient close to [[0],[0],[0],[0],[0],[0],[0],[0]]


import numpy as np


def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def SUCSGradient(f, x: np.array, h: float, verbose=0):

    if verbose: # print information
        print('Start SUCSGradient...') # print start

    grad_f_h = x.copy() # initialize simplex gradient of f

    # INCOMPLETE CODE STARTS
    n = x.shape[0]  # Get dimension of input vector x.
    grad_f_h = np.zeros_like(x) # zero vector for storing the gradient.
    for j in range(n):  # Loop over each dimension of x to compute partial derivatives
        ej = np.zeros_like(x)  # unit vector in direction j
        ej[j, 0] = 1  # Set the j-th component to 1
        f_plus = f.objective(x + h * ej) # Evaluate function at plus
        f_minus = f.objective(x - h * ej)  # Evaluate function at minus
        grad_f_h[j, 0] = (f_plus - f_minus) / (2 * h)  # Approximate derivative using central difference formula
    # INCOMPLETE CODE ENDS

    if verbose: # print information
        print('SUCSGradient terminated with gradient =', grad_f_h) # print termination

    return grad_f_h


def SUCSStencilFailure(f, x: np.array, h: float, verbose=0):

    if verbose: # print information
        print('Check for SUCSStencilFailure...') # print start of check

    stenFail = 1 # initialize stencil failure with true

    # INCOMPLETE CODE STARTS, DO NOT FORGET TO WRITE A COMMENT FOR EACH LINE YOU WRITE
    n = x.shape[0]  # Get dimension of x
    fx = f.objective(x)  # Evaluate function at x

    for j in range(n):  # Loop over each direction to check for stencil failure
        ej = np.zeros_like(x)  #unit vector in the j-th direction
        ej[j, 0] = 1
        try:
            f_plus = f.objective(x + h * ej)  ## Evaluate function at plus
            f_minus = f.objective(x - h * ej)  # Evaluate function at minus
        except Exception:
            return 1  # Any evaluation error is stencil failure
        # Fail if f_plus/f_minus not finite
        if np.isnan(f_plus) or np.isnan(f_minus) or np.isinf(f_plus) or np.isinf(f_minus):
            return 1
        # If ANY direction leads to a lower (strictly) function value, no failure
        if (f_plus < fx) or (f_minus < fx):
            stenFail = 0  # Stencil is OK in at least one direction

    # INCOMPLETE CODE ENDS
    
    if verbose: # print information
        print('SUCSStencilFailure check returns ', stenFail) # print termination

    return stenFail
