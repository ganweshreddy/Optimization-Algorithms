# Optimization for Engineers - Dr.Johannes Hild
# inexact Newton CG

# Purpose: Find xmin to satisfy norm(gradf(xmin))<=eps
# Iteration: x_k = x_k + t_k * d_k
# d_k starts as a steepest descent step and then CG steps are used to improve the descent direction until negative curvature is detected or a full Newton step is made.
# t_k results from Wolfe-Powell

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# x0: column vector in R ** n(domain point)
# eps: tolerance for termination. Default value: 1.0e-3
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# xmin: column vector in R ** n(domain point)

# Required files:
# dA = directionalHessApprox(f, x, d) from directionalHessApprox.py
# t = WolfePowellSearch(f, x, d) from WolfePowellSearch.py

# Test cases:
# myObjective = noHessianObjective()
# x0 = np.array([[-0.01], [0.01]])
# xmin = inexactNewtonCG(myObjective, x0, 1.0e-6, 1)
# should return
# xmin close to [[0.26],[-0.21]]

import numpy as np
import WolfePowellSearch as WP
import directionalHessApprox as DHA

def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def inexactNewtonCG(f, x0: np.array, eps=1.0e-3, verbose=0):

    if eps <= 0: # check for positive eps
        raise TypeError('range of eps is wrong!')

    if verbose: # print information
        print('Start inexactNewtonCG...') # print start

    countIter = 0 # counter for number of loop iterations
    x_k = x0.copy()  # Start at the given initial guess x0
    curv_fail=False
    # INCOMPLETE CODE STARTS, DO NOT FORGET TO WRITE A COMMENT FOR EACH LINE YOU WRITE
    while np.linalg.norm(f.gradient(x_k)) > eps:
        # Initializing variables for the inner CG loop
        x_j = x_k.copy()                # Temporary iterate within CG steps
        x_j_updated=False
        r_j = f.gradient(x_k)               # Compute the gradient at the current point
        d_j = -r_j                      # Start with steepest descent direction
        eta_k = min(0.5, np.sqrt(np.linalg.norm(r_j))) * np.linalg.norm(r_j)
        # Inner Conjugate Gradient loop to refine the Newton direction
        while np.linalg.norm(r_j) > eta_k:
            # Approximate the product of the Hessian and current direction
            d_A = DHA.directionalHessApprox(f, x_k, d_j)
            ro_j = np.dot(d_j.T, d_A)   # Compute curvature (directional second derivative)

            # If curvature is non-positive or too small, break: we’ve likely hit negative curvature
            if ro_j <= eps * np.linalg.norm(d_j)**2:
                curv_fail = True
                break
            x_j_updated=True
            # Compute step length in CG space
            t_j = np.linalg.norm(r_j)**2 / ro_j
            x_j = x_j + t_j * d_j         # Update the inner iterate
            r_old = r_j.copy()
            r_j = r_old + t_j * d_A       # Update residual

            # Compute the CG beta coefficient to combine directions
            beta_j = np.linalg.norm(r_j)**2 / np.linalg.norm(r_old)**2
            d_j = -r_j + beta_j * d_j     # Update the direction using CG formula

        # After CG loop, compute the overall direction of descent
        if not curv_fail and x_j_updated:
            d_k = x_j - x_k
        else:
            d_k = -f.gradient(x_k)

        # Perform line search to find step size satisfying Wolfe-Powell conditions
        t_k = WP.WolfePowellSearch(f, x_k, d_k)

        # Update the current iterate
        x_k = x_k + t_k * d_k
        countIter = countIter + 1
    # INCOMPLETE CODE ENDS
    
    if verbose: # print information
        stationarity = np.linalg.norm(f.gradient(x_k)) # store stationarity value
        print('inexactNewtonCG terminated after ', countIter, ' steps with norm of gradient =', stationarity) # print termination with stationarity value

    return x_k
