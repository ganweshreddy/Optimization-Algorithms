# Optimization for Engineers - Dr.Johannes Hild
# projected BFGS descent

# Purpose: Find xmin to satisfy norm(xmin - P(xmin - gradf(xmin)))<=eps
# Iteration: x_k = P(x_k + t_k * d_k)
# d_k is the reduced BFGS direction. If a descent direction check fails, d_k is set to steepest descent and the BFGS matrix is reset.
# t_k results from projected backtracking

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# P: box projection class with method .project() and .activeIndexSet()
# x0: column vector in R ** n(domain point)
# eps: tolerance for termination. Default value: 1.0e-3
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# xmin: column vector in R ** n(domain point)

# Required files:
# d = PrecCGSolver(A,b) from PrecCGSolver.py
# t = projectedBacktrackingSearch(f, P, x, d) from projectedBacktrackingSearch.py

# Test cases:
# p = np.array([[1], [1]])
# myObjective = simpleValleyObjective(p)
# a = np.array([[1], [1]])
# b = np.array([[2], [2]])
# myBox = projectionInBox(a, b)
# x0 = np.array([[2], [2]], dtype=float)
# eps = 1.0e-3
# xmin = projectedBFGSDescent(myObjective, myBox, x0, eps, 1)
# should return xmin close to [[1],[1]]

import numpy as np
import projectedBacktrackingSearch as PB
import PrecCGSolver as PCG


def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def projectedBFGSDescent(f, P, x0: np.array, eps=1.0e-3, verbose=0):

    if eps <= 0: # check for positive eps
        raise TypeError('range of eps is wrong!')

    if verbose: # print information
        print('Start projectedBFGSDescent...') # print start

    countIter = 0 # counter for number of loop iterations
    xp = P.project(x0) # initialize with projected starting point

    # INCOMPLETE CODE STARTS, DO NOT FORGET TO WRITE A COMMENT FOR EACH LINE YOU WRITE
    # Get problem dimension
    n = xp.shape[0]

    # Identity matrix of size n for initializing Hk
    E = np.eye(n)

    # Initialize Hk as identity (approximation to reduced Hessian)
    Hk = E

    # Get active set at starting point
    Ak = P.activeIndexSet(xp)

    # Main loop: Stop when projected gradient stationarity is below eps
    while np.linalg.norm(xp - P.project(xp - f.gradient(xp))) > eps:

        # (a) Solve Hk * dk = -grad f using Preconditioned CG
        dk = PCG.PrecCGSolver(Hk, -f.gradient(xp))

        # (b) If no descent direction, fallback to steepest descent and reset Hk
        if f.gradient(xp).T @ dk >= 0:
            dk = -f.gradient(xp)
            Hk = E

        # (c) Step size via projected backtracking line search
        tk = PB.projectedBacktrackingSearch(f, P, xp, dk)

        # (d) Update x and active set
        x_plus = P.project(xp + tk * dk)
        A_plus = P.activeIndexSet(x_plus)

        # (e) If active set changed, reset Hk to identity on active rows and cols
        if not np.array_equal(A_plus, Ak):
            Hk[:, A_plus] = E[:, A_plus]
            Hk[A_plus, :] = E[A_plus, :]

        # (f) Else update Hk with BFGS update
        else:
            del_gk = f.gradient(x_plus) - f.gradient(xp)  # gradient difference
            del_xp = x_plus - xp  # iterate difference

            # Curvature condition violated, reset Hk
            if del_gk.T @ del_xp <= eps**2:
                Hk = E
            # BFGS update for reduced Hessian
            else:
                Hk = Hk \
                    + ((del_gk @ del_gk.T) / (del_gk.T @ del_xp)) \
                    - ((Hk @ del_xp) @ (Hk @ del_xp).T) / (del_xp.T @ Hk @ del_xp)
                # Reduce active set components to identity again
                Hk[A_plus, :] = E[A_plus, :]
                Hk[:, A_plus] = E[:, A_plus]

        # (g) Update iterate and active set for next loop
        xp = x_plus
        Ak = A_plus

        # Count iteration
        countIter = countIter + 1

    
    # INCOMPLETE CODE ENDS

    if verbose: # print information
        gradx = f.gradient(xp) # get gradient
        stationarity = np.linalg.norm(xp - P.project(xp - gradx)) # get stationarity
        print('projectedBFGSDescent terminated after ', countIter, ' steps with stationarity =', np.linalg.norm(stationarity)) # print termination

    return xp


