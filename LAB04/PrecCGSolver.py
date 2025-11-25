# Optimization for Engineers - Dr.Johannes Hild
# Preconditioned Conjugate Gradient Solver

# Purpose: PregCGSolver finds y such that norm(A * y - b) <= delta using incompleteCholesky as preconditioner

# Input Definition:
# A: real valued matrix nxn
# b: column vector in R ** n
# delta: positive value, tolerance for termination. Default value: 1.0e-6.
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# x: column vector in R ^ n(solution in domain space)

# Required files:
# L = incompleteCholesky(A, 1.0e-3, delta) from IncompleteCholesky.py
# y = LLTSolver(L, r) from LLTSolver.py

# Test cases:
# A = np.array([[4, 1, 0], [1, 7, 0], [ 0, 0, 3]], dtype=float)
# b = np.array([[5], [8], [3]], dtype=float)
# delta = 1.0e-6
# x = PrecCGSolver(A, b, delta, 1)
# should return x = [[1], [1], [1]]

# A = np.array([[484, 374, 286, 176, 88], [374, 458, 195, 84, 3], [286, 195, 462, -7, -6], [176, 84, -7, 453, -10], [88, 3, -6, -10, 443]], dtype=float)
# b = np.array([[1320], [773], [1192], [132], [1405]], dtype=float)
# delta = 1.0e-6
# x = PrecCGSolver(A, b, delta, 1)
# should return approx x = [[1], [0], [2], [0], [3]]


import numpy as np
import incompleteCholesky as IC
import LLTSolver as LLT


def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def PrecCGSolver(A: np.array, b: np.array, delta=1.0e-6, verbose=0):

    if verbose: # print information
        print('Start PrecCGSolver...') # print start

    countIter = 0 # counter for number of loop iterations

    L = IC.incompleteCholesky(A) # initialize L as incomplete Cholesky decomposition of A
    x_j = LLT.LLTSolver(L, b) # store solution of L x = b
    r_j = A @ x_j - b # residual of solving the linear system

    # INCOMPLETE CODE STARTS, DO NOT FORGET TO WRITE A COMMENT FOR EACH LINE YOU WRITE
    d_j = -LLT.LLTSolver(L, r_j)  # Initialize the first direction by applying the preconditioner to the residual
    while np.linalg.norm(r_j) > delta :  # Continue iterating as long the residual norm exceeds the allowed tolerance
        countIter = countIter +1  # increment loop counter
        d_tilda_j = A @ d_j  # apply matrix A to direction vector
        ro_j = d_j.T @ d_tilda_j  # compute denominator for step size
        t_j = r_j.T @ LLT.LLTSolver(L, r_j) / ro_j # compute optimal step length
        x_j = x_j + t_j * d_j  # update solution estimate
        r_old = r_j # save current residual
        r_j = r_old + t_j * d_tilda_j # compute new residual
        beta_j = (r_j.T @ LLT.LLTSolver(L, r_j)) / (r_old.T @ LLT.LLTSolver(L, r_old))  # compute scale for new direction
        d_j = -LLT.LLTSolver(L, r_j) + beta_j * d_j  # update direction using new residual
    # INCOMPLETE CODE ENDS

    if verbose: # print information
        print('precCGSolver terminated after ', countIter, ' steps with norm of residual being ', np.linalg.norm(r_j)) # print termination

    return x_j