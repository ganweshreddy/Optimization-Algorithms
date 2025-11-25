# Optimization for Engineers - Dr.Johannes Hild
# Levenberg-Marquardt descent

# Purpose: Find pmin to satisfy norm(jacobian_R.T @ R(pmin))<=eps

# Input Definition:
# R: error vector class with methods .residual() and .jacobian()
# p0: column vector in R**n (parameter point), starting point.
# eps: positive value, tolerance for termination. Default value: 1.0e-4.
# alpha0: positive value, starting value for damping. Default value: 1.0e-3.
# beta: positive value bigger than 1, scaling factor for alpha. Default value: 100.
# verbose: bool, if set to true, verbose information is displayed.

# Output Definition:
# pmin: column vector in R**n (parameter point)

# Required files:
# d = PrecCGSolver(A,b) from PrecCGSolver.py

# Test cases:
# p0 = np.array([[2], [-1]], dtype=float)
# myObjectives = np.array([simpleValleyObjective(p0)], dtype=object)
# myWeights = np.array([1], dtype=float)
# myErrorVector = leastSquaresFeasiblePoint(myObjectives, myWeights)
# x0 = np.array([[0], [4]], dtype=float)
# eps = 1.0e-6
# alpha0 = 1.0e-8
# beta = 1000
# xFeasible = levenbergMarquardtDescent(myErrorVector, x0, eps, alpha0, beta, 1)
# feasibleErrorVector = myErrorVector.residual(xFeasible)
# should return feasibleErrorVector close to zeros

import numpy as np
import PrecCGSolver as PCG


def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def levenbergMarquardtDescent(R, p0: np.array, eps=1.0e-4, alpha0=1.0e-3, beta=100, verbose=0):
    if eps <= 0: # check for positive eps
        raise TypeError('range of eps is wrong!')

    if alpha0 <= 0: # check for positive alpha0
        raise TypeError('range of alpha0 is wrong!')

    if beta <= 1: # check for sufficiently large beta
        raise TypeError('range of beta is wrong!')

    if verbose: # print information
        print('Start levenbergMarquardtDescent...') # print start

    countIter = 0 # counter for loop iterations

    # INCOMPLETE CODE STARTS, DO NOT FORGET TO WRITE A COMMENT FOR EACH LINE YOU WRITE
    p = p0
    

    # INCOMPLETE CODE STARTS

    p = p0.copy()  # Initialize starting point
    alphak = alpha0  # Initial damping factor

    while np.linalg.norm(np.dot(R.jacobian(p).T, R.residual(p))) > eps: # Continue until gradient norm is below eps
        Jacobian_k = R.jacobian(p)  # Evaluate the Jacobian at p
        Residual_k = R.residual(p)  # Evaluate the residual at p
        A = np.dot(Jacobian_k.T, Jacobian_k) + alphak * np.identity(Jacobian_k.shape[1])  # Add damping term to the system matrix
        B = -np.dot(Jacobian_k.T, Residual_k)  # Compute right hand side
        dire_k = PCG.PrecCGSolver(A, B)  # Solve the linear system using Preconditioned Conjugate Gradient (PCG) solver

        if (0.5 * np.linalg.norm(np.dot(R.residual(p + dire_k).T, R.residual(p + dire_k)))) < (0.5 * np.linalg.norm(np.dot(R.residual(p).T, R.residual(p)))):  # Evaluate the trial step by checking if the residual norm reduces
            p = p + dire_k  # update p
            alphak = alpha0  # Reset alpha to initial value
        else:
            alphak = alphak * beta #increase alpha

        countIter = countIter + 1  # Increment the iteration counter

    # INCOMPLETE CODE ENDS
    
    if verbose: # print information
        gradp = R.jacobian(p).T @ R.residual(p) # store final gradient
        print('levenbergMarquardtDescent terminated after ', countIter, ' steps with norm of gradient =', np.linalg.norm(gradp)) # print termination and gradient information

    return p
