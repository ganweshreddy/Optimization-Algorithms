# Optimization for Engineers - Dr.Johannes Hild
# projected Wolfe-Powell line search

# Purpose: Find t to satisfy f(P(x+t*d))<f(x) + sigma*gradf(x).T@(P(x+t*d)-x) with P(x+t*d)-x being a descent direction
# and in addition but only if x+t*d is inside the feasible set gradf(x+t*d).T@d >= rho*gradf(x).T@d

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# P: box projection class with method .project()
# x: column vector in R ** n(domain point)
# d: column vector in R ** n(search direction)
# sigma: value in (0, 1 / 2), marks quality of decrease. Default value: 1.0e-3
# rho: value in (sigma, 1), marks quality of steepness. Default value: 1.0e-2
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# t: t is set to the biggest 2**m, such that 2**m satisfies the projected sufficient decrease condition
# and in addition if x+t*d is inside the feasible set, the second Wolfe-Powell condition holds

# Required files:
# <none>

# Test cases:
# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# a = np.array([[-2], [1]])
# b = np.array([[2], [2]])
# eps = 1.0e-6
# myBox = projectionInBox(a, b, eps)
# x = np.array([[1], [1]])
# d = np.array([[-1.99], [0]])
# sigma = 0.499
# rho = 0.75
# t = projectedBacktrackingSearch(myObjective, myBox, x, d, sigma, rho, 1)
# should return t = 0.25

import numpy as np


def matrnr():
    # set your matriculation number here
    matrnr = 23352101
    return matrnr


def projectedBacktrackingSearch(f, P, x: np.array, d: np.array, sigma=1.0e-4, rho=1.0e-2, verbose=0):
    xp = P.project(x) # initialize with projected starting point
    fx = f.objective(xp) # get current objective
    gradx = f.gradient(xp) # get current gradient
    descent = gradx.T @ d # descent direction check value

    if descent >= 0: # if not a descent direction
        raise TypeError('descent direction check failed!')

    if sigma <= 0 or sigma >= 0.5: # if sigma is out of range
        raise TypeError('range of sigma is wrong!')

    if rho <= sigma or rho >= 1: # if rho does not fit to sigma
        raise TypeError('range of rho is wrong!')

    if verbose: # print information
        print('Start projectedBacktracking...') # print start

    t = 1 # starting guess for t

    # INCOMPLETE CODE STARTS, DO NOT FORGET TO WRITE A COMMENT FOR EACH LINE YOU WRITE
    t_minus = None  # initialize t_minus
    t_plus = None  # initialize t_plus

    # W1: sufficient decrease condition
    def W1(t):
        xktdk = x + t * d  # compute x + t*d
        pxktdk = P.project(xktdk)  # project onto feasible set
        intvar = f.gradient(x).T @ (pxktdk - x)  # directional derivative
        lhs = f.objective(pxktdk)  # objective at projected x+t*d
        rhs = f.objective(x) + sigma * intvar  # sufficient decrease RHS
        return (intvar < 0) and (lhs <= rhs)

    # W2: curvature condition or projection changes
    def W2(t):
        xktdk = x + t * d  # compute x + t*d
        pxktdk = P.project(xktdk)  # project onto feasible set
        lhs = f.gradient(pxktdk).T @ d  # directional derivative at projected point
        rhs = rho * f.gradient(x).T @ d  # scaled initial descent
        return (not np.allclose(xktdk, pxktdk)) or (lhs >= rhs)

    # If W1 fails, perform backtracking
    if W1(t) == False:
        t = t / 2  # halve t
        while W1(t) == False:  # repeat until W1 is satisfied
            t = t / 2
        t_minus = t  # store t_minus
        t_plus = 2 * t  # set t_plus to 2 * t_minus
    # If W2 holds, return t immediately
    elif W2(t) == True:
        return t
    # Otherwise perform fronttracking
    else:
        t = 2 * t  # double t
        while W1(t) == True and np.allclose(x + t * d, P.project(x + t * d)):
            t = 2 * t  # continue fronttracking
        t_minus = t / 2  # store half of last t as t_minus
        t_plus = t  # store current t as t_plus

    # Refinement phase between t_minus and t_plus
    t = t_minus
    while W2(t) == False:
        t = (t_minus + t_plus) / 2  # bisect t
        if W1(t):  # if W1 holds, update t_minus
            t_minus = t
        else:  # otherwise update t_plus
            t_plus = t
    t = t_minus  # final t is t_minus
    # INCOMPLETE CODE ENDS

    if verbose: # print verbose information
        xt = P.project(x + t * d) # get x+td for found step size t
        fxt = f.objective(xt) # get objective value at this point
        print('projectedBacktracking terminated with t=', t) # print termination
        print('Sufficient decrease: ', fxt, '<=', fx+t*sigma*descent) # print result of sufficient decrease check

    return t



# def W1(t):
#         xktdk = x + t * d
#         pxktdk = P.project(xktdk) 
#         intvar = f.gradient(x).T @ (pxktdk - x)
#         lhs = f.objective(pxktdk).T
#         rhs = f.objective(x) + sigma * intvar
#         return (intvar[0] < 0) and (lhs <= rhs)
    
#     def W2(t):
#         xktdk = x + t * d
#         pxktdk = P.project(xktdk) 
#         lhs = f.gradient(pxktdk).T @ d
#         rhs = rho * f.gradient(x).T @ d
#         return np.allclose(xktdk, pxktdk) and (lhs >= rhs)
    
#     if W1(t) == False:
#         t = t /2
#         while W1(t) == False:
#             t = t/2
#         t_minus = t
#         t_plus = 2*t
#     elif W2(t) == True:
#         return t
#     else:
#         t = 2*t
#         xktdk = x + t*d
#         pxktdk = P.project(x + t*d)
#         while W1(t) == True and np.allclose(xktdk, pxktdk):
#             t = 2*t
#         t_minus = t / 2
#         t_plus = t
#     t = t_minus
#     while W2(t) == False:
#         t = (t_plus + t_minus) / 2
#         if W1(t) == True :
#             t_minus = t
#         else
#             t_plus = t