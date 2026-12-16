"""Inverse kinematics of a spherical parallel manipulator with coaxial inputs.

Line-for-line Python port of the MATLAB code in
https://github.com/mateofernandezmier19/3-RRR_SPM (MATLAB_CODE/inverse_kinematics.m,
define_coefficients.m, calculate_vi.m, define_v0i.m, define_Q.m),
Copyright (c) 2023 Mateo Fernandez Mier, MIT License. Their frame: Z up along
the input shafts, angles in degrees. arm_mimic/neck_ik.py maps our neck onto it.
"""
import math
import numpy as np
d = math.radians

def define_Q(phi, theta, psi):
    Rz = np.array([[math.cos(d(phi)), math.sin(-d(phi)), 0], [math.sin(d(phi)), math.cos(d(phi)), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(d(theta)), -math.sin(d(theta))], [0, math.sin(d(theta)), math.cos(d(theta))]])
    Ry = np.array([[math.cos(d(psi)), 0, math.sin(d(psi))], [0, 1, 0], [-math.sin(d(psi)), 0, math.cos(-d(psi))]])
    return Rz @ Rx @ Ry

def define_v0i(beta2, eta2):
    return np.array([math.sin(d(eta2)) * math.sin(d(beta2)), -math.cos(d(eta2)) * math.sin(d(beta2)), -math.cos(d(beta2))])

def define_coefficients(alpha1, eta1, alpha2, v):
    s1, c1 = math.sin(d(alpha1)), math.cos(d(alpha1))
    A = -math.cos(d(eta1)) * s1 * v[0] - math.sin(d(eta1)) * s1 * v[1] - c1 * v[2] - math.cos(d(alpha2))
    B = math.sin(d(eta1)) * s1 * v[0] - math.cos(d(eta1)) * s1 * v[1]
    C = math.cos(d(eta1)) * s1 * v[0] + math.sin(d(eta1)) * s1 * v[1] - c1 * v[2] - math.cos(d(alpha2))
    return A, B, C

def inverse_kinematics(alpha1, eta1s, alpha2, beta2, eta2s, Q, root=+1):
    out = []
    for eta1, eta2 in zip(eta1s, eta2s):
        v = Q @ define_v0i(beta2, eta2)
        A, B, C = define_coefficients(alpha1, eta1, alpha2, v)
        disc = (2 * B) ** 2 - 4 * A * C
        if disc < 0:
            out.append(float("nan")); continue
        t = (-(2 * B) + root * math.sqrt(disc)) / (2 * A)
        out.append(math.degrees(2 * math.atan2(t, 1)))
    return out
