import time

start_time = time.time()
import logging
import math
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
sys.path.append(os.getcwd() + '/src/')
import np_tda.event_selection as es
import json
from scipy.optimize import curve_fit

import numpy as np

def levy_function(pT, dNdy, C, n, m0):
    """
    Lévy function from Equation (11).

    Parameters
    ----------
    pT : float or array
        Transverse momentum (GeV/c).
    dNdy : float
        Particle yield per unit rapidity.
    C : float
        Lévy parameter (GeV).
    n : float
        Power-law exponent (dimensionless).
    m0 : float
        Rest mass of the particle (GeV/c^2).

    Returns
    -------
    float or numpy.ndarray
        (1 / 2*pi*pT) * d^2N/(dy dpT)
    """

    mT = np.sqrt(pT**2 + m0**2)

    numerator = (n - 1) * (n - 2)

    denominator = (2 * np.pi * n * C * (n * C + m0 * (n - 2)))

    power_term = (1 + (mT - m0) / (n * C))**(-n)

    return dNdy * numerator / denominator * power_term

def load_hepdata(path):
    with open(path) as f:
        tab = json.load(f)
    x_lo, x_hi = [], []
    y = {0: [], 1: []}
    e = {0: [], 1: []}
    for row in tab["values"]:
        x_lo.append(float(row["x"][0]["low"]))
        x_hi.append(float(row["x"][0]["high"]))
        for col in row["y"]:
            g = col["group"]
            y[g].append(float(col["value"]))
            e[g].append(float(col["errors"][0]["symerror"]))
    x_lo, x_hi = np.array(x_lo), np.array(x_hi)
    return (0.5 * (x_lo + x_hi), x_hi - x_lo,
            {g: np.array(v) for g, v in y.items()},
            {g: np.array(v) for g, v in e.items()})

x_data, w_data, y_data, e_data = load_hepdata("Data/ALICE_pp_13TeV_ptSpectra_2005.11120.json")
print(y_data)

dNdy_guess = 20
C_guess = 0.2
n_guess = 6.42
parameter_guesses = [C_guess, n_guess]

lower_bounds = [0, 6.41]
upper_bounds = [0.315, 6.43]

m0 = 0.14 # Pion Mass in GeV
dNdy_pion = 12 
popt, pcov = curve_fit(lambda pT, C, n: levy_function(pT, dNdy_pion, C, n, m0), 
                        x_data[0], y_data[0],
                        p0 = parameter_guesses,
                        sigma = y_data[0],
                        absolute_sigma = True,
                        bounds = (lower_bounds, upper_bounds),
                        x_scale='jac')

print(f"C = {popt[0]:.4f} +/- {pcov[0][0]:.4f}")
print(f"n = {popt[1]:.4f} +/- {pcov[1][1]:.4f}")

levy_fit = levy_function(x_data, dNdy_pion, popt[0], popt[1], m0)

# Plot data points with error bars
plt.figure(figsize=(8, 5))

plt.errorbar(
    x=x_data, 
    y=y_data[0], 
    yerr=e_data[0], 
    fmt='o-', 
    capsize=3, 
    color='orange', 
    ecolor='orange', 
    label=r'INEL0'
)

plt.errorbar(
    x=x_data, 
    y=levy_fit,  
    fmt='s-', 
    capsize=3, 
    color='red', 
    ecolor='red', 
    label=r'Levy Fit'
)

plt.xscale('log')
plt.yscale('log')

plt.xlabel(r'$p_{t}$')
plt.ylabel(r'$\frac{1}{N_{INEL}}\frac{d^2N}{dp_{T}dy}$')
plt.title(r'ALICE PP Collision $\sqrt{13}$ TeV')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

 