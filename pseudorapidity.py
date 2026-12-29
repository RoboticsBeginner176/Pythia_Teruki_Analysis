#!/usr/bin/env python3
#
# run vietoris rips using ripser
# produce persistence diagrams
# store diagram information in root files using
# awkward arrays and uproot
#
# run with ripser_diagram.sh
#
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

logging.basicConfig(
    stream=sys.stdout,
    level=getattr(
        logging, os.environ.get("LOG_LEVEL", "WARNING").upper(), logging.WARNING
    ),
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
import uproot
import pickle
import awkward as ak
import matplotlib.pyplot as plt
# import np_tda.event_selection as es


sys_name = "pp13000GeV"
date = "/2026-11-02/"

pgm_loc = "/mnt/c/Users/tiwao/Documents/pythia/"
# pgm_loc = "/mnt/c/Users/moschelli/Dropbox/lochow/pythia_python/"
# noether="/mnt/f/lochow/pythia_results/" # noether
noether = "/mnt/c/Users/tiwao/Documents/pythia/"  # noether

# file path of pythia event file
ev_path = noether + "events/" + sys_name + date

# ev_filename = sys_name + "_py_10kEv_0_FoundJets.root"
ev_filename = sys_name + "_py_100kEv_0.root"


# file path to place output files
outpath = noether + "out/"

# output file name
tda_filename = sys_name + "_teruki_analysis"

infile = ev_path + ev_filename


# ----------------------------------------------------------------------
# set some parameters
# ----------------------------------------------------------------------
# kinematic cuts
etamin = -1.8  # pseudorapidity min
etamax = 1.8  # pseudorapidity max
ymin = -1.8  # rapidity min
ymax = 1.8  # rapidity max
ptmin = 0.15  # [GeV] minimum transverse momentum
ptmax = 20.0  # [GeV] maximum transverse momentum

# use these to count accepted events as a check with other methods
Nev_accept = 0
Nev_jet_accept = 0
Nev_no_jet_accept = 0
N_event_entries = 0


# ----------------------------------------------------------------------
# open the event files
# ----------------------------------------------------------------------
# open a .root file
# rootfile = uproot.open(ev_path+sysname+"26Aug2024/"+filename)
rootfile = uproot.open(infile)
print("Opening file: " + infile)
# get tree of event information from file
events = rootfile["events"]

# get arrays of event information, each entry in the array is for one event
evn = events["evn"].array()
eCM = events["eCM"].array()
wgt = events["weight"].array()
sigGen = events["sigmaGen"].array()
ptHat = events["pTHat"].array()
thetaHat = events["thetaHat"].array()
phiHat = events["phiHat"].array()
NA_ak = events["idA"].array()
NB_ak = events["idB"].array()
b = events["b"].array()
evt_phi = events["evt_phi"].array()
# sigTot		= events["sigmaTot"].array()
Ncoll = events["Ncoll"].array()
Npart = events["nev"].array()
# evtJetFlag = events["evtJetFlag"].array()

# get some things that are true for all events so we don't need arrays
sqrts = eCM[0]
NA = NA_ak[0]
NB = NB_ak[0]
# number of events BEFORE checking acceptance conditions
# so the number of generated events in this event file
N_event_entries = len(evn)


# get awkward array of particle attributes
# each "row" is an event with column lenght of that multiplicity
nev_tmp = events["nev"].array()
pid_tmp = events["pid"].array()
px_tmp = events["px"].array()
py_tmp = events["py"].array()
pz_tmp = events["pz"].array()
pt_tmp = events["pt"].array()
E_tmp = events["E"].array()
y_tmp = events["y"].array()
eta_tmp = events["eta"].array()
phi_tmp = events["phi"].array()
mass_tmp = events["mass"].array()
mt_tmp = events["mt"].array()
Et_tmp = events["Et"].array()
charge_tmp = events["charge"].array()
# prtJetFlag_tmp = events["prtJetFlag"].array()

print(f"Total number of events: {N_event_entries}")
print(f"Center of the mass collision energy {sqrts} GeV")
print(f"Projectile atomic number: {NA}")
print(f"Target atomic number: {NB}")


pt_min_bool = pt_tmp >= ptmin
pt_max_bool = pt_tmp <= ptmax
pt_bool = pt_min_bool & pt_max_bool
pt_accepted = pt_tmp[pt_bool]
# print(pt_accepted)

eta_min_bool = eta_tmp >= etamin
eta_max_bool = eta_tmp <= etamax
eta_bool = eta_min_bool & eta_max_bool
pt_eta_accepted = pt_tmp[eta_bool]
# print(pt_eta_accepted)

charge_bool = charge_tmp != 0
y_min_bool = y_tmp >= ymin
y_max_bool = y_tmp <= ymax
y_bool = y_min_bool & y_max_bool
absolute_bool = pt_bool & eta_bool & charge_bool & y_bool
accept = pt_tmp[absolute_bool]
# print(accept)

eta_accept = eta_tmp[absolute_bool]

# eta bool for |eta| < 1
eta_bool_L1 = eta_accept <= 1
eta_bool_M1 = eta_accept >= -1
eta_1bool = eta_bool_L1 & eta_bool_M1
eta_1accepted = eta_accept[eta_1bool]

count_eta = ak.count_nonzero(eta_1accepted, axis = 1)
total_eta = ak.sum(count_eta) 
n_good_events_eta = ak.count_nonzero(count_eta)
inel0_evt_idx = ak.where(count_eta != 0)[0]


custom_bins2 = np.linspace(-1.8, 1.8, 19)
master_counts = np.zeros(len(custom_bins2) - 1, dtype=int)

for event in eta_accept[inel0_evt_idx]:
    
    # Calculate the histogram for the current chunk
    counts, bins = np.histogram(event, bins=custom_bins2)
    
    # 2. Accumulate the counts directly into your master array
    master_counts += np.array(counts)

dNch_deta = master_counts / n_good_events_eta / 0.2





# ----------------------------------------------------------------------
# ALICE 13 TeV data from HEPData (Table 1, Fig. 1)
# group 0 = INEL, group 1 = INEL>0; error is the total (stat (+) syst)
# ----------------------------------------------------------------------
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
 
 
x_data, w_data, y_data, e_data = load_hepdata("Data/ALICE_pp_13TeV_pseudorapadity_1509.08734.json")
print(y_data)

# Plot data points with error bars
plt.figure(figsize=(8, 5))
plt.errorbar(
    x=x_data, 
    y=y_data[0], 
    yerr=e_data[0], 
    fmt='o-', 
    capsize=3, 
    color='red', 
    ecolor='red', 
    label=r'INEL'
)

plt.errorbar(
    x=x_data, 
    y=y_data[1], 
    yerr=e_data[1], 
    fmt='o-', 
    capsize=3, 
    color='green', 
    ecolor='green', 
    label=r'INEL0'
)

plt.plot(custom_bins2[:-1], dNch_deta, color='blue', marker='s')


plt.xlabel(r'$\eta$')
plt.ylabel(r'$\frac{dN_{ch}}{d\eta}$')
plt.title(r'ALICE PP Collision $\sqrt{13}$ TeV')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()