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


sys_name = "pp2760GeV"
date = "/2026-10-21/"

pgm_loc = "/mnt/c/Users/tiwao/Documents/pythia/"
# pgm_loc = "/mnt/c/Users/moschelli/Dropbox/lochow/pythia_python/"
# noether="/mnt/f/lochow/pythia_results/" # noether
noether = "/mnt/c/Users/tiwao/Documents/pythia/"  # noether

# file path of pythia event file
ev_path = noether + "events/" + sys_name + date

# ev_filename = sys_name + "_py_10kEv_0_FoundJets.root"
ev_filename = sys_name + "_py_10kEv_tune4c_0.root"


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

eta_min_bool = eta_tmp >= etamin
eta_max_bool = eta_tmp <= etamax
eta_bool = eta_min_bool & eta_max_bool
pt_eta_accepted = pt_tmp[eta_bool]

charge_bool = charge_tmp != 0
y_min_bool = y_tmp >= ymin
y_max_bool = y_tmp <= ymax
y_bool = y_min_bool & y_max_bool
absolute_bool = pt_bool & eta_bool & charge_bool & y_bool
accept = pt_tmp[absolute_bool]

mult = ak.count_nonzero(accept, axis = 1)
total_mult = ak.sum(mult) 
n_good_events = ak.count_nonzero(mult)
print(f"Number of Accepted Events: {n_good_events}")
multiplicity_avg = total_mult / n_good_events
print(f"Average Multiplicity: {multiplicity_avg}")

total_pt = ak.sum(ak.sum(accept, axis=1))
pt_avg = total_pt / n_good_events
print(f"<PT> {pt_avg}")

pt_avg_per_particle = pt_avg/multiplicity_avg
print(f"<pt> {pt_avg_per_particle}")

highest_mult = max(mult)

values, counts = np.unique(mult[mult != 0], return_counts=True)
frequencies = dict(zip(values, counts))

custom_bins = np.linspace(1, highest_mult, highest_mult)
Nev_hist, bin_edges = np.histogram(mult, bins=custom_bins)
plt.hist(mult, bins=custom_bins, edgecolor='black')
plt.title("Multiplicity Histogram")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()



totalPT_event = ak.sum(accept, axis=1)

pt_average_array = []
pt_average_average_array = []
pt_squared_average = []

print(f"N\t<Nev>\t<PT>\t<pt>\tStD")

bin_assignments = np.digitize(mult, bin_edges)
for i in range(1, len(bin_edges)):
    original_indices = ak.where(mult == i)[0]
    actual_values = sum(totalPT_event[original_indices])
    pt_squared = totalPT_event[original_indices]**2
    n_events = ak.count(original_indices)

    pt_average = actual_values / n_events
    pt_average_array.append(pt_average)

    pt_average_average = pt_average / i
    pt_average_average_array.append(pt_average_average)

    pt_sq_average = sum(pt_squared) / n_events
    pt_squared_average.append(pt_sq_average)

    print(f"{i}\t{n_events}\t{pt_average}\t{pt_average_average}\t{(pt_sq_average - pt_average**2)**0.5}")


pt_total_Stdev = pt_squared_average - pt_avg_per_particle**2

# Line 14 is the 14th line (1-indexed), so skipping 13 lines makes line 14 the header row.
# Columns A and D correspond to indices 0 and 3.
df = pd.read_csv(
    'HEPData-ins1241423-v1-Table_2.csv', 
    skiprows=13, 
    usecols=[0, 3, 4, 5, 6, 7]
)

print(df.head(10))

# Calculate total uncertainty by combining statistical and systematic errors in quadrature
stat_err = df['stat +'].abs()
sys_err = df['sys +'].abs()
total_err = np.sqrt(stat_err**2 + sys_err**2)

# Plot data points with error bars
plt.figure(figsize=(8, 5))
plt.errorbar(
    x=df['MULT(P=3)'], 
    y=df['MEAN(NAME=PT) [GEV]'], 
    yerr=total_err, 
    fmt='o-', 
    capsize=3, 
    color='blue', 
    ecolor='red', 
    label=r'Mean $p_T$ $\pm$ Total Uncertainty'
)

plt.plot(custom_bins[:-1], pt_average_average_array, color='red', marker='o')


plt.xlabel('Multiplicity')
plt.ylabel('Mean $p_T$ [GeV]')
plt.title('Mean Transverse Momentum vs Multiplicity (with Errors)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
