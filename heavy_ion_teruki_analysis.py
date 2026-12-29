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
import gc
import psutil
from scipy.integrate import simpson, cumulative_simpson
from scipy.interpolate import make_interp_spline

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


sys_name = "PbPb2760GeV"
date = "/2026-12/"

pgm_loc = "/mnt/c/Users/tiwao/Documents/pythia/"
# pgm_loc = "/mnt/c/Users/moschelli/Dropbox/lochow/pythia_python/"
# noether="/mnt/f/lochow/pythia_results/" # noether
noether = "/mnt/c/Users/tiwao/Documents/pythia/"  # noether

# file path of pythia event file
ev_path = noether + "events/" + sys_name + date

# file path to place output files
outpath = noether + "out/"

# output file name
tda_filename = sys_name + "_heavy_ion_teruki_analysis"

# Memory Calculation by Professor Moschelli
def get_memory_mb():
    process = psutil.Process(os.getpid())
    # rss = Resident Set Size (actual physical RAM used)
    return process.memory_info().rss / (1024 * 1024)

# ----------------------------------------------------------------------
# set some parameters
# ----------------------------------------------------------------------
# kinematic cuts
etamin = -0.5  # pseudorapidity min
etamax = 0.5  # pseudorapidity max
ymin = -0.5  # rapidity min
ymax = 0.5  # rapidity max
ptmin = 0.05  # [GeV] minimum transverse momentum
ptmax = 1000000.0  # [GeV] maximum transverse momentum

# use these to count accepted events as a check with other methods
Nev_accept = 0
Nev_jet_accept = 0
Nev_no_jet_accept = 0
N_event_entries = 0

# For the histogram's bins' sizes of 0.1
n_bins = 220
custom_bins = np.linspace(0, 22, n_bins + 1)
n_ev_hist_total = np.zeros(n_bins)

branches = [
    "evtJetFlag",
    "pt",
    "evn",
    "b",
    "Npart",
    "pid",
    "y",
    "eta",
    "charge",
    "prtJetFlag",
]

# Impact Parameters for Percent Centrality for 24 Events
b_cnt = np.array([0, 2.9598511, 4.22732861, 6.02644944, 7.44971127, 8.70416811, 9.87395443, 10.95543667, 11.99509585, 12.98978555, 14.05291676, 100000000000])
n_ev_cnt = np.zeros(len(b_cnt) - 1)
n_prt_average = np.zeros(len(b_cnt) - 1)
n_prt_mult_average = np.zeros(len(b_cnt) - 1)

# Looping the files to get all the events
for i in range(2):
    ev_filename = sys_name + "_py_10kEv_" + str(i) + "_FoundJets.root"
    # ev_filename = sys_name + "_py_10kEv_0.root"

    infile = ev_path + ev_filename
    print(f"In the file right now: {i}")

    #----------------------------------------------------------------------
    # open the event files in chunks
    #----------------------------------------------------------------------
    #branches = ["nnev", "px"] # use this to only extract array "branches" that you want
    for events, report in uproot.iterate(
        {infile : "events"}, # dict of file path/name : "TreeName"
        step_size="1000 MB", # or number of entries
        expressions=branches,
        library="ak", # return as awkward arrays
        report = True
        ):

        print("Global entry start: ", report.global_entry_start)
        print("Global entry stop: ", report.global_entry_stop)

        print(f"Memory Used Right Now: {get_memory_mb():.3f} MB")

        # get arrays of event information, each entry in the array is for one event
        evn = events["evn"]
        # eCM = events["eCM"].array()
        # wgt = events["weight"].array()
        # sigGen = events["sigmaGen"].array()
        # ptHat = events["pTHat"].array()
        # thetaHat = events["thetaHat"].array()
        # phiHat = events["phiHat"].array()
        # NA_ak = events["idA"].array()
        # NB_ak = events["idB"].array()
        b = events["b"]
        # evt_phi = events["evt_phi"].array()
        # sigTot		= events["sigmaTot"].array()
        # Ncoll = events["Ncoll"].array()
        Npart = events["Npart"]
        # evtJetFlag = events["evtJetFlag"].array()

        # get some things that are true for all events so we don't need arrays
        # sqrts = eCM[0]
        # NA = NA_ak[0]
        # NB = NB_ak[0]
        # number of events BEFORE checking acceptance conditions
        # so the number of generated events in this event file
        # N_event_entries = len(evn)


        # get awkward array of particle attributes
        # each "row" is an event with column lenght of that multiplicity
        # nev_tmp = events["nev"].array()
        pid_tmp = events["pid"]
        # px_tmp = events["px"].array()
        # py_tmp = events["py"].array()
        # pz_tmp = events["pz"].array()
        pt_tmp = events["pt"]
        # E_tmp = events["E"].array()
        y_tmp = events["y"]
        eta_tmp = events["eta"]
        # phi_tmp = events["phi"].array()
        # mass_tmp = events["mass"].array()
        # mt_tmp = events["mt"].array()
        # Et_tmp = events["Et"].array()
        charge_tmp = events["charge"]
        # prtJetFlag_tmp = events["prtJetFlag"].array()

        # print(f"Total number of events: {N_event_entries}")
        # print(f"Center of the mass collision energy {sqrts} GeV")
        # print(f"Projectile atomic number: {NA}")
        # print(f"Target atomic number: {NB}")

        evt_accept_bool, prt_accept_bool = es.kinematic_selection(pt_tmp,
                                                                  eta_tmp, 
                                                                  y_tmp, 
                                                                  charge_tmp, 
                                                                  pid_tmp, 
                                                                  ptmin, 
                                                                  ptmax, 
                                                                  etamin, 
                                                                  etamax, 
                                                                  ymin, 
                                                                  ymax, 
                                                                  0)

        b_accepted = b[evt_accept_bool]

        Nev_hist, bin_edges = np.histogram(b_accepted, bins=custom_bins)
        n_ev_hist_total += np.array(Nev_hist)
        
        # For looping for the centrality values
        for i in range(len(b_cnt) - 1):
            min_boolean = b >= b_cnt[i]
            max_boolean = b < b_cnt[i+1]
            boolean = min_boolean & max_boolean & evt_accept_bool

            # Great News... my friend's name, but it is for boolean that slices for b_cnt and each participants (percent centrality range)
            TylerBoolean = min_boolean & max_boolean
            BryceIndex = ak.where((TylerBoolean) == True)[0]
            accepted_prt_cnt = prt_accept_bool[BryceIndex]

            # Forms an array containing how many multiplicity from each events
            mult_cent = ak.count_nonzero(accepted_prt_cnt, axis = 1)

            # Actually summing up the multiplicity only... haven't averaged it
            n_prt_mult_average[i] += sum(mult_cent)

            # Counting how many of impact parameter fits into boolean
            # Counts number of events in the centrality class i
            n_ev_cnt[i] += ak.count(b[boolean])

            # Summing up the participants
            n_prt_average[i] += sum(Npart[boolean])


        # Forces python to clean up memory 
        del events; gc.collect()

# Histogram of Impact Parameter w/ 1/total_num_events dN_ev(Number of events)/(2pi b(center of b) db (width))

b_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
total_num_events = sum(n_ev_hist_total)
print(f"Total Number Events from the Histogram: {total_num_events}")
print(f"Total Number Events from the Centrality Booleans: {sum(n_ev_cnt)}")

b_modified = 1/total_num_events*n_ev_hist_total/(2*math.pi*b_centers)
b_integration = 1/total_num_events*n_ev_hist_total
total_x_sec = simpson(b_integration, x = b_centers) 
b_Prob = b_integration / total_x_sec

cdf = cumulative_simpson(b_Prob, x = b_centers, initial = 0)

print(f"Total Number of Events: {total_num_events}")

plt.stairs(b_modified, bin_edges, fill=True, edgecolor='black')

plt.title("Number of Event to Impact Parameter Histogram")
plt.xlabel("b")
plt.ylabel("Number of Event")
plt.show()

percent_array = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
cdf_linear = make_interp_spline(cdf[:177], b_centers[:177], k = 1)
cdf_new = cdf_linear(percent_array)

plt.plot(b_centers, cdf, color = "blue", marker = "s")

plt.xlabel("Centers of b")
plt.ylabel("Cumulative Distribution Fraction")
plt.title('Distribution Graph for b')
plt.show()

# Number of Participants in Average from the for loop
n_prt_average = n_prt_average / n_ev_cnt
print(f"Number of Participants in Average for Us: {n_prt_average}")

# Number of Multiplicity in Average from the for loop of each centrality
n_prt_mult_average = n_prt_mult_average / n_ev_cnt
print(f"Number of Multiplicity in Average for Us: {n_prt_mult_average}")

# Arxiv 1012.1657 Table 1 n Participant Array
N_part_Alice = [382.8, 329.7, 260.5, 186.4, 128.9, 85, 52.8, 30, 15.8]
N_part_errorBounds = [3.1, 4.6, 4.4, 3.9, 3.3, 2.6, 2.0, 1.3, 0.6]
dN_deta_Alice = [1601, 1294, 966, 649, 426, 261, 149, 76, 35]

# Plotting the data for average partcipants
plt.plot(percent_array, n_prt_average, color = "red", marker = "o")
plt.plot(percent_array[:9], N_part_Alice, color = "blue", marker = "s")

plt.xlabel("Percent Centrality")
plt.ylabel("Number of Participants in Average")
plt.title("Enjoyment")
plt.show()

# Plotting the data for average partcipants
plt.plot(percent_array, n_prt_mult_average, color = "red", marker = "o")
plt.plot(percent_array[:9], dN_deta_Alice, color = "blue", marker = "s")

plt.xlabel("Percent Centrality")
plt.ylabel("Multiplicity of Average")
plt.title("Enjoyment Part 2")
plt.show()

# New Year's Comment: I can explain the strategies of code and be sure to understand the concept completely