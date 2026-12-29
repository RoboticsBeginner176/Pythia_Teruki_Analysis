def spectra_function(array)
    master_counts = np.zeros(len(bin_edges) - 1, dtype=int)

    for event in array:
    
        # Calculate the histogram for the current chunk
        counts, bins = np.histogram(event, bins=bin_edges)
    
        # 2. Accumulate the counts directly into your master array
        master_counts += np.array(counts)

    dN_dpT = master_counts / np.diff(bin_edges)
    invariant_yield = dN_dpT / (2 * np.pi * pt_centers * array)