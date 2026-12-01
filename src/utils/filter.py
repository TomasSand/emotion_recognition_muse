
def filter_raw(raw, l_freq, h_freq):
    raw = raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', method="iir", verbose=False)

    return raw.copy()
