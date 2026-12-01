

def reference(raw):
    raw_ = raw.copy()
    raw_.set_eeg_reference('average', projection=True)
    # raw_.apply_proj()
    return raw_
