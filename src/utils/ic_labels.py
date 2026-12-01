from mne.preprocessing import ICA

# from mne_icalabel import label_components

def iclabels(raw):
    ica = ICA(
        n_components=14,
        max_iter="auto",
        method="infomax",
        random_state=97,
        fit_params=dict(extended=True),
    )
    ica.fit(raw)

    # ic_labels = label_components(raw, ica, method="iclabel")
    # # selected_indices = [i for i, (label, proba) in enumerate(zip(ic_labels['labels'], ic_labels['y_pred_proba']))
    # #                     if label == 'other' and proba > 0.8]
    #
    # labels = ic_labels["labels"]
    # exclude_idx = [
    #     idx for idx, label in enumerate(labels) if label not in ["brain", "other"]
    # ]
    #
    # reconst_raw = raw.copy()
    # ica.apply(reconst_raw, exclude=exclude_idx)

    # return reconst_raw
