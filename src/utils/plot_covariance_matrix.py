from pyriemann.classification import MDM
from pyriemann.estimation import Coherences, Covariances
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_covariance_matrix(X, y, channels):
    cov_data_train = Covariances().transform(X)
    mdm = MDM(metric='euclid')
    mdm.fit(cov_data_train, y)

    fig, axes = plt.subplots(1, 2, figsize=[8, 4])
    ch_names = [ch.replace(".", "") for ch in channels]

    df = pd.DataFrame(data=mdm.covmeans_[0], index=ch_names, columns=ch_names)
    g = sns.heatmap(
        df, ax=axes[0], square=True, cbar=False, xticklabels=1, yticklabels=1)
    g.set_title("Mean covariance - Left")

    df = pd.DataFrame(data=mdm.covmeans_[1], index=ch_names, columns=ch_names)
    g = sns.heatmap(
        df, ax=axes[1], square=True, cbar=False, xticklabels=1, yticklabels=1)
    plt.xticks(rotation="vertical")
    plt.yticks(rotation="horizontal")
    g.set_title("Mean covariance - Right")

    # dirty fix
    plt.sca(axes[0])
    plt.xticks(rotation="vertical")
    plt.yticks(rotation="horizontal")
    plt.show(block=True)
