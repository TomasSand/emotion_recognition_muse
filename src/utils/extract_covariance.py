from pyriemann.classification import MDM
from pyriemann.estimation import Coherences, Covariances
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def extract_covariance_matrix(X):
    cov_data_train = Covariances().transform(X)
    # triangular_feat = []
    # for cov in range(cov_data_train.shape[0]):
    #     upper_tri = np.tril(cov_data_train[cov], k=0).flatten()
    #     idx = np.where(upper_tri!=0)
    #     upper_tri = upper_tri[idx]
    #     triangular_feat.append(upper_tri)
    #
    # triangular_feat = np.array(triangular_feat)

    return cov_data_train