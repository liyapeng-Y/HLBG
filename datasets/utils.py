# -*- coding: utf-8 -*-
import numpy as np
from sklearn.model_selection import KFold


def train_test_splitKFold(kfold=5, random_state=42, n_sub=1035):
    indices = np.arange(n_sub)
    kf = KFold(n_splits=kfold, random_state=random_state, shuffle=True)

    train_index = []
    test_index = []
    for tr, te in kf.split(indices):
        train_index.append(tr.astype(np.int64))
        test_index.append(te.astype(np.int64))

    return train_index, test_index
