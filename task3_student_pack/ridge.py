"""Replace fit and predict with your own method. All times are local, spaced 15 min."""
import numpy as np

def fit(train):
    models = {}
    for site, df in train.groupby('site'):
        x = df.nwp_ghi.to_numpy()/1000
        y = (df.power_mw/df.capacity_mw).to_numpy()
        models[site] = (x@y)/(x@x + 1.0)
    return models

def predict(models, history, forecast):
    # forecast contains 96 rows. Return MW in the same order.
    coef = models[forecast.site.iloc[0]]
    return np.clip(coef * forecast.nwp_ghi.to_numpy()/1000, 0, 1)*forecast.capacity_mw.to_numpy()
