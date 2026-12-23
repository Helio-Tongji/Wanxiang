"""Verify Task 3 interface contracts, input sanitization, cross-year safety, and evaluation outputs."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

import solution
from compare_models import OUT


def main():
    data = pd.read_csv(Path(__file__).with_name('train.csv'), parse_dates=['time'])
    model = solution.fit(data)
    frozen = pickle.dumps(model)
    for site, d in data.groupby('site'):
        h = d.iloc[:672].copy()
        f = d.iloc[672:768, :5].copy()
        for block in (h, f):
            block['time'] += pd.Timedelta(days=365)
        pred = solution.predict(model, h.copy(), f.copy())
        assert pred.shape == (96,) and np.isfinite(pred).all()
        assert ((pred >= 0) & (pred <= f.capacity_mw.to_numpy())).all()

        rev = solution.predict(model, h.iloc[::-1], f.iloc[::-1])
        np.testing.assert_allclose(pred, rev[::-1], atol=1e-10)

        for col in ('nwp_ghi', 'nwp_temp'):
            f_nan = f.copy()
            f_nan.iloc[48, f_nan.columns.get_loc(col)] = np.nan
            pred_nan = solution.predict(model, h.copy(), f_nan)
            assert pred_nan.shape == (96,) and np.isfinite(pred_nan).all()
            assert ((pred_nan >= 0) & (pred_nan <= f.capacity_mw.to_numpy())).all()

        ev = np.sort(np.abs(np.linalg.eigvals(model['local'][site]['hmm'].A)))
        print(f'{site} |lambda2| = {ev[-2]:.5f}')
    assert pickle.dumps(model) == frozen, 'prediction mutated the model'

    r = pd.read_csv(OUT / 'cases.csv')
    assert len(r) == 375 and not r.duplicated(['site', 'day']).any()
    sparse = r[r.nonoverlap]
    assert len(sparse) == 60

    legacy_ref = OUT.parent / 'ablation_5folds.csv'
    if legacy_ref.exists():
        ref = pd.read_csv(legacy_ref)
        np.testing.assert_allclose(
            sparse.groupby('start')[['naive', 'ridge']].mean().to_numpy(),
            ref.iloc[:, [1, 2]].to_numpy(),
            atol=1e-7,
        )
        print('Cross-checked naive & ridge against legacy ablation_5folds.csv.')
    else:
        print(f'[skip] {legacy_ref.name} not found; skipping optional legacy cross-check.')

    curves = pd.read_csv(OUT / 'curves_mw.csv')
    assert curves.groupby(['site', 'day']).size().eq(96).all()
    caps = data.groupby('site').capacity_mw.first()
    truth = data.set_index(['site', 'time']).power_mw
    index = pd.MultiIndex.from_arrays([curves.site, pd.to_datetime(curves.time)])
    np.testing.assert_allclose(curves.actual, truth.reindex(index))
    curves['error'] = 100 * (curves.new - curves.actual).abs() / curves.site.map(caps)
    obs = curves.groupby(['site', 'day']).error.mean()
    expected = sparse[sparse.start.eq('11-30')].set_index(['site', 'day']).new.sort_index()
    assert len(obs) == 12 and obs.index.equals(expected.index)
    np.testing.assert_allclose(obs, expected, atol=1e-7)
    print(r.groupby(r.js >= 0.25)[['new', 'adaptive']].agg(['mean', 'size']))
    print('All checks passed.')


if __name__ == '__main__':
    main()
