"""检查预测接口、跨年日期、历史长度对照与评分。无需额外依赖。"""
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
        # 只把公开样本的日期平移一年，检验接口，不计算准确率。
        h = d.iloc[:672].copy()
        f = d.iloc[672:768, :5].copy()
        for block in (h, f):
            block['time'] += pd.Timedelta(days=365)
        pred = solution.predict(model, h.copy(), f.copy())
        assert pred.shape == (96,) and np.isfinite(pred).all()
        assert ((pred >= 0) & (pred <= f.capacity_mw.to_numpy())).all()
        rev = solution.predict(model, h.iloc[::-1], f.iloc[::-1])
        np.testing.assert_allclose(pred, rev[::-1], atol=1e-10)
        ev = np.sort(np.abs(np.linalg.eigvals(model['local'][site]['hmm'].A)))
        print(f'{site} |lambda2| = {ev[-2]:.5f}')
    assert pickle.dumps(model) == frozen, 'prediction mutated the model'

    r = pd.read_csv(OUT / 'cases.csv')
    assert len(r) == 375 and not r.duplicated(['site', 'day']).any()
    sparse = r[r.nonoverlap]
    assert len(sparse) == 60
    ref = pd.read_csv(OUT.parent / 'ablation_5folds.csv')
    keys = ['naive', 'ridge', 'teammate']
    np.testing.assert_allclose(sparse.groupby('start')[keys].mean().to_numpy(),
                               ref.iloc[:, [1, 2, 7]].to_numpy(), atol=1e-7)
    curves = pd.read_csv(OUT / 'curves_mw.csv')
    assert curves.groupby(['site', 'day']).size().eq(96).all()
    caps = data.groupby('site').capacity_mw.first()
    truth = data.set_index(['site', 'time']).power_mw
    index = pd.MultiIndex.from_arrays([curves.site, pd.to_datetime(curves.time)])
    np.testing.assert_allclose(curves.actual, truth.reindex(index))
    curves['error'] = 100 * (curves.new - curves.actual).abs() / curves.site.map(caps)
    obs = curves.groupby(['site','day']).error.mean()
    expected = sparse[sparse.start.eq('11-30')].set_index(['site','day']).new.sort_index()
    assert len(obs) == 12 and obs.index.equals(expected.index)
    np.testing.assert_allclose(obs, expected, atol=1e-7)
    print(r.groupby(r.js >= 0.25)[['new','adaptive']].agg(['mean','size']))
    print('All checks passed.')


if __name__ == '__main__':
    main()
