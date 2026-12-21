"""从原始训练表重做对照。执行 python compare_models.py，无需安装绘图包。"""
from pathlib import Path
import numpy as np
import pandas as pd

import ridge
import regime_pv
import solution

FOLDS = ('05-01', '07-01', '09-01', '10-28', '11-30')
ABLATIONS = {
    'no_temperature_texture': dict(texture=False),
    'no_prior_correction': dict(prior_power=0),
    'full_prior_correction': dict(prior_power=1),
    'no_shape': dict(detail=0),
    'fixed_shape': dict(detail=0.5),
    'mean_level': dict(median=False),
    'local_analogs': dict(pooled=False),
}
NAMES = ['naive', 'ridge', 'teammate', 'new', *ABLATIONS,
         'stationary', 'day1', 'day2', 'day3', 'masked1', 'masked2', 'masked3', 'adaptive']
OUT = Path(__file__).resolve().parents[1] / 'assignment' / 'results' / 'task3' / 'comparison'


def history_study(ctx, history):
    """固定训练库与功率响应函数，只改变用于修正相似日权重的先验。"""
    models, local, prior, x, *_ = ctx
    hmm = local['hmm']
    obs = solution._obs(solution._days(history, 'lmd_ghi'), solution._sky(local, history))
    priors = {'stationary': hmm.pi_stat}
    for n in (1, 2, 3):
        priors[f'day{n}'] = hmm.forward_filter_sequence(obs[-n:])[-1] @ hmm.A
    # 删除最后 r 天观测后，多传播 r 步。直接截短序列会错位。
    for r in (1, 2, 3):
        alpha = hmm.forward_filter_sequence(obs[:-r])[-1]
        priors[f'masked{r}'] = alpha @ np.linalg.matrix_power(hmm.A, r + 1)

    # M8 用预报相似度构造参考分布，仅以预测前可见的输入计算 JS 散度。
    dist = np.sum(((models['features'] - x) / solution.BANDWIDTH)**2, axis=1)
    w = np.exp(-0.5 * (dist - dist.min()))
    q = (w / w.sum()) @ models['states']
    mid = (prior + q) / 2
    js = 0.5 * sum(p @ np.log2(np.maximum(p, 1e-15) / mid) for p in (prior, q))
    assert -1e-10 <= js <= 1 + 1e-10
    priors['adaptive'] = (1 - js) * prior + js * hmm.pi_stat
    preds = {name: solution._forecast((*ctx[:2], p, *ctx[3:])) for name, p in priors.items()}
    return preds, js


def evaluate():
    data = pd.read_csv('train.csv', parse_dates=['time']).sort_values(['site', 'time'])
    cases, curves, gains = [], [], []
    for start in FOLDS:
        cutoff = pd.Timestamp('2025-' + start)
        train = data.loc[data.time < cutoff].copy()
        block = data.loc[(data.time >= cutoff) & (data.time < cutoff + pd.Timedelta(days=32))]
        original = ridge.fit(train)
        old = regime_pv.fit(train)
        fitted = solution.fit(train)
        gains.append(dict(start=start, **dict(zip(['low', 'mid', 'high'], fitted['gain']))))
        for site, group in block.groupby('site'):
            assert len(group) == 32 * 96
            for i in range(7, 32):
                h = group.iloc[(i - 7) * 96:i * 96].copy()
                truth = group.iloc[i * 96:(i + 1) * 96]
                f = truth.iloc[:, :5].copy()
                assert list(f) == ['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']
                assert h.time.max() < f.time.min() and train.time.max() < h.time.min()
                ctx = solution._context(fitted, h, f)
                preds = dict(
                    naive=h.power_mw.to_numpy()[-96:],
                    ridge=ridge.predict(original, h, f),
                    teammate=regime_pv.predict(old, h, f),
                    new=solution.predict(fitted, h, f),
                )
                preds.update({k: solution._forecast(ctx, **v) for k, v in ABLATIONS.items()})
                history_preds, js = history_study(ctx, h)
                preds.update(history_preds)
                if i == 7:
                    check = solution.predict(fitted, h.iloc[::-1], f.iloc[::-1])
                    np.testing.assert_allclose(check[::-1], preds['new'], atol=1e-10)
                for v in preds.values():
                    assert v.shape == (96,) and np.isfinite(v).all()
                y = truth.power_mw.to_numpy()
                cap = f.capacity_mw.to_numpy()
                assert ((preds['new'] >= 0) & (preds['new'] <= cap)).all()
                err = {k: np.mean(np.abs(v - y) / cap) * 100 for k, v in preds.items()}
                key = dict(start=start, site=site, day=str(f.time.iloc[0].date()),
                           nonoverlap=(i % 8 == 7))
                cases.append({**key, **err, "js": js})
                if start == FOLDS[-1] and key["nonoverlap"]:
                    curves.append(pd.DataFrame({**key, 'time': f.time.to_numpy(), 'actual': y,
                                            **{k: preds[k] for k in NAMES[:4]}}))
        print('Completed', start, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    r = pd.DataFrame(cases)
    assert len(r) == 375 and r.nonoverlap.sum() == 60
    r.to_csv(OUT / 'cases.csv', index=False, float_format="%.9f")
    pd.concat(curves, ignore_index=True).to_csv(OUT / 'curves_mw.csv', index=False, float_format="%.9f")
    pd.DataFrame(gains).to_csv(OUT / 'gains.csv', index=False, float_format="%.9f")
    sparse = r[r.nonoverlap]
    subsets = {'all': r, 'development': r[r.start.isin(FOLDS[:3])],
               'later': r[r.start.isin(FOLDS[3:])], 'nonoverlap': sparse,
               'extra': r[~r.nonoverlap], 'teacher': sparse[sparse.start == FOLDS[-1]]}
    subsets.update({str(k): v for k, v in r.groupby('start')})
    subsets.update({str(k): v for k, v in r.groupby('site')})
    summary = []
    for tag, b in subsets.items():
        avg = b.groupby('site')[NAMES].mean().mean()
        summary.append(dict(group=tag, n=len(b), wins=int((b.new < b.teammate).sum()),
                            **avg.to_dict()))
    summary = pd.DataFrame(summary).set_index('group')
    summary.to_csv(OUT / 'summary.csv', float_format="%.9f")
    print(summary[['day1','new','stationary','masked1','masked2','masked3','adaptive']].round(5))
    print(summary.iloc[:, :6].round(5).to_string())


if __name__ == '__main__':
    evaluate()
