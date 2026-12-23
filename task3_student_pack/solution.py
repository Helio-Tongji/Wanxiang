"""Task 3 day-ahead PV power forecaster using per-site 3-state Gaussian HMM and state-weighted analogs."""
from __future__ import annotations

import numpy as np
import pandas as pd

SLOTS = np.arange(96)
BANDWIDTH = np.array([0.08, 0.025, 4.0])


class GaussianHMM3:
    """3-state Gaussian HMM fitted by pure-NumPy scaled forward-backward Baum-Welch EM."""

    def __init__(self, n_states: int = 3, n_iter: int = 50, min_var: float = 1e-3):
        self.K = int(n_states)
        self.n_iter = int(n_iter)
        self.min_var = float(min_var)
        self.pi: np.ndarray | None = None
        self.pi_stat: np.ndarray | None = None
        self.A: np.ndarray | None = None
        self.means_hist: np.ndarray | None = None
        self.covs_hist: np.ndarray | None = None

    def _log_gauss(self, X: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
        N, D = X.shape
        log_prob = np.empty((N, self.K), dtype=float)
        eye = self.min_var * np.eye(D, dtype=float)
        const = D * np.log(2.0 * np.pi)
        for k in range(self.K):
            diff = X - means[k]
            cov = covs[k] + eye
            _, logdet = np.linalg.slogdet(cov)
            inv_cov = np.linalg.inv(cov)
            mahal = np.sum((diff @ inv_cov) * diff, axis=1)
            log_prob[:, k] = -0.5 * (const + logdet + mahal)
        return log_prob

    def _scaled_likelihood(self, X: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
        log_b = self._log_gauss(X, means, covs)
        log_b -= np.max(log_b, axis=1, keepdims=True)
        return np.maximum(np.exp(log_b), 1e-300)

    def _forward_backward(
        self, B: np.ndarray, A: np.ndarray, pi: np.ndarray, is_contig: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N, K = B.shape
        alpha = np.empty((N, K), dtype=float)
        scales = np.empty(N, dtype=float)

        a0 = pi * B[0]
        c0 = float(np.sum(a0))
        if c0 <= 1e-300:
            alpha[0] = 1.0 / K
            scales[0] = 1.0
        else:
            alpha[0] = a0 / c0
            scales[0] = c0

        for t in range(1, N):
            pred = alpha[t - 1] @ A if is_contig[t] else pi
            at = pred * B[t]
            ct = float(np.sum(at))
            if ct <= 1e-300:
                alpha[t] = 1.0 / K
                scales[t] = 1.0
            else:
                alpha[t] = at / ct
                scales[t] = ct

        beta = np.ones((N, K), dtype=float)
        for t in range(N - 2, -1, -1):
            if is_contig[t + 1]:
                bt = A @ (B[t + 1] * beta[t + 1])
                beta[t] = bt / scales[t + 1]
            else:
                beta[t] = 1.0

        gamma = alpha * beta
        g_sum = np.sum(gamma, axis=1, keepdims=True)
        gamma = np.where(g_sum > 1e-300, gamma / np.maximum(g_sum, 1e-300), 1.0 / K)

        xi_sum = np.zeros((K, K), dtype=float)
        if N > 1:
            idx = np.nonzero(is_contig[1:])[0]
            if len(idx) > 0:
                right = B[idx + 1] * beta[idx + 1]
                # Numerator of xi_t(i, j): alpha[t, i] * A[i, j] * B[t+1, j] * beta[t+1, j] / scales[t+1]
                xi_batch = (
                    alpha[idx, :, None]
                    * A[None, :, :]
                    * right[:, None, :]
                    / scales[idx + 1, None, None]
                )
                xi_norm = np.sum(xi_batch, axis=(1, 2), keepdims=True)
                xi_batch = np.where(xi_norm > 1e-300, xi_batch / np.maximum(xi_norm, 1e-300), 0.0)
                xi_sum = np.sum(xi_batch, axis=0)

        return alpha, beta, gamma, xi_sum

    def fit(self, X_hist: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
        """Fit HMM emission and transition parameters via deterministic quantile-initialized EM."""
        X_hist = np.asarray(X_hist, dtype=float)
        N, D = X_hist.shape
        K = self.K

        # Deterministic quantile initialization ordered by clearness index k_lmd (col 0)
        q_edges = np.quantile(X_hist[:, 0], np.linspace(0.0, 1.0, K + 1))
        means = np.zeros((K, D), dtype=float)
        covs = np.zeros((K, D, D), dtype=float)
        fallback_cov = np.cov(X_hist.T) + 1e-2 * np.eye(D) if N > 1 else 1e-2 * np.eye(D)
        if fallback_cov.ndim == 0:
            fallback_cov = np.array([[float(fallback_cov)]])

        for k in range(K):
            mask = (X_hist[:, 0] >= q_edges[k] - 1e-6) & (X_hist[:, 0] <= q_edges[k + 1] + 1e-6)
            sub = X_hist[mask]
            if len(sub) >= 2:
                means[k] = sub.mean(axis=0)
                c = np.cov(sub.T)
                covs[k] = (np.array([[float(c)]]) if c.ndim == 0 else c) + 1e-2 * np.eye(D)
            elif len(sub) == 1:
                means[k] = sub[0]
                covs[k] = fallback_cov.copy()
            else:
                means[k] = X_hist.mean(axis=0)
                covs[k] = fallback_cov.copy()

        pi = np.full(K, 1.0 / K, dtype=float)
        A = np.full((K, K), 0.15 / max(K - 1, 1), dtype=float)
        np.fill_diagonal(A, 0.85)

        is_contig = np.zeros(N, dtype=bool)
        if N > 1:
            is_contig[1:] = (dates[1:] - dates[:-1]).days == 1

        eye_d = self.min_var * np.eye(D, dtype=float)
        for _ in range(self.n_iter):
            B = self._scaled_likelihood(X_hist, means, covs)
            _, _, gamma, xi_sum = self._forward_backward(B, A, pi, is_contig)

            pi = gamma.mean(axis=0) + 1e-2
            pi /= pi.sum()
            A = xi_sum + 0.05
            A /= A.sum(axis=1, keepdims=True)

            for k in range(K):
                w = gamma[:, k] + 1e-6
                w_sum = float(np.sum(w))
                means[k] = (w[:, None] * X_hist).sum(axis=0) / w_sum
                diff = X_hist - means[k]
                covs[k] = (diff.T * w) @ diff / w_sum + eye_d

        # Canonical state ordering by ascending mean clearness: low, intermediate, high
        order = np.argsort(means[:, 0])
        self.pi = pi[order]
        self.A = A[np.ix_(order, order)]
        self.means_hist = means[order]
        self.covs_hist = covs[order]

        # Stationary distribution via Markov matrix power
        stat = np.linalg.matrix_power(self.A, 200)[0]
        stat = np.maximum(stat, 1e-6)
        self.pi_stat = stat / stat.sum()

        B_final = self._scaled_likelihood(X_hist, self.means_hist, self.covs_hist)
        _, _, gamma, _ = self._forward_backward(B_final, self.A, self.pi_stat, is_contig)
        return gamma

    def forward_filter_sequence(self, X_hist: np.ndarray) -> np.ndarray:
        """Pure causal forward filter P(S_t = k | o_{1:t}) over a contiguous sequence."""
        X_hist = np.asarray(X_hist, dtype=float)
        B = self._scaled_likelihood(X_hist, self.means_hist, self.covs_hist)
        N, K = B.shape
        alphas = np.empty((N, K), dtype=float)

        a = self.pi_stat * B[0]
        s = float(np.sum(a))
        alphas[0] = a / s if s > 1e-300 else np.full(K, 1.0 / K)

        for t in range(1, N):
            a = (alphas[t - 1] @ self.A) * B[t]
            s = float(np.sum(a))
            alphas[t] = a / s if s > 1e-300 else np.full(K, 1.0 / K)
        return alphas


def _sanitize_series(values: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if np.isfinite(arr).all():
        return arr
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full(arr.shape, fallback, dtype=float)
    idx = np.arange(arr.size, dtype=float)
    flat = arr.reshape(-1)
    mask = finite.reshape(-1)
    return np.interp(idx, idx[mask], flat[mask]).reshape(arr.shape)


def _days(d, col):
    fallback = 20.0 if 'temp' in col else 0.0
    return _sanitize_series(d[col].to_numpy(dtype=float), fallback).reshape(-1, 96)


def _season(d):
    day = d.time.dt.dayofyear.to_numpy()[::96]
    phase = 2 * np.pi * (day - 1) / 365.25
    return np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])


def _geometry(model, d):
    """用预报的非零区间约束平滑日长，按各站太阳正午对齐。"""
    lit = _days(d, 'nwp_ghi') > 0
    width = lit.sum(1)
    length = np.clip(_season(d) @ model['length'], width - 0.8, width + 0.8)
    phase = (SLOTS - model['center']) / np.maximum(length[:, None], 1)
    shape = np.maximum(np.cos(np.pi * phase), 0)**1.2
    return length, shape * lit


def _sky(model, d):
    w, shape = _geometry(model, d)
    peak = np.clip(model['peak'][0] + model['peak'][1] * (w - 48), 300, 1300)
    return shape * peak[:, None]


def _obs(l, c):
    """历史实测的相对辐照量与去除日周期后的对数波动。"""
    k = l.sum(1) / np.maximum(c.sum(1), 1)
    r = np.std(l - k[:, None] * c, axis=1) / np.maximum(c.max(1), 1)
    return np.column_stack([k, np.log(0.015 + r) * 0.25])


def _signals(m, d, c):
    """只使用预测开始前可获得的预报。"""
    g = _days(d, 'nwp_ghi')
    t = _days(d, 'nwp_temp')
    k = g.sum(1) / np.maximum(c.sum(1), 1)
    texture = np.diff(t, n=2, axis=1).std(1)
    anomaly = t.mean(1) - _season(d) @ m['temp']
    return np.column_stack([k, texture, anomaly])


def _pv(g, t):
    u = g / 1000
    return np.stack([u, u * (t - 25) / 25, u * u], axis=-1)


def _envelope(lengths, peaks):
    """合并三站训练日，近似拟合峰值随日长变化的 97.5% 分位线。"""
    X = np.column_stack([np.ones(len(lengths)), np.array(lengths) - 48])
    y = np.array(peaks)
    w = np.ones(len(y))
    for _ in range(30):
        peak = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        e = y - X @ peak
        w = np.sqrt(np.where(e > 0, 0.975, 0.025) / (np.abs(e) + 1))
    return peak


def _gains(u, v, states):
    """各状态下最小化 sum gamma * |v - b*u|，b 为 v/u 的加权中位数。"""
    i, j = np.nonzero(np.abs(u) > 1e-6)
    ratio = v[i, j] / u[i, j]
    order = np.argsort(ratio)
    weight = np.abs(u[i, j])[:, None] * states[i]
    cumulative = np.cumsum(weight[order], axis=0)
    idx = (cumulative >= 0.5 * cumulative[-1]).argmax(axis=0)
    return np.clip(ratio[order[idx]], 0, 1)


def fit(train: pd.DataFrame) -> dict:
    """所有预处理、跨站参考日和状态估计均严格限定在传入的训练集。"""
    models = {}
    lengths, peaks = [], []
    groups = {s: d.sort_values('time') for s, d in train.groupby('site')}
    for s, d in groups.items():
        g, t, l = [_days(d, col) for col in ('nwp_ghi', 'nwp_temp', 'lmd_ghi')]
        B = _season(d)
        m = models[s] = {}
        center = (g @ SLOTS) / np.maximum(g.sum(1), 1)
        m['center'] = np.median(center[g.sum(1) >= np.median(g.sum(1))])
        m['length'] = np.linalg.lstsq(B, (g > 0).sum(1), rcond=None)[0]
        m['temp'] = np.linalg.lstsq(B, t.mean(1), rcond=None)[0]
        w, shape = _geometry(m, d)
        lengths.extend(w)
        peaks.extend(l.sum(1) / np.maximum(shape.sum(1), 1))
        X = _pv(l, _days(d, 'lmd_temp')).reshape(-1, 3)
        y = _sanitize_series((d.power_mw / d.capacity_mw).to_numpy(dtype=float), 0.0)
        m['beta'] = np.linalg.lstsq(X, y, rcond=None)[0]

    peak = _envelope(lengths, peaks)
    features, states, levels, u, v, sites = [], [], [], [], [], []
    for s, d in groups.items():
        m = models[s]
        m['peak'] = peak
        c = _sky(m, d)
        obs = _obs(_days(d, 'lmd_ghi'), c)
        feats = _signals(m, d, c)
        dates = pd.DatetimeIndex(d.time.iloc[::96])
        hmm = m['hmm'] = GaussianHMM3(n_iter=30)
        gamma = hmm.fit(obs, dates)
        features.extend(feats)
        states.extend(gamma)
        levels.extend(obs[:, 0])
        sites.extend([s] * len(dates))
        u.extend(_days(d, 'nwp_ghi') - feats[:, 0, None] * c)
        v.extend(_days(d, 'lmd_ghi') - obs[:, 0, None] * c)

    ids = np.argsort(levels)
    return dict(local=models, features=np.array(features)[ids], states=np.array(states)[ids],
                levels=np.array(levels)[ids], sites=np.array(sites)[ids],
                gain=_gains(np.array(u), np.array(v), np.array(states)))


def _context(models, history, forecast):
    site = forecast.site.iloc[0]
    m = models['local'][site]
    hmm = m['hmm']
    h = history.sort_values('time')
    order = np.argsort(forecast.time.to_numpy())
    d = forecast.iloc[order]
    c = _sky(m, d)
    obs = _obs(_days(h, 'lmd_ghi'), _sky(m, h))
    prior = hmm.forward_filter_sequence(obs)[-1] @ hmm.A
    x = _signals(m, d, c)[0]
    return models, m, prior, x, c[0], d, np.argsort(order)


def _forecast(ctx, *, prior_power=0.5, median=True, detail=None,
              texture=True, pooled=True, scale=BANDWIDTH):
    """可选参数只用于消融实验。正式预测统一使用默认值。"""
    models, m, prior, x, c, d, inv = ctx
    F, G, Y = models['features'], models['states'], models['levels']
    if not pooled:
        use = models['sites'] == d.site.iloc[0]
        F, G, Y = F[use], G[use], Y[use]
    diff = (F - x) / scale
    if not texture:
        diff[:, 1] = 0
    dist = (diff**2).sum(axis=1)
    ratio = prior / np.maximum(G.mean(0), 1e-9)
    w = np.exp(-0.5 * (dist - dist.min())) * (G @ (ratio**prior_power))
    w /= w.sum()
    k = np.interp(0.5, np.cumsum(w) - 0.5 * w, Y) if median else w @ Y
    gain = (w @ G) @ models['gain'] if detail is None else detail
    g = _sanitize_series(d.nwp_ghi.to_numpy(dtype=float), 0.0)
    temp = _sanitize_series(d.nwp_temp.to_numpy(dtype=float), 20.0)
    cap = _sanitize_series(d.capacity_mw.to_numpy(dtype=float), 0.0)
    irr = np.maximum(k * c + gain * (g - x[0] * c), 0)
    y = _pv(irr, temp) @ m['beta']
    pred = np.clip(np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0), 0, 1) * cap
    return pred[inv]


def predict(models: dict, history: pd.DataFrame, forecast: pd.DataFrame) -> np.ndarray:
    """返回与 forecast 同序的 96 个 MW 值。不同测试样本之间不共享信息。"""
    return _forecast(_context(models, history, forecast))
