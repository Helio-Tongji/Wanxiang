"""Task 3: HMM-RegimePV — pure NumPy/Pandas regime-aware day-ahead PV forecaster.

Algorithm overview (per site, strictly causal, zero external files read):
1. Solar-geometry clear-sky envelope G_clear(doy, slot):
   1st-order annual Fourier harmonic upper-envelope fitted by asymmetric IRLS (tau=0.96).
2. 3-state Gaussian HMM (Baum-Welch EM with scaled forward-backward, pure NumPy):
   Daily latent weather states (0=Overcast, 1=Cloudy/Volatile, 2=Sunny/Clear) are inferred
   from historical observed summaries (k_lmd, r_lmd). NWP emission distributions over
   (k_nwp, r_nwp, k_nwp_noon) are estimated using smoothed state posteriors.
3. Causal target-day Bayesian inference:
   Forward filter over the 7-day history yields alpha_{t-1}; Markov transition yields
   pi_prior = alpha_{t-1} @ A; Bayesian fusion with target-day NWP likelihood yields
   posterior state distribution gamma_post.
4. State-conditioned L1 Mixture of Experts (IRLS-L1):
   Scale-invariant physical basis Phi (11 dims) is fitted per latent state with weighted
   IRLS minimizing L1 loss (matching the nMAE metric). Predictions are posterior-weighted
   expectations clipped to [0, 1] * capacity_mw, with exact 0.0 MW when nwp_ghi <= 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42


def fit_solar_clearsky(site_df: pd.DataFrame, tau: float = 0.96) -> np.ndarray:
    """Fit periodic 1st-order solar declination harmonic upper-envelope (367, 96)."""
    piv = site_df.pivot(index="date", columns="slot", values="lmd_ghi").sort_index(axis=1)
    doys = pd.DatetimeIndex(piv.index).day_of_year.to_numpy(dtype=float)
    theta = 2.0 * np.pi * doys / 365.25
    B = np.column_stack([np.ones_like(theta), np.cos(theta), np.sin(theta)])

    all_doys = np.arange(1, 367, dtype=float)
    th_all = 2.0 * np.pi * all_doys / 365.25
    B_all = np.column_stack([np.ones_like(th_all), np.cos(th_all), np.sin(th_all)])

    table = np.zeros((367, 96), dtype=float)
    Y = piv.to_numpy(dtype=float)
    slots = piv.columns.to_numpy(dtype=int)
    reg = np.diag([1e-4, 5e-2, 5e-2])

    for col_idx, s in enumerate(slots):
        y = Y[:, col_idx]
        if not np.isfinite(y).all():
            y = np.nan_to_num(y, nan=0.0)
        if np.max(y) < 1.0:
            continue
        w = np.ones_like(y)
        beta = np.zeros(3, dtype=float)
        for _ in range(14):
            BW = B.T * w
            beta = np.linalg.solve(BW @ B + reg, BW @ y)
            r = y - B @ beta
            w = np.where(r >= 0.0, tau, 1.0 - tau) / (np.abs(r) + 4.0)
        table[1:, s] = np.maximum(B_all @ beta, 0.0)

    # Ensure DOY=0 falls back safely to DOY=1
    table[0] = table[1]
    return table


def smooth_1d(arr: np.ndarray, win: int) -> np.ndarray:
    """Edge-padded moving average of odd window width."""
    kernel = np.ones(win, dtype=float) / float(win)
    pad = win // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def _pivot_matrix(df: pd.DataFrame, col: str) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Pivot long 15-min dataframe to (n_days, 96) ordered array without dropping columns."""
    piv = df.pivot_table(index="date", columns="slot", values=col, aggfunc="mean")
    piv = piv.reindex(columns=np.arange(96), fill_value=0.0).sort_index()
    return pd.DatetimeIndex(piv.index), piv.to_numpy(dtype=float)


def extract_daily_summaries(
    df_days: pd.DataFrame, cs_table: np.ndarray, has_actuals: bool
) -> pd.DataFrame:
    """Summarize each 96-step day into dimensionless clearness and roughness descriptors."""
    df = df_days.copy()
    doy = np.clip(df["time"].dt.day_of_year.to_numpy(dtype=int), 1, 366)
    slot = (df["time"].dt.hour * 4 + df["time"].dt.minute // 15).to_numpy(dtype=int)
    df["date"] = df["time"].dt.floor("D")
    df["slot"] = slot
    df["cs_ghi"] = cs_table[doy, slot]

    dates, piv_cs = _pivot_matrix(df, "cs_ghi")
    _, piv_nwp = _pivot_matrix(df, "nwp_ghi")
    piv_nwp = np.maximum(np.nan_to_num(piv_nwp, nan=0.0), 0.0)
    piv_cs = np.maximum(np.nan_to_num(piv_cs, nan=0.0), 0.0)

    cs_sum = np.maximum(piv_cs.sum(axis=1), 10.0)
    nwp_sum = np.maximum(piv_nwp.sum(axis=1), 10.0)
    k_nwp = piv_nwp.sum(axis=1) / cs_sum
    r_nwp = np.abs(np.diff(piv_nwp, axis=1)).sum(axis=1) / nwp_sum
    k_nwp_noon = piv_nwp[:, 36:60].sum(axis=1) / np.maximum(piv_cs[:, 36:60].sum(axis=1), 10.0)

    out = pd.DataFrame(
        {
            "date": dates,
            "k_nwp": k_nwp,
            "r_nwp": r_nwp,
            "k_nwp_noon": k_nwp_noon,
        }
    )

    if has_actuals:
        _, piv_lmd = _pivot_matrix(df, "lmd_ghi")
        piv_lmd = np.maximum(np.nan_to_num(piv_lmd, nan=0.0), 0.0)
        lmd_sum = np.maximum(piv_lmd.sum(axis=1), 10.0)
        out["k_lmd"] = piv_lmd.sum(axis=1) / cs_sum
        out["r_lmd"] = np.abs(np.diff(piv_lmd, axis=1)).sum(axis=1) / lmd_sum
    return out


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
        self.means_nwp: np.ndarray | None = None
        self.covs_nwp: np.ndarray | None = None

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

    def fit(self, X_hist: np.ndarray, X_nwp: np.ndarray, dates: pd.DatetimeIndex) -> GaussianHMM3:
        """Fit HMM emission and transition parameters via deterministic quantile-initialized EM."""
        X_hist = np.asarray(X_hist, dtype=float)
        X_nwp = np.asarray(X_nwp, dtype=float)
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

        # Canonical state ordering by ascending mean clearness: 0=Overcast, 1=Cloudy, 2=Sunny
        order = np.argsort(means[:, 0])
        self.pi = pi[order]
        self.A = A[np.ix_(order, order)]
        self.means_hist = means[order]
        self.covs_hist = covs[order]

        # Stationary distribution via Markov matrix power
        stat = np.linalg.matrix_power(self.A, 200)[0]
        stat = np.maximum(stat, 1e-6)
        self.pi_stat = stat / stat.sum()

        # Estimate NWP emission distributions from smoothed posteriors in canonical order
        B_final = self._scaled_likelihood(X_hist, self.means_hist, self.covs_hist)
        _, _, gamma_final, _ = self._forward_backward(B_final, self.A, self.pi_stat, is_contig)

        Dn = X_nwp.shape[1]
        self.means_nwp = np.zeros((K, Dn), dtype=float)
        self.covs_nwp = np.zeros((K, Dn, Dn), dtype=float)
        eye_dn = self.min_var * np.eye(Dn, dtype=float)
        for k in range(K):
            w = gamma_final[:, k] + 1e-6
            w_sum = float(np.sum(w))
            self.means_nwp[k] = (w[:, None] * X_nwp).sum(axis=0) / w_sum
            diff = X_nwp - self.means_nwp[k]
            self.covs_nwp[k] = (diff.T * w) @ diff / w_sum + eye_dn
        return self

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

    def infer_target_day(
        self,
        X_hist_7d: np.ndarray | None,
        x_nwp_target: np.ndarray,
        use_markov_history: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Infer (alpha_seq, pi_prior, gamma_post) for target day from 7d history + NWP."""
        x_nwp_target = np.asarray(x_nwp_target, dtype=float)
        if use_markov_history and X_hist_7d is not None and len(X_hist_7d) > 0:
            alpha_seq = self.forward_filter_sequence(X_hist_7d)
            pi_prior = alpha_seq[-1] @ self.A
        else:
            alpha_seq = np.repeat(self.pi_stat[None, :], 7, axis=0)
            pi_prior = self.pi_stat.copy()

        pi_prior = np.maximum(pi_prior, 1e-9)
        pi_prior /= pi_prior.sum()

        log_like = self._log_gauss(x_nwp_target[None, :], self.means_nwp, self.covs_nwp)[0]
        log_post = np.log(pi_prior) + log_like
        log_post -= np.max(log_post)
        gamma_post = np.exp(log_post)
        gamma_post /= np.sum(gamma_post)
        return alpha_seq, pi_prior, gamma_post


def fit_irls_l1(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 1.5,
    n_iter: int = 20,
) -> np.ndarray:
    """Fast vectorized IRLS for weighted L1 (median) linear regression."""
    Xd = np.column_stack([np.ones(len(X), dtype=float), X])
    P = Xd.shape[1]
    reg = l2_reg * np.eye(P, dtype=float)
    reg[0, 0] = 0.0
    sw = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    w = sw.copy()
    beta = np.zeros(P, dtype=float)
    for _ in range(n_iter):
        XW = Xd.T * w
        beta = np.linalg.solve(XW @ Xd + reg, XW @ y)
        res = np.abs(y - Xd @ beta)
        w = sw / np.maximum(res, 1e-3)
    return beta


def predict_irls_l1(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return beta[0] + X @ beta[1:]


def make_physical_basis(
    nwp_ghi: np.ndarray,
    nwp_temp: np.ndarray,
    cs_ghi: np.ndarray,
    pi_prior: np.ndarray,
    gamma_post: np.ndarray,
    state_k_means: np.ndarray,
) -> np.ndarray:
    """Construct 11-dim scale-invariant physical basis for a single 96-step day."""
    g = np.maximum(nwp_ghi, 0.0) / 1000.0
    c = np.maximum(cs_ghi, 0.0) / 1000.0
    g_s3 = smooth_1d(g, 3)
    g_s5 = smooth_1d(g, 5)
    g_ceil = np.minimum(g, c * 1.02)
    g_excess = np.maximum(g - c, 0.0)

    c_day = max(float(c.sum()), 0.1)
    k_day = float(g.sum()) / c_day
    t_c = (nwp_temp - 25.0) / 25.0

    k_markov = float(pi_prior @ state_k_means)
    k_bayes = float(gamma_post @ state_k_means)

    return np.column_stack(
        [
            g,
            g_s3,
            g_s5,
            g_ceil,
            g_excess,
            c,
            g ** 2,
            g * t_c,
            c * k_day,
            c * k_markov,
            c * k_bayes,
        ]
    )


def _fit_single_site(site_df: pd.DataFrame) -> dict:
    df = site_df.sort_values("time").reset_index(drop=True).copy()
    df["date"] = df["time"].dt.floor("D")
    df["slot"] = (df["time"].dt.hour * 4 + df["time"].dt.minute // 15).astype(int)
    cap = float(df["capacity_mw"].iloc[0])
    df["p_norm"] = df["power_mw"].to_numpy(dtype=float) / cap

    cs_table = fit_solar_clearsky(df, tau=0.96)
    daily = extract_daily_summaries(df, cs_table, has_actuals=True)
    dates = pd.DatetimeIndex(daily["date"])
    X_h_all = daily[["k_lmd", "r_lmd"]].to_numpy(dtype=float)
    X_n_all = daily[["k_nwp", "r_nwp", "k_nwp_noon"]].to_numpy(dtype=float)

    hmm = GaussianHMM3(n_states=3, n_iter=50, min_var=1e-3).fit(X_h_all, X_n_all, dates)

    _, piv_nwp_g = _pivot_matrix(df, "nwp_ghi")
    _, piv_nwp_t = _pivot_matrix(df, "nwp_temp")
    _, piv_p = _pivot_matrix(df, "p_norm")
    doys = np.clip(dates.day_of_year.to_numpy(dtype=int), 1, 366)

    Phi_list, y_list, G_list = [], [], []
    for i in range(7, len(dates)):
        if (dates[i] - dates[i - 7]).days != 7:
            continue
        cs_i = cs_table[int(doys[i])]
        _, pi_p, gam_p = hmm.infer_target_day(
            X_h_all[i - 7 : i], X_n_all[i], use_markov_history=True
        )
        Phi_d = make_physical_basis(
            piv_nwp_g[i],
            piv_nwp_t[i],
            cs_i,
            pi_p,
            gam_p,
            hmm.means_hist[:, 0],
        )
        act = piv_nwp_g[i] > 0.0
        if not np.any(act):
            continue
        Phi_list.append(Phi_d[act])
        y_list.append(piv_p[i, act])
        G_list.append(np.repeat(gam_p[None, :], int(np.sum(act)), axis=0))

    Phi_tr = np.vstack(Phi_list)
    y_tr = np.concatenate(y_list)
    G_tr = np.vstack(G_list)

    m_phi = Phi_tr.mean(axis=0)
    s_phi = np.maximum(Phi_tr.std(axis=0), 1e-6)
    Phi_z = (Phi_tr - m_phi) / s_phi

    experts = [
        fit_irls_l1(Phi_z, y_tr, sample_weight=G_tr[:, k] + 0.03, l2_reg=1.5, n_iter=20)
        for k in range(3)
    ]

    return {
        "cs_table": cs_table,
        "hmm": hmm,
        "m_phi": m_phi,
        "s_phi": s_phi,
        "experts": experts,
    }


def fit(train: pd.DataFrame) -> dict:
    """Fit per-site solar clear-sky envelope, 3-state Gaussian HMM, and L1 regime experts."""
    np.random.seed(SEED)
    models = {}
    for site, site_df in train.groupby("site", sort=True):
        models[site] = _fit_single_site(site_df)
    return models


def predict(models: dict, history: pd.DataFrame, forecast: pd.DataFrame) -> np.ndarray:
    """Predict 96 day-ahead PV power values (MW) in the exact row order of forecast."""
    site = forecast["site"].iloc[0]
    m = models[site]
    cap = forecast["capacity_mw"].to_numpy(dtype=float)

    # Sort copies chronologically while preserving inverse permutation to restore original order
    fc_times = forecast["time"].to_numpy()
    fc_order = np.argsort(fc_times, kind="mergesort")
    fc_inv = np.empty_like(fc_order)
    fc_inv[fc_order] = np.arange(len(fc_order))

    hist = history.sort_values("time", kind="mergesort").reset_index(drop=True)
    fc = forecast.iloc[fc_order].reset_index(drop=True)

    cs_table = m["cs_table"]
    hmm: GaussianHMM3 = m["hmm"]

    d_hist = extract_daily_summaries(hist, cs_table, has_actuals=True)
    d_fc = extract_daily_summaries(fc, cs_table, has_actuals=False)
    X_h7 = d_hist[["k_lmd", "r_lmd"]].to_numpy(dtype=float)[-7:]
    x_nt = d_fc[["k_nwp", "r_nwp", "k_nwp_noon"]].to_numpy(dtype=float)[0]

    _, pi_p, gam_p = hmm.infer_target_day(X_h7, x_nt, use_markov_history=True)

    doy = int(np.clip(fc["time"].dt.day_of_year.iloc[0], 1, 366))
    slots = (fc["time"].dt.hour * 4 + fc["time"].dt.minute // 15).to_numpy(dtype=int)
    cs_i = cs_table[doy, np.clip(slots, 0, 95)]
    nwp_g = np.nan_to_num(fc["nwp_ghi"].to_numpy(dtype=float), nan=0.0)
    nwp_t = np.nan_to_num(fc["nwp_temp"].to_numpy(dtype=float), nan=20.0)

    Phi_d = make_physical_basis(
        nwp_g, nwp_t, cs_i, pi_p, gam_p, hmm.means_hist[:, 0]
    )

    pred_norm = np.zeros(len(fc), dtype=float)
    act = nwp_g > 0.0
    if np.any(act):
        Phi_z = (Phi_d[act] - m["m_phi"]) / m["s_phi"]
        p_mix = np.zeros(int(np.sum(act)), dtype=float)
        for k in range(3):
            p_mix += gam_p[k] * predict_irls_l1(m["experts"][k], Phi_z)
        pred_norm[act] = np.clip(p_mix, 0.0, 1.0)

    pred_mw = pred_norm[fc_inv] * cap
    pred_mw = np.asarray(pred_mw, dtype=float).reshape(-1)
    if pred_mw.shape != (96,) or not np.isfinite(pred_mw).all():
        pred_mw = np.clip(np.nan_to_num(pred_mw, nan=0.0, posinf=0.0, neginf=0.0), 0.0, float(cap[0]))
    return pred_mw
