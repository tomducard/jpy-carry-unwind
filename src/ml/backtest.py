from __future__ import annotations
from typing import List, Tuple, Iterable, Dict

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
)

# --------- helpers métriques ---------
def evaluate_prob(y_true: pd.Series, p: np.ndarray, thresh: float = 0.5) -> dict:
    """AUC / PR_AUC / F1 pour un seuil donné."""
    y_true = pd.Series(y_true).astype(int)
    out = {"thr": float(thresh)}

    if y_true.nunique() == 2:
        out["AUC"] = float(roc_auc_score(y_true, p))
        out["PR_AUC"] = float(average_precision_score(y_true, p))
        out["F1@thr"] = float(f1_score(y_true, (p > thresh).astype(int)))
    else:
        out["AUC"] = np.nan
        out["PR_AUC"] = np.nan
        out["F1@thr"] = np.nan
    return out


def best_f1_threshold(y_true: pd.Series, p: np.ndarray, grid=None) -> tuple[float, float]:
    """Cherche le seuil qui maximise F1 sur un petit grid."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)
    y_true = pd.Series(y_true).astype(int)

    best_t, best_f1 = 0.5, 0.0
    for t in grid:
        y_hat = (p > t).astype(int)
        if y_true.nunique() < 2:
            f1 = 0.0
        else:
            f1 = f1_score(y_true, y_hat, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t), float(best_f1)


def precision_at_topk(y_true: pd.Series, p: np.ndarray, frac: float = 0.05) -> float:
    """Précision en ne gardant que les K% jours avec la proba la plus élevée."""
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p)
    n = len(p)
    if n == 0:
        return np.nan
    k = max(1, int(frac * n))
    idx = np.argsort(p)[-k:]
    y_hat = np.zeros_like(y_true, dtype=int)
    y_hat[idx] = 1
    return float(precision_score(y_true, y_hat, zero_division=0))


def threshold_for_topk(p_train: np.ndarray, frac: float) -> float:
    """Seuil sur train pour déclencher K% d’alertes (≈ quantile)."""
    q = 1.0 - frac
    return float(np.quantile(p_train, q))


def yearly_hit_rate(index, y_true, p, frac=0.10) -> pd.DataFrame:
    """precision@topK par année, juste pour diagnostic."""
    df = pd.DataFrame({"y": y_true, "p": p}, index=index)
    out = []
    for year in sorted(df.index.year.unique()):
        d = df[df.index.year == year]
        if len(d) < 10:
            continue
        k = max(1, int(frac * len(d)))
        topk = d.nlargest(k, "p")
        out.append((year, float(topk["y"].mean()), float(d["y"].mean())))
    return pd.DataFrame(out, columns=["year", "prec@topK", "prev"])



def make_expanding_splits(
    index: pd.DatetimeIndex,
    n_splits: int = 5,
    test_size: int = 252,
    embargo: int = 5,
    H: int | None = None,
    prewarn_days: int | None = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:

    eff_embargo = embargo
    if H is not None:
        eff_embargo = max(eff_embargo, H)
    if prewarn_days is not None:
        eff_embargo = max(eff_embargo, prewarn_days)

    n = len(index)
    first_test_start = n - n_splits * test_size
    first_test_start = max(test_size, first_test_start)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    test_start = first_test_start
    while test_start + test_size <= n:
        train_end = max(0, test_start - eff_embargo)
        tr = np.arange(0, train_end)
        te = np.arange(test_start, test_start + test_size)
        if len(tr) > 0 and len(te) > 0:
            splits.append((tr, te))
        test_start += test_size
    return splits



def run_backtest(
    X: pd.DataFrame,
    y: pd.Series,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    *,
    exclude_meetings_train: bool = False,
    meeting_prefix: str = "D_BOJ_",
    topk_fracs: Iterable[float] = (0.02, 0.05, 0.10),
    hgb_params: dict | None = None,
) -> Dict[str, dict]:

    if hgb_params is None:
        hgb_params = dict(
            max_depth=2,
            learning_rate=0.03,
            max_iter=1200,
            min_samples_leaf=20,
            l2_regularization=0.0,
            random_state=42,
        )

    y = pd.Series(y).astype(int)
    X = X.copy()

    metrics_lr: list[dict] = []
    metrics_hgb: list[dict] = []

    # Pour reconstruire les prédictions OOS HGB
    y_oof_list: list[pd.Series] = []
    p_oof_list: list[pd.Series] = []

    meet_cols = [c for c in X.columns if c.startswith(meeting_prefix) and c.endswith("_t1")]

    for fold, (tr, te) in enumerate(splits, start=1):
        Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
        ytr, yte = y.iloc[tr].copy(), y.iloc[te].copy()

        # exclusion of meetings days
        if exclude_meetings_train and meet_cols:
            bad = (Xtr[meet_cols].sum(axis=1) > 0)
            Xtr, ytr = Xtr[~bad], ytr[~bad]

        prev_tr, prev_te = float(ytr.mean()), float(yte.mean())
        if ytr.nunique() < 2 or yte.nunique() < 2:
            print(f"[Fold {fold}] ⏭️ skipped (one class) | prev_tr={prev_tr:.3f}, prev_te={prev_te:.3f}")
            continue

        # ========== LOGIT ==========
        lr = LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=300)
        lr.fit(Xtr, ytr)
        p_tr_lr = lr.predict_proba(Xtr)[:, 1]
        p_te_lr = lr.predict_proba(Xte)[:, 1]

        # optimal F1
        t_lr, f1_lr_best = best_f1_threshold(yte, p_te_lr)
        m_lr = evaluate_prob(yte, p_te_lr, thresh=t_lr)
        m_lr.update({"F1@best": f1_lr_best, "Prev": prev_te})

        # TopK calibration
        for f in topk_fracs:
            thr_k = threshold_for_topk(p_tr_lr, frac=f)
            prec_k = precision_at_topk(yte, p_te_lr, frac=f)
            m_lr[f"Prec@Top{int(f * 100)}%"] = prec_k

        metrics_lr.append(m_lr)

        # ========== HGB ==========
        hgb = HistGradientBoostingClassifier(**hgb_params).fit(Xtr, ytr)
        p_tr_hgb = hgb.predict_proba(Xtr)[:, 1]
        p_te_hgb = hgb.predict_proba(Xte)[:, 1]

        t_hgb, f1_hgb_best = best_f1_threshold(yte, p_te_hgb)
        m_hgb = evaluate_prob(yte, p_te_hgb, thresh=t_hgb)
        m_hgb.update({"F1@best": f1_hgb_best, "Prev": prev_te})

        for f in topk_fracs:
            thr_k = threshold_for_topk(p_tr_hgb, frac=f)
            prec_k = precision_at_topk(yte, p_te_hgb, frac=f)
            m_hgb[f"Prec@Top{int(f * 100)}%"] = prec_k

        metrics_hgb.append(m_hgb)

        print(
            f"[Fold {fold}] prev_tr={prev_tr:.3f} prev_te={prev_te:.3f} | "
            f"LOGIT AUC={m_lr['AUC']:.3f} PR={m_lr['PR_AUC']:.3f} F1*={m_lr['F1@best']:.3f} | "
            f"HGB AUC={m_hgb['AUC']:.3f} PR={m_hgb['PR_AUC']:.3f} F1*={m_hgb['F1@best']:.3f}"
        )

        # HGB: top features 
        try:
            imp = pd.Series(hgb.feature_importances_, index=X.columns).sort_values(ascending=False)
            print("   HGB top:", ", ".join([f"{k}:{v:.3f}" for k, v in imp.head(5).items()]))
        except Exception:
            pass

        # annual Top10%
        yr = yearly_hit_rate(Xte.index, yte, p_te_hgb, frac=0.10)
        if not yr.empty:
            print("   Yearly prec@10%:", yr.to_dict(orient="records"))

        # 🔥 On stocke les prédictions OOS HGB pour ce fold
        y_oof_list.append(yte.copy())
        p_oof_list.append(pd.Series(p_te_hgb, index=Xte.index))

    # finale agg
    def agg(ms: List[dict]) -> dict:
        if not ms:
            return {}
        df = pd.DataFrame(ms)
        out = df.mean(numeric_only=True).round(4).to_dict()
        return {k: float(v) for k, v in out.items()}

    print("\n=== Summary (expanding + TopK calibrated, simple backtest) ===")
    res_lr = agg(metrics_lr)
    res_hgb = agg(metrics_hgb)
    print("Logit:", res_lr)
    print("HGB  :", res_hgb)

    # 🔥 On reconstruit un y_oof / p_oof global (HGB) pour le trading
    if y_oof_list:
        y_oof = pd.concat(y_oof_list).sort_index()
        p_oof = pd.concat(p_oof_list).reindex(y_oof.index)
    else:
        y_oof = pd.Series(dtype=int)
        p_oof = pd.Series(dtype=float)

    return {
        "logit": res_lr,
        "hgb": res_hgb,
        "oof_hgb": {
            "y": y_oof,
            "p": p_oof,
        },
    }


