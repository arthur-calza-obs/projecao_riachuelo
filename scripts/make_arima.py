import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass
from itertools import product
from typing import Optional, Tuple, List, Union

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ----------------------------
# Wrapper para metadados/props
# ----------------------------
@dataclass
class MakeARIMAResult:
    order: Tuple[int, int, int]
    trend: str
    summary: str
    accuracy: Optional[dict]               # {'RMSE':..., 'MAE':..., 'MAPE':..., 'teste_periodos': N} ou None
    leaderboard: Optional[pd.DataFrame]    # ranking das especificações testadas (ou None)


def _ensure_trends_arg(trends: Union[None, str, List[str], Tuple[str, ...]]) -> List[str]:
    """
    Normaliza o argumento trends:
    - None     -> ['t']
    - 'all'    -> ['n','c','t','ct']
    - 'c'/'t'/... -> [label]
    - lista/tupla -> retorna como lista
    """
    if trends is None:
        return ['t']
    if isinstance(trends, str):
        if trends.lower() == 'all':
            return ['n', 'c', 't', 'ct']
        return [trends]
    if isinstance(trends, (list, tuple)):
        return list(trends)
    # fallback seguro
    return ['t']


def _compute_accuracy(y_true: pd.Series, y_pred: pd.Series) -> dict:
    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae  = mean_absolute_error(y_true, y_pred)
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))) if mask.any() else np.nan
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


def make_ARIMA(
    base: pd.DataFrame,
    serie: str,
    coluna_data: Optional[str] = None,
    p_max: int = 1,
    d_max: int = 0,
    q_max: int = 1,
    trends: Union[None, str, List[str], Tuple[str, ...]] = None,   # None->'t'; 'all'->['n','c','t','ct']; ou lista
    teste_periodos: int = 8,
    passos_frente: int = 6,
    order_manual: Optional[Tuple[int, int, int]] = None,           # pular seleção e usar esta ordem
    trend_manual: Optional[str] = None,                             # ex: 'ct'
    manual_fit_period: str = "full"                                 # 'train' (usa .apply) ou 'full' (reestima no full)
) -> Tuple[pd.DataFrame, pd.DataFrame, MakeARIMAResult]:
    """
    Gera:
      - df_ARIMA: índice = data (ou o índice original), colunas [serie, 'serie_fitted_proj']
      - df_betas: DataFrame ['parametro','beta'] com os parâmetros estimados
      - meta: objeto MakeARIMAResult com .order, .trend, .summary, .accuracy, .leaderboard

    Modos de operação:
      (A) Seleção automática (pseudo-OOS):
          - Faz split treino/teste
          - Seleciona (p,d,q,trend) por menor RMSE (desempate MAE), entre p∈[0..p_max], d∈[0..d_max], q∈[0..q_max]
          - Ajusta no TREINO, e aplica os MESMOS PARÂMETROS (.apply) na série completa
      (B) Ordem manual:
          - Define diretamente order_manual=(p,d,q) e trend_manual (ex.: 'ct')
          - Se manual_fit_period='train': estima no treino e **aplica** (.apply) na série completa (não reestima)
          - Se manual_fit_period='full' : estima direto na série completa (sem .apply)
          - Em 'train', calcula accuracy no holdout; em 'full', accuracy=None.

    Observações:
      - Aceita p_max/d_max/q_max = 0 (permite AR puro, MA puro, random walk etc.)
      - Se coluna_data for None, usa o índice atual do DataFrame sem conversão de datas.
    """
    # -------- validações básicas --------
    if serie not in base.columns:
        raise KeyError(f"A coluna '{serie}' não existe em 'base'.")

    if manual_fit_period not in ("train", "full"):
        raise ValueError("manual_fit_period deve ser 'train' ou 'full'.")

    df = base.copy()

    # índice temporal, se fornecido
    if coluna_data is not None:
        if coluna_data not in df.columns and coluna_data != df.index.name:
            raise KeyError(f"coluna_data='{coluna_data}' não está em 'base'.")
        if coluna_data in df.columns:  # permite já estar no index também
            df[coluna_data] = pd.to_datetime(df[coluna_data], dayfirst=True, errors="coerce")
            df = df.dropna(subset=[coluna_data]).set_index(coluna_data).sort_index()
        else:
            # já está no índice; garantir datetime se fizer sentido
            try:
                df.index = pd.to_datetime(df.index, dayfirst=True, errors="coerce")
                df = df[~df.index.to_series().isna()].sort_index()
            except Exception:
                # se não for conversível, seguimos com o índice como está
                df = df.sort_index()

    # série numérica
    y_full = pd.to_numeric(df[serie], errors="coerce").dropna()

    # ------------------------------
    # (B) ORDEM MANUAL
    # ------------------------------
    if order_manual is not None:
        if trend_manual is None:
            trend_manual = 't'  # default pragmático

        if manual_fit_period == "full":
            # === reestima no conjunto completo ===
            fitted_all = ARIMA(
                endog=y_full,
                order=tuple(map(int, order_manual)),
                trend=trend_manual,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()

            fitted_in = fitted_all.fittedvalues
            fc_mean   = fitted_all.get_forecast(steps=int(passos_frente)).predicted_mean

            # monta df_ARIMA
            last_obs  = y_full.index.max() if len(y_full.index) > 0 else None
            idx_union = y_full.index.union(fc_mean.index)

            df_ARIMA = pd.DataFrame(index=idx_union)
            df_ARIMA[serie] = y_full.reindex(idx_union)

            serie_fitted_proj = pd.Series(index=idx_union, dtype="float64")
            serie_fitted_proj.loc[fitted_in.index] = fitted_in.values
            if last_obs is not None:
                future_mask = serie_fitted_proj.index > last_obs
                serie_fitted_proj.loc[future_mask] = fc_mean.reindex(serie_fitted_proj.index[future_mask]).values
            else:
                serie_fitted_proj.iloc[-len(fc_mean):] = fc_mean.values

            df_ARIMA["serie_fitted_proj"] = serie_fitted_proj
            df_ARIMA = df_ARIMA[[serie, "serie_fitted_proj"]]

            df_betas = (
                fitted_all.params.rename("beta").to_frame().reset_index()
                .rename(columns={"index": "parametro"})
            )

            meta = MakeARIMAResult(
                order=tuple(map(int, order_manual)),
                trend=str(trend_manual),
                summary=str(fitted_all.summary()),
                accuracy=None,             # sem split, sem accuracy
                leaderboard=None
            )
            return df_ARIMA, df_betas, meta

        else:  # manual_fit_period == "train"
            if len(y_full) <= teste_periodos + 5:
                raise ValueError("Série muito curta para o tamanho de teste especificado.")

            y_train = y_full.iloc[:-teste_periodos]
            y_test  = y_full.iloc[-teste_periodos:]

            fit_train = ARIMA(
                endog=y_train,
                order=tuple(map(int, order_manual)),
                trend=trend_manual,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()

            # accuracy no período de teste
            y_pred = fit_train.get_forecast(steps=len(y_test)).predicted_mean
            y_pred.index = y_test.index
            acc = _compute_accuracy(y_test, y_pred)
            acc["teste_periodos"] = int(teste_periodos)

            # aplica os MESMOS parâmetros na série completa (igual ao automático)
            applied_full = fit_train.apply(endog=y_full)
            fitted_full  = applied_full.fittedvalues
            fc_mean      = applied_full.get_forecast(steps=int(passos_frente)).predicted_mean

            # montar df_ARIMA
            last_obs  = y_full.index.max() if len(y_full.index) > 0 else None
            idx_union = y_full.index.union(fc_mean.index)

            df_ARIMA = pd.DataFrame(index=idx_union)
            df_ARIMA[serie] = y_full.reindex(idx_union)

            serie_fitted_proj = pd.Series(index=idx_union, dtype="float64")
            serie_fitted_proj.loc[fitted_full.index] = fitted_full.values
            if last_obs is not None:
                future_mask = serie_fitted_proj.index > last_obs
                serie_fitted_proj.loc[future_mask] = fc_mean.reindex(serie_fitted_proj.index[future_mask]).values
            else:
                serie_fitted_proj.iloc[-len(fc_mean):] = fc_mean.values

            df_ARIMA["serie_fitted_proj"] = serie_fitted_proj
            df_ARIMA = df_ARIMA[[serie, "serie_fitted_proj"]]

            # betas do ajuste no TREINO (os que foram usados no .apply)
            df_betas = (
                fit_train.params.rename("beta").to_frame().reset_index()
                .rename(columns={"index": "parametro"})
            )

            meta = MakeARIMAResult(
                order=tuple(map(int, order_manual)),
                trend=str(trend_manual),
                summary=str(fit_train.summary()),   # sumário do ajuste no treino
                accuracy=acc,
                leaderboard=None
            )
            return df_ARIMA, df_betas, meta

    # ------------------------------
    # (A) SELEÇÃO AUTOMÁTICA (pseudo-OOS)
    # ------------------------------
    if len(y_full) <= teste_periodos + 5:
        raise ValueError("Série muito curta para o tamanho de teste especificado.")

    y_train = y_full.iloc[:-teste_periodos]
    y_test  = y_full.iloc[-teste_periodos:]

    P_VALUES = list(range(0, int(p_max) + 1))   # inclui 0
    D_VALUES = list(range(0, int(d_max) + 1))   # inclui 0
    Q_VALUES = list(range(0, int(q_max) + 1))   # inclui 0
    TRENDS   = _ensure_trends_arg(trends)

    linhas = []
    for p, d, q, trend in product(P_VALUES, D_VALUES, Q_VALUES, TRENDS):
        try:
            fit = ARIMA(
                endog=y_train,
                order=(int(p), int(d), int(q)),
                trend=str(trend),
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()

            y_pred = fit.get_forecast(steps=len(y_test)).predicted_mean
            y_pred.index = y_test.index

            acc = _compute_accuracy(y_test, y_pred)
            linhas.append({
                "p": int(p), "d": int(d), "q": int(q), "trend": str(trend),
                "RMSE": acc["RMSE"], "MAE": acc["MAE"], "MAPE": acc["MAPE"]
            })
        except Exception:
            continue

    leaderboard = pd.DataFrame(linhas)
    if leaderboard.empty:
        raise RuntimeError("Nenhuma especificação ARIMA válida foi ajustada no conjunto de treino.")

    leaderboard = leaderboard.sort_values(["RMSE", "MAE"], ascending=[True, True]).reset_index(drop=True)

    best_p     = int(leaderboard.loc[0, "p"])
    best_d     = int(leaderboard.loc[0, "d"])
    best_q     = int(leaderboard.loc[0, "q"])
    best_trend =        leaderboard.loc[0, "trend"]

    # Ajuste no TREINO (para obter parâmetros que serão mantidos)
    fit_train = ARIMA(
        endog=y_train,
        order=(best_p, best_d, best_q),
        trend=best_trend,
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit()

    # Aplicar MESMOS parâmetros na série completa (sem reestimar)
    applied_full = fit_train.apply(endog=y_full)

    fitted_full = applied_full.fittedvalues
    fc_mean     = applied_full.get_forecast(steps=int(passos_frente)).predicted_mean

    last_obs  = y_full.index.max() if len(y_full.index) > 0 else None
    idx_union = y_full.index.union(fc_mean.index)

    df_ARIMA = pd.DataFrame(index=idx_union)
    df_ARIMA[serie] = y_full.reindex(idx_union)

    serie_fitted_proj = pd.Series(index=idx_union, dtype="float64")
    serie_fitted_proj.loc[fitted_full.index] = fitted_full.values
    if last_obs is not None:
        future_mask = serie_fitted_proj.index > last_obs
        serie_fitted_proj.loc[future_mask] = fc_mean.reindex(serie_fitted_proj.index[future_mask]).values
    else:
        serie_fitted_proj.iloc[-len(fc_mean):] = fc_mean.values

    df_ARIMA["serie_fitted_proj"] = serie_fitted_proj
    df_ARIMA = df_ARIMA[[serie, "serie_fitted_proj"]]

    # betas do fit no TREINO (os que foram usados no .apply)
    df_betas = (
        fit_train.params.rename("beta").to_frame().reset_index()
        .rename(columns={"index": "parametro"})
    )

    meta = MakeARIMAResult(
        order=(best_p, best_d, best_q),
        trend=best_trend,
        summary=str(fit_train.summary()),
        accuracy={
            "RMSE": float(leaderboard.loc[0, "RMSE"]),
            "MAE" : float(leaderboard.loc[0, "MAE"]),
            "MAPE": float(leaderboard.loc[0, "MAPE"]),
            "teste_periodos": int(teste_periodos)
        },
        leaderboard=leaderboard
    )

    return df_ARIMA, df_betas, meta