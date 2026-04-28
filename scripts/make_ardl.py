import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from itertools import product
from dataclasses import dataclass
from typing import Optional, List, Tuple, Union, Dict, Any

from statsmodels.tsa.ardl import ARDL
from make_arima import make_ARIMA

# métricas exatamente como no notebook
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error
)

# COMENTÁRIO SAGRADO PARA NÃO DAR O NÚMERO DA BESTA

# ----------------------------
# Wrapper para metadados/props
# ----------------------------
@dataclass
class MakeARDLResult:
    p: int                              # ordem da endógena
    q_vec: Optional[Tuple]              # especificação de lags das exógenas usada no grid (p.ex. (1,3))
    trend: str                          # trend escolhido
    order_exog: Optional[Dict[str, Any]]  # dict passado para 'order' no ARDL
    summary: str                        # summary() do modelo final
    accuracy: Optional[dict]            # métricas out-of-sample (se houver teste)
    leaderboard: Optional[pd.DataFrame] # ranking das especificações testadas (ou None)


def _ensure_trends_arg(trend_param: Union[None, str, List[str], Tuple[str, ...]]) -> List[str]:
    """
    Normaliza o argumento 'trend' para lista:
      - None      -> ['t']
      - 'all'     -> ['n','c','t','ct']
      - 'c','t'.. -> [trend]
      - lista/tupla -> list(...)
    """
    if trend_param is None:
        return ['t']
    if isinstance(trend_param, str):
        if trend_param.lower() == 'all':
            return ['n', 'c', 't', 'ct']
        return [trend_param]
    if isinstance(trend_param, (list, tuple)):
        return list(trend_param)
    return ['t']


def make_ARDL(
    df: pd.DataFrame,
    col_endog: str,
    cols_exog: Optional[List[str]] = None,
    col_date: Optional[str] = None,      # nome da coluna de data (opcional)
    test_size: int = 12,
    max_p: int = 6,
    max_q: int = 6,
    manual_p: Optional[int] = None,
    manual_q: Optional[Union[int, List[int], Tuple[int, ...]]] = None,
    order_manual: Optional[Union[List[Any], Tuple[Any, ...], Dict[str, Any]]] = None,
    trend: Union[str, List[str], Tuple[str, ...], None] = "ct",   # para AUTO (pode ser 'all' ou lista)
    trend_manual: Optional[str] = None,                           # para MANUAL
    causal: bool = False,
    project_exog: bool = False,
    steps_ahead: int = 6,
    manual_fit_period: str = "train",  # 'train' (treino) ou 'full' (amostra inteira)
    selection_criteria: str = "RMSE",   # 'AIC', 'RMSE', 'MSE', 'MAE', 'MAPE'
    arima_kwargs: Optional[dict] = None,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, MakeARDLResult]:
    """
    Retorna:
      - df_out: DataFrame com [col_endog, col_endog + '_hat']
      - df_betas: DataFrame ['parametro','beta'] com parâmetros do modelo final
      - meta: objeto MakeARDLResult com:
          .p, .q_vec, .trend, .order_exog, .summary, .accuracy, .leaderboard

    Modos de operação:

    (1) ORDEM MANUAL:
        - Se order_manual for LISTA/TUPLA:
            order_manual = [p, q1, q2, ..., qk]
              -> p = lags da endógena
              -> qi = LAG MÁXIMO da exógena i (lags sequenciais 1..qi)
        - Se order_manual for DICT:
            order_manual = {"IPCA_full":[1,5,6], "CUB_BR_full":[1,2], ...}
              -> lags NÃO-SEQUENCIAIS permitidos por exógena
              -> 'p' deve ser informado via manual_p
        - Caso order_manual seja None, usa manual_p/manual_q como antes
          (manual_q int -> mesmo max-lag para todas as exógenas; ou lista -> max-lag por exógena)

        - trend_manual, se fornecido, é usado na estimação manual;
          caso contrário, usa 'trend' (se for string) ou default 't'.

    (2) SELEÇÃO AUTOMÁTICA (grid):
        - Percorre p em [1..max_p]
        - Percorre combinações (q1,..,qk) ∈ [0..max_q]^k   (lags MÁXIMOS, sequenciais 1..qi)
        - Percorre trend ∈ trends_grid, onde:
            trends_grid = _ensure_trends_arg(trend)
        - Para cada (p, q_vec, trend):
            * Estima no TREINO
            * Se crit!='AIC': projeta no TESTE e calcula RMSE/MSE/MAE/MAPE
            * Escolhe o melhor segundo 'selection_criteria'

        - leaderboard (meta.leaderboard) contém ranking das especificações testadas.
          meta.accuracy contém métricas do melhor modelo no TESTE (se test_size>0).

    Observações:
      - Projeção out-of-sample é feita manualmente via betas, como nos notebooks.
      - Exógenas podem ser projetadas com make_ARIMA se project_exog=True.
    """
    if arima_kwargs is None:
        arima_kwargs = {}

    df = df.copy()

    # -----------------------------------------------------------
    # 0) ÍNDICE DE DATA (col_date opcional, estilo make_ARIMA)
    # -----------------------------------------------------------
    if col_date is not None:
        if col_date in df.columns:
            df[col_date] = pd.to_datetime(df[col_date], errors="coerce")
            df = df.dropna(subset=[col_date]).set_index(col_date)
        else:
            try:
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df[~df.index.to_series().isna()]
            except Exception:
                pass

    df = df.sort_index()

    # -----------------------------------------------------------
    # 0.1) GARANTIR QUE O ÍNDICE É DATETIMEINDEX (SEM 1970+ns)
    # -----------------------------------------------------------
    if not isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        if verbose:
            print("Index não é datetime. Ajustando índice temporal...")

        if np.issubdtype(df.index.dtype, np.number):
            if verbose:
                print("Índice numérico detectado. Criando date_range artificial (mensal).")
            df.index = pd.date_range(
                start="2000-01-01",
                periods=len(df),
                freq="MS"
            )
        else:
            try:
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df[~df.index.to_series().isna()]
                if verbose:
                    print("Conversão para DatetimeIndex bem-sucedida!")
            except Exception:
                if verbose:
                    print("Falha na conversão. Criando date_range artificial (mensal).")
                df.index = pd.date_range(
                    start="2000-01-01",
                    periods=len(df),
                    freq="MS"
                )

    if cols_exog is None:
        cols_exog = []

    cols_usadas = [col_endog] + cols_exog
    df = df[cols_usadas]

    # -----------------------------------------------------------
    # 1) DEFINIR TREINO/TESTE NO MESMO ESTILO DO NOTEBOOK
    #    df_ardl = df[[exogs, endog]].dropna()
    # -----------------------------------------------------------
    # Para horizon/forecast, ainda vamos usar a endógena completa:
    y_full = df[col_endog].astype(float)
    y_nonnull_endog = y_full.dropna()

    # Para treino/teste, seguir o notebook: dropna em TODAS as colunas usadas
    df_ardl = df.dropna(subset=cols_usadas).copy()
    if df_ardl.empty:
        raise ValueError("Não há observações sem NaN em todas as colunas usadas para o ARDL.")

    y_all_nonnull = df_ardl[col_endog]

    if len(y_all_nonnull) == 0:
        raise ValueError("A série endógena não possui valores não-nulos após dropna em todas as colunas.")

    if test_size > 0 and test_size < len(y_all_nonnull):
        idx_train = y_all_nonnull.index[:-test_size]
        idx_test = y_all_nonnull.index[-test_size:]
    else:
        idx_train = y_all_nonnull.index
        idx_test = []

    df_train = df_ardl.loc[idx_train, cols_usadas]
    df_test = df_ardl.loc[idx_test, cols_usadas] if len(idx_test) > 0 else None

    if verbose:
        print(f"N. obs endógenas não-nulas total (pós-dropna em todas colunas): {len(y_all_nonnull)}")
        print(f"N. obs de treino (definidas por test_size={test_size}): {len(df_train)}")
        if len(idx_test) > 0:
            print(f"N. obs de teste: {len(idx_test)}")

    y_train = df_train[col_endog]
    X_train = df_train[cols_exog] if cols_exog else None

    y_test = None
    X_test = None
    if df_test is not None and len(df_test) > 0:
        y_test = df_test[col_endog]
        X_test = df_test[cols_exog] if cols_exog else None

    crit = selection_criteria.upper()
    if crit not in ["AIC", "RMSE", "MSE", "MAE", "MAPE"]:
        raise ValueError("selection_criteria deve ser 'AIC', 'RMSE', 'MSE', 'MAE' ou 'MAPE'.")

    trends_grid = _ensure_trends_arg(trend)

    # -----------------------------------------------------------
    # 2) Funções auxiliares
    # -----------------------------------------------------------
    def build_order_from_qvec(q_vec):
        """
        Converte q_vec em 'order' do ARDL, usado principalmente no AUTO:

          - None      -> None (sem exógenas defasadas)
          - int       -> mesmo max lag (sequencial) para todas as exógenas
          - list/tuple de ints (len == nº exógenas) -> lag máximo sequencial por exógena
          - dict      -> repassa direto (permite lags NÃO-SEQUENCIAIS por exógena)
        """
        if not cols_exog:
            return None

        if isinstance(q_vec, dict):
            return q_vec  # já está no formato esperado pelo ARDL

        if q_vec is None:
            return {col: 0 for col in cols_exog}

        if isinstance(q_vec, int):
            return {col: int(q_vec) for col in cols_exog}

        q_list = list(q_vec)
        if len(q_list) != len(cols_exog):
            raise ValueError(
                f"q_vec tem tamanho {len(q_list)}, mas há {len(cols_exog)} exógenas."
            )
        return {col: int(q_list[i]) for i, col in enumerate(cols_exog)}

    def fit_ardl_train(p, q_vec, tr):
        """
        Ajusta ARDL no conjunto de TREINO, com:
          - p       : lags da endógena
          - q_vec   : especificação de lags das exógenas (ver build_order_from_qvec)
          - tr      : trend ('n','c','t','ct')
        """
        if cols_exog:
            order_arg = build_order_from_qvec(q_vec)
            model = ARDL(
                endog=y_train,
                lags=p,
                exog=X_train,
                order=order_arg,
                trend=tr,
                causal=causal
            )
        else:
            model = ARDL(
                endog=y_train,
                lags=p,
                trend=tr,
                causal=causal
            )
        return model.fit()

    def compute_metrics(y_true, y_pred):
        """
        Métricas exatamente na mesma definição do notebook:
        usa mean_squared_error, mean_absolute_error e
        mean_absolute_percentage_error do sklearn.
        """
        y_true_arr = np.asarray(y_true).ravel()
        y_pred_arr = np.asarray(y_pred).ravel()

        mse = float(mean_squared_error(y_true_arr, y_pred_arr))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
        mape = float(mean_absolute_percentage_error(y_true_arr, y_pred_arr))

        return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape}

    # -----------------------------------------------------------
    # 3) Escolha (p, q_1,...,q_k, trend): manual ou grid
    # -----------------------------------------------------------
    best_res = None
    best_p = None
    best_q_vec = None
    best_trend = None
    best_score = np.inf
    leaderboard_rows = []

    usando_manual = (order_manual is not None) or (manual_p is not None) or (manual_q is not None)

    # ========= 3A) ORDEM MANUAL =========
    if usando_manual:

        # ---------- interpretar trend manual ----------
        if trend_manual is not None:
            tr_used = trend_manual
        else:
            # se 'trend' for string simples, usa; se não, default 't'
            if isinstance(trend, str) and trend.lower() != 'all':
                tr_used = trend
            else:
                tr_used = 't'

        # ---------- interpretar ordem manual ----------
        if order_manual is not None:
            # (i) LISTA/TUPLA: [p, q1, q2, ..., qk] (lags sequenciais)
            if isinstance(order_manual, (list, tuple)):
                lst = list(order_manual)
                if len(lst) < 1:
                    raise ValueError("order_manual lista precisa ter pelo menos 1 elemento (p).")
                p = int(lst[0])

                if cols_exog:
                    if len(lst) < 1 + len(cols_exog):
                        raise ValueError(
                            "order_manual lista precisa ter tamanho >= 1 + nº exógenas."
                        )
                    q_vec = [int(v) for v in lst[1:1 + len(cols_exog)]]
                else:
                    q_vec = None

                order_arg = build_order_from_qvec(q_vec)
                best_p, best_q_vec, best_trend = p, q_vec, tr_used

            # (ii) DICT: exog -> lags (sequenciais OU não-sequenciais)
            elif isinstance(order_manual, dict):
                if cols_exog and not set(order_manual.keys()).issuperset(set(cols_exog)):
                    raise ValueError(
                        "order_manual dict deve pelo menos conter todas as cols_exog como chaves."
                    )
                if manual_p is None:
                    raise ValueError(
                        "Quando order_manual é dict, informe manual_p como ordem de lags da endógena."
                    )
                p = int(manual_p)
                q_vec = order_manual  # aqui pode ser int OU lista -> passa direto
                order_arg = build_order_from_qvec(q_vec)
                best_p, best_q_vec, best_trend = p, q_vec, tr_used

            else:
                raise ValueError("order_manual deve ser lista/tupla ou dict.")

        else:
            # sem order_manual, volta para manual_p + manual_q (como antes)
            p = manual_p if manual_p is not None else 1

            if cols_exog:
                if manual_q is None:
                    q_vec = [0] * len(cols_exog)
                elif isinstance(manual_q, int):
                    q_vec = [manual_q] * len(cols_exog)
                else:
                    q_vec = list(manual_q)
                    if len(q_vec) != len(cols_exog):
                        raise ValueError(
                            f"manual_q tem tamanho {len(q_vec)}, "
                            f"mas há {len(cols_exog)} exógenas. "
                            "Precisa ser um lag por exógena."
                        )
            else:
                q_vec = None

            order_arg = build_order_from_qvec(q_vec)
            best_p, best_q_vec, best_trend = p, q_vec, tr_used

        if verbose:
            if cols_exog:
                print(f"Usando ordem manual: p={best_p}, q={best_q_vec}, trend='{best_trend}'")
            else:
                print(f"Usando ordem manual: p={best_p}, trend='{best_trend}' (sem exógenas)")

        # --------- estimação manual: train ou full ----------
        if manual_fit_period == "train":
            if verbose:
                print("Estimando ARDL apenas no período de treino.")
            best_res = fit_ardl_train(best_p, best_q_vec, best_trend)
        else:  # 'full'
            if verbose:
                print("Estimando ARDL na amostra completa (todas observações não-nulas de y).")
            # aqui, para FULL, usamos novamente df_ardl (tudo sem NaN em todas as colunas)
            idx_full_est = df_ardl.index
            df_full_est = df_ardl.loc[idx_full_est, cols_usadas]
            y_full_est = df_full_est[col_endog]
            X_full_est = df_full_est[cols_exog] if cols_exog else None

            if cols_exog:
                model_full = ARDL(
                    endog=y_full_est,
                    lags=best_p,
                    exog=X_full_est,
                    order=order_arg,
                    trend=best_trend,
                    causal=causal
                )
            else:
                model_full = ARDL(
                    endog=y_full_est,
                    lags=best_p,
                    trend=best_trend,
                    causal=causal
                )
            best_res = model_full.fit()

        leaderboard = None
        # accuracy para modo manual:
        accuracy = None
        if manual_fit_period == "train" and y_test is not None and len(y_test) > 0:
            # previsão no período de teste, igual notebook
            y_pred = best_res.predict(
                start=idx_test[0],
                end=idx_test[-1],
                exog_oos=X_test
            )
            # alinhar índice para compatibilidade, mas compute_metrics usa apenas valores
            y_pred = pd.Series(y_pred, index=y_test.index)
            mets = compute_metrics(y_test, y_pred)
            mets["teste_periodos"] = int(len(y_test))
            accuracy = mets

    # ========= 3B) SELEÇÃO AUTOMÁTICA POR GRID =========
    else:
        if crit != "AIC" and (y_test is None or len(y_test) == 0):
            raise ValueError(
                "Para seleção por métricas de acurácia (RMSE/MSE/MAE/MAPE), "
                "é necessário test_size > 0."
            )

        if verbose:
            if crit == "AIC":
                print("Selecionando (p, q_1,...,q_k, trend) por AIC no conjunto de treino...")
            else:
                print(f"Selecionando (p, q_1,...,q_k, trend) por {crit} no período de teste...")

        # grid de max lags das exógenas
        if cols_exog:
            q_grid = list(product(range(0, max_q + 1), repeat=len(cols_exog)))
        else:
            q_grid = [None]

        for p in range(1, max_p + 1):
            for q_vec in q_grid:
                for tr in trends_grid:
                    try:
                        res = fit_ardl_train(p, q_vec, tr)
                    except Exception:
                        continue

                    row = {"p": p, "q_vec": q_vec, "trend": tr, "AIC": res.aic,
                           "RMSE": np.nan, "MSE": np.nan, "MAE": np.nan, "MAPE": np.nan}

                    if y_test is not None and len(y_test) > 0:
                        y_pred = res.predict(
                            start=idx_test[0],
                            end=idx_test[-1],
                            exog_oos=X_test
                        )
                        y_pred = pd.Series(y_pred, index=y_test.index)
                        mets = compute_metrics(y_test, y_pred)
                        row.update(mets)

                        if crit == "AIC":
                            score = res.aic
                        else:
                            score = mets[crit]
                    else:
                        score = res.aic  # fallback se não houver teste

                    leaderboard_rows.append(row)

                    if score < best_score:
                        best_score = score
                        best_res = res
                        best_p, best_q_vec, best_trend = p, q_vec, tr

        if not leaderboard_rows:
            raise RuntimeError("Nenhuma especificação ARDL válida foi ajustada no conjunto de treino.")

        leaderboard = pd.DataFrame(leaderboard_rows)

        if crit == "AIC":
            leaderboard = leaderboard.sort_values(["AIC"]).reset_index(drop=True)
        else:
            leaderboard = leaderboard.sort_values([crit]).reset_index(drop=True)

        if verbose and best_res is not None:
            print(f"Melhor modelo encontrado: p={best_p}, q={best_q_vec}, trend='{best_trend}' "
                  f"({crit}={best_score:.3f})")

        # accuracy final do melhor modelo (se houver teste)
        accuracy = None
        if y_test is not None and len(y_test) > 0 and best_res is not None:
            y_pred = best_res.predict(
                start=idx_test[0],
                end=idx_test[-1],
                exog_oos=X_test
            )
            y_pred = pd.Series(y_pred, index=y_test.index)
            mets = compute_metrics(y_test, y_pred)
            mets["teste_periodos"] = int(len(y_test))
            accuracy = mets

    if best_res is None:
        raise RuntimeError("Não foi possível estimar nenhum ARDL válido.")

    res = best_res
    params = res.params

    if verbose:
        print(res.summary())

    # -----------------------------------------------------------
    # 4) Criar horizonte futuro (a partir da ÚLTIMA y não-nula)
    #    Para horizonte, usamos a endógena completa (y_nonnull_endog)
    # -----------------------------------------------------------
    from pandas.tseries.frequencies import to_offset

    freq = pd.infer_freq(df.index) or "MS"
    y_last_idx = y_nonnull_endog.index[-1]

    if cols_exog:
        last_exog_indices = [df[c].dropna().index[-1] for c in cols_exog if df[c].dropna().size > 0]
        X_last_idx = max(last_exog_indices) if last_exog_indices else y_last_idx
    else:
        X_last_idx = y_last_idx

    future_idx_candidate = pd.date_range(
        y_last_idx + to_offset(freq),
        periods=steps_ahead,
        freq=freq
    )

    if cols_exog and not project_exog:
        future_idx = [d for d in future_idx_candidate if d <= X_last_idx]
    else:
        future_idx = list(future_idx_candidate)

    df_exp = df.copy()

    if len(future_idx) > 0:
        futuros = pd.DataFrame(index=future_idx, columns=df_exp.columns, dtype=float)
        df_exp = pd.concat([df_exp, futuros])
        df_exp = df_exp[~df_exp.index.duplicated()].sort_index()

    # -----------------------------------------------------------
    # 5) Projetar exógenas com ARIMA, se solicitado
    # -----------------------------------------------------------
    if project_exog and cols_exog and len(future_idx) > 0:
        if verbose:
            print("Projetando exógenas com make_ARIMA (versão default simples)...")
        for col in cols_exog:
            base_exog = df_exp[[col]].dropna().copy()
            base_exog = base_exog.rename(columns={col: col})
            df_arima, _, meta_arima = make_ARIMA(
                base=base_exog,
                serie=col,
                coluna_data=None,
                p_max=1,
                d_max=0,
                q_max=1,
                trends='t',
                teste_periodos=0,
                passos_frente=len(future_idx),
                order_manual=None,
                trend_manual=None,
                manual_fit_period="full"
            )
            serie_proj = df_arima["serie_fitted_proj"]
            for dt in future_idx:
                if dt in serie_proj.index:
                    df_exp.at[dt, col] = serie_proj.loc[dt]

    # -----------------------------------------------------------
    # 6) Construção manual do y_hat (fitted + forecast)
    # -----------------------------------------------------------
    import re

    index_full = df_exp.index
    y_obs = df_exp[col_endog].copy()
    y_hat = pd.Series(index=index_full, dtype=float)

    const = params.get("const", 0.0)
    trend_coef = params.get("trend", 0.0) if "trend" in params.index else 0.0

    pattern = r"^(?P<var>.+)\.L(?P<lag>\d+)$"
    lag_terms = []

    for name, beta in params.items():
        if name in ("const", "trend"):
            continue
        m = re.match(pattern, name)
        if m:
            var = m.group("var")
            lag = int(m.group("lag"))
            lag_terms.append((var, lag, beta))

    max_lag = max([lag for (_, lag, _) in lag_terms], default=0)

    last_obs_y = y_nonnull_endog.index[-1]
    trend_series = pd.Series(np.arange(1, len(index_full) + 1), index=index_full)

    for pos, t in enumerate(index_full):
        if pos < max_lag:
            continue

        valor = const + trend_coef * trend_series.iloc[pos]

        for var, lag, beta in lag_terms:
            lag_pos = pos - lag
            if lag_pos < 0:
                continue

            t_lag = index_full[lag_pos]

            if var == col_endog:
                if t_lag <= last_obs_y:
                    base = y_obs.loc[t_lag]
                else:
                    base = y_hat.loc[t_lag]
            else:
                base = df_exp[var].loc[t_lag]

            if pd.isna(base):
                continue

            valor += beta * base

        y_hat.loc[t] = valor

    df_out = pd.DataFrame({
        col_endog: y_obs,
        f"{col_endog}_hat": y_hat
    })

    # df_betas no estilo make_ARIMA
    df_betas = (
        params.rename("beta").to_frame().reset_index()
        .rename(columns={"index": "parametro"})
    )

    meta = MakeARDLResult(
        p=int(best_p),
        q_vec=tuple(best_q_vec) if (best_q_vec is not None and not isinstance(best_q_vec, dict)) else best_q_vec,
        trend=str(best_trend),
        order_exog=build_order_from_qvec(best_q_vec) if cols_exog else None,
        summary=str(res.summary()),
        accuracy=accuracy,
        leaderboard=leaderboard
    )

    return df_out, df_betas, meta
