import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass
from typing import Optional, Dict, Any, Union, Tuple, List

import numpy as np
import pandas as pd

from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from pandas.tseries.frequencies import to_offset

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
)


# ----------------------------
# Wrapper para metadados/props
# ----------------------------
@dataclass
class MakeVARResult:
    p: int                                  # ordem escolhida
    summary: str                            # summary() do modelo final
    accuracy: Optional[dict]                # métricas OOS (se houver teste)
    leaderboard: Optional[pd.DataFrame]     # ranking dos p testados
    diff_orders: Dict[str, int]             # ordem de diferença usada por série
    selection_criteria: str                 # critério de seleção usado


# ----------------------------
# Funções auxiliares
# ----------------------------

def _ensure_datetime_index(df: pd.DataFrame, col_date: Optional[str]) -> pd.DataFrame:
    """
    Ajusta índice temporal no estilo dos seus outros wrappers:
      - se col_date for passada, usa como índice (datetime)
      - senão, tenta converter índice atual; se falhar, cria uma date_range artificial (mensal).
    """
    df = df.copy()

    if col_date is not None:
        if col_date in df.columns:
            df[col_date] = pd.to_datetime(df[col_date], errors="coerce")
            df = df.dropna(subset=[col_date]).set_index(col_date)
        else:
            # tenta converter o índice atual
            try:
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df[~df.index.to_series().isna()]
            except Exception:
                pass

    df = df.sort_index()

    if not isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        # tenta converter
        try:
            df.index = pd.to_datetime(df.index, errors="coerce")
            df = df[~df.index.to_series().isna()]
        except Exception:
            pass

    if not isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        # fallback: índice artificial mensal
        df.index = pd.date_range(start="2000-01-01", periods=len(df), freq="MS")

    return df.sort_index()


def _determine_diff_orders(
    df: pd.DataFrame,
    diff: Union[None, int, Dict[str, int], str] = None,
    adf_alpha: float = 0.05,
    max_diff: int = 1,
) -> Dict[str, int]:
    """
    Define ordem de diferença por série.

    diff:
      - None           -> todas com d=0
      - int            -> todas com d = diff (tipicamente 0 ou 1)
      - dict           -> mapeia col->ordem; colunas não listadas ficam com 0
      - "auto"         -> usa ADF até max_diff para tornar estacionária (se possível)
    """
    cols = df.columns.tolist()
    diff_orders = {c: 0 for c in cols}

    if diff is None:
        return diff_orders

    if isinstance(diff, int):
        for c in cols:
            diff_orders[c] = int(diff)
        return diff_orders

    if isinstance(diff, dict):
        for c in cols:
            diff_orders[c] = int(diff.get(c, 0))
        return diff_orders

    if isinstance(diff, str) and diff.lower() == "auto":
        for c in cols:
            serie = df[c].dropna().astype(float)
            d = 0
            while d < max_diff:
                if len(serie) < 10:   # série muito curta, melhor não forçar nada
                    break
                try:
                    stat, pval, *_ = adfuller(serie, autolag="AIC")
                except Exception:
                    break
                if pval <= adf_alpha:
                    # estacionária -> parar
                    break
                # não estacionária -> diferencia uma vez
                serie = serie.diff().dropna()
                d += 1
            diff_orders[c] = d
        return diff_orders

    # fallback: se diff não é reconhecido, não diferencia
    return diff_orders


def _apply_diff(df: pd.DataFrame, diff_orders: Dict[str, int]) -> pd.DataFrame:
    """
    Aplica diferenciação série a série de acordo com diff_orders.
    Por enquanto suportamos apenas d=0 ou d=1 (na prática max_diff=1).
    """
    df_diff = df.copy().astype(float)
    for c, d in diff_orders.items():
        if d == 1:
            df_diff[c] = df_diff[c].diff()
        elif d == 0:
            continue
        else:
            raise NotImplementedError("Esta versão suporta apenas d=0 ou d=1 por série.")
    return df_diff


def _inverse_diff_series(
    y_orig: pd.Series,
    diff_hat: pd.Series,
    d: int
) -> pd.Series:
    """
    Reconstrói previsão em nível a partir de previsões em diferença (d=1).
    - y_orig: série original em nível (observada)
    - diff_hat: previsões em diferença (index pode incluir teste e futuro)
    - d: ordem de diferença (0 ou 1)

    Retorna y_hat com índice = diff_hat.index.
    """
    if d == 0:
        # já está em nível
        return diff_hat

    if d != 1:
        raise NotImplementedError("Inverse diff implementado apenas para d=1 nesta versão.")

    # garantir ordenação temporal
    diff_hat = diff_hat.sort_index()
    y_orig = y_orig.sort_index()

    # série combinada usada como 'base' para construir previsões futuras
    y_comb = y_orig.copy().astype(float)
    y_hat = pd.Series(index=diff_hat.index, dtype=float)

    for t in diff_hat.index:
        # último índice com valor conhecido antes de t
        prev_candidates = y_comb.index[y_comb.index < t]
        if len(prev_candidates) == 0:
            # caso extremo: não há valor anterior -> não dá para reconstruir
            y_hat.loc[t] = np.nan
            continue
        prev_idx = prev_candidates.max()
        base_val = y_comb.loc[prev_idx]

        y_t = base_val + diff_hat.loc[t]
        y_hat.loc[t] = y_t
        # atualiza base (para usar nas próximas datas)
        y_comb.loc[t] = y_t

    return y_hat


def _compute_multivar_metrics(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame
) -> dict:
    """
    Calcula métricas série a série e a média entre elas.
    Retorna:
      {
        'MSE_mean': ...,
        'RMSE_mean': ...,
        'MAE_mean': ...,
        'MAPE_mean': ...,
        'per_series': {
            'col1': {'MSE':..., 'RMSE':...,...},
            ...
        }
      }
    """
    common_idx = y_true.index.intersection(y_pred.index)
    y_true = y_true.loc[common_idx]
    y_pred = y_pred.loc[common_idx]

    per_series = {}
    mse_list, rmse_list, mae_list, mape_list = [], [], [], []

    for col in y_true.columns:
        yt = np.asarray(y_true[col], dtype=float)
        yp = np.asarray(y_pred[col], dtype=float)

        # máscara para evitar divisão por zero no MAPE
        mask = yt != 0
        mse = float(mean_squared_error(yt, yp))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(yt, yp))
        if mask.any():
            mape = float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])))
        else:
            mape = np.nan

        per_series[col] = {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE": mape
        }

        mse_list.append(mse)
        rmse_list.append(rmse)
        mae_list.append(mae)
        mape_list.append(mape)

    metrics = {
        "MSE_mean": float(np.nanmean(mse_list)),
        "RMSE_mean": float(np.nanmean(rmse_list)),
        "MAE_mean": float(np.nanmean(mae_list)),
        "MAPE_mean": float(np.nanmean(mape_list)),
        "per_series": per_series
    }
    return metrics


# ----------------------------
# Função principal: make_VAR
# ----------------------------

def make_VAR(
    df: pd.DataFrame,
    col_date: Optional[str] = None,
    test_size: int = 8,
    max_p: int = 6,
    p_manual: Optional[int] = None,
    steps_ahead: int = 6,
    diff: Union[None, int, Dict[str, int], str] = None,  # None, 0/1, dict ou "auto"
    max_diff: int = 1,
    adf_alpha: float = 0.05,
    selection_criteria: str = "RMSE",   # 'AIC','BIC','HQIC','RMSE','MSE','MAE','MAPE'
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, MakeVARResult]:
    """
    Gera:
      - df_VAR: DataFrame com as séries originais + colunas *_hat (fitted + projeções)
      - df_betas: DataFrame ['parametro','beta'] com coeficientes do VAR
      - meta: objeto MakeVARResult:
          .p, .summary, .accuracy, .leaderboard, .diff_orders, .selection_criteria

    Funcionamento (visão geral):

      1) Ajusta índice temporal (col_date opcional).
      2) Define ordem de diferença por série (diff_orders):
           - diff=None/0/1/dict/"auto" (com ADF).
      3) Aplica diferença conforme diff_orders e dropna para estimation sample.
      4) Split treino/teste (test_size últimas linhas).
      5) Escolha da ordem p:
           - se p_manual é fornecido: usa p_manual (sem grid, leaderboard=None).
           - caso contrário: testa p=1..max_p, segundo selection_criteria:
                 - se crit em {AIC,BIC,HQIC}: usa atributo do modelo
                 - se crit em {RMSE,MSE,MAE,MAPE}: faz forecast no teste
                   (reconstruído em nível) e calcula métrica média entre séries.
      6) Reestima VAR na amostra completa (sem NaN) com p escolhido.
      7) Constrói:
           - in-sample fitted em nível (para todas as séries),
           - forecast steps_ahead em nível,
           - df_VAR com colunas originais + *_hat.
    """
    df = df.copy()
    if df.isna().all(axis=None):
        raise ValueError("DataFrame vazio ou só com NaN.")

    # 1) Índice temporal
    df = _ensure_datetime_index(df, col_date=col_date)

    # Só usamos colunas numéricas, por segurança
    df = df.select_dtypes(include=[np.number]).copy()
    df = df.sort_index()

    if df.shape[1] < 2:
        raise ValueError("make_VAR requer pelo menos 2 séries (tudo endógeno).")

    cols = df.columns.tolist()

    # 2) Ordem de diferença por série
    diff_orders = _determine_diff_orders(
        df=df,
        diff=diff,
        adf_alpha=adf_alpha,
        max_diff=max_diff
    )
    if verbose:
        print("Ordens de diferença por série:", diff_orders)

    # 3) Aplica diferenciação e define amostra de estimação
    df_diff = _apply_diff(df, diff_orders=diff_orders)
    df_est = df_diff.dropna().copy()

    if len(df_est) <= max_p + test_size + 5:
        raise ValueError("Série muito curta para o max_p/test_size especificados.")

    # 4) Treino/Teste
    if test_size > 0 and test_size < len(df_est):
        idx_train = df_est.index[:-test_size]
        idx_test = df_est.index[-test_size:]
    else:
        idx_train = df_est.index
        idx_test = pd.DatetimeIndex([])

    df_train = df_est.loc[idx_train]
    df_test = df_est.loc[idx_test] if len(idx_test) > 0 else None

    crit = selection_criteria.upper()
    valid_crit = ["AIC", "BIC", "HQIC", "RMSE", "MSE", "MAE", "MAPE"]
    if crit not in valid_crit:
        raise ValueError(f"selection_criteria deve ser um de {valid_crit}.")

    # 5) Escolha de p
    best_p = None
    best_model_train = None
    best_score = np.inf
    leaderboard_rows = []

    usando_manual = p_manual is not None

    if usando_manual:
        best_p = int(p_manual)
        if verbose:
            print(f"Usando p_manual={best_p} (sem grid).")
        # ajusta somente em treino (para eventual acurácia)
        model = VAR(df_train)
        best_model_train = model.fit(best_p)
        leaderboard = None
    else:
        if verbose:
            print(f"Selecionando p em 1..{max_p} usando critério '{crit}'...")

        for p in range(1, max_p + 1):
            try:
                model = VAR(df_train)
                res_p = model.fit(p)
            except Exception:
                continue

            row = {"p": p, "AIC": res_p.aic, "BIC": res_p.bic, "HQIC": res_p.hqic,
                   "RMSE_mean": np.nan, "MSE_mean": np.nan,
                   "MAE_mean": np.nan, "MAPE_mean": np.nan}

            if len(idx_test) > 0 and crit in ["RMSE", "MSE", "MAE", "MAPE"]:
                # forecast no espaço DIFERENCIADO
                y_fore_diff = res_p.forecast(
                    y=df_train.values[-res_p.k_ar:], steps=len(idx_test)
                )
                df_fore_diff = pd.DataFrame(
                    y_fore_diff,
                    index=idx_test,
                    columns=cols
                )

                # Reconstruir em nível para o período de teste
                df_fore_level = pd.DataFrame(index=idx_test, columns=cols, dtype=float)
                for c in cols:
                    d = diff_orders.get(c, 0)
                    df_fore_level[c] = _inverse_diff_series(
                        y_orig=df[c],
                        diff_hat=df_fore_diff[c],
                        d=d
                    )

                # Verdade em nível no teste
                df_true_level = df.loc[idx_test, cols]
                mets = _compute_multivar_metrics(df_true_level, df_fore_level)

                row["MSE_mean"] = mets["MSE_mean"]
                row["RMSE_mean"] = mets["RMSE_mean"]
                row["MAE_mean"] = mets["MAE_mean"]
                row["MAPE_mean"] = mets["MAPE_mean"]

                if crit == "RMSE":
                    score = mets["RMSE_mean"]
                elif crit == "MSE":
                    score = mets["MSE_mean"]
                elif crit == "MAE":
                    score = mets["MAE_mean"]
                elif crit == "MAPE":
                    score = mets["MAPE_mean"]
                else:
                    score = res_p.aic  # fallback (não deveria cair aqui)

            else:
                # seleção com base em AIC/BIC/HQIC (somente treino)
                if crit == "AIC":
                    score = res_p.aic
                elif crit == "BIC":
                    score = res_p.bic
                elif crit == "HQIC":
                    score = res_p.hqic
                else:
                    # se crit de acurácia mas não há teste, cai no AIC
                    score = res_p.aic

            leaderboard_rows.append(row)

            if score < best_score:
                best_score = score
                best_p = p
                best_model_train = res_p

        if not leaderboard_rows:
            raise RuntimeError("Nenhum VAR válido foi ajustado no conjunto de treino.")

        leaderboard = pd.DataFrame(leaderboard_rows)
        if crit in ["AIC", "BIC", "HQIC"]:
            leaderboard = leaderboard.sort_values(by=crit).reset_index(drop=True)
        else:
            leaderboard = leaderboard.sort_values(by=f"{crit}_mean").reset_index(drop=True)

        if verbose:
            print(f"Melhor p encontrado: {best_p} (score={best_score:.4f})")

    if best_model_train is None or best_p is None:
        raise RuntimeError("Não foi possível estimar um VAR válido.")

    # 6) Acurácia final no teste (em nível), se houver
    accuracy = None
    if len(idx_test) > 0:
        # faz forecast a partir do modelo treinado (df_train)
        y_fore_diff = best_model_train.forecast(
            y=df_train.values[-best_model_train.k_ar:], steps=len(idx_test)
        )
        df_fore_diff = pd.DataFrame(
            y_fore_diff,
            index=idx_test,
            columns=cols
        )

        df_fore_level = pd.DataFrame(index=idx_test, columns=cols, dtype=float)
        for c in cols:
            d = diff_orders.get(c, 0)
            df_fore_level[c] = _inverse_diff_series(
                y_orig=df[c],
                diff_hat=df_fore_diff[c],
                d=d
            )

        df_true_level = df.loc[idx_test, cols]
        mets = _compute_multivar_metrics(df_true_level, df_fore_level)
        mets["teste_periodos"] = int(len(idx_test))
        accuracy = mets

    # 7) Reestimar no conjunto COMPLETO para usar como modelo final
    model_full = VAR(df_est)
    res_full = model_full.fit(best_p)

    if verbose:
        print(res_full.summary())

    # 8) Construir fitted + forecast (em nível) para TODAS as datas

    # 8.1) fitted em espaço diferenciado
    fitted_diff = res_full.fittedvalues
    # alinhar com índice completo da amostra usada (df_est)
    fitted_diff = fitted_diff.reindex(df_est.index)

    # 8.2) gerar índices futuros
    freq = pd.infer_freq(df.index)
    if freq is None:
        freq = "MS"
    last_idx = df.index.max()
    future_idx = pd.date_range(
        start=last_idx + to_offset(freq),
        periods=steps_ahead,
        freq=freq
    )

    # forecast em espaço diferenciado
    y_fore_diff_full = res_full.forecast(
        y=df_est.values[-res_full.k_ar:], steps=steps_ahead
    )
    df_fore_diff_full = pd.DataFrame(
        y_fore_diff_full,
        index=future_idx,
        columns=cols
    )

    # 8.3) juntar fitted + forecast em espaço diferenciado
    df_diff_hat = pd.concat([fitted_diff, df_fore_diff_full], axis=0)

    # 8.4) converter para nível série a série
    df_hat_level = pd.DataFrame(index=df_diff_hat.index, columns=cols, dtype=float)
    for c in cols:
        d = diff_orders.get(c, 0)
        df_hat_level[c] = _inverse_diff_series(
            y_orig=df[c],
            diff_hat=df_diff_hat[c],
            d=d
        )

    # 8.5) montar df_VAR com observados + *_hat
    idx_union = df.index.union(future_idx)
    df_VAR = pd.DataFrame(index=idx_union)

    for c in cols:
        df_VAR[c] = df[c].reindex(idx_union)
        col_hat = f"{c}_hat"
        df_VAR[col_hat] = df_hat_level[c].reindex(idx_union)

    # 9) df_betas no mesmo estilo dos outros wrappers
    params = res_full.params  # DataFrame: index = termos, columns = equações

    df_betas = (
        params
        .stack()  # vira Series com MultiIndex (termo, equação)
        .rename("beta")
        .reset_index()
        .rename(columns={"level_0": "parametro", "level_1": "equacao"})
    )

    # opcional: reordenar colunas
    df_betas = df_betas[["equacao", "parametro", "beta"]]

    meta = MakeVARResult(
        p=int(best_p),
        summary=str(res_full.summary()),
        accuracy=accuracy,
        leaderboard=leaderboard,
        diff_orders=diff_orders,
        selection_criteria=crit
    )

    return df_VAR, df_betas, meta
