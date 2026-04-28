import argparse
import json
import math
import shutil
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations, product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.ardl import ARDL
from statsmodels.tsa.x13 import x13_arima_analysis

from make_arima import make_ARIMA

warnings.filterwarnings("ignore")


@dataclass
class SpecResult:
    spec_id: str
    model_type: str
    data_variant: str
    n_exog: int
    exog_tuple: Tuple[str, ...]
    p: int
    d: Optional[int]
    q: Optional[int]
    trend: str
    lag_dict: Optional[Dict[str, int]]
    rmse: float
    n_test: int
    spec_text: str


def normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = "".join(char for char in text.lower() if char.isalnum())
    return text


def resolve_column_name(columns: Sequence[str], requested: str, kind: str) -> str:
    if requested in columns:
        return requested

    normalized_map = {normalize_text(col): col for col in columns}
    normalized_requested = normalize_text(requested)

    if normalized_requested in normalized_map:
        return normalized_map[normalized_requested]

    if kind == "target":
        for col in columns:
            ncol = normalize_text(col)
            if "receita" in ncol and "riachu" in ncol:
                return col

    raise KeyError(
        f"Coluna de {kind} '{requested}' nao encontrada. Colunas disponiveis: {list(columns)}"
    )


def resolve_exog_order(exog_cols: Sequence[str], requested_order: Sequence[str]) -> List[str]:
    chosen: List[str] = []
    used_norm: set = set()

    exog_by_norm = {normalize_text(col): col for col in exog_cols}

    for raw_name in requested_order:
        key = normalize_text(raw_name)
        if key in exog_by_norm and key not in used_norm:
            chosen.append(exog_by_norm[key])
            used_norm.add(key)

    for col in exog_cols:
        key = normalize_text(col)
        if key not in used_norm:
            chosen.append(col)
            used_norm.add(key)

    return chosen


def load_and_prepare_data(input_path: Path, date_col: str, target_col: str) -> Tuple[pd.DataFrame, str, str, List[str]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {input_path}")

    df = pd.read_excel(input_path).copy()
    if df.empty:
        raise ValueError("Base vazia.")

    date_col_real = resolve_column_name(df.columns, date_col, kind="data")
    target_col_real = resolve_column_name(df.columns, target_col, kind="target")

    df[date_col_real] = pd.to_datetime(df[date_col_real], errors="coerce")
    df = df.dropna(subset=[date_col_real]).sort_values(date_col_real).reset_index(drop=True)

    numeric_cols = [col for col in df.columns if col != date_col_real]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    exog_cols = [col for col in df.columns if col not in {date_col_real, target_col_real}]
    exog_cols = [col for col in exog_cols if df[col].notna().sum() > 0]

    if not exog_cols:
        raise ValueError("Nenhuma variavel exogena valida encontrada na base.")

    return df, date_col_real, target_col_real, exog_cols


def resolve_x13_search_path(x13_path: Path) -> Optional[Path]:
    if x13_path.is_file():
        folder = x13_path.parent
    elif x13_path.exists() and x13_path.is_dir():
        folder = x13_path
    else:
        return None

    if (folder / "x13as.exe").exists() or (folder / "x13as").exists():
        return folder

    ascii_binary = folder / "x13as_ascii.exe"
    alias_binary = folder / "x13as.exe"
    if ascii_binary.exists():
        try:
            if not alias_binary.exists():
                shutil.copy2(ascii_binary, alias_binary)
            return folder
        except Exception:
            return None

    return None


def infer_freq(index: pd.DatetimeIndex) -> Optional[str]:
    freq = pd.infer_freq(index)
    if freq is not None:
        return freq

    if len(index) < 3:
        return None

    deltas = index.to_series().diff().dropna().dt.days
    if deltas.empty:
        return None

    median_days = float(deltas.median())
    if 80.0 <= median_days <= 100.0:
        return "QS"
    if 26.0 <= median_days <= 32.0:
        return "MS"

    return None


def seasonal_adjust_series(series: pd.Series, x13_search_path: Path, use_log: bool) -> Tuple[pd.Series, str]:
    clean = series.dropna().astype(float)
    if len(clean) < 12:
        return series.copy(), "amostra curta para X-13; serie original mantida"

    if not isinstance(clean.index, pd.DatetimeIndex):
        clean.index = pd.to_datetime(clean.index, errors="coerce")
        clean = clean.dropna()

    freq = infer_freq(clean.index) or "QS"
    clean = clean.asfreq(freq)

    log_used = bool(use_log and (clean > 0).all())

    try:
        adjustment = x13_arima_analysis(
            endog=clean,
            trading=True,
            log=log_used,
            x12path=str(x13_search_path),
        )
        seasadj = pd.Series(adjustment.seasadj).dropna()

        if isinstance(seasadj.index, pd.PeriodIndex):
            seasadj.index = seasadj.index.to_timestamp(how="start")
        seasadj.index = pd.to_datetime(seasadj.index, errors="coerce")

        adjusted = series.copy().astype(float)
        adjusted.loc[:] = np.nan
        adjusted.loc[seasadj.index] = pd.to_numeric(seasadj, errors="coerce")
        adjusted = adjusted.combine_first(series.astype(float))

        log_tag = "log" if log_used else "sem_log"
        return adjusted, f"X-13 ok ({log_tag})"
    except Exception as exc:
        return series.copy(), f"X-13 falhou ({exc}); serie original mantida"


def apply_seasonal_adjustment(
    df: pd.DataFrame,
    date_col: str,
    model_cols: Sequence[str],
    x13_path: Path,
    x13_log: bool,
) -> Tuple[pd.DataFrame, str, List[dict]]:
    logs: List[dict] = []
    x13_search_path = resolve_x13_search_path(x13_path)

    if x13_search_path is None:
        logs.append({"column": "*", "status": f"x13 nao encontrado em {x13_path}"})
        return df.copy(), "raw", logs

    model_df = df.copy().sort_values(date_col).set_index(date_col)

    for col in model_cols:
        adjusted, status = seasonal_adjust_series(model_df[col], x13_search_path=x13_search_path, use_log=x13_log)
        model_df[col] = adjusted
        logs.append({"column": col, "status": status})

    model_df = model_df.reset_index()

    if all("X-13 ok" in row["status"] for row in logs):
        return model_df, "seasadj", logs
    return model_df, "raw", logs


def build_exog_subsets(exog_order: Sequence[str], max_vars: Optional[int]) -> List[Tuple[str, ...]]:
    limit = len(exog_order) if max_vars is None else max(1, min(len(exog_order), int(max_vars)))

    subsets: List[Tuple[str, ...]] = []
    for k in range(1, limit + 1):
        for subset in combinations(exog_order, k):
            subsets.append(tuple(subset))
    return subsets


def split_train_test(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    exog_subset: Sequence[str],
    test_size: int,
) -> Tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    cols = [date_col, target_col, *exog_subset]
    base = df[cols].copy().sort_values(date_col).set_index(date_col)
    base = base[[target_col, *exog_subset]].dropna()

    if len(base) <= test_size + 2:
        raise ValueError(
            f"Amostra insuficiente para subset={list(exog_subset)} com test_size={test_size}."
        )

    y_train = base[target_col].iloc[:-test_size].astype(float)
    y_test = base[target_col].iloc[-test_size:].astype(float)
    X_train = base[list(exog_subset)].iloc[:-test_size].astype(float)
    X_test = base[list(exog_subset)].iloc[-test_size:].astype(float)
    return y_train, y_test, X_train, X_test


def evaluate_arima_baseline(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    test_size: int,
    p_max: int,
    d_max: int,
    q_max: int,
    data_variant: str,
) -> Tuple[SpecResult, List[dict], Tuple[int, int, int], str]:
    base = df[[date_col, target_col]].dropna().copy()
    if len(base) <= test_size + 5:
        raise ValueError(
            f"Serie muito curta para teste de {test_size} periodos. Linhas validas: {len(base)}"
        )

    _, _, meta = make_ARIMA(
        base=base,
        serie=target_col,
        coluna_data=date_col,
        p_max=p_max,
        d_max=d_max,
        q_max=q_max,
        trends="all",
        teste_periodos=test_size,
        passos_frente=1,
        manual_fit_period="train",
    )

    y = base.set_index(date_col)[target_col].astype(float)
    y_train = y.iloc[:-test_size]
    y_test = y.iloc[-test_size:]

    fit = ARIMA(
        endog=y_train,
        order=meta.order,
        trend=meta.trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()

    pred = fit.get_forecast(steps=len(y_test)).predicted_mean
    pred.index = y_test.index
    rmse = math.sqrt(mean_squared_error(y_test.values, pred.values))

    spec_id = f"{data_variant}_ARIMA_p{meta.order[0]}d{meta.order[1]}q{meta.order[2]}_tr{meta.trend}"

    result = SpecResult(
        spec_id=spec_id,
        model_type="ARIMA",
        data_variant=data_variant,
        n_exog=0,
        exog_tuple=tuple(),
        p=int(meta.order[0]),
        d=int(meta.order[1]),
        q=int(meta.order[2]),
        trend=str(meta.trend),
        lag_dict=None,
        rmse=float(rmse),
        n_test=int(len(y_test)),
        spec_text=f"order={meta.order}, trend={meta.trend}",
    )

    prediction_rows = []
    for dt, observed, predicted in zip(y_test.index, y_test.values, pred.values):
        prediction_rows.append(
            {
                "Date": dt,
                "spec_id": result.spec_id,
                "model_type": result.model_type,
                "data_variant": result.data_variant,
                "n_exog": result.n_exog,
                "exog_set": "(nenhuma)",
                "observed": float(observed),
                "predicted": float(predicted),
                "residual": float(observed - predicted),
            }
        )

    return result, prediction_rows, meta.order, str(meta.trend)


def fit_predict_ardl_rmse(
    y_train: pd.Series,
    y_test: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    p: int,
    lag_dict: Dict[str, int],
    trend: str,
) -> Tuple[float, np.ndarray]:
    fit = ARDL(
        endog=y_train,
        lags=int(p),
        exog=X_train,
        order=lag_dict,
        trend=trend,
        causal=False,
    ).fit()

    pred = fit.predict(start=y_test.index[0], end=y_test.index[-1], exog_oos=X_test)
    pred_arr = np.asarray(pred).ravel()
    rmse = math.sqrt(mean_squared_error(y_test.values, pred_arr))
    return float(rmse), pred_arr


def exhaustive_ardl_search(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    data_variant: str,
    exog_order: Sequence[str],
    test_size: int,
    p_values: Sequence[int],
    max_q: int,
    trends: Sequence[str],
    max_vars: Optional[int],
    max_specs: Optional[int],
) -> Tuple[List[SpecResult], List[dict], pd.DataFrame]:
    subsets = build_exog_subsets(exog_order, max_vars=max_vars)
    cache: Dict[Tuple[str, ...], Tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]] = {}

    fail_counter = Counter()

    for subset in subsets:
        try:
            cache[subset] = split_train_test(
                df=df,
                date_col=date_col,
                target_col=target_col,
                exog_subset=subset,
                test_size=test_size,
            )
        except Exception as exc:
            fail_counter[f"split::{str(exc)[:120]}"] += 1

    results: List[SpecResult] = []
    pred_rows: List[dict] = []

    total_possible = 0
    for subset in cache.keys():
        total_possible += len(p_values) * len(trends) * ((max_q + 1) ** len(subset))

    print(
        f"[EXH {data_variant}] subsets validos={len(cache)} | "
        f"especificacoes potenciais={total_possible}"
    )

    done = 0
    success = 0

    for subset in sorted(cache.keys(), key=lambda x: (len(x), x)):
        y_train, y_test, X_train, X_test = cache[subset]
        q_grid = product(range(0, max_q + 1), repeat=len(subset))

        for q_vec in q_grid:
            lag_dict = {subset[i]: int(q_vec[i]) for i in range(len(subset))}

            for p in p_values:
                for trend in trends:
                    if max_specs is not None and done >= int(max_specs):
                        break

                    done += 1
                    try:
                        rmse, pred_arr = fit_predict_ardl_rmse(
                            y_train=y_train,
                            y_test=y_test,
                            X_train=X_train,
                            X_test=X_test,
                            p=int(p),
                            lag_dict=lag_dict,
                            trend=str(trend),
                        )

                        success += 1
                        subset_slug = "_".join(normalize_text(col) for col in subset)
                        q_slug = "-".join(str(v) for v in q_vec)
                        spec_id = (
                            f"{data_variant}_ARDL_p{int(p)}_tr{trend}_"
                            f"x{subset_slug}_q{q_slug}"
                        )

                        result = SpecResult(
                            spec_id=spec_id,
                            model_type="ARDL",
                            data_variant=data_variant,
                            n_exog=len(subset),
                            exog_tuple=tuple(subset),
                            p=int(p),
                            d=None,
                            q=None,
                            trend=str(trend),
                            lag_dict=dict(lag_dict),
                            rmse=float(rmse),
                            n_test=int(len(y_test)),
                            spec_text=(
                                f"p={int(p)}, trend={trend}, "
                                f"lags_exog={json.dumps(lag_dict, ensure_ascii=False, sort_keys=True)}"
                            ),
                        )
                        results.append(result)

                        for dt, observed, predicted in zip(y_test.index, y_test.values, pred_arr):
                            pred_rows.append(
                                {
                                    "Date": dt,
                                    "spec_id": spec_id,
                                    "model_type": "ARDL",
                                    "data_variant": data_variant,
                                    "n_exog": len(subset),
                                    "exog_set": " + ".join(subset),
                                    "observed": float(observed),
                                    "predicted": float(predicted),
                                    "residual": float(observed - predicted),
                                }
                            )

                    except Exception as exc:
                        fail_counter[str(exc)[:160]] += 1

                if max_specs is not None and done >= int(max_specs):
                    break
            if max_specs is not None and done >= int(max_specs):
                break
        if max_specs is not None and done >= int(max_specs):
            break

        if done > 0 and done % 1000 == 0:
            print(f"[EXH {data_variant}] processadas={done} | sucesso={success}")

    failure_rows = [
        {"data_variant": data_variant, "failure_reason": reason, "count": int(count)}
        for reason, count in fail_counter.most_common()
    ]
    failures_df = pd.DataFrame(failure_rows)

    print(f"[EXH {data_variant}] finalizadas={done} | sucesso={success}")

    return results, pred_rows, failures_df


def build_best_by_size(specs: Sequence[SpecResult]) -> pd.DataFrame:
    rows = []
    for variant in sorted({s.data_variant for s in specs}):
        variant_specs = [s for s in specs if s.data_variant == variant and s.model_type == "ARDL"]
        if not variant_specs:
            continue

        sizes = sorted({s.n_exog for s in variant_specs})
        for n in sizes:
            candidates = [s for s in variant_specs if s.n_exog == n]
            if not candidates:
                continue
            best = min(candidates, key=lambda x: x.rmse)
            rows.append(
                {
                    "data_variant": variant,
                    "n_exog": n,
                    "spec_id": best.spec_id,
                    "rmse": best.rmse,
                    "exog_set": " + ".join(best.exog_tuple),
                    "p": best.p,
                    "trend": best.trend,
                    "lag_dict": json.dumps(best.lag_dict or {}, ensure_ascii=False, sort_keys=True),
                    "spec_text": best.spec_text,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "data_variant",
                "n_exog",
                "spec_id",
                "rmse",
                "exog_set",
                "p",
                "trend",
                "lag_dict",
                "spec_text",
            ]
        )

    return pd.DataFrame(rows).sort_values(["data_variant", "n_exog"], ignore_index=True)


def build_didactic_path(specs: Sequence[SpecResult], exog_order: Sequence[str]) -> pd.DataFrame:
    rows: List[dict] = []
    order_rank = {var: idx for idx, var in enumerate(exog_order)}

    for variant in sorted({s.data_variant for s in specs}):
        candidates = [s for s in specs if s.data_variant == variant and s.model_type == "ARDL"]
        one_var = [s for s in candidates if s.n_exog == 1]
        if not one_var:
            continue

        current = min(one_var, key=lambda x: x.rmse)
        current_vars = list(current.exog_tuple)
        fixed_lags = dict(current.lag_dict or {})
        fixed_p = int(current.p)

        rows.append(
            {
                "data_variant": variant,
                "step": 1,
                "spec_id": current.spec_id,
                "added_var": current_vars[0],
                "exog_set": " + ".join(current_vars),
                "rmse": current.rmse,
                "fixed_p": fixed_p,
                "lag_dict": json.dumps(fixed_lags, ensure_ascii=False, sort_keys=True),
                "trend": current.trend,
            }
        )

        while True:
            next_k = len(current_vars) + 1
            next_candidates = [
                s
                for s in candidates
                if s.n_exog == next_k
                and s.p == fixed_p
                and set(current_vars).issubset(set(s.exog_tuple))
                and all((s.lag_dict or {}).get(var) == fixed_lags.get(var) for var in current_vars)
            ]

            if not next_candidates:
                break

            best_next = min(next_candidates, key=lambda x: x.rmse)
            new_vars = [var for var in best_next.exog_tuple if var not in current_vars]
            if not new_vars:
                break

            new_vars = sorted(new_vars, key=lambda x: order_rank.get(x, 9999))
            chosen_new = new_vars[0]

            current_vars = list(best_next.exog_tuple)
            fixed_lags = dict(best_next.lag_dict or fixed_lags)

            rows.append(
                {
                    "data_variant": variant,
                    "step": next_k,
                    "spec_id": best_next.spec_id,
                    "added_var": chosen_new,
                    "exog_set": " + ".join(current_vars),
                    "rmse": best_next.rmse,
                    "fixed_p": fixed_p,
                    "lag_dict": json.dumps(fixed_lags, ensure_ascii=False, sort_keys=True),
                    "trend": best_next.trend,
                }
            )

            if next_k >= len(exog_order):
                break

    if not rows:
        return pd.DataFrame(
            columns=["data_variant", "step", "spec_id", "added_var", "exog_set", "rmse", "fixed_p", "lag_dict", "trend"]
        )

    return pd.DataFrame(rows).sort_values(["data_variant", "step"], ignore_index=True)


def specs_to_metrics_df(specs: Sequence[SpecResult]) -> pd.DataFrame:
    rows = []
    for s in specs:
        rows.append(
            {
                "spec_id": s.spec_id,
                "model_type": s.model_type,
                "data_variant": s.data_variant,
                "n_exog": s.n_exog,
                "exog_set": " + ".join(s.exog_tuple) if s.exog_tuple else "(nenhuma)",
                "p": s.p,
                "d": s.d,
                "q": s.q,
                "trend": s.trend,
                "lag_dict": json.dumps(s.lag_dict or {}, ensure_ascii=False, sort_keys=True),
                "rmse": s.rmse,
                "n_test": s.n_test,
                "spec_text": s.spec_text,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "spec_id",
                "model_type",
                "data_variant",
                "n_exog",
                "exog_set",
                "p",
                "d",
                "q",
                "trend",
                "lag_dict",
                "rmse",
                "n_test",
                "spec_text",
            ]
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["rmse", "data_variant", "model_type"], ascending=[True, True, True], ignore_index=True)
    df["rank_global_rmse"] = np.arange(1, len(df) + 1)
    df["rank_variant_rmse"] = df.groupby("data_variant")["rmse"].rank(method="dense", ascending=True)
    return df


def export_outputs(
    output_dir: Path,
    metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    best_by_size_df: pd.DataFrame,
    didactic_path_df: pd.DataFrame,
    seasonal_log_df: pd.DataFrame,
    failures_df: pd.DataFrame,
    also_csv: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "proj_select_metrics.csv"
    predictions_path = output_dir / "proj_select_predictions_long.csv"
    best_by_size_path = output_dir / "proj_select_best_by_size.csv"
    didactic_path_path = output_dir / "proj_select_didactic_path.csv"
    seasonal_path = output_dir / "proj_select_seasonal_adjustment_log.csv"
    failures_path = output_dir / "proj_select_failures.csv"
    xlsx_path = output_dir / "proj_select_report.xlsx"

    if also_csv:
        metrics_df.to_csv(metrics_path, index=False)
        predictions_df.to_csv(predictions_path, index=False)
        best_by_size_df.to_csv(best_by_size_path, index=False)
        didactic_path_df.to_csv(didactic_path_path, index=False)
        seasonal_log_df.to_csv(seasonal_path, index=False)
        failures_df.to_csv(failures_path, index=False)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="metrics", index=False)
        predictions_df.to_excel(writer, sheet_name="predictions_long", index=False)
        best_by_size_df.to_excel(writer, sheet_name="best_by_size", index=False)
        didactic_path_df.to_excel(writer, sheet_name="didactic_path", index=False)
        seasonal_log_df.to_excel(writer, sheet_name="seasonal_log", index=False)
        failures_df.to_excel(writer, sheet_name="failures", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compara ARIMA e ARDL em modo abrangente com metricas consolidadas e "
            "predicoes em formato long."
        )
    )

    parser.add_argument("--input", type=str, default="data/data_riachuelo.xlsx")
    parser.add_argument("--output-dir", type=str, default="data/output")
    parser.add_argument("--date-col", type=str, default="Date")
    parser.add_argument("--target-col", type=str, default="Receita_Riachuelo")
    parser.add_argument("--test-size", type=int, default=6)

    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["raw", "seasadj", "both"],
        help="raw: sem ajuste sazonal; seasadj: somente dessazonalizada; both: compara os dois.",
    )
    parser.add_argument("--x13-path", type=str, default="src/x13as")
    parser.add_argument("--x13-log", action="store_true", default=True)
    parser.add_argument("--no-x13-log", action="store_false", dest="x13_log")

    parser.add_argument(
        "--exog-order",
        type=str,
        default="PIB,Servicos,Comercio,Consumo das Familias",
        help="Ordem didatica desejada para leitura dos resultados.",
    )
    parser.add_argument("--max-vars", type=int, default=None)

    parser.add_argument("--arima-p-max", type=int, default=3)
    parser.add_argument("--arima-d-max", type=int, default=1)
    parser.add_argument("--arima-q-max", type=int, default=3)

    parser.add_argument("--ardl-max-p", type=int, default=4)
    parser.add_argument("--ardl-max-q", type=int, default=4)
    parser.add_argument(
        "--trends",
        type=str,
        default="n,c,t,ct",
        help="Trends do ARDL separados por virgula.",
    )

    parser.add_argument(
        "--keep-p-from-arima",
        action="store_true",
        default=True,
        help="Mantem p do ARDL igual ao p do melhor ARIMA em cada variante (padrao: ativo).",
    )
    parser.add_argument(
        "--free-p",
        action="store_false",
        dest="keep_p_from_arima",
        help="Permite ARDL testar p=1..ardl-max-p.",
    )
    parser.add_argument(
        "--max-specs",
        type=int,
        default=None,
        help="Limite de especificacoes ARDL por variante (None = sem limite).",
    )
    parser.add_argument(
        "--also-csv",
        action="store_true",
        default=False,
        help="Tambem salva os consolidadores em CSV (padrao: somente XLSX).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = datetime.now()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    x13_path = Path(args.x13_path)

    df_raw, date_col, target_col, exog_cols_available = load_and_prepare_data(
        input_path=input_path,
        date_col=args.date_col,
        target_col=args.target_col,
    )

    requested_order = [chunk.strip() for chunk in args.exog_order.split(",") if chunk.strip()]
    exog_order = resolve_exog_order(exog_cols_available, requested_order)

    trends = [token.strip() for token in args.trends.split(",") if token.strip()]
    if not trends:
        trends = ["ct"]

    print("=" * 100)
    print("Proj Select - Modo abrangente (raw x seasadj) com consolidacao completa")
    print("=" * 100)
    print(f"Base: {input_path}")
    print(f"Linhas totais: {len(df_raw)}")
    print(f"Coluna de data usada: {date_col}")
    print(f"Coluna alvo usada: {target_col}")
    print(f"Exogenas disponiveis na ordem didatica: {exog_order}")
    print(f"Teste: ultimos {args.test_size} trimestres")
    print(f"Modo: {args.mode}")

    variants: List[Tuple[str, pd.DataFrame]] = []
    seasonal_logs: List[dict] = []

    if args.mode in {"raw", "both"}:
        variants.append(("raw", df_raw.copy()))
        for col in [target_col, *exog_order]:
            seasonal_logs.append(
                {
                    "data_variant": "raw",
                    "column": col,
                    "status": "nao aplicado (serie bruta)",
                }
            )

    if args.mode in {"seasadj", "both"}:
        df_sa, variant_name, logs = apply_seasonal_adjustment(
            df=df_raw,
            date_col=date_col,
            model_cols=[target_col, *exog_order],
            x13_path=x13_path,
            x13_log=args.x13_log,
        )

        if variant_name != "seasadj":
            print("[X-13] dessazonalizacao nao disponivel; variante seasadj nao foi criada.")
            for row in logs:
                seasonal_logs.append(
                    {
                        "data_variant": "seasadj",
                        "column": row.get("column", "*"),
                        "status": row.get("status", "sem status"),
                    }
                )
            if args.mode == "seasadj":
                raise RuntimeError("Modo seasadj solicitado, mas X-13 nao foi aplicado com sucesso.")
        else:
            variants.append(("seasadj", df_sa))
            for row in logs:
                seasonal_logs.append(
                    {
                        "data_variant": "seasadj",
                        "column": row.get("column", "*"),
                        "status": row.get("status", "sem status"),
                    }
                )

    if not variants:
        raise RuntimeError("Nenhuma variante de dados disponivel para modelagem.")

    all_specs: List[SpecResult] = []
    all_predictions: List[dict] = []
    failure_frames: List[pd.DataFrame] = []

    for variant_name, variant_df in variants:
        print("-" * 100)
        print(f"[VARIANTE] {variant_name}")

        arima_spec, arima_pred_rows, arima_order, arima_trend = evaluate_arima_baseline(
            df=variant_df,
            date_col=date_col,
            target_col=target_col,
            test_size=args.test_size,
            p_max=args.arima_p_max,
            d_max=args.arima_d_max,
            q_max=args.arima_q_max,
            data_variant=variant_name,
        )

        all_specs.append(arima_spec)
        all_predictions.extend(arima_pred_rows)

        print(
            f"[ARIMA {variant_name}] rmse={arima_spec.rmse:.3f} | "
            f"order={arima_order} | trend={arima_trend}"
        )

        if args.keep_p_from_arima:
            p_ref = max(1, int(arima_order[0]))
            p_values = [p_ref]
            print(f"[ARDL {variant_name}] p fixado no p do ARIMA: {p_ref}")
        else:
            p_values = list(range(1, int(args.ardl_max_p) + 1))
            print(f"[ARDL {variant_name}] p livre no grid: {p_values}")

        ardl_specs, ardl_pred_rows, failures_df = exhaustive_ardl_search(
            df=variant_df,
            date_col=date_col,
            target_col=target_col,
            data_variant=variant_name,
            exog_order=exog_order,
            test_size=args.test_size,
            p_values=p_values,
            max_q=int(args.ardl_max_q),
            trends=trends,
            max_vars=args.max_vars,
            max_specs=args.max_specs,
        )

        all_specs.extend(ardl_specs)
        all_predictions.extend(ardl_pred_rows)
        failure_frames.append(failures_df)

        if ardl_specs:
            best_ardl = min(ardl_specs, key=lambda x: x.rmse)
            print(
                f"[BEST ARDL {variant_name}] rmse={best_ardl.rmse:.3f} | "
                f"exog={'+'.join(best_ardl.exog_tuple)} | p={best_ardl.p} | trend={best_ardl.trend}"
            )

    metrics_df = specs_to_metrics_df(all_specs)

    predictions_df = pd.DataFrame(all_predictions)
    if predictions_df.empty:
        predictions_df = pd.DataFrame(
            columns=[
                "Date",
                "spec_id",
                "model_type",
                "data_variant",
                "n_exog",
                "exog_set",
                "observed",
                "predicted",
                "residual",
            ]
        )
    else:
        predictions_df["Date"] = pd.to_datetime(predictions_df["Date"], errors="coerce")
        predictions_df = predictions_df.sort_values(["Date", "data_variant", "spec_id"]).reset_index(drop=True)

    best_by_size_df = build_best_by_size(all_specs)
    didactic_path_df = build_didactic_path(all_specs, exog_order=exog_order)

    seasonal_log_df = pd.DataFrame(seasonal_logs)
    if seasonal_log_df.empty:
        seasonal_log_df = pd.DataFrame(columns=["data_variant", "column", "status"])

    failures_df = pd.concat(failure_frames, ignore_index=True) if failure_frames else pd.DataFrame()
    if failures_df.empty:
        failures_df = pd.DataFrame(columns=["data_variant", "failure_reason", "count"])

    export_outputs(
        output_dir=output_dir,
        metrics_df=metrics_df,
        predictions_df=predictions_df,
        best_by_size_df=best_by_size_df,
        didactic_path_df=didactic_path_df,
        seasonal_log_df=seasonal_log_df,
        failures_df=failures_df,
        also_csv=bool(args.also_csv),
    )

    elapsed = datetime.now() - start

    print("-" * 100)
    print(f"Modelos avaliados (sucesso): {len(metrics_df)}")
    if not metrics_df.empty:
        print("Top 10 por RMSE:")
        print(metrics_df.head(10).to_string(index=False))
    print(f"Saidas gravadas em: {output_dir.resolve()}")
    print(f"Tempo total: {elapsed}")


if __name__ == "__main__":
    main()
