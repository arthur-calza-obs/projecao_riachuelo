import shutil
import unicodedata
from pathlib import Path

import pandas as pd
from statsmodels.tsa.x13 import x13_arima_analysis


def norm(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = "".join(ch for ch in text.lower() if ch.isalnum())
    return text


def main() -> None:
    base_path = Path("data/data_riachuelo.xlsx")
    output_path = Path("data/output/serie_observada_raw_vs_seasadj.xlsx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(base_path)
    columns = list(df.columns)

    date_col = "Date" if "Date" in columns else next((c for c in columns if norm(c) == "date"), None)
    if date_col is None:
        raise KeyError(f"Coluna de data nao encontrada. Colunas: {columns}")

    target_col = None
    for col in columns:
        col_norm = norm(col)
        if "receita" in col_norm and "riachu" in col_norm:
            target_col = col
            break
    if target_col is None:
        raise KeyError(f"Coluna alvo nao encontrada. Colunas: {columns}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df[[date_col, target_col]].dropna().sort_values(date_col)

    observed = df.set_index(date_col)[target_col].astype(float)

    x13_dir = Path("src/x13as")
    if not (x13_dir / "x13as.exe").exists() and (x13_dir / "x13as_ascii.exe").exists():
        shutil.copy2(x13_dir / "x13as_ascii.exe", x13_dir / "x13as.exe")

    freq = pd.infer_freq(observed.index) or "QS"
    observed_freq = observed.asfreq(freq)

    result = x13_arima_analysis(
        endog=observed_freq,
        trading=True,
        log=bool((observed_freq > 0).all()),
        x12path=str(x13_dir),
    )

    seasadj = pd.Series(result.seasadj)
    if isinstance(seasadj.index, pd.PeriodIndex):
        seasadj.index = seasadj.index.to_timestamp(how="start")
    seasadj.index = pd.to_datetime(seasadj.index, errors="coerce")

    out = pd.DataFrame(index=observed.index)
    out["série observada (sem ajuste sazonal)"] = observed
    out["série observada (com ajuste sazonal)"] = seasadj.reindex(out.index)
    out = out.reset_index().rename(columns={"index": "data", date_col: "data"})

    out = out[["data", "série observada (sem ajuste sazonal)", "série observada (com ajuste sazonal)"]]
    out.to_excel(output_path, index=False)

    print(f"arquivo: {output_path}")
    print(f"linhas: {len(out)}")
    print(f"nans_serie_ajustada: {int(out['série observada (com ajuste sazonal)'].isna().sum())}")


if __name__ == "__main__":
    main()
