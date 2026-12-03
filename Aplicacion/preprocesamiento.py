"""Módulo de carga, auditoría de calidad, limpieza Unicode NFC y formateo de secuencias auxiliares."""
import os
import re
import unicodedata
import pandas as pd
from scipy import stats

try:
    from .config import RAW_CSV, CLEAN_CSV, TEXT_COL, RATING_COL, TITLE_COL, DATE_COL, ASPECT_CATEGORIES
except ImportError:
    from config import RAW_CSV, CLEAN_CSV, TEXT_COL, RATING_COL, TITLE_COL, DATE_COL, ASPECT_CATEGORIES


def normalizar_texto_nfc(texto: str) -> str:
    """Conserva conectores adversativos y negaciones; aplica NFC y anonimización básica (Sec. 3.5.1)."""
    t = unicodedata.normalize("NFC", str(texto))
    t = re.split(
        r"(?:Dear\s+[A-Z]|Estimad[oa]\s+|On behalf of\s+|Thank you for sharing your feedback)", t
    )[0]
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\S+@\S+|https?://\S+|\+?\d[\d\s\-]{7,}\d", "[ANON]", t)
    return re.sub(r"\s+", " ", t).strip()


def formatear_par_auxiliar(resena: str, categoria_aspecto: str) -> tuple:
    """Estructura X_input = [CLS] o S o [SEP] o A o [SEP] (Ec. 3.2)."""
    s_clean = normalizar_texto_nfc(resena)
    a_aux = ASPECT_CATEGORIES.get(categoria_aspecto, categoria_aspecto)
    return s_clean, a_aux


def cargar_dataset(ruta_csv: str = RAW_CSV) -> pd.DataFrame:
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No existe el archivo {ruta_csv}. Ejecute primero: python 1_setup_data.py")
    return pd.read_csv(ruta_csv)


def depurar_dataset(df: pd.DataFrame, guardar_limpio: bool = True):
    """Audita nulos (>50 %), construye las 6 variables derivadas y evalúa normalidad/correlación (Sec. 4.1)."""
    n_orig = int(len(df))
    n_dups = int(df.duplicated().sum())
    null_pct = (df.isna().mean() * 100.0).round(2).sort_values(ascending=False)
    drop_cols = [c for c in null_pct.index if null_pct[c] > 50.0]

    df_w = df.drop(columns=drop_cols).drop_duplicates()
    df_w = df_w.dropna(subset=[TEXT_COL, RATING_COL]).copy()

    df_w[TEXT_COL] = df_w[TEXT_COL].astype(str)
    df_w["text_length"] = df_w[TEXT_COL].str.len()
    df_w["word_count"] = df_w[TEXT_COL].str.split().str.len()
    df_w["title_length"] = (
        df_w[TITLE_COL].fillna("").astype(str).str.len() if TITLE_COL in df_w.columns else 0
    )
    if DATE_COL in df_w.columns:
        dt = pd.to_datetime(df_w[DATE_COL], errors="coerce", utc=True)
        df_w["review_year"] = dt.dt.year
        df_w["review_month"] = dt.dt.month
    df_w["rating_round"] = df_w[RATING_COL].round().clip(1, 5).astype(int)

    r = df_w[RATING_COL].astype(float)
    q1, q3 = float(r.quantile(0.25)), float(r.quantile(0.75))
    iqr = q3 - q1
    k2, p_norm = stats.normaltest(r)
    groups = [g["word_count"].values for _, g in df_w.groupby("rating_round") if len(g) > 0]
    kw_h, kw_p = stats.kruskal(*groups)
    sp_rho, sp_p = stats.spearmanr(df_w["word_count"], r)

    num_cols = [
        c for c in [RATING_COL, "text_length", "word_count", "title_length", "review_year", "review_month"]
        if c in df_w.columns
    ]
    corr_p = df_w[num_cols].astype(float).corr(method="pearson")
    corr_s = df_w[num_cols].astype(float).corr(method="spearman")

    resumen = {
        "n_registros": n_orig,
        "duplicados": n_dups,
        "columnas_descartadas": drop_cols,
        "porcentaje_nulos": null_pct.to_dict(),
        "media_rating": round(float(r.mean()), 2),
        "mediana_rating": round(float(r.median()), 2),
        "de_rating": round(float(r.std()), 2),
        "Q1": round(q1, 2),
        "Q3": round(q3, 2),
        "IQR": round(iqr, 2),
        "lim_inf_tukey": round(q1 - 1.5 * iqr, 2),
        "dagostino_p": float(p_norm),
        "kruskal_wallis_p": float(kw_p),
        "spearman_wordcount_rating": round(float(sp_rho), 3),
        "pearson_multicol": round(float(corr_p.loc["text_length", "word_count"]), 3),
        "spearman_multicol": round(float(corr_s.loc["text_length", "word_count"]), 3),
    }

    df_clean = df_w.drop(columns=["text_length"])
    if guardar_limpio:
        os.makedirs(os.path.dirname(CLEAN_CSV), exist_ok=True)
        df_clean.to_csv(CLEAN_CSV, index=False)

    return df_w, df_clean, corr_p, corr_s, resumen
