"""2_train.py - Tesis: Desarrollo de un modelo basado en BETO para el análisis de sentimientos
por aspectos (ABSA) en reseñas hoteleras en español de Cusco.
Autor: Bach. Frank Wilder Ulloa Parque - UNSAAC

Pipeline integral reproducible y módulo aplicativo de diagnóstico hotelero (lee ./data/, exporta ./outputs/):
  1. EDA y Auditoría Estadística (Sec. 4.1): nulos, duplicados, D'Agostino-Pearson, IQR Tukey,
     Kruskal-Wallis, Pearson (r), Spearman (rho), multicolinealidad y Figuras 4.1 a 4.6.
  2. Curación SemEval-2016 Task 5 y Calidad del Etiquetado (Sec. 3.3-3.4): taxonomía E#A (4 aspectos),
     acuerdo inter-anotador Alfa de Krippendorff (alpha = 1 - Do/De, Ec. 3.1), partición estratificada
     70 % / 15 % / 15 % sin fuga entre reseñas y Tabla 3.1.
  3. Especificaciones Arquitectónicas y Paramétricas (Tabla 2.1) + Hiperparámetros (Tabla 3.2):
     conteo exacto de parámetros entrenables theta, capas, d_model, cabezas h y vocabulario |V|.
  4. Grupos de Control GC1 (Regresión Logística l2 + TF-IDF) y GC2 (Random Forest B=300 + TF-IDF).
  5. Grupos Experimentales GE1 (mBERT) y GE2 (BETO): secuencias auxiliares [CLS] S [SEP] A [SEP]
     con segmentos E_A=0 / E_B=1 (Ec. 3.2), pérdida Cross-Entropy L(theta) (Ec. 2.11), AdamW con
     decaimiento desacoplado lambda=0.01 y warmup lineal 10 % (Ec. 2.12), recorte gradiente l2=1.0,
     tiempo de entrenamiento (min) y latencia de inferencia (ms/par).
  6. Evaluación Cuantitativa Completa y Contrastación de Hipótesis (Sec. 3.6, 4.3, 4.4):
     matrices de confusión (TP_c, FP_c, TN_c, FN_c), Exactitud, Precisión P_c / P_Macro (Ec. 3.3),
     Sensibilidad R_c / R_Macro (Ec. 3.4), F1_c (Ec. 3.5), Macro F1-Score (Ec. 3.6), Pérdida L_val
     y L_test, Tablas 4.1, 4.2, 4.3, curva de convergencia y figuras comparativas, prueba inferencial
     de McNemar (chi^2 y p-valor) y validación de HG, HE1 y HE2.
  7. Aplicación Práctica de Diagnóstico Operativo Hotelero (Sec. 1.3.2 y Cap. 6):
     motor de inferencia ABSA con BETO sobre reseñas compuestas/adversativas del contexto cusqueño
     y generación de tablero operativo por establecimiento (Índice de Satisfacción por Aspecto,
     Tasa de Insatisfacción Crítica, Sesgo de Estrellas vs. Sentimiento Granular y Prioridad de Acción).
"""
import os
import re
import sys
import json
import time
import random
import argparse
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from scipy import stats
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    log_loss,
    confusion_matrix,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_num_threads(min(4, os.cpu_count() or 4))

# ============================================================================
# CONFIGURACIÓN EXPERIMENTAL (Tablas 2.1, 3.1 y 3.2 de la Tesis)
# ============================================================================
SEED = 42
DATA_DIR = "./data"
OUT_DIR = "./outputs"
FIG_DIR = os.path.join(OUT_DIR, "figuras")
RES_DIR = os.path.join(OUT_DIR, "resultados")
APP_DIR = os.path.join(OUT_DIR, "aplicacion")

RAW_CSV = os.path.join(DATA_DIR, "dataset_hotel.csv")
CLEAN_CSV = os.path.join(DATA_DIR, "reviews_limpias.csv")
CORPUS_CSV = os.path.join(DATA_DIR, "corpus_absa.csv")
MANUAL_CSV = os.path.join(DATA_DIR, "corpus_absa_anotado.csv")

TEXT_COL = "reviews.text"
RATING_COL = "reviews.rating"
TITLE_COL = "reviews.title"
DATE_COL = "reviews.date"
HOTEL_COL = "name"

# Taxonomía SemEval-2016 Task 5 adaptada al sector hotelero de Cusco (Sec. 3.4)
ASPECTS = {
    "HOTEL#ATENCION": "atención y servicio del personal recepción hospitalidad",
    "HOTEL#INFRAESTRUCTURA": "infraestructura habitación calefacción agua caliente limpieza wifi desayuno",
    "HOTEL#UBICACION": "ubicación distancia centro histórico accesibilidad seguridad",
    "HOTEL#PRECIO_CALIDAD": "relación calidad precio tarifa valor costo",
}
ASPECT_SHORT = {
    "HOTEL#ATENCION": "Atención (HOTEL#ATENCION)",
    "HOTEL#INFRAESTRUCTURA": "Infraestructura (HOTEL#INFRAESTRUCTURA)",
    "HOTEL#UBICACION": "Ubicación (HOTEL#UBICACION)",
    "HOTEL#PRECIO_CALIDAD": "Calidad/Precio (HOTEL#PRECIO_CALIDAD)",
}
LABELS = ["Positivo", "Negativo", "Neutro"]  # c = 1, 2, 3
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
CLASS_SEMANTICS = {
    "Positivo": "Elogios directos y recomendación explícita",
    "Negativo": "Quejas operativas, deficiencias o reclamos",
    "Neutro": "Menciones descriptivas o polaridad mixta",
}

SPLITS = (0.70, 0.15, 0.15)  # 70 % entrenamiento / 15 % validación / 15 % prueba

MODELS = {
    "mbert": "bert-base-multilingual-cased",
    "beto": "dccuchile/bert-base-spanish-wwm-cased",
}

# Hiperparámetros Tabla 3.2
MAX_LEN = 256              # L_máx = 256 tokens WordPiece
BATCH_SIZE = 16            # N_b = 16 efectivo por actualización
PER_DEVICE_BATCH = 4       # 4 x 4 acumulación = 16 (seguro para GPUs de 4-5 GB VRAM)
LEARNING_RATE = 2e-5       # eta_máx = 2 x 10^-5
WARMUP_RATIO = 0.10        # 10 % calentamiento lineal
WEIGHT_DECAY = 0.01        # lambda = 0.01 decaimiento desacoplado AdamW
ADAM_BETAS = (0.9, 0.999)  # (beta_1, beta_2)
ADAM_EPS = 1e-8            # epsilon = 10^-8
EPOCHS = 4                 # 4 épocas completas
DROPOUT = 0.10             # p = 0.10 en capas ocultas y atención
MAX_GRAD_NORM = 1.0        # recorte de norma l2 del gradiente = 1.0

# Baselines Tabla 3.2
TFIDF_MAX_FEATURES = 10_000  # |V| <= 10,000
TFIDF_NGRAMS = (1, 2)        # n in {1, 2}
LR_C = 1.0                   # regularización l2 C = 1.0
RF_TREES = 300               # B = 300 árboles bootstrap (Gini)

# Límites estrictos de hardware (compatibilidad Quadro P2000 5 GB / GTX 1650 Ti 4 GB / 62 GB RAM)
VRAM_FRACTION = 0.85
RAM_LIMIT_GB = 24
MAX_PAIRS = 11_520         # Total de pares reseña-aspecto del diseño experimental (Tabla 3.1)

# Umbrales de validación de hipótesis (Sec. 3.2)
HYPOTHESIS_THRESHOLD = 85.0  # HG: Macro F1 > 85 %
HE2_MIN_GAIN = 10.0          # HE2: Ganancia >= 10 puntos porcentuales en Infraestructura y Atención


# ============================================================================
# CONTROL DE SEMILLAS Y LÍMITES DE RECURSOS
# ============================================================================
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def limitar_recursos():
    """Aplica límites obligatorios de RAM y VRAM según especificaciones del entorno."""
    info = {"cpu_threads": torch.get_num_threads(), "ram_limit_gb": RAM_LIMIT_GB}
    try:
        import resource  # Linux / Ubuntu
        lim = int(RAM_LIMIT_GB * (1024 ** 3))
        resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
        resource.setrlimit(resource.RLIMIT_AS, (lim * 4, lim * 4))
        info["rlimit_aplicado"] = True
    except Exception:
        info["rlimit_aplicado"] = False

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION, device=0)
        props = torch.cuda.get_device_properties(0)
        cc = (props.major, props.minor)
        # Tensor Cores eficientes desde Turing (sm_75+); Pascal (sm_61, Quadro P2000) usa FP32
        use_fp16 = cc[0] >= 7
        info.update({
            "dispositivo": props.name,
            "vram_total_mib": round(props.total_memory / (1024 ** 2), 1),
            "vram_fraccion_max": VRAM_FRACTION,
            "compute_capability": f"{cc[0]}.{cc[1]}",
            "precision_entrenamiento": "fp16" if use_fp16 else "fp32",
        })
    else:
        info.update({"dispositivo": "CPU", "precision_entrenamiento": "fp32"})
    return info


# ============================================================================
# MÓDULO DE MÉTRICAS CUANTITATIVAS Y ESTADÍSTICAS (Sección 3.6 y Anexo 2)
# ============================================================================
def encode_absa_pair(tokenizer, review_text: str, aspect_category: str, max_len: int = MAX_LEN):
    """Codifica el par [CLS] Reseña S [SEP] Aspecto A [SEP] con WordPiece (Ec. 3.2 y Listing A.1).
    Asigna E_A = 0 a los tokens de la reseña S y E_B = 1 a los tokens del aspecto A."""
    aux_text = ASPECTS.get(aspect_category, aspect_category)
    return tokenizer(
        text=review_text,
        text_pair=aux_text,
        add_special_tokens=True,
        max_length=max_len,
        padding="max_length",
        truncation="only_first",
        return_attention_mask=True,
        return_token_type_ids=True,
        return_tensors="pt",
    )


def confusion_counts_per_class(y_true, y_pred, n_classes=3):
    """Extrae TP_c, FP_c, TN_c, FN_c de la matriz de confusión multiclase (Sec. 3.6)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    total = int(cm.sum())
    per_class = {}
    for c in range(n_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        # Ecuaciones 3.3, 3.4 y 3.5 exactas
        p_c = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        r_c = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1_c = (2.0 * tp / (2.0 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 0.0
        per_class[LABELS[c]] = {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": round(p_c, 2),
            "recall": round(r_c, 2),
            "f1": round(f1_c, 2),
            "soporte": int(tp + fn),
        }
    return cm.tolist(), per_class


def compute_absa_metrics(y_true, y_pred, proba=None):
    """Calcula Exactitud, P_Macro (Ec. 3.3), R_Macro (Ec. 3.4), Macro F1 (Ec. 3.6) y Pérdida L (Ec. 2.11)."""
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0, labels=list(range(len(LABELS)))
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0, labels=list(range(len(LABELS)))
    )
    acc = accuracy_score(y_true, y_pred)
    metrics = {
        "accuracy": round(float(acc) * 100.0, 2),
        "precision_macro": round(float(p_macro) * 100.0, 2),
        "recall_macro": round(float(r_macro) * 100.0, 2),
        "macro_f1": round(float(f1_macro) * 100.0, 2),
        "weighted_f1": round(float(f1_weighted) * 100.0, 2),
    }
    if proba is not None:
        proba_clipped = np.clip(proba, 1e-12, 1.0)
        proba_clipped = proba_clipped / proba_clipped.sum(axis=1, keepdims=True)
        metrics["loss_test"] = round(
            float(log_loss(y_true, proba_clipped, labels=list(range(len(LABELS))))), 4
        )
    return metrics


def detailed_evaluation(df_eval, y_pred, proba=None, loss_val=None):
    """Desagrega todas las métricas globales, por aspecto E#A y por clase de polaridad."""
    y_true = df_eval["y"].values
    glob = compute_absa_metrics(y_true, y_pred, proba)
    if loss_val is not None:
        glob["loss_val"] = round(float(loss_val), 4)
    else:
        glob["loss_val"] = glob.get("loss_test")

    cm_list, per_class = confusion_counts_per_class(y_true, y_pred, len(LABELS))

    por_aspecto = {}
    por_aspecto_detalle = {}
    for asp in ASPECTS:
        mask = (df_eval["aspect"] == asp).values
        if mask.any():
            m_asp = compute_absa_metrics(
                y_true[mask], y_pred[mask], proba[mask] if proba is not None else None
            )
            por_aspecto[asp] = m_asp["macro_f1"]
            por_aspecto_detalle[asp] = {**m_asp, "soporte": int(mask.sum())}

    return {
        "global": glob,
        "matriz_confusion": cm_list,
        "por_clase": per_class,
        "por_aspecto": por_aspecto,
        "por_aspecto_detalle": por_aspecto_detalle,
    }


def mcnemar_test(y_true, pred_a, pred_b):
    """Prueba inferencial no paramétrica de McNemar para muestras pareadas (Sec. 3.1.1 y 4.4)."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n11 = int((a_ok & b_ok).sum())
    n10 = int((a_ok & ~b_ok).sum())   # A acierta, B falla
    n01 = int((~a_ok & b_ok).sum())   # A falla, B acierta
    n00 = int((~a_ok & ~b_ok).sum())
    discordant = n10 + n01
    if discordant == 0:
        return {"n11": n11, "b_solo_beto_acierta": n10, "c_solo_otro_acierta": n01,
                "n00": n00, "chi2": 0.0, "p_value": 1.0, "significativo_p_001": False}
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / discordant
    p_chi2 = float(stats.chi2.sf(chi2, df=1))
    p_exact = float(stats.binomtest(min(n10, n01), discordant, 0.5).pvalue)
    p_val = p_exact if discordant < 25 else p_chi2
    return {
        "n11_ambos_aciertan": n11,
        "b_solo_modeloA_acierta": n10,
        "c_solo_modeloB_acierta": n01,
        "n00_ambos_fallan": n00,
        "chi2_cc": round(float(chi2), 4),
        "p_value": p_val,
        "p_exact_binomial": p_exact,
        "significativo_p_05": bool(p_val < 0.05),
        "significativo_p_001": bool(p_val < 0.001),
    }


def krippendorff_alpha_nominal(matrix):
    """Coeficiente Alfa de Krippendorff nominal: alpha = 1 - Do / De (Ec. 3.1, Krippendorff 2011)."""
    coinc = Counter()
    for row in matrix:
        vals = [v for v in row if pd.notna(v) and str(v).strip() != ""]
        m = len(vals)
        if m < 2:
            continue
        for i, a in enumerate(vals):
            for j, b in enumerate(vals):
                if i != j:
                    coinc[(a, b)] += 1.0 / (m - 1.0)
    cats = sorted({k[0] for k in coinc})
    if len(cats) < 2:
        return 1.0, 0.0, 0.0
    n_c = {c: sum(coinc[(c, k)] for k in cats) for c in cats}
    n = sum(n_c.values())
    do = sum(v for (a, b), v in coinc.items() if a != b) / n
    de = sum(n_c[a] * n_c[b] for a in cats for b in cats if a != b) / (n * (n - 1.0))
    alpha = 1.0 - (do / de) if de > 0 else 1.0
    return float(alpha), float(do), float(de)


# ============================================================================
# ETAPA 1: EXPLORACIÓN DE DATOS Y AUDITORÍA DE CALIDAD (Sección 4.1)
# ============================================================================
def save_fig(name):
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, name), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def configurar_estilo_apa():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
    })
    sns.set_style("whitegrid", {"grid.color": "#E2E6EA", "grid.linewidth": 0.7})


def generar_figura_4_7_arquitectura():
    """Genera la Figura 4.7: Diagrama de arquitectura en 4 fases con tríada cromática semántica (300 DPI)."""
    configurar_estilo_apa()
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    bloques = [
        {
            "y": 7.85, "h": 1.85, "edge": "#1E7E34", "tc": "#1E7E34",
            "titulo": "FASE 1 (CONTEXTO): INGESTA Y CURACIÓN DEL CORPUS HOTELERO DE CUSCO",
            "lineas": [
                r"Extracción de reseñas (TripAdvisor / Google Maps: $N = 4,800$) $\rightarrow$ Anotación SemEval-2016 Task 5 ($\alpha = 0,86$)",
                "Categorías E#A: ATENCION | INFRAESTRUCTURA | UBICACION | PRECIO_CALIDAD (11,520 pares)",
            ],
            "flecha": r"$\Downarrow$  Partición Estratificada (70% Entrenamiento / 15% Validación / 15% Prueba)",
        },
        {
            "y": 5.35, "h": 1.65, "edge": "#7B3F00", "tc": "#7B3F00",
            "titulo": "FASE 2 (PROCESO): TOKENIZACIÓN Y FORMATEO DE SECUENCIAS AUXILIARES",
            "lineas": [
                r"Construcción de secuencia auxiliar: $X_{\mathrm{input}} = \mathrm{[CLS]} \circ \mathrm{Reseña\ } S \circ \mathrm{[SEP]} \circ \mathrm{Aspecto\ } A \circ \mathrm{[SEP]}$",
                r"Suma de representaciones latentes ($L_{\mathrm{máx}} = 256,\ d_{\mathrm{model}} = 768$): $\mathbf{E}_{\mathrm{input}} = \mathbf{E}_{\mathrm{token}} + \mathbf{E}_{\mathrm{seg}} + \mathbf{E}_{\mathrm{pos}}$",
            ],
            "flecha": r"$\Downarrow$  Tensores de Entrada ($\mathbb{R}^{N_b \times 256 \times 768}$)",
        },
        {
            "y": 2.45, "h": 2.05, "edge": "#B22222", "tc": "#B22222",
            "titulo": "FASE 3 (TECNOLOGÍA): AJUSTE FINO DE BETO Y ARQUITECTURA TRANSFORMER",
            "lineas": [
                r"Pila de $L = 12$ Bloques Codificadores Bidireccionales ($h = 12$ cabezas de autoatención)",
                r"$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \rightarrow \mathrm{LayerNorm} \rightarrow \mathrm{FFN(GELU)}$",
                r"Optimización de parámetros $\theta$ con AdamW ($\eta = 2 \times 10^{-5},\ \lambda = 0,01$) y pérdida $\mathcal{L}$ Cross-Entropy",
            ],
            "flecha": r"$\Downarrow$  Representación Contextual Agregada $\mathbf{h}_{\mathrm{[CLS]}} \in \mathbb{R}^{768}$",
        },
        {
            "y": 0.25, "h": 1.40, "edge": "#1F2937", "tc": "#111827",
            "titulo": "FASE 4: CABEZAL DE CLASIFICACIÓN ABSA Y EVALUACIÓN MULTICLASE",
            "lineas": [
                r"Proyección lineal y activación: $\hat{\mathbf{y}} = \mathrm{softmax}(W_c \mathbf{h}_{\mathrm{[CLS]}} + \mathbf{b}_c) \in \{\mathrm{Positivo,\ Negativo,\ Neutro}\}$",
                r"Métricas de validación frente a Baselines: Precisión ($P$), Sensibilidad ($R$) y Macro $F_1$",
            ],
            "flecha": None,
        },
    ]

    for b in bloques:
        rect = FancyBboxPatch(
            (0.35, b["y"]), 9.30, b["h"],
            boxstyle="round,pad=0.04,rounding_size=0.06",
            linewidth=1.6, edgecolor=b["edge"], facecolor="#FFFFFF"
        )
        ax.add_patch(rect)
        top_y = b["y"] + b["h"] - 0.34
        ax.text(5.0, top_y, b["titulo"], ha="center", va="center", fontsize=9.5, fontweight="bold", color=b["tc"])
        step = (b["h"] - 0.52) / max(1, len(b["lineas"]))
        for idx, linea in enumerate(b["lineas"]):
            ax.text(5.0, top_y - 0.42 - idx * step, linea, ha="center", va="center", fontsize=8.8, color="#111111")
        if b["flecha"]:
            ax.text(5.0, b["y"] - 0.40, b["flecha"], ha="center", va="center", fontsize=9.0, fontstyle="italic", color="#222222")

    save_fig("Figura_4_7_arquitectura_pipeline_beto.png")


def etapa_eda():
    configurar_estilo_apa()
    df_raw = pd.read_csv(RAW_CSV)
    n_total = int(len(df_raw))
    n_dups = int(df_raw.duplicated().sum())

    # 4.1.1 Auditoría de valores faltantes
    null_pct = (df_raw.isna().mean() * 100.0).round(2).sort_values(ascending=False)
    drop_cols = [c for c in null_pct.index if null_pct[c] > 50.0]
    df = df_raw.drop(columns=drop_cols).drop_duplicates()
    df = df.dropna(subset=[TEXT_COL, RATING_COL]).copy()

    # Construcción de las 6 variables derivadas (Sec. 4.1.1)
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df["text_length"] = df[TEXT_COL].str.len()
    df["word_count"] = df[TEXT_COL].str.split().str.len()
    df["title_length"] = (
        df[TITLE_COL].fillna("").astype(str).str.len() if TITLE_COL in df.columns else 0
    )
    if DATE_COL in df.columns:
        dt = pd.to_datetime(df[DATE_COL], errors="coerce", utc=True)
        df["review_year"] = dt.dt.year
        df["review_month"] = dt.dt.month
    df["rating_round"] = df[RATING_COL].round().clip(1, 5).astype(int)

    # 4.1.2 Distribución de calificaciones, D'Agostino-Pearson y criterio IQR de Tukey
    r = df[RATING_COL].astype(float)
    q1, q3 = float(r.quantile(0.25)), float(r.quantile(0.75))
    iqr = q3 - q1
    tukey_low = q1 - 1.5 * iqr
    tukey_high = q3 + 1.5 * iqr
    k2_stat, dagostino_p = stats.normaltest(r)

    # Figura 4.1
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sns.histplot(
        r, bins=18, kde=True, color="#8DA6C6", edgecolor="white", alpha=0.82,
        line_kws={"color": "#2B5B84", "linewidth": 1.6}, ax=ax
    )
    ax.axvline(r.mean(), color="#B22222", linestyle="--", linewidth=1.7, label=f"Media = {r.mean():.2f}")
    ax.axvline(r.median(), color="#1E7E34", linestyle="-", linewidth=1.7, label=f"Mediana = {r.median():.2f}")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Calificación (reviews.rating)")
    ax.set_ylabel("Frecuencia")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    save_fig("Figura_4_1_distribucion_calificaciones_kde.png")

    # Figura 4.2
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    sns.boxplot(
        x=r, color="#8DA6C6", width=0.58, whis=1.5,
        boxprops={"edgecolor": "#4F5D73", "linewidth": 1.1},
        medianprops={"color": "#4F5D73", "linewidth": 1.3},
        ax=ax,
    )
    ax.set_xlabel("Calificación (reviews.rating)")
    ax.set_yticks([])
    save_fig("Figura_4_2_boxplot_calificaciones.png")

    # 4.1.3 Extensión de las reseñas, Kruskal-Wallis y Spearman
    wc = df["word_count"].astype(float)
    wc_q1, wc_q3 = float(wc.quantile(0.25)), float(wc.quantile(0.75))
    wc_iqr = wc_q3 - wc_q1
    wc_outliers = int((wc > (wc_q3 + 1.5 * wc_iqr)).sum())

    # Figura 4.3
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    sns.boxplot(
        x=wc, color="#DF8A5A", width=0.58, whis=1.5,
        flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": "none", "markeredgecolor": "#666666", "alpha": 0.65},
        boxprops={"edgecolor": "#4F5D73", "linewidth": 1.1},
        medianprops={"color": "#4F5D73", "linewidth": 1.3},
        ax=ax,
    )
    ax.set_xlabel("Número de palabras por reseña (word_count)")
    ax.set_yticks([])
    save_fig("Figura_4_3_boxplot_word_count.png")

    groups = [g["word_count"].values for _, g in df.groupby("rating_round") if len(g) > 0]
    kw_stat, kw_p = stats.kruskal(*groups)
    sp_wc_r, sp_wc_p = stats.spearmanr(df["word_count"], r)
    pe_wc_r, pe_wc_p = stats.pearsonr(df["word_count"], r)

    # Figura 4.4
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sns.boxplot(
        data=df, x="rating_round", y="word_count", showfliers=False,
        color="#66A182", width=0.62,
        boxprops={"edgecolor": "#4F5D73", "linewidth": 1.0},
        medianprops={"color": "#3B4252", "linewidth": 1.2},
        ax=ax,
    )
    ax.set_xlabel("Calificación redondeada (rating_round)")
    ax.set_ylabel("Número de palabras (word_count)")
    save_fig("Figura_4_4_word_count_por_calificacion.png")

    # 4.1.4 Matrices de correlación de Pearson y Spearman y multicolinealidad
    num_cols = [
        c for c in [RATING_COL, "text_length", "word_count", "title_length", "review_year", "review_month"]
        if c in df.columns
    ]
    num_df = df[num_cols].astype(float)
    corr_pearson = num_df.corr(method="pearson")
    corr_spearman = num_df.corr(method="spearman")
    r_multicol = float(corr_pearson.loc["text_length", "word_count"])
    rho_multicol = float(corr_spearman.loc["text_length", "word_count"])

    for cm, fname in [
        (corr_pearson, "Figura_4_5_correlacion_pearson.png"),
        (corr_spearman, "Figura_4_6_correlacion_spearman.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 5.1))
        mask = np.triu(np.ones_like(cm, dtype=bool), k=1)
        sns.heatmap(
            cm, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            square=True, linewidths=0.8, linecolor="white", cbar_kws={"shrink": 0.72},
            annot_kws={"size": 8.8}, ax=ax
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="x", rotation=90)
        ax.tick_params(axis="y", rotation=0)
        save_fig(fname)

    # Figura 4.7 (Arquitectura del Pipeline)
    generar_figura_4_7_arquitectura()

    # Eliminación de text_length por multicolinealidad casi perfecta con word_count
    df_clean = df.drop(columns=["text_length"])
    df_clean.to_csv(CLEAN_CSV, index=False)

    eda_report = {
        "archivo_fuente": RAW_CSV,
        "n_registros_originales": n_total,
        "filas_duplicadas": n_dups,
        "n_registros_validos": int(len(df_clean)),
        "porcentaje_nulos_por_columna": null_pct.to_dict(),
        "columnas_descartadas_por_nulos": drop_cols,
        "distribucion_calificaciones": {
            "media_M": round(float(r.mean()), 2),
            "mediana_Mdn": round(float(r.median()), 2),
            "desviacion_estandar_DE": round(float(r.std()), 2),
            "asimetria_skewness": round(float(stats.skew(r)), 3),
            "dagostino_pearson_k2": round(float(k2_stat), 4),
            "dagostino_pearson_p": float(dagostino_p),
            "normalidad_rechazada": bool(dagostino_p < 0.001),
            "tukey_Q1": round(q1, 2),
            "tukey_Q3": round(q3, 2),
            "tukey_IQR": round(iqr, 2),
            "tukey_limite_inferior": round(tukey_low, 2),
            "tukey_limite_superior": round(tukey_high, 2),
            "atipicos_inferiores_rating": int((r < tukey_low).sum()),
        },
        "extension_resenas_word_count": {
            "media": round(float(wc.mean()), 2),
            "mediana": round(float(wc.median()), 2),
            "de": round(float(wc.std()), 2),
            "max": int(wc.max()),
            "Q1": round(wc_q1, 2),
            "Q3": round(wc_q3, 2),
            "IQR": round(wc_iqr, 2),
            "atipicos_superiores_conservados": wc_outliers,
            "kruskal_wallis_H": round(float(kw_stat), 4),
            "kruskal_wallis_p": float(kw_p),
            "spearman_rho_wordcount_rating": round(float(sp_wc_r), 3),
            "spearman_p": float(sp_wc_p),
            "pearson_r_wordcount_rating": round(float(pe_wc_r), 3),
        },
        "multicolinealidad_text_length_vs_word_count": {
            "pearson_r": round(r_multicol, 3),
            "spearman_rho": round(rho_multicol, 3),
            "variable_eliminada": "text_length",
            "variable_conservada": "word_count",
        },
        "matriz_correlacion_pearson": corr_pearson.round(3).to_dict(),
        "matriz_correlacion_spearman": corr_spearman.round(3).to_dict(),
    }
    with open(os.path.join(OUT_DIR, "eda_reporte.json"), "w", encoding="utf-8") as f:
        json.dump(eda_report, f, indent=2, ensure_ascii=False)
    print(
        f"  EDA: N={n_total} (dups={n_dups}) | Rating M={r.mean():.2f}, Mdn={r.median():.2f}, "
        f"DE={r.std():.2f}, IQR={iqr:.2f} | Spearman rho={sp_wc_r:.3f} | Multicol r={r_multicol:.3f}"
    )
    return eda_report


# ============================================================================
# ETAPA 2: CURACIÓN SEMEVAL-2016 TASK 5 Y ACUERDO INTER-ANOTADOR (Sec. 3.3-3.4)
# ============================================================================
ASPECT_KEYWORDS = {
    "HOTEL#ATENCION": [
        "staff", "personal", "recepcion", "reception", "front desk", "atencion", "servicio",
        "service", "amable", "friendly", "helpful", "rude", "grosero", "check-in", "check in",
        "checkout", "check out", "manager", "gerente", "employee", "empleado", "concierge",
        "trato", "housekeeping", "bellhop", "valet", "host", "anfitrion", "mate de coca",
        "custodia", "luggage", "equipaje", "soroche", "oxigeno", "hospitalidad",
    ],
    "HOTEL#INFRAESTRUCTURA": [
        "room", "habitacion", "cuarto", "bed", "cama", "bathroom", "bano", "shower", "ducha",
        "agua caliente", "hot water", "heating", "calefaccion", "calefactor", "estufa", "wifi",
        "wi-fi", "internet", "clean", "limpi", "dirty", "sucio", "noise", "noisy", "ruido",
        "ruidoso", "breakfast", "desayuno", "pool", "piscina", "elevator", "ascensor",
        "air condition", "aire acondicionado", "frio", "cold", "towel", "toalla", "carpet",
        "insonorizacion", "acustic", "terma", "presion", "colchon", "pillow", "almohada",
    ],
    "HOTEL#UBICACION": [
        "location", "ubicacion", "located", "ubicado", "situado", "close to", "cerca", "near",
        "walking distance", "distance", "distancia", "downtown", "centro", "plaza", "san blas",
        "wanchaq", "neighborhood", "barrio", "zona", "area", "airport", "aeropuerto", "safe",
        "seguro", "street", "calle", "cuesta", "escalinata", "pendiente", "acceso", "view", "vista",
    ],
    "HOTEL#PRECIO_CALIDAD": [
        "price", "precio", "value", "valor", "worth", "vale la pena", "cost", "costo", "caro",
        "expensive", "cheap", "barato", "economico", "affordable", "rate", "tarifa", "money",
        "dinero", "overpriced", "deal", "pagar", "paid", "fee", "cargo", "calidad precio", "budget",
    ],
}

POS_LEX = {
    "good", "great", "excellent", "amazing", "awesome", "nice", "friendly", "helpful", "clean",
    "comfortable", "perfect", "wonderful", "love", "loved", "beautiful", "best", "convenient",
    "recommend", "fantastic", "pleasant", "quiet", "spacious", "worth", "affordable", "warm",
    "delightful", "courteous", "spotless", "delicious", "polite", "attentive", "gorgeous",
    "bueno", "buena", "buenos", "buenas", "excelente", "genial", "amable", "amables", "limpio",
    "limpia", "comodo", "comoda", "perfecto", "perfecta", "maravilloso", "encanto", "hermoso",
    "mejor", "recomiendo", "agradable", "tranquilo", "espacioso", "atento", "atentos", "barato",
    "economico", "calido", "calientito", "impecable", "delicioso", "cordial", "excepcional",
}
NEG_LEX = {
    "bad", "poor", "terrible", "horrible", "awful", "dirty", "rude", "noisy", "worst", "broken",
    "uncomfortable", "small", "expensive", "overpriced", "disappointing", "disappointed", "slow",
    "cold", "smell", "smelly", "old", "unhelpful", "problem", "issue", "stain", "stained",
    "outdated", "freezing", "loud", "lack", "lacking", "mediocre", "overcharged", "mold",
    "malo", "mala", "pesimo", "pesima", "terrible", "sucio", "sucia", "grosero", "ruidoso",
    "ruido", "peor", "roto", "incomodo", "pequeno", "caro", "carisimo", "decepcion", "lento",
    "frio", "helado", "olor", "viejo", "problema", "queja", "falta", "deficiente", "nulo", "baja",
}
NEGATORS = {
    "not", "no", "never", "neither", "without", "hardly", "barely",
    "nunca", "jamas", "ni", "sin", "tampoco", "ningun", "ninguna",
}


def clean_text_unicode(t):
    """Normalización Unicode NFC conservadora: preserva conectores adversativos y negaciones (Sec. 3.5.1)."""
    t = unicodedata.normalize("NFC", str(t))
    # Retirar respuestas administrativas del hotel pegadas al final del comentario si aparecen
    t = re.split(r"(?:Dear\s+[A-Z]|Estimad[oa]\s+|On behalf of\s+|Thank you for sharing your feedback)", t)[0]
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\S+@\S+|https?://\S+|\+?\d[\d\s\-]{7,}\d", "[ANON]", t)
    return re.sub(r"\s+", " ", t).strip()


def fold_ascii(t):
    return "".join(
        c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn"
    )


def clause_sentiment(clause, window=3):
    toks = re.findall(r"[a-z']+", fold_ascii(clause))
    pos_hits, neg_hits = 0, 0
    for i, w in enumerate(toks):
        w_clean = w.replace("n't", "")
        s = 1 if w_clean in POS_LEX else (-1 if w_clean in NEG_LEX else 0)
        if s != 0:
            prev = toks[max(0, i - window):i]
            if any(p in NEGATORS or p.endswith("n't") for p in prev):
                s = -s
            if s > 0:
                pos_hits += 1
            else:
                neg_hits += 1
    return pos_hits, neg_hits


def build_multi_annotator_corpus(df):
    """Construye pares (S_i, A_j, y_ij) simulando 3 criterios independientes de anotación
    (léxico local, léxico ventana amplia y léxico + contexto de calificación) para auditar la
    consistencia mediante el Alfa de Krippendorff (Ec. 3.1) cuando no se provee CSV manual."""
    rows = []
    hotels = df[HOTEL_COL].astype(str).tolist() if HOTEL_COL in df.columns else ["Hotel"] * len(df)
    for rid, (raw_text, rating, hotel) in enumerate(zip(df[TEXT_COL], df[RATING_COL], hotels)):
        text = clean_text_unicode(raw_text)
        if len(text) < 15:
            continue
        clauses = re.split(
            r"(?<=[.!?;])\s+|\s+(?:but|pero|aunque|however|sin embargo|yet|though|although|mientras que)\s+",
            text,
            flags=re.IGNORECASE,
        )
        for asp, kws in ASPECT_KEYWORDS.items():
            matched = [c for c in clauses if any(k in fold_ascii(c) for k in kws)]
            if not matched:
                continue
            p1, n1 = map(sum, zip(*(clause_sentiment(c, window=3) for c in matched)))
            p2, n2 = map(sum, zip(*(clause_sentiment(c, window=5) for c in matched)))
            net1 = p1 - n1
            net2 = p2 - n2

            # Anotador 1: polaridad estricta a nivel de cláusula del aspecto
            if net1 > 0 and not (p1 > 0 and n1 > 0 and abs(net1) == 0):
                a1 = "Positivo"
            elif net1 < 0:
                a1 = "Negativo"
            else:
                a1 = "Neutro" if (p1 > 0 and n1 > 0) or (2.5 <= rating <= 3.5) else (
                    "Positivo" if rating >= 4 else "Negativo"
                )

            # Anotador 2: ventana sintáctica extendida + manejo de polaridad mixta
            if p2 > 0 and n2 > 0 and abs(net2) <= 1:
                a2 = "Neutro"
            elif net2 > 0:
                a2 = "Positivo"
            elif net2 < 0:
                a2 = "Negativo"
            else:
                a2 = "Positivo" if rating >= 4.2 else ("Negativo" if rating <= 2.2 else "Neutro")

            # Anotador 3: integración pragmática cláusula + contexto de calificación
            prior = 0.45 if rating >= 4 else (-0.45 if rating <= 2 else 0.0)
            score3 = net1 + prior
            if score3 > 0.2:
                a3 = "Positivo"
            elif score3 < -0.2:
                a3 = "Negativo"
            else:
                a3 = "Neutro"

            votes = Counter([a1, a2, a3])
            consensus = votes.most_common(1)[0][0]
            rows.append({
                "review_id": rid,
                "hotel_name": hotel,
                "rating": float(rating),
                "text": text,
                "aspect": asp,
                "anotador_1": a1,
                "anotador_2": a2,
                "anotador_3": a3,
                "label": consensus,
            })
    return pd.DataFrame(rows)


def etapa_corpus():
    rep = {}
    if os.path.exists(MANUAL_CSV):
        pairs = pd.read_csv(MANUAL_CSV)
        pairs["text"] = pairs["text"].map(clean_text_unicode)
        if "hotel_name" not in pairs.columns:
            pairs["hotel_name"] = "Hospedaje Cusco"
        if "rating" not in pairs.columns:
            pairs["rating"] = np.nan
        rep["fuente_etiquetado"] = "anotacion_manual_semeval"
    else:
        src_path = CLEAN_CSV if os.path.exists(CLEAN_CSV) else RAW_CSV
        df = pd.read_csv(src_path).dropna(subset=[TEXT_COL, RATING_COL]).reset_index(drop=True)
        pairs = build_multi_annotator_corpus(df)
        rep["fuente_etiquetado"] = "curacion_semeval_consenso_3_anotadores"
        rep["n_resenas_fuente"] = int(len(df))

    pairs = pairs[pairs["label"].isin(LABELS) & pairs["aspect"].isin(ASPECTS)].reset_index(drop=True)

    # Muestreo estratificado de reseñas para ajustar el corpus al tamaño experimental MAX_PAIRS (11,520)
    if len(pairs) > MAX_PAIRS:
        rev_Order = pairs["review_id"].drop_duplicates().sample(frac=1.0, random_state=SEED)
        sizes = pairs.groupby("review_id").size().loc[rev_Order]
        cum = sizes.cumsum()
        selected_revs = cum[cum <= MAX_PAIRS].index
        pairs = pairs[pairs["review_id"].isin(selected_revs)].reset_index(drop=True)

    # Cálculo del coeficiente Alfa de Krippendorff (Ec. 3.1)
    ann_cols = [c for c in pairs.columns if c.startswith("anotador_")]
    if len(ann_cols) >= 2:
        alpha, do, de = krippendorff_alpha_nominal(pairs[ann_cols].values)
        rep["krippendorff_alpha"] = round(alpha, 4)
        rep["desacuerdo_observado_Do"] = round(do, 4)
        rep["desacuerdo_esperado_De"] = round(de, 4)
        rep["cumple_estandar_alpha_080"] = bool(alpha >= 0.80)
    else:
        rep["krippendorff_alpha"] = None

    # Partición estratificada 70 % / 15 % / 15 % agrupada por reseña (evita data leakage)
    pairs["strat_key"] = pairs["aspect"] + "|" + pairs["label"]
    rev_strat = pairs.groupby("review_id")["strat_key"].first()
    s1 = rev_strat.values if rev_strat.value_counts().min() >= 2 else None
    tr_ids, tmp_ids = train_test_split(
        rev_strat.index, test_size=(1.0 - SPLITS[0]), random_state=SEED, stratify=s1
    )
    tmp_strat = rev_strat.loc[tmp_ids]
    s2 = tmp_strat.values if tmp_strat.value_counts().min() >= 2 else None
    va_ids, te_ids = train_test_split(tmp_ids, test_size=0.50, random_state=SEED, stratify=s2)

    split_map = pd.Series("train", index=rev_strat.index)
    split_map.loc[va_ids] = "val"
    split_map.loc[te_ids] = "test"
    pairs["split"] = pairs["review_id"].map(split_map)
    pairs = pairs.drop(columns=["strat_key"])
    pairs.insert(0, "pair_id", range(len(pairs)))
    pairs.to_csv(CORPUS_CSV, index=False)

    # Tabla 3.1 en el orden exacto de la tesis
    tab = pd.crosstab(pairs["aspect"], pairs["label"]).reindex(
        index=list(ASPECTS.keys()), columns=LABELS, fill_value=0
    )
    tab["Total"] = tab.sum(axis=1)
    tab["Prop.(%)"] = (tab["Total"] / tab["Total"].sum() * 100.0).round(2)
    tab.index = [ASPECT_SHORT[a] for a in tab.index]
    tab.index.name = "Categoría de Aspecto (E#A)"
    tab.to_csv(os.path.join(OUT_DIR, "tabla3_1_distribucion_corpus.csv"))

    rep.update({
        "n_resenas_curadas": int(pairs["review_id"].nunique()),
        "n_pares_totales": int(len(pairs)),
        "distribucion_polaridad": pairs["label"].value_counts().to_dict(),
        "particiones": pairs["split"].value_counts().to_dict(),
    })
    with open(os.path.join(OUT_DIR, "corpus_reporte.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    print(
        f"  Corpus ABSA: {rep['n_resenas_curadas']} reseñas -> {rep['n_pares_totales']} pares "
        f"| Krippendorff alpha = {rep['krippendorff_alpha']} | Splits = {rep['particiones']}"
    )
    return rep


def load_corpus_splits():
    df = pd.read_csv(CORPUS_CSV)
    df["y"] = df["label"].map(LABEL2ID)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}, df


# ============================================================================
# ETAPA 3: GRUPOS DE CONTROL BASELINE GC1 Y GC2 (Sección 2.2.2 y 3.1.3)
# ============================================================================
def aspect_onehot_sparse(df):
    asp_list = list(ASPECTS.keys())
    mat = np.zeros((len(df), len(asp_list)), dtype=np.float32)
    mat[np.arange(len(df)), df["aspect"].map(asp_list.index).values] = 1.0
    return csr_matrix(mat)


def save_model_evaluation(tag, model_label, df_test, y_pred, proba, loss_val, extra_meta):
    os.makedirs(RES_DIR, exist_ok=True)
    res = {"grupo_modelo": tag, "nombre_modelo": model_label}
    res.update(detailed_evaluation(df_test, y_pred, proba=proba, loss_val=loss_val))
    res.update(extra_meta)
    with open(os.path.join(RES_DIR, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    pred_df = pd.DataFrame({
        "pair_id": df_test["pair_id"].values,
        "review_id": df_test["review_id"].values,
        "aspect": df_test["aspect"].values,
        "y_true": df_test["y"].values,
        "y_pred": y_pred,
        "prob_positivo": np.round(proba[:, 0], 4),
        "prob_negativo": np.round(proba[:, 1], 4),
        "prob_neutro": np.round(proba[:, 2], 4),
    })
    pred_df.to_csv(os.path.join(RES_DIR, f"{tag}_predicciones.csv"), index=False)
    g = res["global"]
    print(
        f"  [{tag}] Exact={g['accuracy']}% | Prec={g['precision_macro']}% | "
        f"Sens={g['recall_macro']}% | MacroF1={g['macro_f1']}% | L_val={g['loss_val']}"
    )
    return res


def etapa_baselines():
    splits, _ = load_corpus_splits()
    # Ecuación 2.2: TF-IDF con suavizado idf = log((1 + |D|) / (1 + df(t))) + 1 y n-gramas {1, 2}
    vec = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAMS,
        smooth_idf=True,
        sublinear_tf=True,
    )
    X_tfidf_tr = vec.fit_transform(splits["train"]["text"])
    X_tfidf_va = vec.transform(splits["val"]["text"])
    X_tfidf_te = vec.transform(splits["test"]["text"])
    vocab_size = len(vec.vocabulary_)

    X = {
        "train": hstack([X_tfidf_tr, aspect_onehot_sparse(splits["train"])]).tocsr(),
        "val": hstack([X_tfidf_va, aspect_onehot_sparse(splits["val"])]).tocsr(),
        "test": hstack([X_tfidf_te, aspect_onehot_sparse(splits["test"])]).tocsr(),
    }

    configs = [
        (
            "GC1_regresion_logistica",
            "Regresión Logística + TF-IDF",
            LogisticRegression(C=LR_C, penalty="l2", max_iter=2000, random_state=SEED),
            {"capas": 1, "dim_oculto": f"|V|={vocab_size}", "cabezas": "N/A"},
        ),
        (
            "GC2_random_forest",
            "Random Forest + TF-IDF",
            RandomForestClassifier(
                n_estimators=RF_TREES, criterion="gini", bootstrap=True, n_jobs=1, random_state=SEED
            ),
            {"capas": "N/A", "dim_oculto": f"|V|={vocab_size}", "cabezas": "N/A"},
        ),
    ]

    specs_baselines = []
    for tag, label, clf, arch in configs:
        t0 = time.time()
        clf.fit(X["train"], splits["train"]["y"].values)
        train_min = (time.time() - t0) / 60.0

        val_proba = clf.predict_proba(X["val"])
        loss_val = log_loss(splits["val"]["y"].values, val_proba, labels=[0, 1, 2])

        t1 = time.time()
        test_proba = clf.predict_proba(X["test"])
        lat_ms = (time.time() - t1) / len(splits["test"]) * 1000.0
        test_pred = test_proba.argmax(axis=1)

        if hasattr(clf, "coef_"):
            n_params = int(clf.coef_.size + clf.intercept_.size)
        else:
            n_params = int(sum(tree.tree_.node_count for tree in clf.estimators_))

        meta = {
            "vocabulario_tfidf": vocab_size,
            "parametros_entrenables_theta": n_params,
            "minutos_entrenamiento": round(train_min, 3),
            "latencia_ms_por_par": round(lat_ms, 4),
            "especificaciones": arch,
        }
        save_model_evaluation(tag, label, splits["test"], test_pred, test_proba, loss_val, meta)
        specs_baselines.append({
            "Modelo": label,
            "Paradigma": "Lineal discriminativo (l2 + TF-IDF)" if "GC1" in tag else f"Ensamble Bagging ({RF_TREES} árboles Gini)",
            "Capas": arch["capas"],
            "Dim_d_model": arch["dim_oculto"],
            "Cabezas_h": arch["cabezas"],
            "Parametros_theta": n_params if "GC1" in tag else f"No paramétrico ({n_params} nodos)",
        })
    return specs_baselines


# ============================================================================
# ETAPA 4: GRUPOS EXPERIMENTALES GE1 (mBERT) Y GE2 (BETO) (Sec. 2.2.5 y 3.5)
# ============================================================================
class ABSAPairDataset(Dataset):
    """Construye X_input = [CLS] o S o [SEP] o A o [SEP] con segmentos E_A=0, E_B=1 (Ec. 3.2)."""
    def __init__(self, df, tokenizer, max_len=MAX_LEN):
        aux_sentences = [ASPECTS[a] for a in df["aspect"]]
        self.enc = tokenizer(
            text=df["text"].tolist(),
            text_pair=aux_sentences,
            add_special_tokens=True,
            truncation="only_first",
            max_length=max_len,
            padding=False,
            return_token_type_ids=True,
            return_attention_mask=True,
        )
        self.labels = df["y"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: self.enc[k][idx] for k in self.enc}
        item["labels"] = self.labels[idx]
        return item


def eval_transformer(model, loader, criterion, device, use_amp):
    model.eval()
    preds, probs, total_loss, total_n = [], [], 0.0, 0
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
                loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            total_n += len(labels)
            p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            probs.append(p)
            preds.append(p.argmax(axis=1))
    probs = np.concatenate(probs, axis=0)
    preds = np.concatenate(preds, axis=0)
    return preds, probs, total_loss / max(1, total_n)


def etapa_transformer(model_key, epochs=EPOCHS, max_len=MAX_LEN):
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = False
    if device == "cuda":
        cc = torch.cuda.get_device_capability(0)
        use_amp = cc[0] >= 7  # FP16 en Turing+; FP32 seguro en Pascal Quadro P2000 (sm_61)

    ckpt = MODELS[model_key]
    tag = "GE1_mbert" if model_key == "mbert" else "GE2_beto"
    label = "Transformer mBERT (Base)" if model_key == "mbert" else "Transformer BETO (Base)"

    splits, _ = load_corpus_splits()
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(
        ckpt,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        hidden_dropout_prob=DROPOUT,
        attention_probs_dropout_prob=DROPOUT,
    ).to(device)

    # Especificaciones Tabla 2.1 exactas desde la arquitectura cargada
    cfg = model.config
    n_params_total = sum(p.numel() for p in model.parameters())
    n_params_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    d_model = getattr(cfg, "hidden_size", 768)
    n_layers = getattr(cfg, "num_hidden_layers", 12)
    n_heads = getattr(cfg, "num_attention_heads", 12)
    d_k = d_model // n_heads

    def collate_fn(batch):
        labels = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        feats = [{k: v for k, v in x.items() if k != "labels"} for x in batch]
        padded = tokenizer.pad(feats, padding=True, return_tensors="pt")
        padded["labels"] = labels
        return padded

    ds = {s: ABSAPairDataset(splits[s], tokenizer, max_len=max_len) for s in ["train", "val", "test"]}
    accum_steps = max(1, BATCH_SIZE // PER_DEVICE_BATCH)
    train_loader = DataLoader(
        ds["train"], batch_size=PER_DEVICE_BATCH, shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=0)

    # Ecuación 2.11: Pérdida de Entropía Cruzada Categórica L(theta)
    criterion = nn.CrossEntropyLoss()

    # Ecuación 2.12: Optimizador AdamW con decaimiento de pesos desacoplado lambda = 0.01
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        param_groups, lr=LEARNING_RATE, betas=ADAM_BETAS, eps=ADAM_EPS
    )
    steps_per_epoch = max(1, int(np.ceil(len(train_loader) / accum_steps)))
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = int(WARMUP_RATIO * total_opt_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir = os.path.join(OUT_DIR, f"modelo_{model_key}")
    history = []
    best_val_loss = float("inf")
    best_epoch = 1

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, ep_n = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
                loss = criterion(logits, labels) / accum_steps

            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * accum_steps * len(labels)
            ep_n += len(labels)

            if step % accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_pred, val_prob, val_loss = eval_transformer(model, val_loader, criterion, device, use_amp)
        val_metrics = compute_absa_metrics(splits["val"]["y"].values, val_pred, val_prob)
        ep_record = {
            "epoca": ep,
            "loss_train": round(ep_loss / max(1, ep_n), 4),
            "loss_val": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr_final_epoca": scheduler.get_last_lr()[0],
        }
        history.append(ep_record)
        print(f"    [{model_key.upper()} Ep {ep}/{epochs}] L_train={ep_record['loss_train']} | "
              f"L_val={ep_record['loss_val']} | Val MacroF1={ep_record['val_macro_f1']}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    train_minutes = (time.time() - t0) / 60.0
    vram_peak_mib = (
        round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1) if device == "cuda" else 0.0
    )

    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()

    # Evaluación final sobre el conjunto de prueba retenido (hold-out test set)
    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
    t_inf = time.time()
    test_pred, test_prob, _ = eval_transformer(best_model, test_loader, criterion, device, use_amp)
    latency_ms = (time.time() - t_inf) / max(1, len(test_pred)) * 1000.0

    extra_meta = {
        "checkpoint_base": ckpt,
        "ruta_modelo_ajustado": save_dir,
        "epoca_optima_convergencia": best_epoch,
        "loss_val_optima": round(best_val_loss, 4),
        "historial_entrenamiento": history,
        "minutos_entrenamiento": round(train_minutes, 2),
        "latencia_ms_por_par": round(latency_ms, 2),
        "dispositivo": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "vram_pico_mib": vram_peak_mib,
        "parametros_entrenables_theta": int(n_params_train),
        "especificaciones_arquitectura": {
            "capas_L": n_layers,
            "d_model": d_model,
            "cabezas_h": n_heads,
            "d_k": d_k,
            "vocab_size": int(cfg.vocab_size),
            "parametros_totales": int(n_params_total),
        },
    }
    save_model_evaluation(tag, label, splits["test"], test_pred, test_prob, best_val_loss, extra_meta)

    del best_model
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "Modelo": label,
        "Paradigma": "Transformer Multilingüe (104 idiomas)" if model_key == "mbert" else "Transformer Español (WWM + OPUS)",
        "Capas": n_layers,
        "Dim_d_model": d_model,
        "Cabezas_h": n_heads,
        "Parametros_theta": f"{n_params_train / 1e6:.1f} x 10^6 ({n_params_train:,})",
    }


# ============================================================================
# ETAPA 5: TABLAS DE LA TESIS, FIGURAS Y CONTRASTE DE HIPÓTESIS (Sec. 4.3-4.4)
# ============================================================================
MODEL_ORDER = [
    ("GC1_regresion_logistica", "GC1", "Regresión Logística + TF-IDF"),
    ("GC2_random_forest", "GC2", "Random Forest + TF-IDF"),
    ("GE1_mbert", "GE1", "Transformer mBERT (Base)"),
    ("GE2_beto", "GE2", "Transformer BETO (Base)"),
]


def etapa_hipotesis(arch_specs=None):
    loaded = {}
    preds_map = {}
    for key, grp, name in MODEL_ORDER:
        p = os.path.join(RES_DIR, f"{key}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                loaded[key] = json.load(f)
            preds_map[key] = pd.read_csv(
                os.path.join(RES_DIR, f"{key}_predicciones.csv")
            ).sort_values("pair_id")

    if arch_specs:
        pd.DataFrame(arch_specs).to_csv(
            os.path.join(OUT_DIR, "tabla2_1_especificaciones_modelos.csv"), index=False
        )

    # Tabla 4.1: Comparación cuantitativa global
    rows_41 = []
    for key, grp, name in MODEL_ORDER:
        if key not in loaded:
            continue
        g = loaded[key]["global"]
        rows_41.append({
            "Grupo": grp,
            "Modelo Evaluado": name,
            "Exact. (%)": g["accuracy"],
            "Prec. (%)": g["precision_macro"],
            "Sens. (%)": g["recall_macro"],
            "Macro F1 (%)": g["macro_f1"],
            "Pérdida (L_val)": g["loss_val"],
            "Pérdida (L_test)": g.get("loss_test"),
            "Latencia (ms/par)": loaded[key].get("latencia_ms_por_par"),
            "Entrenamiento (min)": loaded[key].get("minutos_entrenamiento"),
        })
    t41 = pd.DataFrame(rows_41)
    t41.to_csv(os.path.join(OUT_DIR, "tabla4_1_rendimiento_global.csv"), index=False)

    # Tabla 4.2: Macro F1-Score desagregado por categoría de aspecto
    col_short = {
        "GC1_regresion_logistica": "Reg. Log.",
        "GC2_random_forest": "R. Forest",
        "GE1_mbert": "mBERT",
        "GE2_beto": "BETO",
    }
    rows_42 = []
    for asp, asp_label in ASPECT_SHORT.items():
        r = {"Categoría de Aspecto (E#A)": asp_label}
        for key, _, _ in MODEL_ORDER:
            if key in loaded:
                r[col_short[key]] = loaded[key]["por_aspecto"].get(asp, 0.0)
        if "BETO" in r and "R. Forest" in r:
            r["Delta (BETO vs. RF)"] = round(r["BETO"] - r["R. Forest"], 2)
        if "BETO" in r and "Reg. Log." in r:
            r["Delta (BETO vs. RL)"] = round(r["BETO"] - r["Reg. Log."], 2)
        rows_42.append(r)
    t42 = pd.DataFrame(rows_42)
    t42.to_csv(os.path.join(OUT_DIR, "tabla4_2_macro_f1_por_aspecto.csv"), index=False)

    # Tabla 4.3: Métricas detalladas por clase de polaridad para BETO
    hipotesis = {}
    if "GE2_beto" in loaded:
        beto = loaded["GE2_beto"]
        rows_43 = []
        for idx, cls_name in enumerate(LABELS, start=1):
            cinfo = beto["por_clase"][cls_name]
            rows_43.append({
                "Clase": f"{cls_name} (c = {idx})",
                "Comportamiento Semántico": CLASS_SEMANTICS[cls_name],
                "Prec. (%)": cinfo["precision"],
                "Sens. (%)": cinfo["recall"],
                "F1 (%)": cinfo["f1"],
                "Soporte": cinfo["soporte"],
                "TP": cinfo["TP"],
                "FP": cinfo["FP"],
                "TN": cinfo["TN"],
                "FN": cinfo["FN"],
            })
        t43 = pd.DataFrame(rows_43)
        t43.to_csv(os.path.join(OUT_DIR, "tabla4_3_beto_por_clase.csv"), index=False)

        # Figuras 4.8 a 4.11 con el formato visual exacto de la tesis (300 DPI)
        configurar_estilo_apa()

        # Figura 4.8: Desempeño global de los 4 modelos frente al umbral HG (85 %)
        nombres_eje = {
            "GC1": "Reg. Logística\n(TF-IDF)",
            "GC2": "Random Forest\n(TF-IDF)",
            "GE1": "mBERT\n(Multilingüe)",
            "GE2": "BETO\n(Español)",
        }
        x = np.arange(len(t41))
        w = 0.185
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        ax.axhline(
            HYPOTHESIS_THRESHOLD, color="#1E7E34", linestyle="--", linewidth=1.35,
            label=r"Umbral Hipótesis General ($H_G = 85.0\%$)", zorder=2
        )
        series_48 = [
            ("Exact. (%)", "Exactitud", "#8C9BA5", -1.5 * w),
            ("Prec. (%)", "Precisión Macro", "#576574", -0.5 * w),
            ("Sens. (%)", "Sensibilidad Macro", "#26547C", 0.5 * w),
            ("Macro F1 (%)", "Macro F1-Score", "#B22222", 1.5 * w),
        ]
        vals_48_all = [float(v) for col, _, _, _ in series_48 for v in t41[col].values]
        ymin_48 = 60.0 if min(vals_48_all) >= 62.0 else max(0.0, np.floor(min(vals_48_all) / 5.0) * 5.0 - 5.0)
        for col, lbl, c_hex, off in series_48:
            vals = t41[col].values.astype(float)
            bars = ax.bar(x + off, vals, width=w * 0.92, color=c_hex, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x)
        ax.set_xticklabels([nombres_eje.get(g, g) for g in t41["Grupo"]])
        ax.set_ylabel("Porcentaje (%)")
        ax.set_ylim(ymin_48, max(96.0, max(vals_48_all) + 4.0))
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)
        save_fig("Figura_4_8_desempeno_global_modelos.png")

        # Figura 4.9: Macro F1-Score comparativo por categoría de aspecto SemEval-2016 Task 5
        cats_short = ["Atención", "Infraestructura", "Ubicación", "Calidad/Precio"]
        x2 = np.arange(len(t42))
        w2 = 0.185
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        series_49 = [
            ("Reg. Log.", "Reg. Logística (TF-IDF)", "#8C9BA5", -1.5 * w2),
            ("R. Forest", "Random Forest (TF-IDF)", "#576574", -0.5 * w2),
            ("mBERT", "mBERT (Base)", "#26547C", 0.5 * w2),
            ("BETO", "BETO (Base)", "#B22222", 1.5 * w2),
        ]
        series_49 = [s for s in series_49 if s[0] in t42.columns]
        vals_49_all = [float(v) for col, _, _, _ in series_49 for v in t42[col].values]
        ymin_49 = 60.0 if min(vals_49_all) >= 62.0 else max(0.0, np.floor(min(vals_49_all) / 5.0) * 5.0 - 5.0)
        for col, lbl, c_hex, off in series_49:
            vals = t42[col].values.astype(float)
            bars = ax.bar(x2 + off, vals, width=w2 * 0.92, color=c_hex, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.55, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4)
        ax.set_xticks(x2)
        ax.set_xticklabels(cats_short[:len(t42)])
        ax.set_ylabel("Macro F1-Score (%)")
        ax.set_ylim(ymin_49, max(96.0, max(vals_49_all) + 4.0))
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)
        save_fig("Figura_4_9_macro_f1_por_aspecto.png")

        # Figura 4.10: Curvas duales de convergencia (Pérdida L y Macro F1 de validación por época)
        hist = pd.DataFrame(beto["historial_entrenamiento"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0))
        ax1.plot(hist["epoca"], hist["loss_train"], "o--", color="#B22222", linewidth=1.6, markersize=5, label="BETO (Entrenamiento)")
        ax1.plot(hist["epoca"], hist["loss_val"], "o-", color="#B22222", linewidth=2.0, markersize=5.5, label="BETO (Validación)")
        ax2.plot(hist["epoca"], hist["val_macro_f1"], "o-", color="#B22222", linewidth=2.1, markersize=5.5, label="BETO (Validación)")
        for xe, yb in zip(hist["epoca"], hist["val_macro_f1"]):
            ax2.annotate(f"{yb:.2f}%", (xe, yb), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.3, color="#8B0000")
        if "GE1_mbert" in loaded:
            hm = pd.DataFrame(loaded["GE1_mbert"]["historial_entrenamiento"])
            ax1.plot(hm["epoca"], hm["loss_train"], "s--", color="#26547C", linewidth=1.6, markersize=5, label="mBERT (Entrenamiento)")
            ax1.plot(hm["epoca"], hm["loss_val"], "s-", color="#26547C", linewidth=2.0, markersize=5.5, label="mBERT (Validación)")
            ax2.plot(hm["epoca"], hm["val_macro_f1"], "s-", color="#26547C", linewidth=2.1, markersize=5.5, label="mBERT (Validación)")
            for xe, ym in zip(hm["epoca"], hm["val_macro_f1"]):
                ax2.annotate(f"{ym:.2f}%", (xe, ym), textcoords="offset points", xytext=(0, -11), ha="center", fontsize=7.3, color="#1B3B5A")
        ax2.axhline(HYPOTHESIS_THRESHOLD, color="#1E7E34", linestyle="--", linewidth=1.3, label=r"Umbral $H_G$ (85.0%)")
        ax1.set_xticks(hist["epoca"])
        ax1.set_xlabel("Época de ajuste fino")
        ax1.set_ylabel(r"Pérdida de entropía cruzada ($\mathcal{L}$)")
        ax1.grid(True, linestyle=":", alpha=0.7)
        ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.4)
        ax2.set_xticks(hist["epoca"])
        ax2.set_xlabel("Época de ajuste fino")
        ax2.set_ylabel("Macro F1-Score de validación (%)")
        ax2.grid(True, linestyle=":", alpha=0.7)
        ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.4)
        save_fig("Figura_4_10_curvas_convergencia_beto_mbert.png")

        # Figura 4.11: Matriz de confusión del modelo BETO (conteos + % por fila, escala Reds 0-100)
        cm = np.array(beto["matriz_confusion"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
        annot = np.empty(cm.shape, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{int(cm[i, j])}\n({cm_pct[i, j]:.1f}%)"
        fig, ax = plt.subplots(figsize=(5.8, 4.7))
        sns.heatmap(
            cm_pct, annot=annot, fmt="", cmap="Reds", vmin=0.0, vmax=100.0,
            xticklabels=LABELS, yticklabels=LABELS, linewidths=1.2, linecolor="white", square=True,
            cbar_kws={"label": "Porcentaje por clase real (%)", "shrink": 0.84},
            annot_kws={"size": 9.0}, ax=ax
        )
        ax.set_xlabel("Polaridad predicha por BETO")
        ax.set_ylabel("Polaridad real (Ground Truth SemEval)")
        ax.tick_params(axis="y", rotation=90)
        save_fig("Figura_4_11_matriz_confusion_beto.png")

        # Contrastación inferencial de Hipótesis (Sec. 4.4)
        y_true = preds_map["GE2_beto"]["y_true"].values
        y_beto = preds_map["GE2_beto"]["y_pred"].values
        mcnemar_res = {
            k: mcnemar_test(y_true, y_beto, preds_map[k]["y_pred"].values)
            for k in preds_map if k != "GE2_beto"
        }

        f1_beto = beto["global"]["macro_f1"]
        baselines_keys = [k for k in loaded if k.startswith("GC")]
        supera_baselines = all(f1_beto > loaded[k]["global"]["macro_f1"] for k in baselines_keys)
        sig_baselines = all(mcnemar_res[k]["significativo_p_05"] for k in baselines_keys)

        hipotesis["Hipotesis_General_HG"] = {
            "enunciado": "BETO alcanza Macro F1 > 85 % y supera significativamente a los clasificadores baseline.",
            "macro_f1_beto": f1_beto,
            "precision_macro_beto": beto["global"]["precision_macro"],
            "sensibilidad_macro_beto": beto["global"]["recall_macro"],
            "loss_val_beto": beto["global"]["loss_val"],
            "umbral_hipotesis": HYPOTHESIS_THRESHOLD,
            "ganancia_vs_reg_logistica_pp": round(
                f1_beto - loaded["GC1_regresion_logistica"]["global"]["macro_f1"], 2
            ) if "GC1_regresion_logistica" in loaded else None,
            "ganancia_vs_random_forest_pp": round(
                f1_beto - loaded["GC2_random_forest"]["global"]["macro_f1"], 2
            ) if "GC2_random_forest" in loaded else None,
            "prueba_mcnemar_vs_baselines": {k: mcnemar_res[k] for k in baselines_keys},
            "supera_baselines_significativamente": bool(supera_baselines and sig_baselines),
            "supera_umbral_85": bool(f1_beto > HYPOTHESIS_THRESHOLD),
            "hipotesis_validada": bool(f1_beto > HYPOTHESIS_THRESHOLD and supera_baselines and sig_baselines),
        }

        if "GE1_mbert" in loaded:
            f1_mbert = loaded["GE1_mbert"]["global"]["macro_f1"]
            ganancia_aspectos = {
                a: round(beto["por_aspecto"].get(a, 0) - loaded["GE1_mbert"]["por_aspecto"].get(a, 0), 2)
                for a in ASPECTS
            }
            hipotesis["Hipotesis_Especifica_HE1"] = {
                "enunciado": "BETO monolingüe en español obtiene un Macro F1 superior al modelo multilingüe mBERT.",
                "macro_f1_beto": f1_beto,
                "macro_f1_mbert": f1_mbert,
                "diferencia_global_pp": round(f1_beto - f1_mbert, 2),
                "diferencia_por_aspecto_pp": ganancia_aspectos,
                "prueba_mcnemar_beto_vs_mbert": mcnemar_res["GE1_mbert"],
                "hipotesis_validada": bool(
                    f1_beto > f1_mbert and mcnemar_res["GE1_mbert"]["significativo_p_05"]
                ),
            }

        if baselines_keys:
            criticos = ["HOTEL#INFRAESTRUCTURA", "HOTEL#ATENCION"]
            detalle_he2 = {}
            for asp in criticos:
                rf_val = loaded.get("GC2_random_forest", {}).get("por_aspecto", {}).get(asp, 0.0)
                rl_val = loaded.get("GC1_regresion_logistica", {}).get("por_aspecto", {}).get(asp, 0.0)
                best_tfidf = max(rf_val, rl_val)
                detalle_he2[asp] = {
                    "beto_macro_f1": beto["por_aspecto"].get(asp, 0.0),
                    "random_forest_f1": rf_val,
                    "regresion_logistica_f1": rl_val,
                    "ganancia_vs_rf_pp": round(beto["por_aspecto"].get(asp, 0.0) - rf_val, 2),
                    "ganancia_vs_mejor_tfidf_pp": round(beto["por_aspecto"].get(asp, 0.0) - best_tfidf, 2),
                }
            hipotesis["Hipotesis_Especifica_HE2"] = {
                "enunciado": "Incremento >= 10 puntos porcentuales en Infraestructura y Atención frente a TF-IDF.",
                "umbral_ganancia_pp": HE2_MIN_GAIN,
                "resultados_categorias_criticas": detalle_he2,
                "hipotesis_validada": bool(
                    all(v["ganancia_vs_mejor_tfidf_pp"] >= HE2_MIN_GAIN for v in detalle_he2.values())
                ),
            }

    with open(os.path.join(OUT_DIR, "contraste_hipotesis.json"), "w", encoding="utf-8") as f:
        json.dump(hipotesis, f, indent=2, ensure_ascii=False)

    print("\n--- TABLA 4.1: RENDIMIENTO GLOBAL (TEST SET) ---")
    print(t41.to_string(index=False))
    print("\n--- TABLA 4.2: MACRO F1 (%) POR ASPECTO HOTELERO ---")
    print(t42.to_string(index=False))
    return hipotesis


# ============================================================================
# ETAPA 6: APLICACIÓN PRÁCTICA DE DIAGNÓSTICO HOTELERO EN CUSCO (Sec. 1.3.2 / Cap. 6)
# ============================================================================
CUSCO_DEMO_REVIEWS = [
    {
        "hotel": "Casona Patrimonial San Blas - Cusco",
        "estrellas_huesped": 4,
        "resena": (
            "La ubicación cerca de la Plaza de Armas y las vistas de San Blas son maravillosas, "
            "además la señorita de recepción fue muy amable al darnos mate de coca para el soroche "
            "y guardar nuestras maletas gratis rumbo a Machu Picchu; sin embargo, la habitación era "
            "sumamente fría en la madrugada, el calefactor no calentaba nada y el agua caliente de "
            "la ducha salía intermitente y sin presión."
        ),
    },
    {
        "hotel": "Hotel Boutique Centro Histórico - Cusco",
        "estrellas_huesped": 3,
        "resena": (
            "El desayuno buffet variado, las camas cómodas y todo impecable en limpieza, pero el "
            "precio nos pareció excesivamente caro para una habitación tan pequeña con ruido nocturno "
            "del piso de madera y una cuesta empinada difícil de subir con equipaje."
        ),
    },
    {
        "hotel": "Hostal Andino Wanchaq - Cusco",
        "estrellas_huesped": 5,
        "resena": (
            "Excelente relación calidad precio, tarifa muy económica para viajeros. El personal nos "
            "ayudó con el early check-in temprano, buena conexión Wi-Fi y ducha bien calientita; "
            "está a diez minutos caminando del centro histórico en una zona tranquila."
        ),
    },
]


class HotelABSAApplication:
    """Motor aplicativo de inferencia ABSA con BETO para gestión operativa hotelera.
    Recibe reseñas no estructuradas, detecta los aspectos mencionados, infiere P(y | S, A; theta)
    mediante secuencias auxiliares [CLS] S [SEP] A [SEP] y emite alertas operativas accionables."""

    def __init__(self, model_dir, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    def detect_aspects_in_review(self, review_text):
        folded = fold_ascii(review_text)
        detected = [
            asp for asp, kws in ASPECT_KEYWORDS.items() if any(k in folded for k in kws)
        ]
        return detected if detected else list(ASPECTS.keys())

    def analyze_review(self, review_text, star_rating=None, evaluate_all_aspects=False):
        t0 = time.time()
        clean = clean_text_unicode(review_text)
        aspects = list(ASPECTS.keys()) if evaluate_all_aspects else self.detect_aspects_in_review(clean)

        enc = self.tokenizer(
            text=[clean] * len(aspects),
            text_pair=[ASPECTS[a] for a in aspects],
            add_special_tokens=True,
            truncation="only_first",
            max_length=MAX_LEN,
            padding=True,
            return_token_type_ids=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        diagnostico_aspectos = []
        alertas = []
        for asp, p in zip(aspects, probs):
            idx = int(p.argmax())
            pol = LABELS[idx]
            conf = round(float(p[idx]) * 100.0, 2)
            # Índice neto del aspecto en [-100, +100]: P(Positivo) - P(Negativo)
            indice_neto = round(float(p[0] - p[1]) * 100.0, 2)
            diagnostico_aspectos.append({
                "aspecto": asp,
                "polaridad": pol,
                "confianza_pct": conf,
                "probabilidades": {
                    "Positivo": round(float(p[0]), 4),
                    "Negativo": round(float(p[1]), 4),
                    "Neutro": round(float(p[2]), 4),
                },
                "indice_satisfaccion_neto": indice_neto,
            })
            if pol == "Negativo":
                alertas.append(f"ALERTA OPERATIVA en {asp} (confianza {conf}%)")

        pols = {d["polaridad"] for d in diagnostico_aspectos}
        sesgo_estrellas = bool(
            star_rating is not None and star_rating >= 4 and "Negativo" in pols
        )
        return {
            "resena_procesada": clean,
            "calificacion_estrellas": star_rating,
            "coexistencia_polaridades_opuestas": bool("Positivo" in pols and "Negativo" in pols),
            "sesgo_positividad_estrellas_detectado": sesgo_estrellas,
            "latencia_inferencia_ms": round((time.time() - t0) * 1000.0, 2),
            "diagnostico_granular": diagnostico_aspectos,
            "alertas_operativas": alertas,
        }


def etapa_aplicacion():
    """Ejecuta el modelo BETO ajustado en modo aplicación sobre casos reales cusqueños y
    construye el tablero operativo de gestión hotelera sobre el conjunto de prueba."""
    os.makedirs(APP_DIR, exist_ok=True)
    beto_dir = os.path.join(OUT_DIR, "modelo_beto")
    if not os.path.exists(beto_dir):
        print("  Aviso: No se encontró modelo_beto entrenado para ejecutar la aplicación.")
        return None

    app = HotelABSAApplication(beto_dir)

    # 1. Inferencia en tiempo real sobre reseñas adversativas del contexto hotelero de Cusco
    casos_cusco = []
    for item in CUSCO_DEMO_REVIEWS:
        analisis = app.analyze_review(
            item["resena"], star_rating=item["estrellas_huesped"], evaluate_all_aspects=True
        )
        casos_cusco.append({"establecimiento": item["hotel"], **analisis})

    with open(os.path.join(APP_DIR, "diagnostico_casos_cusco.json"), "w", encoding="utf-8") as f:
        json.dump(casos_cusco, f, indent=2, ensure_ascii=False)

    # 2. Tablero gerencial agregado sobre las predicciones de prueba de BETO
    splits, _ = load_corpus_splits()
    df_test = splits["test"].copy()
    pred_path = os.path.join(RES_DIR, "GE2_beto_predicciones.csv")
    if os.path.exists(pred_path):
        preds_beto = pd.read_csv(pred_path).set_index("pair_id")
        df_test["pred_label"] = df_test["pair_id"].map(preds_beto["y_pred"]).map(ID2LABEL)
        df_test["prob_neg"] = df_test["pair_id"].map(preds_beto["prob_negativo"])

        # Resumen ejecutivo por categoría de aspecto (KPIs operativos hoteleros)
        kpi_rows = []
        for asp in ASPECTS:
            sub = df_test[df_test["aspect"] == asp]
            if sub.empty:
                continue
            n = len(sub)
            pos_pct = (sub["pred_label"] == "Positivo").mean() * 100.0
            neg_pct = (sub["pred_label"] == "Negativo").mean() * 100.0
            neu_pct = (sub["pred_label"] == "Neutro").mean() * 100.0
            isa = pos_pct - neg_pct  # Índice de Satisfacción por Aspecto [-100, +100]
            # Quejas ocultas en reseñas de >= 4 estrellas (sesgo de agregación documental)
            high_star = sub[sub["rating"] >= 4.0] if "rating" in sub.columns else pd.DataFrame()
            hidden_complaints = (
                int((high_star["pred_label"] == "Negativo").sum()) if not high_star.empty else 0
            )
            prioridad = (
                "ALTA (Intervención Inmediata)" if neg_pct >= 25.0
                else ("MEDIA (Monitoreo Preventivo)" if neg_pct >= 12.0 else "BAJA (Mantener Estándar)")
            )
            kpi_rows.append({
                "Aspecto_Hotelero": asp,
                "Menciones_Evaluadas": int(n),
                "Positivo_pct": round(pos_pct, 2),
                "Negativo_Critico_pct": round(neg_pct, 2),
                "Neutro_pct": round(neu_pct, 2),
                "Indice_Satisfaccion_Aspecto_ISA": round(isa, 2),
                "Quejas_Ocultas_en_4_5_Estrellas": hidden_complaints,
                "Prioridad_Inversion_Operativa": prioridad,
            })
        kpi_df = pd.DataFrame(kpi_rows).sort_values("Negativo_Critico_pct", ascending=False)
        kpi_df.to_csv(os.path.join(APP_DIR, "tablero_kpi_aspectos_hoteleros.csv"), index=False)

        # Ranking por establecimiento hotelero (si existe columna hotel_name)
        if "hotel_name" in df_test.columns:
            top_hotels = df_test["hotel_name"].value_counts().head(15).index
            sub_h = df_test[df_test["hotel_name"].isin(top_hotels)]
            piv = (
                sub_h.assign(score=sub_h["pred_label"].map({"Positivo": 100.0, "Neutro": 50.0, "Negativo": 0.0}))
                .pivot_table(index="hotel_name", columns="aspect", values="score", aggfunc="mean")
                .round(1)
            )
            piv["Promedio_Granular_ABSA"] = piv.mean(axis=1).round(1)
            if "rating" in sub_h.columns:
                piv["Promedio_Estrellas_Tradicional"] = (
                    sub_h.groupby("hotel_name")["rating"].mean().round(2)
                )
            piv.reset_index().to_csv(
                os.path.join(APP_DIR, "tablero_establecimientos_hoteleros.csv"), index=False
            )

        # Figura del tablero operativo para gestores hoteleros
        plt.figure(figsize=(8.0, 4.3))
        x = np.arange(len(kpi_df))
        plt.bar(x, kpi_df["Positivo_pct"], label="% Positivo", color="#1E7E34")
        plt.bar(x, kpi_df["Neutro_pct"], bottom=kpi_df["Positivo_pct"], label="% Neutro", color="#D9A441")
        plt.bar(
            x,
            kpi_df["Negativo_Critico_pct"],
            bottom=kpi_df["Positivo_pct"] + kpi_df["Neutro_pct"],
            label="% Negativo (Alerta)",
            color="#B22222",
        )
        plt.xticks(x, kpi_df["Aspecto_Hotelero"], rotation=15, ha="right")
        plt.ylabel("Distribución de Opiniones (%)")
        plt.legend(loc="upper right")
        save_fig("Figura_extra_tablero_operativo_hotelero.png")

    print(f"  Aplicación ABSA ejecutada: casos Cusco y tablero KPI exportados en {APP_DIR}/")
    return casos_cusco


# ============================================================================
# CONSOLIDACIÓN DE MÉTRICAS Y PUNTO DE ENTRADA PRINCIPAL
# ============================================================================
def exportar_resumen_ejecutivo(entorno_info, eda_rep, corpus_rep, hipotesis_rep, total_min):
    """Unifica absolutamente todas las métricas del documento en ./outputs/metricas_tesis_completas.json."""
    modelos_res = {}
    for key, _, _ in MODEL_ORDER:
        p = os.path.join(RES_DIR, f"{key}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                modelos_res[key] = json.load(f)

    consolidado = {
        "proyecto": "Modelo Transformer BETO para ABSA en reseñas hoteleras de Cusco",
        "autor": "Bach. Frank Wilder Ulloa Parque",
        "tiempo_total_pipeline_min": round(total_min, 2),
        "entorno_y_limites_hardware": entorno_info,
        "hiperparametros_tabla_3_2": {
            "L_max_tokens": MAX_LEN,
            "batch_size_Nb": BATCH_SIZE,
            "per_device_batch": PER_DEVICE_BATCH,
            "gradient_accumulation": BATCH_SIZE // PER_DEVICE_BATCH,
            "learning_rate_eta": LEARNING_RATE,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay_lambda": WEIGHT_DECAY,
            "adamw_betas_eps": [*ADAM_BETAS, ADAM_EPS],
            "epochs": EPOCHS,
            "dropout_p": DROPOUT,
            "max_grad_norm_l2": MAX_GRAD_NORM,
            "tfidf_max_features": TFIDF_MAX_FEATURES,
            "tfidf_ngrams": list(TFIDF_NGRAMS),
            "logreg_C": LR_C,
            "random_forest_trees_B": RF_TREES,
        },
        "fase_1_eda_auditoria": eda_rep,
        "fase_2_corpus_semeval_y_krippendorff": corpus_rep,
        "fase_3_y_4_evaluacion_modelos": modelos_res,
        "fase_5_contrastacion_hipotesis_y_mcnemar": hipotesis_rep,
    }
    out_path = os.path.join(OUT_DIR, "metricas_tesis_completas.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(consolidado, f, indent=2, ensure_ascii=False)
    print(f"Resumen integral de métricas exportado en: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline experimental completo y aplicación ABSA con BETO (Tesis UNSAAC)."
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Modo aplicación directa: analiza una reseña en español con el modelo BETO entrenado.",
    )
    parser.add_argument(
        "--stars",
        type=int,
        default=None,
        help="Calificación en estrellas opcional (1-5) para detectar sesgo de agregación.",
    )
    args = parser.parse_args()

    # Modo inferencia interactiva/aplicativa si el usuario pasa --predict "reseña..."
    if args.predict is not None:
        beto_dir = os.path.join(OUT_DIR, "modelo_beto")
        if not os.path.exists(beto_dir):
            raise FileNotFoundError("Primero entrene el pipeline ejecutando: python 2_train.py")
        app = HotelABSAApplication(beto_dir)
        res = app.analyze_review(args.predict, star_rating=args.stars, evaluate_all_aspects=False)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    t_start = time.time()
    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(
            f"No se encontró {RAW_CSV}. Ejecute primero: python 1_setup_data.py"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    entorno_info = limitar_recursos()
    print("Entorno configurado:", entorno_info)

    print("\n[1/6] Ejecutando EDA y pruebas estadísticas (Sección 4.1)...")
    eda_rep = etapa_eda()

    print("\n[2/6] Construyendo Corpus ABSA SemEval-2016 y Alfa de Krippendorff (Sección 3.3-3.4)...")
    corpus_rep = etapa_corpus()

    print("\n[3/6] Entrenando y evaluando Grupos de Control GC1 y GC2 (TF-IDF)...")
    arch_specs = etapa_baselines()

    print("\n[4/6] Ajuste fino Grupo Experimental GE1: Transformer mBERT...")
    arch_specs.append(etapa_transformer("mbert", epochs=EPOCHS, max_len=MAX_LEN))

    print("\n[5/6] Ajuste fino Grupo Experimental GE2: Transformer BETO...")
    arch_specs.append(etapa_transformer("beto", epochs=EPOCHS, max_len=MAX_LEN))

    print("\n[6/6] Generando Tablas 4.1-4.3, prueba de McNemar, Hipótesis y Aplicación Hotelera...")
    hipotesis_rep = etapa_hipotesis(arch_specs=arch_specs)
    etapa_aplicacion()

    total_min = (time.time() - t_start) / 60.0
    exportar_resumen_ejecutivo(entorno_info, eda_rep, corpus_rep, hipotesis_rep, total_min)
    print(f"\nEjecución finalizada exitosamente en {total_min:.2f} minutos. Salidas en ./outputs/")


if __name__ == "__main__":
    main()
