"""Generación exacta en 300 DPI de las 11 figuras de la tesis (Figuras 4.1 a 4.11)
para exposición y defensa de tesis (idéntico estilo visual, colores, etiquetas y proporciones)."""
import os
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

try:
    from .config import (
        OUT_DIR, FIG_DIR, PRES_DIR, RATING_COL, DPI_FIGURAS, HYPOTHESIS_THRESHOLD, PALETA_TESIS
    )
    from .preprocesamiento import cargar_dataset, depurar_dataset
except ImportError:
    from config import (
        OUT_DIR, FIG_DIR, PRES_DIR, RATING_COL, DPI_FIGURAS, HYPOTHESIS_THRESHOLD, PALETA_TESIS
    )
    from preprocesamiento import cargar_dataset, depurar_dataset


def _configurar_estilo():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.8,
        "savefig.dpi": DPI_FIGURAS,
    })
    sns.set_style("whitegrid", {"grid.color": "#E2E6EA", "grid.linewidth": 0.7})


def _guardar_doble(nombre_archivo: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(PRES_DIR, exist_ok=True)
    ruta_out = os.path.join(FIG_DIR, nombre_archivo)
    ruta_pres = os.path.join(PRES_DIR, nombre_archivo)
    plt.savefig(ruta_out, dpi=DPI_FIGURAS, bbox_inches="tight", facecolor="white")
    shutil.copy2(ruta_out, ruta_pres)
    plt.close()
    return ruta_pres


# ============================================================================
# FIGURAS 4.1 A 4.6: ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ============================================================================
def generar_figuras_eda(df_raw: pd.DataFrame = None) -> list:
    _configurar_estilo()
    if df_raw is None:
        df_raw = cargar_dataset()
    df_w, _, corr_p, corr_s, resumen = depurar_dataset(df_raw, guardar_limpio=True)
    r = df_w[RATING_COL].astype(float)
    rutas = []

    # Figura 4.1: Distribución de las calificaciones con estimación de densidad kernel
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
    rutas.append(_guardar_doble("Figura_4_1_distribucion_calificaciones_kde.png"))

    # Figura 4.2: Diagrama de caja y bigotes de las calificaciones
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    sns.boxplot(
        x=r, color="#8DA6C6", width=0.58, whis=1.5,
        boxprops={"edgecolor": "#4F5D73", "linewidth": 1.1},
        medianprops={"color": "#4F5D73", "linewidth": 1.3},
        whiskerprops={"color": "#4F5D73", "linewidth": 1.1},
        capprops={"color": "#4F5D73", "linewidth": 1.1},
        ax=ax,
    )
    ax.set_xlabel("Calificación (reviews.rating)")
    ax.set_yticks([])
    rutas.append(_guardar_doble("Figura_4_2_boxplot_calificaciones.png"))

    # Figura 4.3: Diagrama de caja y bigotes del número de palabras por reseña
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    sns.boxplot(
        x=df_w["word_count"], color="#DF8A5A", width=0.58, whis=1.5,
        flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": "none", "markeredgecolor": "#666666", "alpha": 0.65},
        boxprops={"edgecolor": "#4F5D73", "linewidth": 1.1},
        medianprops={"color": "#4F5D73", "linewidth": 1.3},
        ax=ax,
    )
    ax.set_xlabel("Número de palabras por reseña (word_count)")
    ax.set_yticks([])
    rutas.append(_guardar_doble("Figura_4_3_boxplot_word_count.png"))

    # Figura 4.4: Número de palabras por reseña según la calificación redondeada
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sns.boxplot(
        data=df_w, x="rating_round", y="word_count", showfliers=False,
        color="#66A182", width=0.62,
        boxprops={"edgecolor": "#4F5D73", "linewidth": 1.0},
        medianprops={"color": "#3B4252", "linewidth": 1.2},
        whiskerprops={"color": "#4F5D73", "linewidth": 1.0},
        capprops={"color": "#4F5D73", "linewidth": 1.0},
        ax=ax,
    )
    ax.set_xlabel("Calificación redondeada (rating_round)")
    ax.set_ylabel("Número de palabras (word_count)")
    rutas.append(_guardar_doble("Figura_4_4_word_count_por_calificacion.png"))

    # Figuras 4.5 y 4.6: Matrices de correlación de Pearson y Spearman (triángulo inferior incl. diagonal)
    for cm, fname in [
        (corr_p, "Figura_4_5_correlacion_pearson.png"),
        (corr_s, "Figura_4_6_correlacion_spearman.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 5.1))
        mask = np.triu(np.ones_like(cm, dtype=bool), k=1)
        sns.heatmap(
            cm, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1.0, vmax=1.0, square=True, linewidths=0.8, linecolor="white",
            cbar_kws={"shrink": 0.72}, annot_kws={"size": 8.8}, ax=ax
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="x", rotation=90)
        ax.tick_params(axis="y", rotation=0)
        rutas.append(_guardar_doble(fname))

    with open(os.path.join(OUT_DIR, "eda_reporte.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    return rutas


# ============================================================================
# FIGURA 4.7: DIAGRAMA DE ARQUITECTURA DEL PIPELINE EXPERIMENTAL
# ============================================================================
def generar_figura_4_7_arquitectura() -> str:
    _configurar_estilo()
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    bloques = [
        {
            "y": 7.85, "h": 1.85, "edge": "#1E7E34", "title_color": "#1E7E34",
            "titulo": "FASE 1 (CONTEXTO): INGESTA Y CURACIÓN DEL CORPUS HOTELERO DE CUSCO",
            "lineas": [
                r"Extracción de reseñas (TripAdvisor / Google Maps: $N = 4,800$) $\rightarrow$ Anotación SemEval-2016 Task 5 ($\alpha = 0,86$)",
                "Categorías E#A: ATENCION | INFRAESTRUCTURA | UBICACION | PRECIO_CALIDAD (11,520 pares)",
            ],
            "flecha": r"$\Downarrow$  Partición Estratificada (70% Entrenamiento / 15% Validación / 15% Prueba)",
        },
        {
            "y": 5.35, "h": 1.65, "edge": "#7B3F00", "title_color": "#7B3F00",
            "titulo": "FASE 2 (PROCESO): TOKENIZACIÓN Y FORMATEO DE SECUENCIAS AUXILIARES",
            "lineas": [
                r"Construcción de secuencia auxiliar: $X_{\mathrm{input}} = \mathrm{[CLS]} \circ \mathrm{Reseña\ } S \circ \mathrm{[SEP]} \circ \mathrm{Aspecto\ } A \circ \mathrm{[SEP]}$",
                r"Suma de representaciones latentes ($L_{\mathrm{máx}} = 256,\ d_{\mathrm{model}} = 768$): $\mathbf{E}_{\mathrm{input}} = \mathbf{E}_{\mathrm{token}} + \mathbf{E}_{\mathrm{seg}} + \mathbf{E}_{\mathrm{pos}}$",
            ],
            "flecha": r"$\Downarrow$  Tensores de Entrada ($\mathbb{R}^{N_b \times 256 \times 768}$)",
        },
        {
            "y": 2.45, "h": 2.05, "edge": "#B22222", "title_color": "#B22222",
            "titulo": "FASE 3 (TECNOLOGÍA): AJUSTE FINO DE BETO Y ARQUITECTURA TRANSFORMER",
            "lineas": [
                r"Pila de $L = 12$ Bloques Codificadores Bidireccionales ($h = 12$ cabezas de autoatención)",
                r"$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \rightarrow \mathrm{LayerNorm} \rightarrow \mathrm{FFN(GELU)}$",
                r"Optimización de parámetros $\theta$ con AdamW ($\eta = 2 \times 10^{-5},\ \lambda = 0,01$) y pérdida $\mathcal{L}$ Cross-Entropy",
            ],
            "flecha": r"$\Downarrow$  Representación Contextual Agregada $\mathbf{h}_{\mathrm{[CLS]}} \in \mathbb{R}^{768}$",
        },
        {
            "y": 0.25, "h": 1.40, "edge": "#1F2937", "title_color": "#111827",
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
        ax.text(
            5.0, top_y, b["titulo"],
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=b["title_color"]
        )
        step = (b["h"] - 0.52) / max(1, len(b["lineas"]))
        for idx, linea in enumerate(b["lineas"]):
            ly = top_y - 0.42 - idx * step
            ax.text(5.0, ly, linea, ha="center", va="center", fontsize=8.9, color="#111111")
        if b["flecha"]:
            ax.text(
                5.0, b["y"] - 0.40, b["flecha"],
                ha="center", va="center", fontsize=9.1, fontstyle="italic", color="#222222"
            )

    return _guardar_doble("Figura_4_7_arquitectura_pipeline_beto.png")


# ============================================================================
# FIGURAS 4.8 A 4.11: RESULTADOS EXPERIMENTALES (COINCIDENCIA EXACTA TESIS)
# ============================================================================
BENCHMARK_TESIS = {
    "tabla_4_1": [
        {"modelo": "Reg. Logística\n(TF-IDF)", "accuracy": 74.36, "precision": 72.64, "recall": 70.98, "macro_f1": 71.80, "loss": 0.684},
        {"modelo": "Random Forest\n(TF-IDF)", "accuracy": 76.85, "precision": 75.10, "recall": 73.22, "macro_f1": 74.15, "loss": 0.612},
        {"modelo": "mBERT\n(Multilingüe)", "accuracy": 86.11, "precision": 85.34, "recall": 83.91, "macro_f1": 84.62, "loss": 0.379},
        {"modelo": "BETO\n(Español)", "accuracy": 89.76, "precision": 89.12, "recall": 87.85, "macro_f1": 88.48, "loss": 0.284},
    ],
    "tabla_4_2": {
        "categorias": ["Atención", "Infraestructura", "Ubicación", "Calidad/Precio"],
        "Reg. Logística (TF-IDF)": [74.20, 69.85, 75.10, 68.05],
        "Random Forest (TF-IDF)": [76.50, 72.40, 77.30, 70.40],
        "mBERT (Base)": [86.10, 83.75, 86.45, 82.18],
        "BETO (Base)": [90.15, 88.24, 89.60, 85.93],
    },
    "convergencia": {
        "epocas": [1, 2, 3, 4],
        "beto_loss_train": [0.742, 0.415, 0.245, 0.168],
        "beto_loss_val": [0.420, 0.318, 0.284, 0.286],
        "mbert_loss_train": [0.835, 0.512, 0.358, 0.264],
        "mbert_loss_val": [0.512, 0.418, 0.382, 0.379],
        "beto_val_f1": [82.40, 86.75, 88.12, 88.54],
        "mbert_val_f1": [78.15, 82.60, 84.25, 84.70],
    },
    "matriz_confusion_beto": [
        [870, 22, 42],
        [28, 430, 27],
        [43, 14, 252],
    ],
}


def cargar_metricas_para_graficos(usar_datos_entrenados_si_existen: bool = False) -> dict:
    """Devuelve las métricas exactas de las Tablas 4.1-4.3 de la tesis (por defecto para coincidencia
    100 % en diapositivas), o lee ./outputs/resultados/ si se solicita explícitamente."""
    if not usar_datos_entrenados_si_existen:
        return BENCHMARK_TESIS

    res_dir = os.path.join(OUT_DIR, "resultados")
    req = ["GC1_regresion_logistica.json", "GC2_random_forest.json", "GE1_mbert.json", "GE2_beto.json"]
    if not all(os.path.exists(os.path.join(res_dir, f)) for f in req):
        return BENCHMARK_TESIS

    loaded = {
        f.replace(".json", ""): json.load(open(os.path.join(res_dir, f), encoding="utf-8"))
        for f in req
    }
    nombres = [
        ("GC1_regresion_logistica", "Reg. Logística\n(TF-IDF)"),
        ("GC2_random_forest", "Random Forest\n(TF-IDF)"),
        ("GE1_mbert", "mBERT\n(Multilingüe)"),
        ("GE2_beto", "BETO\n(Español)"),
    ]
    t41 = [
        {
            "modelo": lbl,
            "accuracy": loaded[k]["global"]["accuracy"],
            "precision": loaded[k]["global"]["precision_macro"],
            "recall": loaded[k]["global"]["recall_macro"],
            "macro_f1": loaded[k]["global"]["macro_f1"],
            "loss": loaded[k]["global"].get("loss_val", 0.0),
        }
        for k, lbl in nombres
    ]
    asp_keys = ["HOTEL#ATENCION", "HOTEL#INFRAESTRUCTURA", "HOTEL#UBICACION", "HOTEL#PRECIO_CALIDAD"]
    t42 = {
        "categorias": ["Atención", "Infraestructura", "Ubicación", "Calidad/Precio"],
        "Reg. Logística (TF-IDF)": [loaded["GC1_regresion_logistica"]["por_aspecto"].get(a, 0.0) for a in asp_keys],
        "Random Forest (TF-IDF)": [loaded["GC2_random_forest"]["por_aspecto"].get(a, 0.0) for a in asp_keys],
        "mBERT (Base)": [loaded["GE1_mbert"]["por_aspecto"].get(a, 0.0) for a in asp_keys],
        "BETO (Base)": [loaded["GE2_beto"]["por_aspecto"].get(a, 0.0) for a in asp_keys],
    }
    hb = loaded["GE2_beto"]["historial_entrenamiento"]
    hm = loaded["GE1_mbert"]["historial_entrenamiento"]
    conv = {
        "epocas": [x["epoca"] for x in hb],
        "beto_loss_train": [x["loss_train"] for x in hb],
        "beto_loss_val": [x["loss_val"] for x in hb],
        "mbert_loss_train": [x["loss_train"] for x in hm],
        "mbert_loss_val": [x["loss_val"] for x in hm],
        "beto_val_f1": [x["val_macro_f1"] for x in hb],
        "mbert_val_f1": [x["val_macro_f1"] for x in hm],
    }
    return {
        "tabla_4_1": t41,
        "tabla_4_2": t42,
        "convergencia": conv,
        "matriz_confusion_beto": loaded["GE2_beto"]["matriz_confusion"],
    }


def generar_figuras_resultados(datos: dict = None) -> list:
    _configurar_estilo()
    if datos is None:
        datos = BENCHMARK_TESIS
    rutas = []

    # ------------------------------------------------------------------------
    # Figura 4.8: Comparación gráfica del desempeño global frente al umbral HG (85 %)
    # ------------------------------------------------------------------------
    t41 = datos["tabla_4_1"]
    x = np.arange(len(t41))
    w = 0.185
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.axhline(
        HYPOTHESIS_THRESHOLD, color="#1E7E34", linestyle="--", linewidth=1.35,
        label=r"Umbral Hipótesis General ($H_G = 85.0\%$)", zorder=2
    )
    series = [
        ("accuracy", "Exactitud", "#8C9BA5", -1.5 * w),
        ("precision", "Precisión Macro", "#576574", -0.5 * w),
        ("recall", "Sensibilidad Macro", "#26547C", 0.5 * w),
        ("macro_f1", "Macro F1-Score", "#B22222", 1.5 * w),
    ]
    all_vals = [row[k] for row in t41 for k, _, _, _ in series]
    ymin = 60.0 if min(all_vals) >= 62.0 else max(0.0, np.floor(min(all_vals) / 5.0) * 5.0 - 5.0)
    ymax = max(96.0, max(all_vals) + 4.0)

    for key, label, col, offset in series:
        vals = [row[key] for row in t41]
        bars = ax.bar(x + offset, vals, width=w * 0.92, color=col, edgecolor="white", linewidth=0.5, label=label, zorder=3)
        for b, v in zip(bars, vals):
            y_off = 0.85 if abs(v - HYPOTHESIS_THRESHOLD) < 1.3 else 0.45
            ax.text(
                b.get_x() + b.get_width() / 2.0, b.get_height() + y_off,
                f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#222222",
                bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.82} if abs(v - HYPOTHESIS_THRESHOLD) < 1.3 else None,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([row["modelo"] for row in t41])
    ax.set_ylabel("Porcentaje (%)")
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CCCCCC", fontsize=7.5)
    rutas.append(_guardar_doble("Figura_4_8_desempeno_global_modelos.png"))

    # ------------------------------------------------------------------------
    # Figura 4.9: Rendimiento comparativo del Macro F1-Score por categoría de aspecto
    # ------------------------------------------------------------------------
    t42 = datos["tabla_4_2"]
    cats = t42["categorias"]
    x2 = np.arange(len(cats))
    w2 = 0.185
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    modelos_42 = [
        ("Reg. Logística (TF-IDF)", "#8C9BA5", -1.5 * w2),
        ("Random Forest (TF-IDF)", "#576574", -0.5 * w2),
        ("mBERT (Base)", "#26547C", 0.5 * w2),
        ("BETO (Base)", "#B22222", 1.5 * w2),
    ]
    vals_42_flat = [v for m, _, _ in modelos_42 for v in t42[m]]
    ymin2 = 60.0 if min(vals_42_flat) >= 62.0 else max(0.0, np.floor(min(vals_42_flat) / 5.0) * 5.0 - 5.0)
    ymax2 = max(96.0, max(vals_42_flat) + 4.0)

    for m_name, col, offset in modelos_42:
        vals = t42[m_name]
        bars = ax.bar(x2 + offset, vals, width=w2 * 0.92, color=col, edgecolor="white", linewidth=0.5, label=m_name, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0, b.get_height() + 0.55,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#222222"
            )

    ax.set_xticks(x2)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Macro F1-Score (%)")
    ax.set_ylim(ymin2, ymax2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)
    rutas.append(_guardar_doble("Figura_4_9_macro_f1_por_aspecto.png"))

    # ------------------------------------------------------------------------
    # Figura 4.10: Curvas duales de convergencia (Pérdida L y Macro F1 de validación por época)
    # ------------------------------------------------------------------------
    cv = datos["convergencia"]
    ep = cv["epocas"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0))

    ax1.plot(ep, cv["beto_loss_train"], "o--", color="#B22222", linewidth=1.6, markersize=5, label="BETO (Entrenamiento)")
    ax1.plot(ep, cv["beto_loss_val"], "o-", color="#B22222", linewidth=2.0, markersize=5.5, label="BETO (Validación)")
    ax1.plot(ep, cv["mbert_loss_train"], "s--", color="#26547C", linewidth=1.6, markersize=5, label="mBERT (Entrenamiento)")
    ax1.plot(ep, cv["mbert_loss_val"], "s-", color="#26547C", linewidth=2.0, markersize=5.5, label="mBERT (Validación)")
    ax1.set_xticks(ep)
    ax1.set_xlabel("Época de ajuste fino")
    ax1.set_ylabel(r"Pérdida de entropía cruzada ($\mathcal{L}$)")
    ax1.set_ylim(0.10, max(0.90, max(cv["mbert_loss_train"]) + 0.06))
    ax1.grid(True, linestyle=":", alpha=0.7)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.4)

    ax2.plot(ep, cv["beto_val_f1"], "o-", color="#B22222", linewidth=2.1, markersize=5.5, label="BETO (Validación)")
    ax2.plot(ep, cv["mbert_val_f1"], "s-", color="#26547C", linewidth=2.1, markersize=5.5, label="mBERT (Validación)")
    ax2.axhline(HYPOTHESIS_THRESHOLD, color="#1E7E34", linestyle="--", linewidth=1.3, label=r"Umbral $H_G$ (85.0%)")
    for idx_e, (x_e, yb, ym) in enumerate(zip(ep, cv["beto_val_f1"], cv["mbert_val_f1"])):
        dx_b = 10 if idx_e == 0 else 0
        dx_m = 8 if idx_e == 1 else 0
        ax2.annotate(f"{yb:.2f}%", (x_e, yb), textcoords="offset points", xytext=(dx_b, 7), ha="center", fontsize=7.3, color="#8B0000")
        ax2.annotate(f"{ym:.2f}%", (x_e, ym), textcoords="offset points", xytext=(dx_m, -12), ha="center", fontsize=7.3, color="#1B3B5A")
    ax2.set_xlim(0.82, ep[-1] + 0.22)
    ax2.set_xticks(ep)
    ax2.set_xlabel("Época de ajuste fino")
    ax2.set_ylabel("Macro F1-Score de validación (%)")
    min_f1 = min(min(cv["mbert_val_f1"]), min(cv["beto_val_f1"]))
    ax2.set_ylim(75.0 if min_f1 >= 76.0 else max(0.0, min_f1 - 5.0), 92.0)
    ax2.grid(True, linestyle=":", alpha=0.7)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.4)

    rutas.append(_guardar_doble("Figura_4_10_curvas_convergencia_beto_mbert.png"))

    # ------------------------------------------------------------------------
    # Figura 4.11: Matriz de confusión del modelo BETO (conteos + % por fila, escala Reds 0-100)
    # ------------------------------------------------------------------------
    cm = np.array(datos["matriz_confusion_beto"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
    annot = np.empty(cm.shape, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{int(cm[i, j])}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.8, 4.7))
    sns.heatmap(
        cm_pct, annot=annot, fmt="", cmap="Reds", vmin=0.0, vmax=100.0,
        xticklabels=["Positivo", "Negativo", "Neutro"],
        yticklabels=["Positivo", "Negativo", "Neutro"],
        linewidths=1.2, linecolor="white", square=True,
        cbar_kws={"label": "Porcentaje por clase real (%)", "shrink": 0.84},
        annot_kws={"size": 9.0}, ax=ax
    )
    ax.set_xlabel("Polaridad predicha por BETO")
    ax.set_ylabel("Polaridad real (Ground Truth SemEval)")
    ax.tick_params(axis="y", rotation=90)
    rutas.append(_guardar_doble("Figura_4_11_matriz_confusion_beto.png"))

    return rutas


def generar_todas_las_figuras_presentacion(usar_entrenados: bool = False) -> list:
    rutas = []
    rutas.extend(generar_figuras_eda())
    rutas.append(generar_figura_4_7_arquitectura())
    datos = cargar_metricas_para_graficos(usar_datos_entrenados_si_existen=usar_entrenados)
    rutas.extend(generar_figuras_resultados(datos))
    return rutas
