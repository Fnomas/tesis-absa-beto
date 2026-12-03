# Desarrollo de un Modelo Basado en BETO para el Análisis de Sentimientos por Aspectos (ABSA) en Reseñas Hoteleras en Español de Cusco

**Autor:** Bach. Frank Wilder Ulloa Parque — UNSAAC (Seminario de Investigación II)

## Descripción del Modelo y Aplicación
Este proyecto implementa de extremo a extremo el protocolo experimental y el motor aplicativo de diagnóstico hotelero descrito en la tesis:
1. **Auditoría y Análisis Exploratorio de Datos (EDA - Cap. 4.1):** evaluación de valores faltantes, variables derivadas, prueba de normalidad de D'Agostino-Pearson, detección de atípicos con rango intercuartílico (IQR de Tukey), prueba no paramétrica de Kruskal-Wallis, correlaciones de Pearson ($r$) y Spearman ($\rho$), control de multicolinealidad y generación de las Figuras 4.1 a 4.6.
2. **Curación SemEval-2016 Task 5 y Fiabilidad (Cap. 3.3–3.4):** estructuración de pares reseña-aspecto $(S_i, A_j, y_{ij})$ en las 4 categorías operativas (`HOTEL#ATENCION`, `HOTEL#INFRAESTRUCTURA`, `HOTEL#UBICACION`, `HOTEL#PRECIO_CALIDAD`), cálculo del acuerdo inter-anotador **Alfa de Krippendorff ($\alpha = 1 - D_o/D_e$)** y partición estratificada $70\%/15\%/15\%$ sin fuga entre reseñas (Tabla 3.1).
3. **Modelado y Ajuste Fino (Cap. 2.2 y 3.5):** comparación de los clasificadores de referencia con TF-IDF (**Regresión Logística $\ell_2$** y **Random Forest $B=300$**) frente a **mBERT** (`bert-base-multilingual-cased`) y **BETO** (`dccuchile/bert-base-spanish-wwm-cased`) empleando secuencias auxiliares `[CLS] S [SEP] A [SEP]`, optimizador **AdamW** ($\eta = 2\times 10^{-5}$, $\lambda = 0.01$, warmup lineal $10\%$), recorte de gradiente $\ell_2 = 1.0$ y pérdida **Cross-Entropy ($\mathcal{L}$)** durante 4 épocas ($L_{\text{máx}}=256$, $N_b=16$).
4. **Métricas Cuantitativas e Inferencia Estadística (Cap. 3.6, 4.3 y 4.4):** matrices de confusión multiclase ($TP_c, FP_c, TN_c, FN_c$), Exactitud, Precisión por clase y Macro ($P_{\text{Macro}}$), Sensibilidad por clase y Macro ($R_{\text{Macro}}$), $F_{1,c}$, **Macro F1-Score**, pérdidas $\mathcal{L}_{\text{val}}$ y $\mathcal{L}_{\text{test}}$, latencia de inferencia (ms/par), **prueba de McNemar ($\chi^2, p$)** y contrastación automática de las hipótesis $H_G, H_{E1}, H_{E2}$ (Tablas 2.1, 4.1, 4.2 y 4.3).
5. **Aplicación de Diagnóstico Operativo Hotelero (`HotelABSAApplication`):** aplica el modelo BETO entrenado sobre reseñas compuestas/adversativas del sector hotelero de Cusco (detectando quejas ocultas tras calificaciones de 4–5 estrellas) y genera tableros gerenciales de KPIs por aspecto e Índice de Satisfacción por Aspecto (ISA) en `./outputs/aplicacion/`.

## Ejecución Rápida para Presentación y Defensa (11 Figuras en 300 DPI)
Siguiendo el **Anexo 3 (`Aplicacion/app.py`)** de la tesis, puedes generar en pocos segundos las **11 figuras exactas (Figuras 4.1 a 4.11 en 300 DPI)** listas para tus diapositivas en `./figuras_presentacion/` y `./outputs/figuras/`:

```bash
python Aplicacion/app.py --todo      # Genera las 11 figuras (Fig. 4.1 a 4.11 en 300 DPI)
python Aplicacion/app.py --eda       # Auditoría EDA + Figuras 4.1 a 4.6 (300 DPI)
python Aplicacion/app.py --graficos  # Arquitectura Fig. 4.7 + Figuras 4.8 a 4.11 (300 DPI)
python Aplicacion/app.py --demo      # Inferencia demostrativa por aspectos en reseñas de Cusco
python Aplicacion/app.py --texto "Excelente atención con mate de coca, pero la habitación era muy fría."
```

## Flujo de Ejecución Reproducible (Reglamento de Entrega)
```bash
# 1. Crear y activar entorno virtual (recomendado)
python3 -m venv venv_alumno
source venv_alumno/bin/activate        # En Windows PowerShell: .\venv_alumno\Scripts\Activate.ps1

# 2. Instalar dependencias exactas
pip install --upgrade pip
pip install -r requirements.txt

# 3. Descargar dataset desde Google Drive hacia ./data/
python3 1_setup_data.py

# 4. Ejecutar entrenamiento, evaluación de todas las métricas y módulo aplicativo -> ./outputs/
python3 2_train.py
```

### Uso directo en Modo Aplicación (después de entrenar)
```bash
python3 2_train.py --stars 4 --predict "La atención en recepción con mate de coca fue excelente, pero la habitación era muy fría y no había agua caliente en la ducha."
```

## Límites Estrictos de Hardware
- **VRAM GPU:** restringida al $85\%$ (`torch.cuda.set_per_process_memory_fraction(0.85)`), lote físico de $4$ con acumulación de gradiente $\times 4$ ($N_b = 16$ efectivo), compatible con **NVIDIA Quadro P2000 (5 GB)** y GPUs de 4 GB+.
- **RAM del Sistema:** limitada a $24\text{ GB}$ mediante `resource.setrlimit` en Linux/Ubuntu y número de hilos de CPU controlado (`<= 4`).

## Tiempo Estimado de Ejecución
- **Descarga de datos (`1_setup_data.py`):** ~15–30 segundos.
- **EDA + Curación SemEval + Baselines TF-IDF:** ~2–3 minutos.
- **Ajuste fino mBERT + BETO + Evaluación + Aplicación (GPU Quadro P2000):** ~35–50 minutos por modelo Transformer (~1.2 a 1.5 horas en total para los 4 grupos experimentales).
