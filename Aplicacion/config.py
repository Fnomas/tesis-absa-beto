"""Configuración central de la aplicación y experimento ABSA con BETO (Tesis UNSAAC)."""
import os

SEED = 42
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figuras")
PRES_DIR = os.path.join(ROOT_DIR, "figuras_presentacion")

RAW_CSV = os.path.join(DATA_DIR, "dataset_hotel.csv")
CLEAN_CSV = os.path.join(DATA_DIR, "reviews_limpias.csv")
CORPUS_CSV = os.path.join(DATA_DIR, "corpus_absa.csv")

TEXT_COL = "reviews.text"
RATING_COL = "reviews.rating"
TITLE_COL = "reviews.title"
DATE_COL = "reviews.date"

ASPECT_CATEGORIES = {
    "HOTEL#ATENCION": "atención y servicio del personal recepción hospitalidad",
    "HOTEL#INFRAESTRUCTURA": "infraestructura habitación calefacción agua caliente limpieza wifi desayuno",
    "HOTEL#UBICACION": "ubicación distancia centro histórico accesibilidad seguridad",
    "HOTEL#PRECIO_CALIDAD": "relación calidad precio tarifa valor costo",
}
ASPECT_SHORT_LABELS = {
    "HOTEL#ATENCION": "Atención",
    "HOTEL#INFRAESTRUCTURA": "Infraestructura",
    "HOTEL#UBICACION": "Ubicación",
    "HOTEL#PRECIO_CALIDAD": "Calidad/Precio",
}
POLARITY_LABELS = ["Positivo", "Negativo", "Neutro"]
LABEL2ID = {l: i for i, l in enumerate(POLARITY_LABELS)}
ID2LABEL = {i: l for i, l in enumerate(POLARITY_LABELS)}

MODEL_BETO = "dccuchile/bert-base-spanish-wwm-cased"
MODEL_MBERT = "bert-base-multilingual-cased"
MAX_LEN = 256
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
EPOCHS = 4
DROPOUT = 0.10
MAX_GRAD_NORM = 1.0
DPI_FIGURAS = 300
HYPOTHESIS_THRESHOLD = 85.0

# Paleta cromática semántica oficial de la tesis
PALETA_TESIS = {
    "verde_forestal": "#1E7E34",
    "cafe_aspectos": "#7B3F00",
    "rojo_beto": "#B22222",
    "azul_mbert": "#26547C",
    "gris_rf": "#576574",
    "gris_rl": "#8395A7",
}
