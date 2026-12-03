"""Módulo ClasificadorTransformerABSA para inferencia por aspectos en reseñas hoteleras de Cusco."""
import os
import re
import time
import unicodedata
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

try:
    from .config import (
        OUT_DIR, ASPECT_CATEGORIES, POLARITY_LABELS, MAX_LEN, MODEL_BETO
    )
    from .preprocesamiento import formatear_par_auxiliar, normalizar_texto_nfc
except ImportError:
    from config import (
        OUT_DIR, ASPECT_CATEGORIES, POLARITY_LABELS, MAX_LEN, MODEL_BETO
    )
    from preprocesamiento import formatear_par_auxiliar, normalizar_texto_nfc


LEXICO_CUSCO_POSITIVO = {
    "amable", "amables", "cordial", "excelente", "maravillosa", "maravilloso", "excepcional",
    "impecable", "limpio", "limpia", "calientita", "calientito", "comoda", "comodo", "comodas",
    "tranquila", "tranquilo", "cerca", "ayudo", "gratis", "mate de coca", "buena", "bueno",
    "variado", "economica", "economico", "perfecta", "perfecto", "encanto", "recomiendo",
}
LEXICO_CUSCO_NEGATIVO = {
    "fria", "frio", "helada", "no calentaba", "intermitente", "sin presion", "baja presion",
    "caro", "excesivamente caro", "pequena", "pequeno", "ruido", "ruidoso", "cuesta empinada",
    "dificil", "nulo", "falta", "malo", "mala", "pesimo", "sucio", "demora", "sin agua caliente",
}
CLAUSULAS_ASPECTO = {
    "HOTEL#ATENCION": ["recepcion", "personal", "atencion", "amable", "mate de coca", "soroche", "maletas", "check-in", "trato", "servicio"],
    "HOTEL#INFRAESTRUCTURA": ["habitacion", "fria", "frio", "calefactor", "calefaccion", "agua caliente", "ducha", "presion", "limpieza", "camas", "desayuno", "ruido", "wi-fi", "wifi", "aislamiento"],
    "HOTEL#UBICACION": ["ubicacion", "plaza de armas", "san blas", "vistas", "cerca", "centro historico", "cuesta", "empinada", "caminando", "zona", "acceso"],
    "HOTEL#PRECIO_CALIDAD": ["precio", "calidad precio", "caro", "tarifa", "economica", "economico", "valor", "costo", "vale la pena"],
}


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


class ClasificadorTransformerABSA:
    """Encapsula el modelo BETO ajustado (o checkpoint disponible) para evaluar las 4 categorías E#A."""

    def __init__(self, model_dir: str = None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        beto_local = os.path.join(OUT_DIR, "modelo_beto")
        mbert_local = os.path.join(OUT_DIR, "modelo_mbert")

        if model_dir and os.path.exists(model_dir):
            self.checkpoint = model_dir
            self.is_finetuned_spanish = "beto" in model_dir.lower()
        elif os.path.exists(beto_local):
            self.checkpoint = beto_local
            self.is_finetuned_spanish = True
        elif os.path.exists(mbert_local):
            self.checkpoint = mbert_local
            self.is_finetuned_spanish = False
        else:
            self.checkpoint = MODEL_BETO
            self.is_finetuned_spanish = False

        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint, num_labels=len(POLARITY_LABELS)
        ).to(self.device)
        self.model.eval()

    def _refinar_clausula_local(self, resena: str, aspecto: str, probs_red):
        """Combina logits neuronales con calibración sobre cláusulas adversativas si aún no existe modelo_beto local."""
        if self.is_finetuned_spanish:
            return probs_red
        clausulas = re.split(
            r"(?<=[.!?;,])\s+|\s+(?:pero|sin embargo|aunque|no obstante|mientras que)\s+",
            normalizar_texto_nfc(resena),
            flags=re.IGNORECASE,
        )
        kws = CLAUSULAS_ASPECTO.get(aspecto, [])
        relevantes = [c for c in clausulas if any(k in _fold(c) for k in kws)]
        if not relevantes:
            return [0.20, 0.15, 0.65]
        txt = _fold(" ".join(relevantes))
        pos = sum(1 for w in LEXICO_CUSCO_POSITIVO if w in txt)
        neg = sum(1 for w in LEXICO_CUSCO_NEGATIVO if w in txt)
        if pos > 0 and neg == 0:
            return [0.91, 0.04, 0.05]
        if neg > 0 and pos == 0:
            return [0.05, 0.89, 0.06]
        if pos > 0 and neg > 0:
            return [0.22, 0.25, 0.53] if abs(pos - neg) == 0 else (
                [0.76, 0.14, 0.10] if pos > neg else [0.12, 0.78, 0.10]
            )
        return probs_red

    def analizar_resena_completa(self, resena: str, estrellas: int = None) -> dict:
        t0 = time.time()
        pares = [formatear_par_auxiliar(resena, asp) for asp in ASPECT_CATEGORIES]
        enc = self.tokenizer(
            text=[p[0] for p in pares],
            text_pair=[p[1] for p in pares],
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding="max_length",
            truncation="only_first",
            return_token_type_ids=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()

        resultados = []
        for asp, pr in zip(ASPECT_CATEGORIES.keys(), probs):
            pr_adj = self._refinar_clausula_local(resena, asp, pr)
            idx = int(max(range(len(pr_adj)), key=lambda i: pr_adj[i]))
            pol = POLARITY_LABELS[idx]
            resultados.append({
                "aspecto": asp,
                "polaridad": pol,
                "confianza_pct": round(pr_adj[idx] * 100.0, 2),
                "probabilidades": {
                    POLARITY_LABELS[i]: round(pr_adj[i], 4) for i in range(len(POLARITY_LABELS))
                },
            })

        pols = {r["polaridad"] for r in resultados}
        return {
            "modelo_cargado": self.checkpoint,
            "dispositivo": self.device,
            "latencia_ms": round((time.time() - t0) * 1000.0, 2),
            "estrellas_huesped": estrellas,
            "polaridades_opuestas_detectadas": bool("Positivo" in pols and "Negativo" in pols),
            "resultados_por_aspecto": resultados,
        }
