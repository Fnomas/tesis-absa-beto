"""Interfaz principal ejecutable de la Aplicación Modular ABSA (Anexo 3, Listing A.2).

Ejecución desde la raíz del proyecto:
    python Aplicacion/app.py --eda          # Auditoría EDA y Figuras 4.1 a 4.6 (300 DPI)
    python Aplicacion/app.py --graficos     # Arquitectura Fig. 4.7 y Figuras 4.8 a 4.11 (300 DPI)
    python Aplicacion/app.py --todo         # Genera las 11 figuras de la tesis en ./figuras_presentacion/
    python Aplicacion/app.py --demo         # Depuración e inferencia demostrativa por aspectos (Cusco)
    python Aplicacion/app.py --texto "..."  # Análisis ABSA de una reseña personalizada
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import ASPECT_CATEGORIES, PRES_DIR
from preprocesamiento import cargar_dataset, depurar_dataset, formatear_par_auxiliar
from modelos import ClasificadorTransformerABSA
from generar_resultados_graficos import (
    generar_figuras_eda,
    generar_figura_4_7_arquitectura,
    generar_figuras_resultados,
    cargar_metricas_para_graficos,
    generar_todas_las_figuras_presentacion,
)

RESENAS_DEMO_CUSCO = [
    {
        "hospedaje": "Casona Patrimonial San Blas - Cusco",
        "estrellas": 4,
        "texto": (
            "La ubicación frente a la plaza principal y la cordialidad de la recepcionista al darnos "
            "mate de coca para el soroche fueron excepcionales, pero la habitación era sumamente fría, "
            "el aislamiento acústico resultó nulo y la ducha jamás tuvo presión de agua caliente."
        ),
    },
    {
        "hospedaje": "Hotel Boutique Centro Histórico - Cusco",
        "estrellas": 3,
        "texto": (
            "El desayuno variado y las camas muy limpias, sin embargo el precio fue excesivamente caro "
            "y subir la cuesta empinada con maletas fue difícil."
        ),
    },
]


def ejecutar_inferencia_cusco(resena: str, estrellas: int = None) -> dict:
    """Evalúa una reseña hotelera sobre las 4 categorías SemEval-2016 Task 5."""
    clasificador = ClasificadorTransformerABSA()
    return clasificador.analizar_resena_completa(resena, estrellas=estrellas)


def main():
    parser = argparse.ArgumentParser(
        description="Aplicación Modular ABSA con BETO - Sector Hotelero de Cusco (UNSAAC)."
    )
    parser.add_argument("--eda", action="store_true", help="Ejecuta auditoría EDA y genera Figuras 4.1 a 4.6 (300 DPI).")
    parser.add_argument("--graficos", action="store_true", help="Genera Figura 4.7 y Figuras 4.8 a 4.11 de resultados (300 DPI).")
    parser.add_argument("--todo", action="store_true", help="Genera las 11 figuras completas de la tesis para presentación.")
    parser.add_argument("--usar-entrenados", action="store_true", help="Grafica desde ./outputs/resultados/ en lugar de las tablas de la tesis.")
    parser.add_argument("--demo", action="store_true", help="Ejecuta demostración de inferencia por aspectos en reseñas de Cusco.")
    parser.add_argument("--texto", type=str, default=None, help="Analiza una reseña hotelera personalizada en español.")
    parser.add_argument("--estrellas", type=int, default=None, help="Calificación en estrellas opcional (1-5).")
    args = parser.parse_args()

    # Si se invoca sin banderas, genera las 11 figuras para presentación
    if not any([args.eda, args.graficos, args.todo, args.demo, args.texto]):
        args.todo = True

    if args.todo:
        rutas = generar_todas_las_figuras_presentacion(usar_entrenados=args.usar_entrenados)
        print(f"\nSe generaron exitosamente las {len(rutas)} figuras (300 DPI) en: {PRES_DIR}")
        for r in rutas:
            print("  ->", r)

    else:
        if args.eda:
            rutas_eda = generar_figuras_eda()
            print(f"\nAuditoría EDA completada ({len(rutas_eda)} figuras en 300 DPI):")
            for r in rutas_eda:
                print("  ->", r)

        if args.graficos:
            r47 = generar_figura_4_7_arquitectura()
            datos = cargar_metricas_para_graficos(usar_datos_entrenados_si_existen=args.usar_entrenados)
            rutas_res = [r47] + generar_figuras_resultados(datos)
            print(f"\nFiguras de arquitectura y resultados generadas ({len(rutas_res)} figuras en 300 DPI):")
            for r in rutas_res:
                print("  ->", r)

    if args.demo:
        print("\n=== DEMOSTRACIÓN DE INFERENCIA ABSA EN HOSPEDAJES DE CUSCO ===")
        clf = ClasificadorTransformerABSA()
        for caso in RESENAS_DEMO_CUSCO:
            res = clf.analizar_resena_completa(caso["texto"], estrellas=caso["estrellas"])
            print(f"\nEstablecimiento: {caso['hospedaje']} ({caso['estrellas']} estrellas)")
            print(f"Reseña: {caso['texto']}")
            for item in res["resultados_por_aspecto"]:
                print(f"  - {item['aspecto']:<24} -> {item['polaridad']:<9} (confianza: {item['confianza_pct']}%)")

    if args.texto:
        salida = ejecutar_inferencia_cusco(args.texto, estrellas=args.estrellas)
        print(json.dumps(salida, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
