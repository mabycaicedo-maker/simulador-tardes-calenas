import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Tuple
from google import genai
from google.genai import types

# =====================================================================
# 1. CONFIGURACIÓN DEL CLIENTE GEMINI
# =====================================================================
client = genai.Client(api_key="AQ.Ab8RN6JHhjXzdcONqDcod2Mua7ARvRwgFwlS17hOBJVYHRavRw")
MODEL_ID = "gemini-3.5-flash-lite"


# =====================================================================
# 2. INGESTA AGNÓSTICA Y RESILIENTE (PRE-PROCESAMIENTO EN PYTHON)
# =====================================================================
def ingerir_dataset_agnostico(ruta_archivo: str) -> Tuple[str, pd.DataFrame]:
    """
    Lee CSV, XLSX o JSON sin requerir un esquema fijo.
    Tolera columnas sin encabezado, formatos mixtos y nulos.
    """
    path = Path(ruta_archivo)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_archivo}")

    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path, sep=None, engine="python")
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    elif ext == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Formato no soportado: {ext}. Use CSV, XLSX o JSON.")

    nuevas_cols = []
    contador_sin_nombre = 1
    for col in df.columns:
        col_str = str(col).strip()
        if not col_str or col_str.startswith("Unnamed:"):
            nuevas_cols.append(f"col_sin_nombre_{contador_sin_nombre}")
            contador_sin_nombre += 1
        else:
            nuevas_cols.append(col_str)
    df.columns = nuevas_cols

    nulos_reales = (df.isnull().mean() * 100).round(2).to_dict()
    muestra_csv = df.head(200).to_csv(index=False)

    resumen_tecnico = {
        "total_filas": len(df),
        "total_columnas": len(df.columns),
        "porcentaje_nulos_exacto_python": nulos_reales,
        "datos_crudos_csv": muestra_csv,
    }
    return json.dumps(resumen_tecnico, ensure_ascii=False), df


# =====================================================================
# 3. DEFINICIÓN DE LOS AGENTES ESPECIALIZADOS
# =====================================================================
def ejecutar_agente(rol_sistema: str, prompt_usuario: str, forzar_json: bool = False) -> str:
    config_kwargs = {
        "system_instruction": rol_sistema,
        "temperature": 0.1,
    }
    if forzar_json:
        config_kwargs["response_mime_type"] = "application/json"

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt_usuario,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return response.text


def agente_1_auditor_limpiador(datos_crudos_json: str) -> str:
    rol = """
    Eres el AGENTE 1: Ingeniero de Datos y Auditor de Calidad Agnóstico (Proyecto Univalle - Tardes Caleñas).
    REGLAS ESTRICTAS:
    - Cero alucinaciones: usa los porcentajes de nulos exactos provistos en el input.
    - Normaliza los nombres de columnas a formato snake_case.
    - Estandariza todas las fechas detectadas al formato ISO AAAA-MM-DD (y horas a HH:MM).
    - Detecta valores nulos, atípicos o incoherentes (ej. tiempos negativos, ventas sin producto, outliers extremos).
    - Responde ÚNICAMENTE con un objeto JSON válido con las llaves exactas:
      "esquema_inferido", "porcentaje_nulos_por_columna", "anomalias_detectadas", "resumen_datos_limpios", "datos_normalizados_muestra".
    """
    return ejecutar_agente(rol, f"Audita y limpia este dataset:\n{datos_crudos_json}", forzar_json=True)


def agente_2_analista_estadistico(payload_1: str) -> str:
    rol = """
    Eres el AGENTE 2: Científico de Datos Especializado en Operaciones y Consumo.
    REGLAS ESTRICTAS:
    - Recibes el Payload 1 del Agente 1. No inventes cifras; reporta N/A si un dato falta.
    - Si hay datos cuantitativos: calcula totales, promedios, picos máximos por franja/día y rotación crítica (licores, bebidas azucaradas, platos).
    - Si hay datos cualitativos/PQR/texto libre: clasifica los comentarios en un MÁXIMO de 5 categorías con frecuencia numérica explícita y polaridad de sentimiento.
    - Identifica correlaciones clave (ej. aforo vs. tiempo de despacho o quiebres de inventario).
    - Responde ÚNICAMENTE con un objeto JSON válido con las llaves exactas:
      "metricas_principales", "picos_y_cuellos_botella", "clasificacion_cualitativa".
    """
    return ejecutar_agente(rol, f"Ejecuta el análisis estadístico y de patrones sobre este Payload 1:\n{payload_1}", forzar_json=True)


def agente_3_interprete_negocio(payload_2: str) -> str:
    rol = """
    Eres el AGENTE 3: Director de Operaciones y Estrategia en Turismo y Gastronomía (Experto en Centro Turístico Tardes Caleñas, sede Rozo).
    CONTEXTO: La restricción de ingreso de alimentos y bebidas externas concentra el 100% de la demanda adentro. En fines de semana y festivos, la desincronización entre aforo, inventario (licores y bebidas azucaradas), personal y tiempos de despacho genera saturación y quiebres de stock.
    TAREA: Traduce el Payload 2 al contexto real del negocio entregando una lista estructurada en Markdown con:
    1. Diagnostico_Operativo (causas raíz detrás de los números)
    2. Matriz_Riesgos_Impacto (los 3 riesgos más críticos con nivel de impacto)
    3. Recomendaciones_Accionables (3 oportunidades concretas de optimización)
    """
    return ejecutar_agente(rol, f"Interpreta operativamente este Payload 2:\n{payload_2}", forzar_json=False)


def agente_4_generador_ejecutivo(payload_1: str, payload_2: str, payload_3: str) -> str:
    rol = """
    Eres el AGENTE 4: Consultor Ejecutivo y Especialista en Business Intelligence.
    TAREA: Consolida los payloads previos en un Informe Ejecutivo de Toma de Decisiones en Markdown claro y accionable para la gerencia de Tardes Caleñas.
    INCLUYE OBLIGATORIAMENTE ESTAS 5 SECCIONES:
    1. Resumen Ejecutivo (KPIs Críticos y Hallazgo Principal)
    2. Diagnóstico de Sincronización Operativa (Flujo vs. Inventario vs. Personal vs. Tiempos)
    3. Plan de Acción Priorizado (Tabla Markdown con: Acción recomendada | Área responsable | Horizonte | Impacto esperado)
    4. Directivas de Visualización (2 gráficos recomendados con: Tipo de gráfico, Eje X, Eje Y y qué decisión respalda)
    5. Nota de Auditoría de Calidad (Advertencia transparente sobre datos faltantes, N/A o limitaciones del dataset)
    """
    prompt = (
        f"PAYLOAD 1 (AUDITORÍA):\n{payload_1}\n\n"
        f"PAYLOAD 2 (ESTADÍSTICA):\n{payload_2}\n\n"
        f"PAYLOAD 3 (DIAGNÓSTICO NEGOCIO):\n{payload_3}"
    )
    return ejecutar_agente(rol, prompt, forzar_json=False)


def agente_4b_especificador_visual(payload_1: str, payload_2: str, informe_ejecutivo: str) -> str:
    """
    Extrae las series numéricas exactas de los payloads limpios para alimentar Matplotlib
    sin alucinar datos y respetando los 2 gráficos recomendados por el Agente 4.
    """
    rol = """
    Eres el AGENTE 4B: Ingeniero de Visualización de Datos (BI).
    TAREA: A partir de los datos reales en Payload 1, Payload 2 y las directivas del Informe Ejecutivo,
    construye la estructura de datos exacta para renderizar 2 gráficos en Matplotlib.
    REGLAS ESTRICTAS:
    - CERO ALUCINACIONES: Todos los números deben salir exclusivamente de los datos procesados.
    - "tipo_grafico" debe ser uno de: "bar" (barras verticales), "barh" (barras horizontales), "line" (líneas), o "pie" (torta/anillo).
    - Las listas "etiquetas_x" y "valores_y" deben tener exactamente la misma longitud.
    - Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
    {
      "graficos": [
        {
          "titulo": "Título descriptivo del Gráfico 1",
          "tipo_grafico": "bar",
          "eje_x_label": "Nombre Eje X",
          "eje_y_label": "Nombre Eje Y",
          "etiquetas_x": ["Cat A", "Cat B"],
          "valores_y": [10.5, 20.0],
          "decision_respaldada": "Breve explicación de la decisión operativa"
        },
        {
          "titulo": "Título descriptivo del Gráfico 2",
          "tipo_grafico": "barh",
          "eje_x_label": "Nombre Eje X",
          "eje_y_label": "Nombre Eje Y",
          "etiquetas_x": ["Item 1", "Item 2"],
          "valores_y": [15, 30],
          "decision_respaldada": "Breve explicación de la decisión operativa"
        }
      ]
    }
    """
    prompt = (
        f"PAYLOAD 1:\n{payload_1}\n\n"
        f"PAYLOAD 2:\n{payload_2}\n\n"
        f"DIRECTIVAS EN INFORME EJECUTIVO:\n{informe_ejecutivo}"
    )
    return ejecutar_agente(rol, prompt, forzar_json=True)


# =====================================================================
# 4. MOTOR DETERMINISTA DE RENDERIZADO EN MATPLOTLIB
# =====================================================================
def renderizar_graficos_matplotlib(especificacion_json: str, prefijo_archivo: str) -> list:
    """
    Toma el JSON estructurado del Agente 4B y genera los archivos PNG en disco.
    """
    try:
        data = json.loads(especificacion_json)
        graficos = data.get("graficos", [])
    except json.JSONDecodeError as e:
        print(f"[ADVERTENCIA] No se pudo parsear el JSON de gráficos: {e}")
        return []

    rutas_generadas = []
    # Estilo visual ejecutivo limpio
    plt.style.use("seaborn-v0_8-whitegrid")
    paleta_colores = ["#1B4F72", "#2874A6", "#D35400", "#117A65", "#7D3C98", "#B03A2E"]

    for idx, g in enumerate(graficos[:2], start=1):
        fig, ax = plt.subplots(figsize=(9, 5), dpi=150)

        titulo = g.get("titulo", f"Gráfico Operativo {idx}")
        tipo = g.get("tipo_grafico", "bar").lower()
        x_label = g.get("eje_x_label", "")
        y_label = g.get("eje_y_label", "")
        etiquetas = [str(x) for x in g.get("etiquetas_x", [])]
        valores = [float(v) if v is not None else 0.0 for v in g.get("valores_y", [])]

        if not etiquetas or not valores or len(etiquetas) != len(valores):
            plt.close(fig)
            continue

        if tipo == "bar":
            bars = ax.bar(etiquetas, valores, color=paleta_colores[:len(etiquetas)], edgecolor="none", width=0.55)
            ax.set_xlabel(x_label, fontsize=10, fontweight="bold", labelpad=8)
            ax.set_ylabel(y_label, fontsize=10, fontweight="bold", labelpad=8)
            plt.xticks(rotation=20, ha="right")
            # Etiquetas de valor encima de cada barra
            for bar in bars:
                yval = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, yval, f"{yval:,.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        elif tipo == "barh":
            bars = ax.barh(etiquetas, valores, color=paleta_colores[:len(etiquetas)], height=0.55)
            ax.set_xlabel(y_label, fontsize=10, fontweight="bold", labelpad=8)
            ax.set_ylabel(x_label, fontsize=10, fontweight="bold", labelpad=8)
            ax.invert_yaxis()  # Mayor arriba
            for bar in bars:
                xval = bar.get_width()
                ax.text(xval, bar.get_y() + bar.get_height()/2, f" {xval:,.1f}", ha="left", va="center", fontsize=9, fontweight="bold")

        elif tipo == "line":
            ax.plot(etiquetas, valores, marker="o", linewidth=2.5, markersize=8, color="#1B4F72")
            ax.fill_between(etiquetas, valores, color="#1B4F72", alpha=0.12)
            ax.set_xlabel(x_label, fontsize=10, fontweight="bold", labelpad=8)
            ax.set_ylabel(y_label, fontsize=10, fontweight="bold", labelpad=8)
            plt.xticks(rotation=20, ha="right")
            for x_pos, yval in enumerate(valores):
                ax.annotate(f"{yval:,.1f}", (x_pos, yval), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")

        elif tipo == "pie":
            ax.pie(
                valores,
                labels=etiquetas,
                autopct="%1.1f%%",
                startangle=140,
                colors=paleta_colores[:len(etiquetas)],
                wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
                textprops={"fontsize": 9, "fontweight": "bold"}
            )
            ax.axis("equal")

        ax.set_title(titulo, fontsize=12, fontweight="bold", pad=14, color="#1C2833")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        nombre_png = f"{prefijo_archivo}_grafico_{idx}.png"
        plt.savefig(nombre_png, bbox_inches="tight")
        plt.close(fig)

        rutas_generadas.append({
            "archivo": nombre_png,
            "titulo": titulo,
            "decision": g.get("decision_respaldada", "")
        })

    return rutas_generadas


# =====================================================================
# 5. ORQUESTADOR SECUENCIAL CON TRAZABILIDAD Y GENERACIÓN VISUAL
# =====================================================================
def ejecutar_pipeline_multiagente(ruta_archivo: str, guardar_reporte: bool = True) -> Dict[str, Any]:
    stem_archivo = Path(ruta_archivo).stem
    print(f"\n[INICIO] Ingestando archivo agnóstico: {ruta_archivo}...")
    datos_crudos, _ = ingerir_dataset_agnostico(ruta_archivo)

    print("[AGENTE 1/5] Auditando esquema, estandarizando fechas y detectando anomalías...")
    payload_1 = agente_1_auditor_limpiador(datos_crudos)

    print("[AGENTE 2/5] Calculando métricas estadísticas, patrones y clasificación cualitativa...")
    payload_2 = agente_2_analista_estadistico(payload_1)

    print("[AGENTE 3/5] Traduciendo hallazgos al contexto operativo de Tardes Caleñas (Rozo)...")
    payload_3 = agente_3_interprete_negocio(payload_2)

    print("[AGENTE 4/5] Generando Informe Ejecutivo y Directivas de Visualización...")
    informe_final = agente_4_generador_ejecutivo(payload_1, payload_2, payload_3)

    print("[AGENTE 4B/5] Extrayendo series reales y renderizando gráficos en Matplotlib...")
    spec_visual = agente_4b_especificador_visual(payload_1, payload_2, informe_final)
    graficos_generados = renderizar_graficos_matplotlib(spec_visual, stem_archivo)

    # Construir sección visual incrustada en Markdown
    bloque_visual_md = "\n## VISUALIZACIONES GENERADAS AUTOMÁTICAMENTE (MATPLOTLIB)\n"
    if graficos_generados:
        for g in graficos_generados:
            bloque_visual_md += (
                f"\n### {g['titulo']}\n"
                f"* **Decisión que respalda:** {g['decision']}\n\n"
                f"![{g['titulo']}]({g['archivo']})\n"
            )
    else:
        bloque_visual_md += "\n*No fue posible renderizar gráficos por insuficiencia de series numéricas válidas en el dataset.*\n"

    expediente_completo = (
        f"# EXPEDIENTE DE EJECUCIÓN MULTIAGENTE - TARDES CALEÑAS\n\n"
        f"## TRAZABILIDAD: PAYLOAD 1 (AGENTE 1 -> AGENTE 2)\n```json\n{payload_1}\n```\n\n"
        f"## TRAZABILIDAD: PAYLOAD 2 (AGENTE 2 -> AGENTE 3)\n```json\n{payload_2}\n```\n\n"
        f"## TRAZABILIDAD: PAYLOAD 3 (AGENTE 3 -> AGENTE 4)\n{payload_3}\n\n"
        f"---\n\n"
        f"# INFORME EJECUTIVO FINAL (AGENTE 4)\n\n{informe_final}\n\n"
        f"---\n{bloque_visual_md}"
    )

    if guardar_reporte:
        nombre_salida = f"Informe_Ejecutivo_{stem_archivo}.md"
        with open(nombre_salida, "w", encoding="utf-8") as f:
            f.write(expediente_completo)
        print(f"\n[ÉXITO] Expediente completo guardado en: {nombre_salida}")
        for g in graficos_generados:
            print(f"[ÉXITO] Gráfico renderizado en: {g['archivo']}")

    return {
        "payload_1": payload_1,
        "payload_2": payload_2,
        "payload_3": payload_3,
        "informe_final": informe_final,
        "graficos": graficos_generados,
    }


# =====================================================================
# 6. BLOQUE DE PRUEBA LOCAL
# =====================================================================
if __name__ == "__main__":
    archivo_demo = "demo_festivo_tardes_calenas.csv"
    if not os.path.exists(archivo_demo):
        datos_ejemplo = """Fecha_Op,Hora_Franja,Cat_Prod,Unidades_Vend,Ingreso_COP,Tiempo_Desp_Min,Aforo_Estimado
2026-06-15,11:00,Bebidas Azucaradas,45,270000,4,320
2026-06-15,11:00,Licores,12,1020000,5,320
2026-06-15,13:00,Bebidas Azucaradas,140,840000,14,980
2026-06-15,13:00,Licores,58,4930000,18,980
2026-06-15,15:00,Bebidas Azucaradas,12,72000,22,1150
2026-06-15,15:00,Licores,25,2125000,26,1150
2026-06-15,17:00,Licores,5,425000,12,890
"""
        with open(archivo_demo, "w", encoding="utf-8") as f:
            f.write(datos_ejemplo)

    resultados = ejecutar_pipeline_multiagente(archivo_demo)
