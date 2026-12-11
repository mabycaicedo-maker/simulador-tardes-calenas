import os
import time
import json
import base64
import markdown
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from io import BytesIO
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Simulador Multiagente | Tardes Caleñas",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #0E4D64 0%, #137177 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.8rem; }
    .main-header p { color: #E0F2F1; margin: 0.4rem 0 0 0; font-size: 1rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #F0F4F8;
        border-radius: 8px 8px 0px 0px;
        padding: 10px 20px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0E4D64 !important;
        color: white !important;
    }
    </style>
""", unsafe_allow_html=True)

MODELOS_RESPALDO = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
]


def procesar_archivo_subido(archivo_o_buffer, nombre_archivo: str) -> tuple[str, pd.DataFrame]:
    ext = os.path.splitext(nombre_archivo)[1].lower()
    if ext == ".csv":
        try:
            df = pd.read_csv(archivo_o_buffer)
        except Exception:
            if hasattr(archivo_o_buffer, "seek"):
                archivo_o_buffer.seek(0)
            df = pd.read_csv(archivo_o_buffer, sep=None, engine="python")
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(archivo_o_buffer)
    elif ext == ".json":
        df = pd.read_json(archivo_o_buffer)
    else:
        raise ValueError(f"Formato no soportado: {ext}. Usa CSV, XLSX o JSON.")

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


def llamar_gemini(client: genai.Client, rol_sistema: str, prompt_usuario: str, forzar_json: bool = False) -> str:
    config_kwargs = {"system_instruction": rol_sistema, "temperature": 0.1}
    if forzar_json:
        config_kwargs["response_mime_type"] = "application/json"

    ultimo_error = None
    for modelo in MODELOS_RESPALDO:
        for intento in range(2):
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=prompt_usuario,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                return response.text
            except Exception as e:
                ultimo_error = e
                error_str = str(e)
                if "503" in error_str or "UNAVAILABLE" in error_str or "429" in error_str or "404" in error_str:
                    time.sleep(3)
                    continue
                raise e
    raise ultimo_error


def ejecutar_flujo_agentes(client: genai.Client, datos_crudos_json: str) -> dict:
    rol_1 = """
    Eres el AGENTE 1: Ingeniero de Datos y Auditor de Calidad Agnóstico (Proyecto Univalle - Tardes Caleñas).
    Cero alucinaciones: usa los porcentajes de nulos exactos provistos. Normaliza encabezados a snake_case,
    estandariza fechas a ISO AAAA-MM-DD (horas HH:MM) y detecta anomalías.
    Responde ÚNICAMENTE con JSON válido con llaves:
    "esquema_inferido", "porcentaje_nulos_por_columna", "anomalias_detectadas", "resumen_datos_limpios", "datos_normalizados_muestra".
    """
    payload_1 = llamar_gemini(client, rol_1, f"Audita y limpia:\n{datos_crudos_json}", forzar_json=True)

    rol_2 = """
    Eres el AGENTE 2: Científico de Datos Especializado en Operaciones y Consumo.
    No inventes cifras; usa N/A si falta un dato. Calcula métricas cuantitativas o clasifica comentarios en máximo 5 categorías
    con frecuencia y polaridad. Responde ÚNICAMENTE con JSON válido con llaves:
    "metricas_principales", "picos_y_cuellos_botella", "clasificacion_cualitativa".
    """
    payload_2 = llamar_gemini(client, rol_2, f"Analiza estadísticamente:\n{payload_1}", forzar_json=True)

    rol_3 = """
    Eres el AGENTE 3: Director de Operaciones y Estrategia (Centro Turístico Tardes Caleñas, sede Rozo).
    Traduce el Payload 2 al contexto real del parque (restricción de alimentos externos, picos de fin de semana/festivos,
    licores y bebidas azucaradas). Entrega Markdown con: Diagnostico_Operativo, Matriz_Riesgos_Impacto (3 riesgos) y Recomendaciones_Accionables (3 acciones).
    """
    payload_3 = llamar_gemini(client, rol_3, f"Interpreta operativamente:\n{payload_2}", forzar_json=False)

    rol_4 = """
    Eres el AGENTE 4: Consultor Ejecutivo y Especialista en BI.
    Consolida todo en un Informe Ejecutivo en Markdown con 5 secciones obligatorias:
    1. Resumen Ejecutivo (KPIs Críticos y Hallazgo Principal)
    2. Diagnóstico de Sincronización Operativa
    3. Plan de Acción Priorizado (Tabla Markdown: Acción | Responsable | Horizonte | Impacto)
    4. Directivas de Visualización (2 gráficos recomendados)
    5. Nota de Auditoría de Calidad
    """
    prompt_4 = f"PAYLOAD 1:\n{payload_1}\n\nPAYLOAD 2:\n{payload_2}\n\nPAYLOAD 3:\n{payload_3}"
    informe_final = llamar_gemini(client, rol_4, prompt_4, forzar_json=False)

    rol_4b = """
    Eres el AGENTE 4B: Ingeniero de Visualización. Extrae series numéricas reales (CERO ALUCINACIONES) para 2 gráficos.
    "tipo_grafico" debe ser: "bar", "barh", "line" o "pie". "etiquetas_x" y "valores_y" deben tener igual longitud.
    Responde ÚNICAMENTE con JSON válido:
    {
      "graficos": [
        {
          "titulo": "...",
          "tipo_grafico": "bar",
          "eje_x_label": "...",
          "eje_y_label": "...",
          "etiquetas_x": ["A", "B"],
          "valores_y": [10, 20],
          "decision_respaldada": "..."
        }
      ]
    }
    """
    spec_visual = llamar_gemini(client, rol_4b, f"P1:\n{payload_1}\nP2:\n{payload_2}\nInforme:\n{informe_final}", forzar_json=True)

    return {
        "payload_1": payload_1,
        "payload_2": payload_2,
        "payload_3": payload_3,
        "informe_final": informe_final,
        "spec_visual": spec_visual,
    }


def crear_figuras_matplotlib(spec_visual_json: str) -> list:
    try:
        graficos = json.loads(spec_visual_json).get("graficos", [])
    except Exception:
        return []

    figuras = []
    plt.style.use("seaborn-v0_8-whitegrid")
    colores = ["#0E4D64", "#188FA7", "#E36414", "#2A9D8F", "#6A4C93", "#BC4749"]

    for g in graficos[:2]:
        etiquetas = [str(x) for x in g.get("etiquetas_x", [])]
        valores = [float(v) if v is not None else 0.0 for v in g.get("valores_y", [])]
        if not etiquetas or len(etiquetas) != len(valores):
            continue

        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
        tipo = g.get("tipo_grafico", "bar").lower()

        if tipo == "bar":
            bars = ax.bar(etiquetas, valores, color=colores[:len(etiquetas)], width=0.5)
            plt.xticks(rotation=20, ha="right")
            for b in bars:
                ax.text(b.get_x() + b.get_width()/2, b.get_height(), f"{b.get_height():,.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        elif tipo == "barh":
            bars = ax.barh(etiquetas, valores, color=colores[:len(etiquetas)], height=0.5)
            ax.invert_yaxis()
            for b in bars:
                ax.text(b.get_width(), b.get_y() + b.get_height()/2, f" {b.get_width():,.1f}", ha="left", va="center", fontsize=8.5, fontweight="bold")
        elif tipo == "line":
            ax.plot(etiquetas, valores, marker="o", linewidth=2.5, color="#0E4D64")
            ax.fill_between(etiquetas, valores, color="#0E4D64", alpha=0.12)
            plt.xticks(rotation=20, ha="right")
            for i, v in enumerate(valores):
                ax.annotate(f"{v:,.1f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold")
        elif tipo == "pie":
            ax.pie(valores, labels=etiquetas, autopct="%1.1f%%", startangle=140, colors=colores[:len(etiquetas)],
                   wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2})
            ax.axis("equal")

        ax.set_title(g.get("titulo", ""), fontsize=11, fontweight="bold", pad=12, color="#102A43")
        if tipo != "pie":
            ax.set_xlabel(g.get("eje_x_label", ""), fontsize=9, fontweight="bold")
            ax.set_ylabel(g.get("eje_y_label", ""), fontsize=9, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()
        figuras.append({
            "fig": fig,
            "titulo": g.get("titulo", "Gráfico"),
            "decision": g.get("decision_respaldada", ""),
        })

    return figuras


def generar_html_ejecutivo(resultados: dict, figuras: list, nombre_base: str) -> str:
    """Construye un documento HTML profesional autocontenido con tablas y gráficos incrustados."""
    cuerpo_informe_html = markdown.markdown(
        resultados["informe_final"],
        extensions=["tables", "fenced_code"]
    )
    payload_3_html = markdown.markdown(
        resultados["payload_3"],
        extensions=["tables", "fenced_code"]
    )

    bloque_graficos_html = ""
    if figuras:
        bloque_graficos_html += "<h2>Visualizaciones Generadas</h2><div class='charts-grid'>"
        for item in figuras:
            buf = BytesIO()
            item["fig"].savefig(buf, format="png", bbox_inches="tight", dpi=140)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            bloque_graficos_html += f"""
            <div class="chart-card">
                <h3>{item['titulo']}</h3>
                <img src="data:image/png;base64,{img_b64}" alt="{item['titulo']}"/>
                <p class="decision-box"><strong>Decisión que respalda:</strong> {item['decision']}</p>
            </div>
            """
        bloque_graficos_html += "</div>"

    html_completo = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Informe Ejecutivo - Tardes Caleñas ({nombre_base})</title>
    <style>
        body {{
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            line-height: 1.6;
            color: #1F2933;
            background-color: #F4F7F9;
            margin: 0;
            padding: 2rem;
        }}
        .container {{
            max-width: 980px;
            margin: 0 auto;
            background: #FFFFFF;
            padding: 2.5rem 3rem;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        }}
        .header-banner {{
            background: linear-gradient(90deg, #0E4D64 0%, #137177 100%);
            color: #FFFFFF;
            padding: 1.8rem 2rem;
            border-radius: 10px;
            margin-bottom: 2rem;
        }}
        .header-banner h1 {{ margin: 0; font-size: 1.7rem; }}
        .header-banner p {{ margin: 0.4rem 0 0 0; color: #E0F2F1; font-size: 0.95rem; }}
        h1, h2, h3 {{ color: #0E4D64; }}
        h2 {{ border-bottom: 2px solid #E4E7EB; padding-bottom: 0.4rem; margin-top: 2rem; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 1.2rem 0;
            font-size: 0.92rem;
        }}
        th, td {{
            border: 1px solid #D9E2EC;
            padding: 10px 14px;
            text-align: left;
        }}
        th {{
            background-color: #0E4D64;
            color: #FFFFFF;
            font-weight: 600;
        }}
        tr:nth-child(even) {{ background-color: #F8FAFC; }}
        .charts-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
            margin-top: 1rem;
        }}
        .chart-card {{
            border: 1px solid #D9E2EC;
            border-radius: 8px;
            padding: 1rem;
            background: #FAFCFF;
        }}
        .chart-card img {{ max-width: 100%; height: auto; border-radius: 4px; }}
        .decision-box {{
            background: #E6F4F1;
            border-left: 4px solid #137177;
            padding: 0.6rem 0.9rem;
            font-size: 0.88rem;
            margin-top: 0.8rem;
        }}
        pre {{
            background: #102A43;
            color: #F0F4F8;
            padding: 1rem;
            border-radius: 8px;
            overflow-x: auto;
            font-size: 0.82rem;
        }}
        .footer {{
            margin-top: 3rem;
            padding-top: 1rem;
            border-top: 1px solid #D9E2EC;
            font-size: 0.85rem;
            color: #616E7C;
            text-align: center;
        }}
        @media (max-width: 768px) {{
            .charts-grid {{ grid-template-columns: 1fr; }}
            body {{ padding: 1rem; }}
            .container {{ padding: 1.5rem; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header-banner">
            <h1>🌴 Expediente Ejecutivo Multiagente — Tardes Caleñas</h1>
            <p>Proyecto Integrador Universidad del Valle • Fuente analizada: <strong>{nombre_base}</strong></p>
        </div>

        {cuerpo_informe_html}

        {bloque_graficos_html}

        <hr style="margin: 2.5rem 0; border: none; border-top: 2px dashed #CBD2D9;">
        <h2>🔬 Anexo Técnico: Trazabilidad de Payloads</h2>
        <h3>Payload 1: Agente 1 (Auditor y Limpiador) → Agente 2</h3>
        <pre>{resultados['payload_1']}</pre>

        <h3>Payload 2: Agente 2 (Analista Estadístico) → Agente 3</h3>
        <pre>{resultados['payload_2']}</pre>

        <h3>Payload 3: Agente 3 (Director de Operaciones) → Agente 4</h3>
        {payload_3_html}

        <div class="footer">
            Generado automáticamente por el Sistema Multiagente Agnóstico de IA • Centro Turístico Tardes Caleñas (Sede Rozo)
        </div>
    </div>
</body>
</html>"""
    return html_completo


st.markdown("""
<div class="main-header">
    <h1>🌴 Simulador Multiagente de IA Agnóstico — Tardes Caleñas</h1>
    <p>Proyecto Integrador Univalle • Orquestación inteligente para operaciones, inventarios y experiencia del visitante (Sede Rozo)</p>
</div>
""", unsafe_allow_html=True)

api_key = ""
try:
    if "GEMINI_API_KEY" in st.secrets:
        api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = os.environ.get("GEMINI_API_KEY", "")

with st.sidebar:
    st.header("📂 Fuente de Datos")
    modo_entrada = st.radio(
        "Selecciona cómo ingresar los datos:",
        ["Subir archivo (CSV, Excel, JSON)", "Usar Dataset de Prueba (Modo Testeo)"],
    )

    archivo_subido = None
    escenario_demo = None

    if modo_entrada == "Subir archivo (CSV, Excel, JSON)":
        archivo_subido = st.file_uploader("Arrastra tu archivo aquí", type=["csv", "xlsx", "xls", "json"])
    else:
        escenario_demo = st.selectbox(
            "Elige un escenario de testeo:",
            [
                "Prueba A: Ventas POS y Aforo (Domingo Festivo)",
                "Prueba B: Comentarios y PQR de Clientes",
                "Prueba C: Datos Sucios con 30% Nulos y Errores",
            ],
        )

    btn_ejecutar = st.button("🚀 Ejecutar Red Multiagente", type="primary", use_container_width=True)

DATASETS_DEMO = {
    "Prueba A: Ventas POS y Aforo (Domingo Festivo)": (
        "prueba_a_festivo.csv",
        """Fecha_Op,Hora_Franja,Cat_Prod,Unidades_Vend,Ingreso_COP,Tiempo_Desp_Min,Aforo_Estimado,Stock_Final
2026-06-15,11:00,Bebidas Azucaradas,45,270000,4,320,155
2026-06-15,11:00,Licores (Aguardiente/Ron),12,1020000,5,320,88
2026-06-15,13:00,Bebidas Azucaradas,140,840000,14,980,15
2026-06-15,13:00,Licores (Aguardiente/Ron),58,4930000,18,980,30
2026-06-15,15:00,Bebidas Azucaradas,12,72000,22,1150,0
2026-06-15,15:00,Licores (Aguardiente/Ron),25,2125000,26,1150,5
2026-06-15,17:00,Licores (Aguardiente/Ron),5,425000,12,890,0"""
    ),
    "Prueba B: Comentarios y PQR de Clientes": (
        "prueba_b_pqr.csv",
        'id,comentario\n'
        '1,"Fila eterna en el bar, casi 30 minutos para dos cervezas."\n'
        '2,"Nos dieron las gaseosas calientes porque se acabó el hielo."\n'
        '3,"Muy bonito el lugar y las piscinas limpias, volveremos."\n'
        '4,"No dejan entrar ni una botella de agua y adentro no hay gaseosa a las 3pm."\n'
        '5,"El sancocho estuvo delicioso pero se demoró 45 minutos en llegar."\n'
        '6,"Pésima atención en la caja de licores, una sola persona cobrando."\n'
        '7,"La cerveza estaba tibia, con este calor de Rozo es inaceptable."\n'
        '8,"Excelente ambiente familiar y buena música."\n'
        '9,"Se acabó el aguardiente tapa azul temprano el domingo."\n'
        '10,"Mucho desorden para reclamar la comida, no llaman bien los turnos."'
    ),
    "Prueba C: Datos Sucios con 30% Nulos y Errores": (
        "prueba_c_ruido.csv",
        """Fecha_Registro,,Producto_Item,Cant,Valor_Unit,Minutos_Espera
12/05/2026,Barra Principal,Cerveza Poker,10,5000,6
2026-05-12,,Aguardiente Blanco,2,85000,15
May 12 2026,Piscina Norte,Gaseosa 1.5L,,7000,-4
12/05/2026,Barra Principal,,5,6000,8
2026-05-12,Kiosco Sur,Ron Viejo Caldas,1,90000,
12-05-2026,Barra Principal,Agua Botella,20,3000,320
,,Cerveza Club,8,6000,9"""
    ),
}

if btn_ejecutar:
    if not api_key:
        st.error("⚠️ No se detectó la clave GEMINI_API_KEY en Secrets de Streamlit Cloud.")
        st.stop()

    try:
        if modo_entrada == "Subir archivo (CSV, Excel, JSON)":
            if archivo_subido is None:
                st.warning("⚠️ Por favor sube un archivo CSV, Excel o JSON primero.")
                st.stop()
            datos_json, df_vista = procesar_archivo_subido(archivo_subido, archivo_subido.name)
            nombre_base = archivo_subido.name
        else:
            nombre_base, contenido_csv = DATASETS_DEMO[escenario_demo]
            datos_json, df_vista = procesar_archivo_subido(BytesIO(contenido_csv.encode("utf-8")), nombre_base)

        with st.expander(f"👀 Vista previa del dataset ingestado: `{nombre_base}` ({len(df_vista)} filas)", expanded=False):
            st.dataframe(df_vista.head(15), use_container_width=True)

        client = genai.Client(api_key=api_key)
        with st.status("🤖 Ejecutando cadena secuencial de agentes...", expanded=True) as status:
            st.write("🔍 **Agente 1 (Auditor Agnóstico):** Perfilando esquema y detectando nulos/anomalías...")
            st.write("📊 **Agente 2 (Analista Estadístico):** Calculando correlaciones, picos y categorías...")
            st.write("🧭 **Agente 3 (Director de Operaciones):** Contextualizando hallazgos en Tardes Caleñas...")
            st.write("📑 **Agente 4 & 4B (BI y Visualización):** Redactando informe ejecutivo y gráficos...")
            resultados = ejecutar_flujo_agentes(client, datos_json)
            figuras = crear_figuras_matplotlib(resultados["spec_visual"])
            status.update(label="✅ ¡Análisis multiagente completado con éxito!", state="complete", expanded=False)

        tab1, tab2, tab3 = st.tabs([
            "📋 Informe Ejecutivo",
            "📈 Gráficos Recomendados",
            "🔬 Trazabilidad de Payloads (Auditoría)",
        ])

        with tab1:
            st.markdown(resultados["informe_final"])
            st.divider()
            reporte_html = generar_html_ejecutivo(resultados, figuras, nombre_base)
            st.download_button(
                label="⬇️ Descargar Informe Ejecutivo Completo (.html)",
                data=reporte_html.encode("utf-8"),
                file_name=f"Informe_Tardes_Calenas_{os.path.splitext(nombre_base)[0]}.html",
                mime="text/html",
            )

        with tab2:
            if figuras:
                cols = st.columns(len(figuras))
                for idx, item in enumerate(figuras):
                    with cols[idx]:
                        st.subheader(item["titulo"])
                        st.pyplot(item["fig"])
                        st.info(f"**Decisión que respalda:** {item['decision']}")
            else:
                st.info("No se encontraron suficientes series numéricas válidas en este archivo para generar gráficos.")

        with tab3:
            st.subheader("1️⃣ Payload 1: Agente 1 (Auditor) → Agente 2")
            st.json(json.loads(resultados["payload_1"]))
            st.subheader("2️⃣ Payload 2: Agente 2 (Estadístico) → Agente 3")
            st.json(json.loads(resultados["payload_2"]))
            st.subheader("3️⃣ Payload 3: Agente 3 (Negocio) → Agente 4")
            st.markdown(resultados["payload_3"])

    except Exception as e:
        st.error(f"❌ Ocurrió un error durante la ejecución: {e}")
else:
    st.info("👈 Elige un archivo o escenario de prueba en el menú izquierdo y haz clic en **Ejecutar Red Multiagente**.")
