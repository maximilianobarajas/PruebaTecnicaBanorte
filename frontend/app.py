import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path

st.set_page_config(
    page_title="BanFinal GenAI Dashboard",
    page_icon="B",
    layout="wide",
    initial_sidebar_state="expanded",
)

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f1c3a 0%, #1a2e58 100%);
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stRadio label { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] hr { border-color: #2d4a7a; }

/* ---- Metric cards ---- */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    border-left: 4px solid #1a56db;
    margin-bottom: 0.75rem;
}
.metric-card.green  { border-left-color: #0e9f6e; }
.metric-card.orange { border-left-color: #d97706; }
.metric-card.red    { border-left-color: #dc2626; }
.metric-card.purple { border-left-color: #7c3aed; }
.metric-card h3 { margin: 0; font-size: 0.78rem; color: #64748b; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
.metric-card p  { margin: 0.2rem 0 0 0; font-size: 1.9rem; font-weight: 700; color: #0f172a; line-height: 1; }
.metric-card small { font-size: 0.75rem; color: #94a3b8; }

/* ---- Status pills ---- */
.pill { display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: 0.78rem; font-weight: 600; }
.pill-ok      { background: #dcfce7; color: #166534; }
.pill-warn    { background: #fef9c3; color: #92400e; }
.pill-error   { background: #fee2e2; color: #991b1b; }
.pill-info    { background: #e0f2fe; color: #075985; }
.pill-purple  { background: #f3e8ff; color: #6b21a8; }
.pill-cache   { background: #ecfdf5; color: #065f46; }

/* ---- Tool badge ---- */
.tool-badge {
    display: inline-block;
    background: #1e1b4b;
    color: #a5b4fc;
    padding: 3px 10px;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.02em;
}

/* ---- Chat bubbles ---- */
.user-turn { display: flex; justify-content: flex-end; margin: 0.5rem 0; }
.user-bubble {
    background: linear-gradient(135deg, #1a56db, #2563eb);
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1.1rem;
    max-width: 72%;
    font-size: 0.95rem;
    line-height: 1.5;
    box-shadow: 0 2px 8px rgba(26,86,219,0.25);
}
.assistant-turn { display: flex; justify-content: flex-start; margin: 0.5rem 0; }
.assistant-bubble {
    background: white;
    border-radius: 18px 18px 18px 4px;
    padding: 0.75rem 1.1rem;
    max-width: 85%;
    font-size: 0.95rem;
    line-height: 1.5;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    border: 1px solid #e2e8f0;
}
.oos-banner {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    color: #92400e;
    font-size: 0.85rem;
    margin-top: 0.4rem;
}

/* ---- Session ID chip ---- */
.session-chip {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 4px 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #475569;
}

/* ---- Page title ---- */
.page-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.25rem;
}
.page-subtitle { font-size: 0.92rem; color: #64748b; margin-bottom: 1.5rem; }

/* ---- Config panel ---- */
.config-panel {
    background: white;
    border-radius: 12px;
    padding: 1.25rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    border: 1px solid #e2e8f0;
    margin-bottom: 1rem;
}

/* ---- Query result card ---- */
.query-card {
    background: #fafbff;
    border: 1px solid #e0e7ff;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.5rem 0;
}
.query-card-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.6rem;
}

/* ---- Streamlit override fixes ---- */
div[data-testid="stChatMessage"] { background: transparent !important; }
div.stButton > button { border-radius: 8px; font-weight: 600; }
div.stButton > button:first-child {
    background: #1a56db;
    color: white;
    border: none;
}
div.stButton > button:first-child:hover { background: #1d4ed8; }

/* ---- Confidence color ---- */
.conf-high { color: #059669; font-weight: 600; }
.conf-mid  { color: #d97706; font-weight: 600; }
.conf-low  { color: #dc2626; font-weight: 600; }

div[data-testid="metric-container"] {
    background: white;
    border-radius: 10px;
    padding: 1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07);
}
</style>
"""

st.markdown(STYLES, unsafe_allow_html=True)


def get_api_url() -> str:
    return st.session_state.get("api_url", "http://localhost:8000")


def api_get(path: str) -> tuple[dict | None, str | None]:
    try:
        r = requests.get(f"{get_api_url()}{path}", timeout=30)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "No se pudo conectar con la API. Verifica que el servidor este corriendo."
    except requests.exceptions.Timeout:
        return None, "La solicitud expiro (timeout 30s)."
    except requests.exceptions.HTTPError as e:
        try:
            detail = r.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, f"Error {r.status_code}: {detail}"
    except Exception as e:
        return None, f"Error inesperado: {str(e)}"


def api_post(path: str, payload: dict, timeout: int = 600) -> tuple[dict | None, str | None]:
    try:
        r = requests.post(f"{get_api_url()}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "No se pudo conectar con la API. Verifica que el servidor este corriendo."
    except requests.exceptions.Timeout:
        return None, f"La solicitud expiro (timeout {timeout}s)."
    except requests.exceptions.HTTPError as e:
        try:
            detail = r.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, f"Error {r.status_code}: {detail}"
    except Exception as e:
        return None, f"Error inesperado: {str(e)}"


def api_delete(path: str) -> tuple[dict | None, str | None]:
    try:
        r = requests.delete(f"{get_api_url()}{path}", timeout=15)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "No se pudo conectar con la API."
    except requests.exceptions.HTTPError as e:
        try:
            detail = r.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, f"Error {r.status_code}: {detail}"
    except Exception as e:
        return None, f"Error inesperado: {str(e)}"


def conf_html(value: float) -> str:
    pct = f"{value:.1%}"
    if value >= 0.8:
        return f'<span class="conf-high">{pct}</span>'
    elif value >= 0.6:
        return f'<span class="conf-mid">{pct}</span>'
    return f'<span class="conf-low">{pct}</span>'


def render_query_result(query: dict) -> None:
    tool = query["tool_name"]
    data = query["data"]
    cols = query["columns"]
    row_count = query["row_count"]

    st.markdown(
        f'<div class="query-card-header">'
        f'<span class="tool-badge">{tool}</span>'
        f'<span class="pill pill-info">{row_count} filas</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Parametros de consulta"):
        st.json(query["parameters"])

    if not data:
        st.info("La consulta no retorno datos para los parametros especificados.")
        return

    df = pd.DataFrame(data)

    if tool == "get_summary_statistics":
        row = data[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total transacciones", f"{row.get('total_transactions', 0):,}")
        c2.metric("Monto total", f"${row.get('total_amount', 0):,.2f}")
        c3.metric("Confianza promedio", f"{row.get('avg_confidence', 0):.1%}")
        c4.metric("Merchants unicos", row.get("unique_merchants", 0))
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Monto promedio", f"${row.get('avg_amount', 0):,.2f}")
        c6.metric("Baja confianza", row.get("low_confidence_count", 0))
        c7.metric("Categorias unicas", row.get("unique_categories", 0))
        c8.metric("Rango de fechas", f"{str(row.get('date_range_start', ''))[:10]} — {str(row.get('date_range_end', ''))[:10]}")
        return

    if tool in ("aggregate_by_column", "get_top_n_entities"):
        x_col = df.columns[1]
        y_col = df.columns[0]
        fig = px.bar(
            df, x=x_col, y=y_col, orientation="h",
            color=x_col,
            color_continuous_scale="Blues",
            height=max(280, len(df) * 44),
            template="plotly_white",
        )
        fig.update_layout(
            showlegend=False,
            margin=dict(l=0, r=0, t=20, b=0),
            coloraxis_showscale=False,
            yaxis_title="",
            xaxis_title=x_col,
        )
        fig.update_traces(texttemplate="%{x:,.2f}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Ver datos completos"):
            st.dataframe(df, use_container_width=True, hide_index=True)
        return

    if tool == "get_column_distribution":
        cat_col = df.columns[0]
        val_col = df.columns[1]
        fig = px.pie(
            df, names=cat_col, values=val_col,
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.4,
            template="plotly_white",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=320)
        fig.update_traces(textposition="outside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Ver datos completos"):
            st.dataframe(df, use_container_width=True, hide_index=True)
        return

    if tool == "analyze_by_time_period":
        x_col = df.columns[0]
        y_col = df.columns[1]
        fig = px.bar(
            df, x=x_col, y=y_col,
            color_discrete_sequence=["#1a56db"],
            template="plotly_white",
            height=300,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Ver datos completos"):
            st.dataframe(df, use_container_width=True, hide_index=True)
        return

    if tool == "get_low_confidence_transactions":
        def color_confidence(val):
            if isinstance(val, float):
                if val >= 0.8:
                    return "color: #059669; font-weight: 600"
                elif val >= 0.6:
                    return "color: #d97706; font-weight: 600"
                return "color: #dc2626; font-weight: 600"
            return ""

        styled = df.style.applymap(color_confidence, subset=["confidence"])
        st.dataframe(styled, use_container_width=True, hide_index=True, height=min(500, len(df) * 38 + 40))
        return

    st.dataframe(df, use_container_width=True, hide_index=True, height=min(500, len(df) * 38 + 40))


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
                <div style="font-size:2rem; font-weight:800; color:#93c5fd; letter-spacing:-1px;">BanFinal</div>
                <div style="font-size:0.8rem; color:#64748b; margin-top:2px;">GenAI Transaction Processor</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navegacion",
            options=[
                "Chat Analitico",
                "Estandarizar Dataset",
                "Evaluacion de Calidad",
                "Explorar Dataset",
                "Recargar Dataset",
                "Health Check",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown('<div style="font-size:0.75rem; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;">Configuracion</div>', unsafe_allow_html=True)
        api_url = st.text_input(
            "URL de la API",
            value=st.session_state.get("api_url", "http://localhost:8000"),
            label_visibility="collapsed",
            placeholder="http://localhost:8000",
        )
        st.session_state["api_url"] = api_url
        st.caption(api_url)

        st.markdown("---")
        if page == "Chat Analitico":
            st.markdown('<div style="font-size:0.75rem; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;">Sesion activa</div>', unsafe_allow_html=True)
            sid = st.session_state.get("session_id")
            if sid:
                st.markdown(
                    f'<div class="session-chip" style="word-break:break-all;">{sid}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Nueva sesion", use_container_width=True):
                    st.session_state["session_id"] = None
                    st.session_state["chat_messages"] = []
                    st.rerun()
                if st.button("Eliminar sesion en servidor", use_container_width=True):
                    _, err = api_delete(f"/api/v1/chat/{sid}")
                    st.session_state["session_id"] = None
                    st.session_state["chat_messages"] = []
                    if err:
                        st.error(err)
                    else:
                        st.success("Sesion eliminada.")
                    st.rerun()
            else:
                st.caption("Sin sesion activa. Envia un mensaje para comenzar.")

        st.markdown("---")
        st.markdown(
            '<div style="font-size:0.7rem; color:#475569; text-align:center;">Arquitectura Hexagonal<br>OpenAI · FastAPI · Redis · Pandas</div>',
            unsafe_allow_html=True,
        )
    return page


def page_chat():
    st.markdown('<div class="page-title">Chat Analitico</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Haz preguntas en lenguaje natural sobre el dataset estandarizado. El agente ejecutara consultas reales sobre los datos.</div>', unsafe_allow_html=True)

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    dataset_col, model_col = st.columns([3, 1])
    with dataset_col:
        dataset_path = st.text_input(
            "Path del dataset estandarizado",
            value="standardized_output.csv",
            help="Ruta al CSV generado por la estandarizacion",
        )
    with model_col:
        show_raw = st.checkbox("Ver JSON de respuesta", value=False)

    history = st.session_state["chat_messages"]

    chat_container = st.container()
    with chat_container:
        if not history:
            st.markdown(
                """
                <div style="text-align:center; padding: 3rem 1rem; color:#94a3b8;">
                    <div style="font-size:3rem; margin-bottom:0.5rem; opacity:0.4;">&#9707;</div>
                    <div style="font-size:1rem; font-weight:500;">Comienza la conversacion</div>
                    <div style="font-size:0.85rem; margin-top:0.4rem;">
                        Ejemplos: "Cuanto se gasto por categoria?",
                        "Cuales son los merchants mas frecuentes?",
                        "Que transacciones tienen baja confianza?"
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for msg in history:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant"):
                    if msg.get("is_out_of_scope"):
                        st.markdown(
                            '<div class="oos-banner">Esta pregunta esta fuera del alcance del dataset. Solo puedo responder preguntas sobre las transacciones estandarizadas.</div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(msg["content"])

                    queries = msg.get("queries_executed", [])
                    if queries:
                        st.markdown("---")
                        for i, query in enumerate(queries):
                            st.markdown(
                                f"**Consulta {i+1} ejecutada**",
                            )
                            render_query_result(query)

                    cols_meta = st.columns([2, 1])
                    with cols_meta[1]:
                        if msg.get("session_id"):
                            st.markdown(
                                f'<div style="text-align:right;"><span class="session-chip">{msg["session_id"][:8]}...</span></div>',
                                unsafe_allow_html=True,
                            )

                    if show_raw and msg.get("raw"):
                        with st.expander("JSON completo de la respuesta"):
                            st.json(msg["raw"])

    user_input = st.chat_input("Escribe tu pregunta sobre el dataset...")
    if user_input:
        st.session_state["chat_messages"].append({
            "role": "user",
            "content": user_input,
        })

        payload = {
            "message": user_input,
            "session_id": st.session_state.get("session_id"),
            "dataset_path": dataset_path,
        }

        with st.spinner("Consultando al agente..."):
            data, err = api_post("/api/v1/chat", payload, timeout=120)

        if err:
            st.session_state["chat_messages"].append({
                "role": "assistant",
                "content": f"Error al consultar la API: {err}",
                "queries_executed": [],
                "is_out_of_scope": False,
                "raw": None,
            })
        else:
            st.session_state["session_id"] = data["session_id"]
            st.session_state["chat_messages"].append({
                "role": "assistant",
                "content": data["answer"],
                "queries_executed": data.get("queries_executed", []),
                "is_out_of_scope": data.get("is_out_of_scope", False),
                "session_id": data["session_id"],
                "raw": data,
            })

        st.rerun()

    if history:
        example_questions = [
            "Cuanto se gasto en total por categoria?",
            "Cuales son los 5 merchants mas frecuentes?",
            "Que transacciones tienen confianza menor a 0.6?",
            "Como se distribuyen las transacciones por canal?",
            "Cual es el gasto promedio por pais?",
            "Muestra el gasto total por mes",
        ]
        with st.expander("Preguntas de ejemplo"):
            cols = st.columns(3)
            for i, q in enumerate(example_questions):
                with cols[i % 3]:
                    if st.button(q, key=f"example_{i}", use_container_width=True):
                        st.session_state["chat_messages"].append({
                            "role": "user",
                            "content": q,
                        })
                        payload = {
                            "message": q,
                            "session_id": st.session_state.get("session_id"),
                            "dataset_path": dataset_path,
                        }
                        with st.spinner("Consultando..."):
                            data, err = api_post("/api/v1/chat", payload, timeout=120)
                        if err:
                            st.session_state["chat_messages"].append({
                                "role": "assistant",
                                "content": f"Error: {err}",
                                "queries_executed": [],
                                "is_out_of_scope": False,
                            })
                        else:
                            st.session_state["session_id"] = data["session_id"]
                            st.session_state["chat_messages"].append({
                                "role": "assistant",
                                "content": data["answer"],
                                "queries_executed": data.get("queries_executed", []),
                                "is_out_of_scope": data.get("is_out_of_scope", False),
                                "session_id": data["session_id"],
                                "raw": data,
                            })
                        st.rerun()


def page_standardize():
    st.markdown('<div class="page-title">Estandarizar Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Procesa el CSV de entrada con el LLM para generar descripciones estandarizadas. Los resultados se cachean en Redis automaticamente.</div>', unsafe_allow_html=True)

    with st.form("standardize_form"):
        st.markdown("**Rutas de archivo**")
        c1, c2 = st.columns(2)
        input_path = c1.text_input("CSV de entrada", value="Dataset_GenAI_reto1.csv")
        output_path = c2.text_input("CSV de salida", value="standardized_output.csv")

        st.markdown("**Configuracion de procesamiento**")
        c3, c4 = st.columns(2)
        batch_size = c3.slider(
            "Tamano de lote (batch_size)",
            min_value=1, max_value=50, value=10,
            help="Numero de transacciones procesadas por grupo antes de un nuevo ciclo de asyncio.gather",
        )
        concurrency = c4.slider(
            "Concurrencia maxima (semaphore)",
            min_value=1, max_value=20, value=5,
            help="Maximo de llamadas simultaneas a la API de OpenAI. Valores altos son mas rapidos pero pueden exceder rate limits.",
        )

        st.markdown("---")
        c_info = st.columns(3)
        c_info[0].info(f"Lotes estimados: {310 // batch_size + (1 if 310 % batch_size else 0)}")
        c_info[1].info(f"Peticiones paralelas max: {concurrency}")
        c_info[2].info("Segundo run usa 100% cache")

        submitted = st.form_submit_button("Ejecutar estandarizacion", use_container_width=True)

    if submitted:
        payload = {
            "input_path": input_path,
            "output_path": output_path,
            "batch_size": batch_size,
            "concurrency": concurrency,
        }

        progress_placeholder = st.empty()
        with progress_placeholder:
            with st.spinner("Procesando transacciones... (puede tomar varios minutos en la primera ejecucion)"):
                start = datetime.now()
                data, err = api_post("/api/v1/standardize", payload, timeout=900)
                elapsed = (datetime.now() - start).total_seconds()

        if err:
            st.error(f"Error: {err}")
            return

        st.success(f"Estandarizacion completada en {elapsed:.1f}s")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total registros", data["total"])
        c2.metric("Procesados", data["processed"])
        c3.metric("Desde cache", data["cached"],
                  delta=f"{data['cached']/max(data['total'],1)*100:.0f}%",
                  delta_color="off")
        c4.metric("Fallidos", data["failed"],
                  delta_color="inverse")

        bar_data = pd.DataFrame({
            "Origen": ["Cache Redis", "API OpenAI", "Fallidos"],
            "Cantidad": [
                data["cached"],
                data["processed"] - data["cached"],
                data["failed"],
            ],
        })
        fig = px.bar(
            bar_data, x="Origen", y="Cantidad",
            color="Origen",
            color_discrete_map={
                "Cache Redis": "#059669",
                "API OpenAI": "#1a56db",
                "Fallidos": "#dc2626",
            },
            template="plotly_white",
            height=280,
            text="Cantidad",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, margin=dict(t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)

        if data.get("failed_ids"):
            with st.expander(f"IDs fallidos ({len(data['failed_ids'])})"):
                st.code("\n".join(data["failed_ids"]))

        st.info(f"Dataset guardado en: **{data['output_path']}** y cargado en memoria del servidor.")


def page_quality():
    st.markdown('<div class="page-title">Evaluacion de Calidad</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Mide la calidad de la estandarizacion mediante muestreo estadistico y re-evaluacion con LLM como juez.</div>', unsafe_allow_html=True)

    with st.form("quality_form"):
        c1, c2 = st.columns([3, 1])
        output_path = c1.text_input("CSV estandarizado", value="standardized_output.csv")
        sample_size = c2.slider("Tamano de muestra", min_value=5, max_value=200, value=30)

        st.caption(f"Se evaluara con LLM una sub-muestra de hasta 10 registros para el score de calidad. El resto de metricas son estadisticas sobre los {sample_size} registros muestreados.")

        submitted = st.form_submit_button("Evaluar calidad", use_container_width=True)

    if submitted:
        payload = {"output_path": output_path, "sample_size": sample_size}

        with st.spinner("Evaluando calidad... el LLM re-evalua cada estandarizacion."):
            start = datetime.now()
            data, err = api_post("/api/v1/standardize/quality", payload, timeout=300)
            elapsed = (datetime.now() - start).total_seconds()

        if err:
            st.error(f"Error: {err}")
            return

        st.success(f"Evaluacion completada en {elapsed:.1f}s sobre {data['sample_size']} registros")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Confianza promedio", f"{data['avg_confidence']:.1%}")
        c2.metric("Score LLM-juez", f"{data['avg_llm_quality_score']:.1%}")
        c3.metric("Baja confianza", data["low_confidence_count"],
                  help=f"Registros con confidence < {data['low_confidence_threshold']}")
        c4.metric("% Baja confianza", f"{data['pct_low_confidence']:.1f}%",
                  delta_color="inverse")

        st.markdown("---")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("**Distribucion por categoria**")
            cat_df = pd.DataFrame(
                list(data["category_distribution"].items()),
                columns=["Categoria", "Cantidad"],
            ).sort_values("Cantidad", ascending=False)
            fig = px.bar(
                cat_df, x="Cantidad", y="Categoria", orientation="h",
                color="Cantidad", color_continuous_scale="Blues",
                template="plotly_white", height=350,
                text="Cantidad",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=0, r=0, t=10, b=0),
                yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.markdown("**Percentiles de confianza**")
            p = data["confidence_percentiles"]
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=data["avg_confidence"] * 100,
                delta={"reference": 80},
                title={"text": "Confianza promedio (%)", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar": {"color": "#1a56db"},
                    "steps": [
                        {"range": [0, 60], "color": "#fee2e2"},
                        {"range": [60, 80], "color": "#fef9c3"},
                        {"range": [80, 100], "color": "#dcfce7"},
                    ],
                    "threshold": {
                        "line": {"color": "#0f172a", "width": 2},
                        "thickness": 0.75,
                        "value": 80,
                    },
                },
            ))
            gauge_fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10))
            st.plotly_chart(gauge_fig, use_container_width=True)

            st.markdown("**Percentiles**")
            p_df = pd.DataFrame({
                "Percentil": ["P25", "P50 (mediana)", "P75"],
                "Confidence": [p["p25"], p["p50"], p["p75"]],
            })
            p_df["Barra"] = p_df["Confidence"]
            for _, row in p_df.iterrows():
                pct_val = row["Confidence"]
                color = "#059669" if pct_val >= 0.8 else ("#d97706" if pct_val >= 0.6 else "#dc2626")
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:0.75rem;margin:0.3rem 0;">'
                    f'<span style="font-size:0.8rem;color:#64748b;width:90px;">{row["Percentil"]}</span>'
                    f'<div style="flex:1;background:#e2e8f0;border-radius:99px;height:10px;">'
                    f'<div style="width:{pct_val*100:.0f}%;background:{color};height:10px;border-radius:99px;"></div></div>'
                    f'<span style="font-size:0.85rem;font-weight:600;color:{color};width:50px;">{pct_val:.1%}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


def page_explore():
    st.markdown('<div class="page-title">Explorar Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Navega, filtra y visualiza el dataset estandarizado directamente desde el archivo CSV.</div>', unsafe_allow_html=True)

    file_path = st.text_input("Ruta del archivo CSV", value="standardized_output.csv")

    if not Path(file_path).exists():
        parent = Path.cwd()
        alt = parent / file_path
        if alt.exists():
            file_path = str(alt)
        else:
            st.warning(f"Archivo no encontrado: {file_path}. Ejecuta la estandarizacion primero.")
            return

    try:
        df = pd.read_csv(file_path, parse_dates=["fecha"])
    except Exception as e:
        st.error(f"Error al leer el archivo: {e}")
        return

    st.success(f"{len(df):,} registros cargados")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transacciones", f"{len(df):,}")
    c2.metric("Monto total", f"${df['monto'].sum():,.2f}")
    c3.metric("Confianza promedio", f"{df['confidence'].mean():.1%}")
    c4.metric("Merchants unicos", df["merchant_estandarizado"].nunique())

    st.markdown("---")

    with st.expander("Filtros", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        categorias = ["Todas"] + sorted(df["categoria"].dropna().unique().tolist())
        canales = ["Todos"] + sorted(df["canal"].dropna().unique().tolist())
        paises = ["Todos"] + sorted(df["pais"].dropna().unique().tolist())

        cat_sel = f1.selectbox("Categoria", categorias)
        can_sel = f2.selectbox("Canal", canales)
        pai_sel = f3.selectbox("Pais", paises)
        conf_min = f4.slider("Confidence minimo", 0.0, 1.0, 0.0, 0.05)

    filtered = df.copy()
    if cat_sel != "Todas":
        filtered = filtered[filtered["categoria"] == cat_sel]
    if can_sel != "Todos":
        filtered = filtered[filtered["canal"] == can_sel]
    if pai_sel != "Todos":
        filtered = filtered[filtered["pais"] == pai_sel]
    filtered = filtered[filtered["confidence"] >= conf_min]

    st.markdown(f"**{len(filtered):,} registros filtrados**")

    tab1, tab2, tab3, tab4 = st.tabs(["Tabla", "Por Categoria", "Por Canal y Pais", "Confianza"])

    with tab1:
        display_cols = [
            "id_transaccion", "descripcion_original", "merchant_estandarizado",
            "categoria", "monto", "canal", "pais", "confidence", "fecha",
        ]
        existing_cols = [c for c in display_cols if c in filtered.columns]

        def style_confidence(val):
            if isinstance(val, float):
                if val >= 0.8:
                    return "background-color: #dcfce7; color: #166534;"
                elif val >= 0.6:
                    return "background-color: #fef9c3; color: #92400e;"
                return "background-color: #fee2e2; color: #991b1b;"
            return ""

        styled_df = filtered[existing_cols].style.applymap(style_confidence, subset=["confidence"])
        st.dataframe(styled_df, use_container_width=True, hide_index=True, height=500)

        csv_bytes = filtered.to_csv(index=False).encode()
        st.download_button(
            "Descargar CSV filtrado",
            data=csv_bytes,
            file_name=f"filtrado_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

    with tab2:
        agg_cat = filtered.groupby("categoria").agg(
            monto_total=("monto", "sum"),
            num_transacciones=("id_transaccion", "count"),
            confianza_promedio=("confidence", "mean"),
        ).reset_index().sort_values("monto_total", ascending=False)

        c_left, c_right = st.columns(2)
        with c_left:
            fig = px.bar(
                agg_cat, x="monto_total", y="categoria", orientation="h",
                color="monto_total", color_continuous_scale="Blues",
                template="plotly_white", title="Gasto total por categoria",
                text=agg_cat["monto_total"].apply(lambda x: f"${x:,.0f}"),
                height=350,
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, coloraxis_showscale=False,
                              margin=dict(l=0, r=0, t=40, b=0), yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

        with c_right:
            fig2 = px.pie(
                agg_cat, names="categoria", values="num_transacciones",
                title="Distribucion de transacciones por categoria",
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.35, template="plotly_white", height=350,
            )
            fig2.update_layout(margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(agg_cat, use_container_width=True, hide_index=True)

    with tab3:
        c_left, c_right = st.columns(2)
        with c_left:
            agg_canal = filtered.groupby("canal").agg(
                total=("monto", "sum"),
                count=("id_transaccion", "count"),
            ).reset_index()
            fig3 = px.bar(
                agg_canal, x="canal", y="total",
                color="canal", template="plotly_white",
                title="Gasto total por canal",
                text=agg_canal["total"].apply(lambda x: f"${x:,.0f}"),
                height=320,
            )
            fig3.update_traces(textposition="outside")
            fig3.update_layout(showlegend=False, margin=dict(t=40, b=0))
            st.plotly_chart(fig3, use_container_width=True)

        with c_right:
            agg_pais = filtered.groupby("pais").agg(
                total=("monto", "sum"),
                count=("id_transaccion", "count"),
            ).reset_index()
            fig4 = px.treemap(
                agg_pais, path=["pais"], values="total",
                color="total", color_continuous_scale="Blues",
                title="Gasto por pais", height=320,
            )
            fig4.update_layout(margin=dict(t=40, b=0))
            st.plotly_chart(fig4, use_container_width=True)

        if "fecha" in filtered.columns:
            monthly = filtered.copy()
            monthly["mes"] = monthly["fecha"].dt.to_period("M").astype(str)
            monthly_agg = monthly.groupby("mes")["monto"].sum().reset_index()
            fig5 = px.line(
                monthly_agg, x="mes", y="monto",
                markers=True, template="plotly_white",
                title="Gasto mensual total",
                height=280,
            )
            fig5.update_layout(margin=dict(t=40, b=0))
            st.plotly_chart(fig5, use_container_width=True)

    with tab4:
        c_left, c_right = st.columns(2)
        with c_left:
            fig6 = px.histogram(
                filtered, x="confidence", nbins=20,
                color_discrete_sequence=["#1a56db"],
                template="plotly_white",
                title="Distribucion de confidence scores",
                height=320,
            )
            fig6.add_vline(x=0.7, line_dash="dash", line_color="#dc2626",
                           annotation_text="Umbral 0.7")
            fig6.update_layout(margin=dict(t=40, b=0))
            st.plotly_chart(fig6, use_container_width=True)

        with c_right:
            low_conf = filtered[filtered["confidence"] < 0.7]
            st.markdown(f"**Transacciones de baja confianza: {len(low_conf)}**")
            if not low_conf.empty:
                low_display = low_conf[["id_transaccion", "descripcion_original",
                                        "merchant_estandarizado", "categoria",
                                        "confidence", "explicacion_corta"]].head(20)
                st.dataframe(low_display, use_container_width=True, hide_index=True, height=300)
            else:
                st.success("Ninguna transaccion tiene confidence < 0.7")


def page_reload():
    st.markdown('<div class="page-title">Recargar Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Recarga el dataset estandarizado en memoria del servidor para el agente conversacional. Util si el CSV fue actualizado sin pasar por /standardize.</div>', unsafe_allow_html=True)

    with st.form("reload_form"):
        path = st.text_input("Ruta del CSV estandarizado", value="standardized_output.csv")
        submitted = st.form_submit_button("Recargar en servidor", use_container_width=True)

    if submitted:
        with st.spinner("Cargando dataset..."):
            data, err = api_post("/api/v1/chat/reload-dataset", {"path": path}, timeout=60)

        if err:
            st.error(f"Error: {err}")
            return

        st.success(f"Dataset recargado: **{data['rows_loaded']:,} filas** desde `{data['path']}`")
        st.balloons()


def page_health():
    st.markdown('<div class="page-title">Health Check</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Estado en tiempo real de todos los servicios del backend.</div>', unsafe_allow_html=True)

    if st.button("Actualizar estado", use_container_width=False):
        st.rerun()

    with st.spinner("Consultando servicios..."):
        import time
        start = time.perf_counter()
        data, err = api_get("/health")
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

    if err:
        st.error(f"No se pudo conectar con la API: {err}")
        st.markdown(
            """
            **Pasos para diagnosticar:**
            1. Verifica que el servidor este corriendo: `uvicorn src.infrastructure.api.main:app --port 8000`
            2. Revisa que la URL en la barra lateral sea correcta
            3. Confirma que no haya firewall bloqueando el puerto 8000
            """,
        )
        return

    overall = data.get("status", "unknown")
    color = "#059669" if overall == "healthy" else "#d97706"
    pill_class = "pill-ok" if overall == "healthy" else "pill-warn"

    st.markdown(
        f'<div class="metric-card {"green" if overall == "healthy" else "orange"}" style="display:flex;align-items:center;justify-content:space-between;">'
        f'<div><h3>Estado general</h3><p style="font-size:1.4rem;">{overall.upper()}</p></div>'
        f'<div style="text-align:right;"><span class="pill {pill_class}" style="font-size:0.9rem;">{overall}</span>'
        f'<br><small style="color:#94a3b8;">{latency_ms}ms de latencia</small></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    services = data.get("services", {})
    cols = st.columns(3)

    service_configs = {
        "openai": ("OpenAI API", "ok", "ok -> Conectado y autenticado"),
        "redis": ("Redis Cache", "ok", "ok -> Cache y sesiones operativos"),
        "dataset": ("Dataset en memoria", "loaded", "loaded -> Listo para consultas"),
    }

    for i, (key, (label, ok_val, ok_desc)) in enumerate(service_configs.items()):
        val = services.get(key, "unknown")
        is_ok = val == ok_val
        card_color = "green" if is_ok else "red"
        pill_cls = "pill-ok" if is_ok else "pill-error"
        icon = "OK" if is_ok else "ERROR"

        with cols[i]:
            st.markdown(
                f'<div class="metric-card {card_color}" style="height:120px;">'
                f'<h3>{label}</h3>'
                f'<p style="font-size:1.1rem; margin-top:0.4rem;">'
                f'<span class="pill {pill_cls}">{icon}</span></p>'
                f'<small>{val}</small>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("**Respuesta completa de la API:**")
    st.json(data)

    st.markdown("**Endpoints disponibles:**")
    endpoints = [
        ("POST", "/api/v1/standardize", "Estandarizar dataset CSV"),
        ("POST", "/api/v1/standardize/quality", "Evaluar calidad sobre muestra"),
        ("POST", "/api/v1/chat", "Turno de chat conversacional"),
        ("DELETE", "/api/v1/chat/{session_id}", "Eliminar sesion de Redis"),
        ("POST", "/api/v1/chat/reload-dataset", "Recargar dataset en memoria"),
        ("GET", "/health", "Health check de servicios"),
        ("GET", "/docs", "Swagger UI interactivo"),
        ("GET", "/redoc", "Redoc documentacion"),
    ]
    ep_df = pd.DataFrame(endpoints, columns=["Metodo", "Ruta", "Descripcion"])
    st.dataframe(ep_df, use_container_width=True, hide_index=True)

    st.markdown(
        f'<div style="margin-top:1rem;">'
        f'<a href="{get_api_url()}/docs" target="_blank" style="margin-right:1rem;color:#1a56db;font-weight:600;">Abrir Swagger UI</a>'
        f'<a href="{get_api_url()}/redoc" target="_blank" style="color:#1a56db;font-weight:600;">Abrir Redoc</a>'
        f'</div>',
        unsafe_allow_html=True,
    )


def main():
    page = render_sidebar()

    if page == "Chat Analitico":
        page_chat()
    elif page == "Estandarizar Dataset":
        page_standardize()
    elif page == "Evaluacion de Calidad":
        page_quality()
    elif page == "Explorar Dataset":
        page_explore()
    elif page == "Recargar Dataset":
        page_reload()
    elif page == "Health Check":
        page_health()


if __name__ == "__main__":
    main()
