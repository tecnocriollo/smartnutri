"""
Interfaz web con Streamlit para el sistema RAG de nutrición
"""

import streamlit as st
from rag_nutricion import NutricionRAG
import os


@st.cache_resource
def inicializar_rag():
    """Inicializa el sistema RAG una sola vez"""
    rag = NutricionRAG()
    rag.inicializar()
    return rag


def main():
    st.set_page_config(
        page_title="🥗 SmartNUtri",
        page_icon="🥗",
        layout="wide"
    )
    
    st.title("🥗 Sistema de consulta de Composición de Alimentos basado en GenAI")
    st.markdown("---")
    
    # Sidebar con información
    with st.sidebar:
        st.header("ℹ️ Información")
        st.markdown("""
        Este sistema utiliza:
        - **LangChain** para RAG
        - **Ollama + Qwen3:1.7b** como LLM
        - **ChromaDB** como vectorstore
        - **PyPDF** para procesar PDFs
        
        **Fuente de datos:**
        - Tabla de composición de alimentos (PDF)
        """)
        
        st.header("📝 Ejemplos de preguntas")
        ejemplos = [
            "¿Cuál es el contenido de proteínas en el pollo?",
            "¿Qué alimentos tienen más hierro?",
            "¿Cuáles son las calorías por 100g de arroz?",
            "¿Qué alimentos son ricos en vitamina C?",
            "¿Cuál es la composición nutricional de los huevos?"
        ]
        
        for ejemplo in ejemplos:
            if st.button(ejemplo, key=f"btn_{ejemplo[:20]}"):
                st.session_state.pregunta_input = ejemplo
    
    # Verificar si existe la carpeta inputs y PDFs
    inputs_path = "inputs"
    if not os.path.exists(inputs_path):
        st.error("❌ No se encontró la carpeta 'inputs'")
        return
    
    pdf_files = [f for f in os.listdir(inputs_path) if f.endswith('.pdf')]
    if not pdf_files:
        st.error("❌ No se encontraron archivos PDF en la carpeta 'inputs'")
        return
    
    st.success(f"✅ Archivos PDF encontrados: {', '.join(pdf_files)}")
    
    # Inicializar RAG
    try:
        with st.spinner("🔄 Inicializando sistema RAG... (esto puede tomar unos minutos la primera vez)"):
            rag = inicializar_rag()
        st.success("✅ Sistema RAG inicializado correctamente!")
    except Exception as e:
        st.error(f"❌ Error al inicializar RAG: {e}")
        st.markdown("""
        **Posibles soluciones:**
        1. Asegúrate de que Ollama esté ejecutándose: `ollama serve`
        2. Verifica que el modelo qwen3:1.7b esté instalado: `ollama list`
        3. Si no está instalado: `ollama pull qwen3:1.7b`
        4. Verifica que nomic-embed-text esté disponible: `ollama pull nomic-embed-text`
        """)
        return
    
    # Interfaz principal
    st.header("💬 Haz tu consulta sobre nutrición")
    st.markdown("### Modo de Consulta")
    modo = st.radio("Selecciona el modo:", ["Consulta directa", "Receta (agente ingredientes)"])

    # Input de pregunta
    pregunta_key = "pregunta_input"
    if pregunta_key not in st.session_state:
        st.session_state[pregunta_key] = ""
    # Campos adicionales para modo receta
    receta_key = "receta_input"
    if receta_key not in st.session_state:
        st.session_state[receta_key] = ""

    if modo == "Consulta directa":
        pregunta = st.text_area(
            "Escribe tu pregunta:",
            value=st.session_state[pregunta_key],
            height=100,
            placeholder="Ejemplo: ¿Cuántas calorías tiene el arroz por cada 100 gramos?"
        )
    else:
        col_r1, col_r2 = st.columns([1,1])
        with col_r1:
            receta_nombre = st.text_input(
                "Nombre de la receta:",
                value=st.session_state[receta_key],
                placeholder="Ej: tortilla de papas"
            )
        with col_r2:
            pregunta = st.text_area(
                "Pregunta nutricional sobre la receta:",
                height=100,
                placeholder="Ej: ¿Aporte proteico aproximado de la receta?"
            )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        consultar = st.button("🔍 Consultar", type="primary")
    with col2:
        limpiar = st.button("🗑️ Limpiar")

    if limpiar:
        st.session_state[pregunta_key] = ""
        st.session_state[receta_key] = ""
        st.rerun()

    # Procesar consulta
    if modo == "Consulta directa" and consultar and pregunta.strip():
        try:
            with st.spinner("🤔 Procesando tu consulta..."):
                # Usar consultar_silencioso para obtener respuesta y razonamiento
                resultado = rag.consultar_silencioso(pregunta)
            
            st.markdown("---")
            st.header("💡 Respuesta")
            st.markdown(resultado['respuesta'])
            
            # Mostrar razonamiento opcional si existe
            if resultado['razonamiento'].strip():
                mostrar_razonamiento = st.checkbox(
                    "🧠 Mostrar razonamiento del modelo", 
                    value=False,
                    help="Ver cómo el modelo llegó a esta respuesta"
                )
                
                if mostrar_razonamiento:
                    st.markdown("---")
                    st.subheader("🔍 Razonamiento del modelo")
                    with st.expander("Ver detalles del proceso de razonamiento", expanded=True):
                        st.markdown(f"```\n{resultado['razonamiento']}\n```")
            
            # Guardar en historial
            if "historial" not in st.session_state:
                st.session_state.historial = []
            
            st.session_state.historial.append({
                "pregunta": pregunta,
                "respuesta": resultado['respuesta'],
                "razonamiento": resultado['razonamiento']
            })
            
        except Exception as e:
            st.error(f"❌ Error al procesar la consulta: {e}")
    
    elif consultar and not pregunta.strip():
        st.warning("⚠️ Por favor escribe una pregunta")
    
    # Procesar agente de receta
    if modo == "Receta (agente ingredientes)" and consultar:
        if not receta_nombre.strip():
            st.warning("⚠️ Ingresa el nombre de la receta")
        elif not pregunta.strip():
            st.warning("⚠️ Ingresa la pregunta nutricional")
        else:
            try:
                with st.spinner("🧪 Buscando ingredientes y consultando RAG..."):
                    resultado = rag.consultar_receta(receta_nombre, pregunta)
                st.markdown("---")
                st.header("💡 Respuesta basada en ingredientes de la receta")
                st.markdown(resultado['respuesta'])
                st.subheader("🧾 Ingredientes detectados")
                if resultado.get('ingredientes'):
                    st.markdown(", ".join(resultado['ingredientes']))
                else:
                    st.markdown("No se detectaron ingredientes claramente.")
                if resultado.get('fuentes_busqueda'):
                    with st.expander("🔗 Fuentes de búsqueda"):
                        for url in resultado['fuentes_busqueda'][:10]:
                            st.markdown(f"- {url}")
                if resultado.get('razonamiento','').strip():
                    if st.checkbox("🧠 Mostrar razonamiento del modelo (receta)"):
                        st.code(resultado['razonamiento'])
                if resultado.get('analisis_ingredientes'):
                    analisis = resultado['analisis_ingredientes']
                    if 'error' not in analisis:
                        st.subheader("📊 Resumen nutricional aproximado (por 100g base c/ingrediente)")
                        tot = analisis.get('totales', {})
                        # Eliminar variables no utilizadas
                        metric_map = [
                            ("Energía (kcal)", 'energia_kcal'),
                            ("Proteínas (g)", 'proteinas_g'),
                            ("Grasas (g)", 'grasas_g'),
                            ("Carbs (g)", 'carbohidratos_g'),
                        ]
                        for label, key in metric_map:
                            val = tot.get(key)
                            if val is not None:
                                st.metric(label, f"{val:.1f}")
                        with st.expander("Ver detalle por ingrediente"):
                            for fila in analisis.get('por_ingrediente', []):
                                st.markdown(f"**{fila.get('ingrediente','?').title()}**")
                                linea = []
                                for k,label in [('energia_kcal','kcal'),('proteinas_g','Prot'),('grasas_g','Grasa'),('carbohidratos_g','Carb'),('fibra_g','Fibra')]:
                                    v = fila.get(k)
                                    if v is not None:
                                        linea.append(f"{label}:{v:.1f}")
                                if linea:
                                    st.caption(" | ".join(linea))
                    else:
                        st.info(f"No se pudo generar análisis: {analisis['error']}")
            except Exception as e:
                st.error(f"❌ Error en modo receta: {e}")

    # Mostrar historial
    if "historial" in st.session_state and st.session_state.historial:
        st.markdown("---")
        st.header("📚 Historial de consultas")
        
        for i, item in enumerate(reversed(st.session_state.historial[-5:]), 1):
            with st.expander(f"Consulta {len(st.session_state.historial) - i + 1}: {item['pregunta'][:50]}..."):
                st.markdown(f"**Pregunta:** {item['pregunta']}")
                st.markdown(f"**Respuesta:** {item['respuesta']}")
                
                # Mostrar razonamiento si existe y el usuario lo quiere ver
                if item.get('razonamiento', '').strip():
                    if st.checkbox(
                        "🧠 Mostrar razonamiento", 
                        key=f"historial_razonamiento_{len(st.session_state.historial) - i + 1}",
                        value=False
                    ):
                        st.markdown("**Razonamiento del modelo:**")
                        st.code(item['razonamiento'], language="text")


if __name__ == "__main__":
    main()
