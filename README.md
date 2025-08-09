# 🥗 smartnutri

smartnutri es un sistema de Retrieval-Augmented Generation (RAG) para consultas sobre composición de alimentos, desarrollado con LangChain, Ollama y modelo local `qwen3:1.7b` (ligero y rápido). Añade modo agente para recetas con extracción de ingredientes y análisis nutricional aproximado.

## ⚡ Quickstart (one-liner)
Luego de clonar:
```bash
chmod +x quickstart.sh
./quickstart.sh
```
Si presenta problemas de compilación ejecutar - solo se tendría que hacer una sola vez:
```bash
chmod +x quickstart.sh
./quickstart.sh --system-deps
```

## 📋 Características

- **RAG**: Búsqueda semántica + generación controlada
- **LLM local**: Ollama con `qwen3:1.7b` (configurable)
- **Procesamiento de PDFs**: PyPDF, pdfplumber y OCR (Tesseract) como fallback
- **Cache dual**: OCR + VectorDB (Chroma) para acelerar reinicios
- **Interfaz web Streamlit** con:
  - Modo de consulta directa
  - Modo agente de recetas (busca ingredientes en la web vía DuckDuckGo)
  - Razonamiento del modelo oculto por defecto (toggle opcional)
  - Historial de consultas recientes
  - Análisis nutricional estructurado por ingrediente (JSON -> resumen)
- **Herramientas auxiliares**: scripts de test y gestión de cache

## 🛠️ Requisitos previos

### Ollama y modelos
```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```
Asegúrate de que Ollama esté corriendo: `ollama serve`.

### OCR opcional (solo si hay PDFs escaneados)
```bash
sudo apt install poppler-utils tesseract-ocr tesseract-ocr-spa tesseract-ocr-eng
```

### Datos de composición de alimentos
**IMPORTANTE**: Debes conseguir y colocar tu propio PDF de composición de alimentos en la carpeta `inputs/`.

**Fuente recomendada**: Tabla de Composición de Alimentos del Instituto de Nutrición y Tecnología de los Alimentos (INTA) de la Universidad de Chile:
- Sitio web: [INTA - Universidad de Chile](https://inta.cl/)
- Buscar: "Tabla de Composición de Alimentos"
- También disponible en sitios gubernamentales de nutrición de tu país

**Formatos soportados**: PDF (texto nativo o escaneado), DOCX, TXT

### Python
Python 3.10+ recomendado.

## 🚀 Instalación
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**¡IMPORTANTE!** Coloca tu(s) PDF(s) de composición de alimentos en la carpeta `inputs/`. El repositorio no incluye datos por motivos de licencia.

Sin PDFs en `inputs/`, el sistema mostrará un error al inicializar.

## ▶️ Ejecución
```bash
streamlit run app_streamlit.py
```
Primera ejecución: genera embeddings y vectorstore (puede tardar). Siguientes: uso de cache.

## 🧠 Modo Agente de Recetas
Flujo:
1. Ingresas nombre de receta (ej: "tortilla de papas")
2. El sistema busca en DuckDuckGo fragmentos públicos
3. Heurística extrae ingredientes probables
4. Se construye contexto adicional + pregunta nutricional
5. RAG responde basándose SOLO en la tabla cargada
6. Se intenta mapear cada ingrediente a datos nutricionales (si existen en la tabla)
7. Se muestra suma aproximada de macronutrientes por listado base (no pondera cantidades reales)

Limitaciones: extracción heurística; no interpreta cantidades ni proporciones. Uso educativo.

## 📊 Análisis Nutricional Aproximado
Campos intentados por ingrediente (por 100g):
- Energía kcal
- Proteínas g
- Grasas g
- Carbohidratos g
- Fibra g
- Hierro mg
- Calcio mg
- Vitamina C mg
Solo se suman valores encontrados; los ausentes quedan como null.

## 💾 Cache
- `cache_ocr/`: texto OCR por página
- `chroma_db/` + `cache_vectordb.json`: persistencia embeddings
Limpieza selectiva disponible en la clase `NutricionRAG` o scripts.

## 📂 Estructura
```
inputs/
rag_nutricion.py
app_streamlit.py
requirements.txt
README.md
```

## ✏️ Personalización Rápida
Cambiar modelo:
```python
rag = NutricionRAG(model_name="llama3:instruct")
```
Modificar k en retriever (en `configurar_qa_chain`):
```python
retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})
```

## 🐛 Problemas comunes
| Problema | Solución |
|----------|----------|
| Ollama connection refused | Verifica `ollama serve` |
| No PDFs encontrados | Coloca archivos en `inputs/` |
| OCR lento | Instala poppler + tesseract, o evita PDFs escaneados |
| Respuestas vacías | Asegura que haya texto útil en los PDFs |

## 🔮 Ideas futuras
- NER para ingredientes (spaCy / transformers)
- Cantidades y escalado por porciones
- Exportar análisis a CSV/JSON desde la UI
- Evaluación automática (precision@k, grounding)

## 📝 Licencia
MIT (ajusta si es necesario).

Hecho con 💚 para exploración nutricional responsable.
