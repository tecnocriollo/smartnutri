#!/bin/bash

echo "🚀 Instalando dependencias para el sistema RAG de Nutrición..."

# Crear entorno virtual si no existe
if [ ! -d "venv" ]; then
    echo "📦 Creando entorno virtual..."
    python3 -m venv venv
fi

# Activar entorno virtual
echo "🔄 Activando entorno virtual..."
source venv/bin/activate

# Actualizar pip
echo "⬆️ Actualizando pip..."
pip install --upgrade pip

# Instalar dependencias principales
echo "📚 Instalando LangChain y dependencias..."
pip install langchain==0.1.0
pip install langchain-community==0.0.10

echo "🤖 Instalando integración con Ollama..."
pip install langchain-ollama

echo "📄 Instalando procesador de PDFs..."
pip install pypdf==3.17.4

echo "🗄️ Instalando ChromaDB..."
pip install chromadb==0.4.22

echo "🔧 Instalando utilidades..."
pip install tiktoken python-dotenv

echo "🌐 Instalando Streamlit..."
pip install streamlit

echo "✅ ¡Instalación completada!"
echo ""
echo "📋 Para usar el sistema:"
echo "1. Activa el entorno virtual: source venv/bin/activate"
echo "2. Asegúrate de que Ollama esté corriendo: ollama serve"
echo "3. Ejecuta el sistema: python rag_nutricion.py"
echo "4. O usa la interfaz web: streamlit run app_streamlit.py"
