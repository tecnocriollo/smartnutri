#!/usr/bin/env python3
"""
Utilidades y configuración para el sistema RAG de nutrición
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import json

def verificar_ollama():
    """Verificar que Ollama esté corriendo y el modelo Qwen2.5 esté disponible"""
    try:
        import subprocess
        
        # Verificar que Ollama esté corriendo
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=10)
        
        if result.returncode != 0:
            print("❌ Ollama no está corriendo o no está instalado")
            print("💡 Ejecuta: ollama serve")
            return False
        
        # Verificar que el modelo Qwen2.5 esté disponible
        models = result.stdout
        if 'qwen2.5' not in models.lower():
            print("❌ El modelo Qwen2.5 no está disponible en Ollama")
            print("💡 Ejecuta: ollama pull qwen2.5")
            return False
        
        print("✅ Ollama y modelo Qwen2.5 disponibles")
        return True
        
    except subprocess.TimeoutExpired:
        print("❌ Timeout al verificar Ollama")
        return False
    except FileNotFoundError:
        print("❌ Ollama no está instalado")
        print("💡 Instala Ollama desde: https://ollama.ai")
        return False
    except Exception as e:
        print(f"❌ Error al verificar Ollama: {e}")
        return False

def verificar_dependencias():
    """Verificar que todas las dependencias estén instaladas"""
    dependencias = [
        'langchain',
        'langchain_community',
        'langchain_ollama',
        'pypdf',
        'faiss',
        'streamlit',
        'sentence_transformers'
    ]
    
    faltantes = []
    
    for dep in dependencias:
        try:
            __import__(dep)
            print(f"✅ {dep}")
        except ImportError:
            print(f"❌ {dep}")
            faltantes.append(dep)
    
    if faltantes:
        print(f"\n💡 Instala las dependencias faltantes:")
        print(f"pip install {' '.join(faltantes)}")
        return False
    
    return True

def estadisticas_vectorstore(path: str = "vectorstore_nutricion"):
    """Mostrar estadísticas del vectorstore"""
    if not os.path.exists(path):
        print(f"❌ No se encontró vectorstore en {path}")
        return
    
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_community.embeddings import HuggingFaceEmbeddings
        
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        
        vectorstore = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
        
        print(f"📊 Estadísticas del Vectorstore:")
        print(f"   📁 Ubicación: {path}")
        print(f"   📄 Número de documentos: {vectorstore.index.ntotal}")
        print(f"   🔢 Dimensión de embeddings: {vectorstore.index.d}")
        
    except Exception as e:
        print(f"❌ Error al cargar vectorstore: {e}")

def limpiar_vectorstore(path: str = "vectorstore_nutricion"):
    """Eliminar vectorstore existente"""
    if os.path.exists(path):
        import shutil
        shutil.rmtree(path)
        print(f"🗑️ Vectorstore eliminado: {path}")
    else:
        print(f"ℹ️ No existe vectorstore en {path}")

def test_consulta_simple():
    """Hacer una consulta de prueba al sistema"""
    try:
        from rag_nutricion import RAGNutricion
        
        print("🧪 Ejecutando test de consulta...")
        rag = RAGNutricion()
        
        # Cargar vectorstore si existe
        if rag.cargar_vectorstore_existente():
            print("✅ Vectorstore cargado")
        else:
            print("🔄 Creando nuevo vectorstore...")
        
        # Test de consulta
        resultado = rag.consultar("¿Qué es una proteína?")
        
        print("\n📝 Test completado:")
        print(f"Pregunta: {resultado['pregunta']}")
        print(f"Respuesta: {resultado['respuesta'][:200]}...")
        print(f"Documentos consultados: {resultado['num_documentos']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error en test: {e}")
        return False

def configuracion_sistema():
    """Mostrar configuración del sistema"""
    print("🔧 Configuración del Sistema RAG:")
    print("="*50)
    
    # Información del directorio
    cwd = os.getcwd()
    print(f"📁 Directorio actual: {cwd}")
    
    # Archivos importantes
    archivos = [
        "inputs/ilide.info-tabla-de-composicion-de-alimentos-18x2.pdf",
        "rag_nutricion.py",
        "app.py",
        "requirements.txt"
    ]
    
    print("\n📄 Archivos del proyecto:")
    for archivo in archivos:
        if os.path.exists(archivo):
            size = os.path.getsize(archivo) / 1024  # KB
            print(f"   ✅ {archivo} ({size:.1f} KB)")
        else:
            print(f"   ❌ {archivo}")
    
    # Verificar Ollama
    print("\n🤖 Estado de Ollama:")
    verificar_ollama()
    
    # Verificar dependencias
    print("\n📦 Dependencias de Python:")
    verificar_dependencias()
    
    # Estadísticas de vectorstore
    print("\n💾 Vectorstore:")
    estadisticas_vectorstore()

def main():
    """Función principal del script de utilidades"""
    import sys
    
    if len(sys.argv) < 2:
        print("🛠️ Utilidades RAG Nutrición")
        print("="*30)
        print("Uso: python utils.py <comando>")
        print("\nComandos disponibles:")
        print("  config     - Mostrar configuración del sistema")
        print("  test       - Ejecutar test de consulta")
        print("  clean      - Limpiar vectorstore")
        print("  stats      - Mostrar estadísticas del vectorstore")
        print("  check      - Verificar dependencias y Ollama")
        return
    
    comando = sys.argv[1].lower()
    
    if comando == "config":
        configuracion_sistema()
    elif comando == "test":
        test_consulta_simple()
    elif comando == "clean":
        limpiar_vectorstore()
    elif comando == "stats":
        estadisticas_vectorstore()
    elif comando == "check":
        print("🔍 Verificando sistema...")
        verificar_ollama()
        verificar_dependencias()
    else:
        print(f"❌ Comando desconocido: {comando}")

if __name__ == "__main__":
    main()
