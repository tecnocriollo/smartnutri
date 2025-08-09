"""
Script de verificación para comprobar que Ollama y los modelos estén disponibles
"""

import requests


def verificar_ollama():
    """Verifica si Ollama está corriendo"""
    try:
        response = requests.get("http://localhost:11434/api/tags")
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, f"Error {response.status_code}"
    except Exception as e:
        return False, str(e)


def verificar_modelo(modelo):
    """Verifica si un modelo específico está disponible"""
    try:
        payload = {
            "model": modelo,
            "prompt": "Hola",
            "stream": False
        }
        response = requests.post(
            "http://localhost:11434/api/generate", 
            json=payload,
            timeout=30
        )
        return response.status_code == 200
    except Exception:
        return False


def main():
    print("🔍 Verificando configuración de Ollama...")
    print("=" * 50)
    
    # Verificar si Ollama está corriendo
    ollama_ok, info = verificar_ollama()
    
    if not ollama_ok:
        print("❌ Ollama no está corriendo o no está disponible")
        print(f"   Error: {info}")
        print("\n💡 Soluciones:")
        print("   1. Instala Ollama: https://ollama.ai")
        print("   2. Inicia Ollama: ollama serve")
        return
    
    print("✅ Ollama está corriendo")
    
    # Mostrar modelos disponibles
    modelos = info.get("models", [])
    print(f"\n📚 Modelos disponibles ({len(modelos)}):")
    for modelo in modelos:
        nombre = modelo.get("name", "")
        print(f"   - {nombre}")
    
    # Verificar modelos necesarios
    modelos_necesarios = ["qwen2.5", "nomic-embed-text"]
    modelos_disponibles = [m.get("name", "").split(":")[0] for m in modelos]
    
    print("\n🎯 Verificando modelos necesarios:")
    
    for modelo in modelos_necesarios:
        if any(modelo in disp for disp in modelos_disponibles):
            print(f"   ✅ {modelo} - Disponible")
            
            # Verificar que funcione
            if verificar_modelo(modelo):
                print(f"      🟢 {modelo} - Funciona correctamente")
            else:
                print(f"      🟡 {modelo} - Disponible pero no responde")
        else:
            print(f"   ❌ {modelo} - No encontrado")
            print(f"      💡 Instalar con: ollama pull {modelo}")
    
    print("\n📁 Verificando archivos PDF...")
    import os
    
    if os.path.exists("inputs"):
        pdf_files = [f for f in os.listdir("inputs") if f.endswith('.pdf')]
        if pdf_files:
            print(f"   ✅ Encontrados {len(pdf_files)} archivos PDF:")
            for pdf in pdf_files:
                print(f"      - {pdf}")
        else:
            print("   ⚠️ No se encontraron archivos PDF en la carpeta 'inputs'")
    else:
        print("   ❌ Carpeta 'inputs' no encontrada")
    
    print(f"\n{'='*50}")
    print("🚀 Estado del sistema:")
    
    if ollama_ok and all(any(modelo in disp for disp in modelos_disponibles) for modelo in modelos_necesarios):
        print("   ✅ Todo listo para usar el sistema RAG")
        print("\n📋 Comandos para ejecutar:")
        print("   python rag_nutricion.py")
        print("   streamlit run app_streamlit.py")
    else:
        print("   ⚠️ Faltan algunos componentes")
        print("   Consulta las instrucciones arriba")


if __name__ == "__main__":
    main()
