"""
Script de prueba para verificar OCR con el PDF real
"""

import os
from rag_nutricion import NutricionRAG


def probar_ocr():
    print("🔍 Probando sistema RAG con OCR...")
    print("=" * 50)
    
    # Verificar que existe el PDF
    pdf_path = "inputs/ilide.info-tabla-de-composicion-de-alimentos-18x2.pdf"
    if not os.path.exists(pdf_path):
        print("❌ No se encontró el PDF en la ruta esperada")
        return
    
    print(f"✅ PDF encontrado: {pdf_path}")
    print(f"📁 Tamaño: {os.path.getsize(pdf_path)} bytes")
    
    # Crear instancia RAG
    rag = NutricionRAG()
    
    try:
        print("\n🚀 Iniciando procesamiento con OCR...")
        rag.inicializar()
        
        print("\n✅ Sistema inicializado correctamente!")
        
        # Hacer algunas preguntas de prueba
        preguntas = [
            "¿Qué información nutricional puedes encontrar?",
            "¿Cuáles son las calorías del arroz?",
            "¿Qué alimentos aparecen en la tabla?",
            "Dame información sobre proteínas"
        ]
        
        for pregunta in preguntas:
            print(f"\n{'-'*50}")
            try:
                rag.consultar(pregunta)
                print("✅ Consulta exitosa")
            except Exception as e:
                print(f"❌ Error en consulta: {e}")
            print(f"{'-'*50}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Posibles soluciones:")
        print("1. Verificar que Ollama esté ejecutándose")
        print("2. Verificar que los modelos estén instalados")
        print("3. El PDF puede tomar tiempo en procesarse con OCR")


if __name__ == "__main__":
    probar_ocr()
