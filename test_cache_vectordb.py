#!/usr/bin/env python3
"""
Script de prueba para verificar el cache de VectorDB
"""

import time
from rag_nutricion import NutricionRAG


def probar_cache_vectordb():
    print("🧪 Probando sistema de cache de VectorDB...")
    print("=" * 50)
    
    # Primera ejecución - debería crear el vectorstore desde cero
    print("\n🚀 Primera ejecución (creando vectorstore)...")
    start_time = time.time()
    
    rag = NutricionRAG()
    rag.inicializar()
    
    tiempo_primera = time.time() - start_time
    print(f"⏱️ Tiempo primera ejecución: {tiempo_primera:.2f} segundos")
    
    # Hacer una consulta de prueba
    print("\n🔍 Haciendo consulta de prueba...")
    respuesta = rag.consultar("¿Qué información tienes sobre proteínas?")
    print(f"✅ Consulta exitosa: {len(respuesta)} caracteres de respuesta")
    
    # Segunda ejecución - debería usar el cache
    print("\n🚀 Segunda ejecución (usando cache)...")
    start_time = time.time()
    
    rag2 = NutricionRAG()
    rag2.inicializar()
    
    tiempo_segunda = time.time() - start_time
    print(f"⏱️ Tiempo segunda ejecución: {tiempo_segunda:.2f} segundos")
    
    # Hacer otra consulta para verificar que funciona
    print("\n🔍 Haciendo segunda consulta de prueba...")
    respuesta2 = rag2.consultar("¿Qué alimentos tienen hierro?")
    print(f"✅ Segunda consulta exitosa: {len(respuesta2)} caracteres de respuesta")
    
    # Análisis de rendimiento
    print("\n📊 Análisis de rendimiento:")
    print("-" * 30)
    print(f"⏱️ Primera ejecución: {tiempo_primera:.2f}s")
    print(f"⚡ Segunda ejecución: {tiempo_segunda:.2f}s")
    
    if tiempo_primera > tiempo_segunda:
        mejora = ((tiempo_primera - tiempo_segunda) / tiempo_primera) * 100
        print(f"🚀 Mejora de velocidad: {mejora:.1f}%")
        
        if mejora > 50:
            print("✅ Cache funcionando excelentemente!")
        elif mejora > 20:
            print("✅ Cache funcionando bien!")
        else:
            print("⚠️ Mejora marginal, verificar configuración")
    else:
        print("⚠️ No se detectó mejora de velocidad")
    
    print("\n🔍 Para más detalles del cache, ejecuta:")
    print("   python gestionar_cache.py")


if __name__ == "__main__":
    probar_cache_vectordb()
