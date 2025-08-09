#!/usr/bin/env python3
"""
Utilidad para gestionar el cache del sistema RAG
"""

import shutil
from pathlib import Path
import json
import time
import time


def mostrar_info_cache():
    """Muestra información sobre el cache actual"""
    cache_folder = Path("cache_ocr")
    
    if not cache_folder.exists():
        print("📂 No existe carpeta de cache")
        return
    
    cache_files = list(cache_folder.glob("*.json"))
    
    if not cache_files:
        print("📂 Carpeta de cache vacía")
        return
    
    print(f"📊 Cache encontrado: {len(cache_files)} archivos")
    
    total_size = 0
    total_pages = 0
    
    for cache_file in cache_files:
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            file_size = cache_file.stat().st_size
            pages = len(cache_data.get("documentos", []))
            archivo_original = cache_data.get("archivo", "desconocido")
            
            total_size += file_size
            total_pages += pages
            
            print(f"  📄 {cache_file.name}")
            print(f"     📁 Archivo: {Path(archivo_original).name}")
            print(f"     📖 Páginas: {pages}")
            print(f"     💾 Tamaño: {file_size:,} bytes")
            
        except Exception as e:
            print(f"  ❌ Error leyendo {cache_file.name}: {e}")
    
    print("\n📊 Total:")
    print(f"   📖 Páginas en cache: {total_pages}")
    print(f"   💾 Tamaño total: {total_size:,} bytes ({total_size / 1024 / 1024:.1f} MB)")


def limpiar_cache():
    """Limpia todo el cache"""
    cache_folder = Path("cache_ocr")
    
    if not cache_folder.exists():
        print("📂 No hay cache para limpiar")
        return
    
    try:
        shutil.rmtree(cache_folder)
        print("✅ Cache limpiado completamente")
    except Exception as e:
        print(f"❌ Error limpiando cache: {e}")


def limpiar_cache_archivo(nombre_archivo):
    """Limpia el cache de un archivo específico"""
    cache_folder = Path("cache_ocr")
    
    if not cache_folder.exists():
        print("📂 No hay cache")
        return
    
    encontrado = False
    for cache_file in cache_folder.glob("*.json"):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            archivo_original = cache_data.get("archivo", "")
            if nombre_archivo in archivo_original:
                cache_file.unlink()
                print(f"✅ Cache eliminado para: {Path(archivo_original).name}")
                encontrado = True
        except Exception as e:
            print(f"❌ Error procesando {cache_file.name}: {e}")
    
    if not encontrado:
        print(f"❌ No se encontró cache para: {nombre_archivo}")


def mostrar_info_vectordb():
    """Muestra información sobre el cache de vectorDB"""
    vectordb_folder = Path("chroma_db")
    vectordb_cache_file = Path("cache_vectordb.json")
    
    print("\n🗂️ Cache de VectorDB:")
    
    if not vectordb_folder.exists() and not vectordb_cache_file.exists():
        print("   📂 No existe cache de vectorDB")
        return
    
    # Información de la carpeta vectorDB
    if vectordb_folder.exists():
        folder_size = sum(f.stat().st_size for f in vectordb_folder.rglob('*') if f.is_file())
        file_count = len(list(vectordb_folder.rglob('*')))
        print(f"   📁 Carpeta vectorDB: {file_count} archivos, {folder_size:,} bytes")
    else:
        print("   📁 Carpeta vectorDB: No existe")
    
    # Información del archivo de cache
    if vectordb_cache_file.exists():
        try:
            with open(vectordb_cache_file, 'r', encoding='utf-8') as f:
                cache_info = json.load(f)
            
            timestamp = cache_info.get("timestamp", 0)
            fecha = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))
            
            print("   📄 Info cache:")
            print(f"      📅 Fecha: {fecha}")
            print(f"      🔢 Documentos: {cache_info.get('num_documentos', 'N/A')}")
            print(f"      🤖 Modelo: {cache_info.get('model_name', 'N/A')}")
            print(f"      📝 Chunk size: {cache_info.get('chunk_size', 'N/A')}")
            print(f"      🔗 Overlap: {cache_info.get('chunk_overlap', 'N/A')}")
            
        except Exception as e:
            print(f"   ❌ Error leyendo cache info: {e}")
    else:
        print("   📄 Info cache: No existe")


def limpiar_vectordb_cache():
    """Limpia el cache de vectorDB"""
    import shutil
    vectordb_folder = Path("chroma_db")
    vectordb_cache_file = Path("cache_vectordb.json")
    
    archivos_eliminados = 0
    
    if vectordb_folder.exists():
        shutil.rmtree(vectordb_folder)
        archivos_eliminados += 1
        print("   ✅ Carpeta vectorDB eliminada")
    
    if vectordb_cache_file.exists():
        vectordb_cache_file.unlink()
        archivos_eliminados += 1
        print("   ✅ Archivo de info cache eliminado")
    
    if archivos_eliminados == 0:
        print("   ℹ️ No había cache de vectorDB para limpiar")
    else:
        print(f"   🗑️ Cache de vectorDB limpiado ({archivos_eliminados} elementos)")


def main():
    print("🗃️ Gestor de Cache - Sistema RAG Nutrición")
    print("=" * 50)
    
    while True:
        print("\n📋 Opciones:")
        print("1. 📊 Mostrar información del cache")
        print("2. 🗑️ Limpiar todo el cache")
        print("3. 🗑️ Limpiar cache de archivo específico")
        print("4. 📂 Mostrar información del cache de VectorDB")
        print("5. 🗑️ Limpiar cache de VectorDB")
        print("6. 🚪 Salir")
        
        opcion = input("\n🔢 Selecciona una opción (1-6): ").strip()
        
        if opcion == "1":
            print("\n📊 Información del cache:")
            print("-" * 30)
            mostrar_info_cache()
            
        elif opcion == "2":
            confirmacion = input("\n⚠️ ¿Estás seguro de limpiar todo el cache? (s/N): ").strip().lower()
            if confirmacion in ['s', 'sí', 'si', 'y', 'yes']:
                limpiar_cache()
            else:
                print("❌ Operación cancelada")
                
        elif opcion == "3":
            nombre = input("\n📝 Ingresa parte del nombre del archivo: ").strip()
            if nombre:
                limpiar_cache_archivo(nombre)
            else:
                print("❌ Nombre no válido")
                
        elif opcion == "4":
            mostrar_info_vectordb()
            
        elif opcion == "5":
            confirmacion = input("\n⚠️ ¿Estás seguro de limpiar el cache de VectorDB? (s/N): ").strip().lower()
            if confirmacion in ['s', 'sí', 'si', 'y', 'yes']:
                limpiar_vectordb_cache()
            else:
                print("❌ Operación cancelada")
                
        elif opcion == "6":
            print("👋 ¡Hasta luego!")
            break
            
        else:
            print("❌ Opción no válida")


if __name__ == "__main__":
    main()
