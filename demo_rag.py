"""
Versión de demostración del sistema RAG con datos simulados de composición de alimentos
"""

from rag_nutricion import NutricionRAG
from langchain.schema import Document


class NutricionRAGDemo(NutricionRAG):
    """Versión demo con datos simulados de composición nutricional"""
    
    def cargar_documentos(self):
        """Carga datos simulados de composición de alimentos"""
        print("📋 Cargando datos simulados de composición de alimentos...")
        
        # Datos simulados basados en tablas típicas de composición de alimentos
        datos_alimentos = [
            """
            CEREALES Y DERIVADOS
            
            Arroz blanco cocido (por 100g):
            - Energía: 130 kcal
            - Proteínas: 2.7 g
            - Carbohidratos: 28.2 g
            - Grasas: 0.3 g
            - Fibra: 0.4 g
            - Calcio: 10 mg
            - Hierro: 1.5 mg
            - Magnesio: 25 mg
            - Fósforo: 115 mg
            - Potasio: 115 mg
            - Sodio: 5 mg
            - Zinc: 1.1 mg
            
            Avena (por 100g):
            - Energía: 389 kcal
            - Proteínas: 16.9 g
            - Carbohidratos: 66.3 g
            - Grasas: 6.9 g
            - Fibra: 10.6 g
            - Calcio: 54 mg
            - Hierro: 4.7 mg
            - Magnesio: 177 mg
            - Fósforo: 523 mg
            - Potasio: 429 mg
            - Sodio: 2 mg
            - Zinc: 3.97 mg
            
            Pan blanco (por 100g):
            - Energía: 265 kcal
            - Proteínas: 9.0 g
            - Carbohidratos: 49.4 g
            - Grasas: 3.2 g
            - Fibra: 2.7 g
            - Calcio: 99 mg
            - Hierro: 3.6 mg
            """,
            
            """
            CARNES, AVES Y PESCADOS
            
            Pollo sin piel, cocido (por 100g):
            - Energía: 165 kcal
            - Proteínas: 31.0 g
            - Carbohidratos: 0 g
            - Grasas: 3.6 g
            - Fibra: 0 g
            - Calcio: 15 mg
            - Hierro: 1.3 mg
            - Magnesio: 29 mg
            - Fósforo: 228 mg
            - Potasio: 302 mg
            - Sodio: 82 mg
            - Zinc: 2.13 mg
            
            Carne de res magra (por 100g):
            - Energía: 250 kcal
            - Proteínas: 26.0 g
            - Carbohidratos: 0 g
            - Grasas: 15.0 g
            - Fibra: 0 g
            - Calcio: 18 mg
            - Hierro: 2.9 mg
            - Magnesio: 24 mg
            - Fósforo: 200 mg
            - Potasio: 348 mg
            - Sodio: 72 mg
            - Zinc: 4.8 mg
            
            Salmón (por 100g):
            - Energía: 208 kcal
            - Proteínas: 25.4 g
            - Carbohidratos: 0 g
            - Grasas: 12.4 g
            - Fibra: 0 g
            - Calcio: 59 mg
            - Hierro: 0.8 mg
            - Magnesio: 30 mg
            - Fósforo: 252 mg
            - Potasio: 363 mg
            - Sodio: 59 mg
            - Zinc: 0.64 mg
            """,
            
            """
            LÁCTEOS Y HUEVOS
            
            Leche entera (por 100ml):
            - Energía: 61 kcal
            - Proteínas: 3.2 g
            - Carbohidratos: 4.8 g
            - Grasas: 3.2 g
            - Fibra: 0 g
            - Calcio: 113 mg
            - Hierro: 0.1 mg
            - Magnesio: 10 mg
            - Fósforo: 84 mg
            - Potasio: 150 mg
            - Sodio: 43 mg
            - Zinc: 0.4 mg
            
            Queso cheddar (por 100g):
            - Energía: 403 kcal
            - Proteínas: 24.9 g
            - Carbohidratos: 1.3 g
            - Grasas: 33.1 g
            - Fibra: 0 g
            - Calcio: 721 mg
            - Hierro: 0.7 mg
            - Magnesio: 28 mg
            - Fósforo: 512 mg
            - Potasio: 76 mg
            - Sodio: 621 mg
            - Zinc: 3.1 mg
            
            Huevo entero (por 100g):
            - Energía: 155 kcal
            - Proteínas: 13.0 g
            - Carbohidratos: 1.1 g
            - Grasas: 11.0 g
            - Fibra: 0 g
            - Calcio: 56 mg
            - Hierro: 1.75 mg
            - Magnesio: 12 mg
            - Fósforo: 198 mg
            - Potasio: 138 mg
            - Sodio: 142 mg
            - Zinc: 1.29 mg
            """,
            
            """
            FRUTAS Y VERDURAS
            
            Manzana con piel (por 100g):
            - Energía: 52 kcal
            - Proteínas: 0.3 g
            - Carbohidratos: 13.8 g
            - Grasas: 0.2 g
            - Fibra: 2.4 g
            - Calcio: 6 mg
            - Hierro: 0.12 mg
            - Magnesio: 5 mg
            - Fósforo: 11 mg
            - Potasio: 107 mg
            - Sodio: 1 mg
            - Zinc: 0.04 mg
            - Vitamina C: 4.6 mg
            
            Espinacas crudas (por 100g):
            - Energía: 23 kcal
            - Proteínas: 2.9 g
            - Carbohidratos: 3.6 g
            - Grasas: 0.4 g
            - Fibra: 2.2 g
            - Calcio: 99 mg
            - Hierro: 2.71 mg
            - Magnesio: 79 mg
            - Fósforo: 49 mg
            - Potasio: 558 mg
            - Sodio: 79 mg
            - Zinc: 0.53 mg
            - Vitamina C: 28.1 mg
            
            Naranja (por 100g):
            - Energía: 47 kcal
            - Proteínas: 0.9 g
            - Carbohidratos: 11.8 g
            - Grasas: 0.1 g
            - Fibra: 2.4 g
            - Calcio: 40 mg
            - Hierro: 0.1 mg
            - Magnesio: 10 mg
            - Fósforo: 14 mg
            - Potasio: 181 mg
            - Sodio: 0 mg
            - Zinc: 0.07 mg
            - Vitamina C: 53.2 mg
            
            Brócoli cocido (por 100g):
            - Energía: 34 kcal
            - Proteínas: 2.8 g
            - Carbohidratos: 7.0 g
            - Grasas: 0.4 g
            - Fibra: 2.6 g
            - Calcio: 47 mg
            - Hierro: 0.73 mg
            - Magnesio: 21 mg
            - Fósforo: 67 mg
            - Potasio: 316 mg
            - Sodio: 33 mg
            - Zinc: 0.41 mg
            - Vitamina C: 89.2 mg
            """,
            
            """
            LEGUMBRES Y FRUTOS SECOS
            
            Frijoles negros cocidos (por 100g):
            - Energía: 132 kcal
            - Proteínas: 8.9 g
            - Carbohidratos: 23.0 g
            - Grasas: 0.5 g
            - Fibra: 8.7 g
            - Calcio: 27 mg
            - Hierro: 2.1 mg
            - Magnesio: 70 mg
            - Fósforo: 140 mg
            - Potasio: 355 mg
            - Sodio: 2 mg
            - Zinc: 1.12 mg
            
            Almendras (por 100g):
            - Energía: 579 kcal
            - Proteínas: 21.2 g
            - Carbohidratos: 21.6 g
            - Grasas: 49.9 g
            - Fibra: 12.5 g
            - Calcio: 269 mg
            - Hierro: 3.71 mg
            - Magnesio: 270 mg
            - Fósforo: 481 mg
            - Potasio: 733 mg
            - Sodio: 1 mg
            - Zinc: 3.12 mg
            
            Lentejas cocidas (por 100g):
            - Energía: 116 kcal
            - Proteínas: 9.0 g
            - Carbohidratos: 20.1 g
            - Grasas: 0.4 g
            - Fibra: 7.9 g
            - Calcio: 19 mg
            - Hierro: 3.33 mg
            - Magnesio: 36 mg
            - Fósforo: 180 mg
            - Potasio: 369 mg
            - Sodio: 2 mg
            - Zinc: 1.27 mg
            """
        ]
        
        # Convertir a documentos de LangChain
        documentos = []
        for i, contenido in enumerate(datos_alimentos):
            doc = Document(
                page_content=contenido,
                metadata={"source": "tabla_nutricion_demo", "section": i+1}
            )
            documentos.append(doc)
        
        print(f"✅ Cargados {len(documentos)} secciones de datos nutricionales")
        return documentos


def main():
    """Función principal para la demostración"""
    print("🥗 DEMO - Sistema RAG de Nutrición")
    print("=" * 50)
    print("Esta es una versión de demostración con datos simulados")
    print("de composición de alimentos comunes.")
    print("=" * 50)
    
    # Crear instancia del sistema RAG demo
    rag = NutricionRAGDemo()
    
    try:
        # Inicializar el sistema
        rag.inicializar()
        
        # Preguntas de ejemplo específicas para los datos simulados
        preguntas_ejemplo = [
            "¿Cuántas calorías tiene el arroz blanco por 100g?",
            "¿Qué alimento tiene más proteínas: el pollo o la carne de res?",
            "¿Cuál es el contenido de hierro en las espinacas?",
            "¿Qué alimento es rico en vitamina C?",
            "¿Cuánto calcio tiene la leche?",
            "¿Qué alimento tiene más fibra?"
        ]
        
        print("\n" + "="*50)
        print("EJEMPLOS DE CONSULTAS")
        print("="*50)
        
        for pregunta in preguntas_ejemplo:
            print(f"\n{'-'*50}")
            rag.consultar(pregunta)
            print(f"{'-'*50}")
        
        # Modo interactivo
        print("\n" + "="*50)
        print("MODO INTERACTIVO")
        print("="*50)
        print("Escribe tus preguntas sobre nutrición (escribe 'salir' para terminar)")
        
        while True:
            pregunta = input("\n🥗 Tu pregunta: ").strip()
            
            if pregunta.lower() in ['salir', 'exit', 'quit']:
                print("¡Hasta luego! 👋")
                break
                
            if pregunta:
                try:
                    rag.consultar(pregunta)
                except Exception as e:
                    print(f"❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Error al inicializar el sistema: {e}")


if __name__ == "__main__":
    main()
