"""
Sistema RAG para consultas sobre tabla de composición de alimentos
Utiliza LangChain + Ollama (Qwen2.5) + ChromaDB
"""

# Parche compatibilidad NumPy 2: algunos paquetes legacy usan np.float_
try:
    import numpy as np  # type: ignore
    if not hasattr(np, "float_"):  # NumPy 2 eliminó ciertos alias
        np.float_ = np.float64  # type: ignore[attr-defined]
except Exception:  # pragma: no cover
    pass

from pathlib import Path
from typing import List
import hashlib
import json
import os
import time

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Para compatibilidad con ChromaDB 1.0+, usar langchain-chroma
try:
    from langchain_chroma import Chroma
    USING_NEW_CHROMA = True
except ImportError:
    # Fallback a la versión antigua si langchain-chroma no está disponible
    from langchain_community.vectorstores import Chroma
    USING_NEW_CHROMA = False


class NutricionRAG:
    def __init__(self, pdf_folder: str = "inputs", model_name: str = "qwen3:1.7b"):
        """
        Inicializa el sistema RAG para consultas nutricionales
        
        Args:
            pdf_folder: Carpeta que contiene los PDFs
            model_name: Nombre del modelo de Ollama a usar (por defecto qwen3:1.7b para mejor velocidad)
        """
        self.pdf_folder = Path(pdf_folder)
        self.model_name = model_name
        self.vectorstore = None
        self.qa_chain = None
        
        # Configurar carpetas de cache
        self.cache_folder = Path("cache_ocr")
        self.cache_folder.mkdir(exist_ok=True)
        
        self.vectordb_folder = Path("chroma_db")
        self.vectordb_cache_file = Path("cache_vectordb.json")
        
        # Configurar embeddings y LLM
        try:
            self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
            self.llm = OllamaLLM(
                model=model_name,
                temperature=0.3  # Temperatura ligeramente aumentada para respuestas más naturales
            )
        except Exception as e:
            raise ValueError(f"Error al conectar con Ollama: {e}")
        
        # Configurar el divisor de texto
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
    def cargar_documentos(self) -> List:
        """Carga todos los PDFs de la carpeta inputs con soporte para OCR"""
        documentos = []
        
        print(f"Cargando documentos desde: {self.pdf_folder}")
        
        for archivo_pdf in self.pdf_folder.glob("*.pdf"):
            print(f"Procesando: {archivo_pdf.name}")
            
            # Intentar cargar desde cache primero
            print("   🔍 Verificando cache...")
            docs_validos = self._cargar_desde_cache(archivo_pdf)
            
            if docs_validos:
                print(f"   ✅ Cargado desde cache: {len(docs_validos)} páginas")
                documentos.extend(docs_validos)
                continue
            
            # Si no hay cache, procesar el archivo
            print("   🔄 No hay cache, procesando archivo...")
            
            # 1. Intentar con PyPDFLoader primero (más rápido)
            try:
                print("   🔄 Intentando extracción de texto nativo...")
                loader = PyPDFLoader(str(archivo_pdf))
                docs = loader.load()
                
                for i, doc in enumerate(docs):
                    if doc.page_content.strip() and len(doc.page_content.strip()) > 50:
                        # Agregar método a metadata
                        doc.metadata["method"] = "PyPDF"
                        docs_validos.append(doc)
                        print(f"      ✅ Página {i+1}: {len(doc.page_content)} caracteres")
                
                if docs_validos:
                    print(f"   ✅ Extracción nativa exitosa: {len(docs_validos)} páginas")
                    
            except Exception as e:
                print(f"   ⚠️ Error con PyPDF: {e}")
            
            # 2. Si no hay contenido suficiente, intentar pdfplumber
            if not docs_validos:
                print("   🔄 Intentando con pdfplumber...")
                try:
                    docs_validos = self._cargar_con_pdfplumber(archivo_pdf)
                    if docs_validos:
                        print(f"   ✅ pdfplumber exitoso: {len(docs_validos)} páginas")
                except Exception as e:
                    print(f"   ⚠️ Error con pdfplumber: {e}")
            
            # 3. Si aún no hay contenido, usar OCR
            if not docs_validos:
                print("   🔄 El PDF parece ser de imágenes. Usando OCR...")
                try:
                    docs_validos = self._cargar_con_ocr(archivo_pdf)
                    if docs_validos:
                        print(f"   ✅ OCR exitoso: {len(docs_validos)} páginas")
                except Exception as e:
                    print(f"   ❌ Error con OCR: {e}")
                    print("   💡 Asegúrate de tener tesseract instalado: sudo apt install tesseract-ocr")
                    continue
            
            # Guardar en cache si se procesó exitosamente
            if docs_validos:
                self._guardar_en_cache(archivo_pdf, docs_validos)
                documentos.extend(docs_validos)
            else:
                print(f"   ❌ No se pudo extraer contenido de {archivo_pdf.name}")
            
        print(f"\nTotal de páginas cargadas: {len(documentos)}")
        
        # Mostrar muestra del contenido para debug
        if documentos:
            print("\n📄 Muestra del contenido:")
            sample_content = documentos[0].page_content[:500]
            print(f"Primeras 500 caracteres: {sample_content}...")
        
        return documentos
    
    def _cargar_con_pdfplumber(self, archivo_pdf):
        """Función auxiliar para cargar PDFs con pdfplumber"""
        import pdfplumber
        from langchain.schema import Document
        
        documentos = []
        
        with pdfplumber.open(archivo_pdf) as pdf:
            for i, page in enumerate(pdf.pages):
                texto = page.extract_text()
                if texto and texto.strip() and len(texto.strip()) > 50:
                    doc = Document(
                        page_content=texto,
                        metadata={"source": str(archivo_pdf), "page": i+1, "method": "pdfplumber"}
                    )
                    documentos.append(doc)
                    print(f"      ✅ Página {i+1}: {len(texto)} caracteres")
        
        return documentos
    
    def _cargar_con_ocr(self, archivo_pdf):
        """Función auxiliar para cargar PDFs usando OCR"""
        try:
            from pdf2image import convert_from_path
            import pytesseract
            from langchain.schema import Document
        except ImportError as e:
            raise ImportError(f"Dependencias OCR no instaladas: {e}")
        
        documentos = []
        
        print("      🔍 Convirtiendo PDF a imágenes...")
        
        # Configurar parámetros de OCR para mejor rendimiento
        custom_config = r'--oem 3 --psm 6 -l spa+eng'  # español + inglés
        
        try:
            # Convertir PDF a imágenes
            images = convert_from_path(str(archivo_pdf), dpi=200, fmt='jpeg')
            
            print(f"      📷 {len(images)} páginas convertidas a imágenes")
            
            for i, image in enumerate(images):
                print(f"      🔍 Procesando OCR página {i+1}...")
                
                try:
                    # Aplicar OCR a la imagen
                    texto = pytesseract.image_to_string(image, config=custom_config)
                    
                    # Limpiar y validar texto
                    texto_limpio = self._limpiar_texto_ocr(texto)
                    
                    if texto_limpio and len(texto_limpio.strip()) > 50:
                        doc = Document(
                            page_content=texto_limpio,
                            metadata={
                                "source": str(archivo_pdf), 
                                "page": i+1, 
                                "method": "OCR",
                                "confidence": "auto"
                            }
                        )
                        documentos.append(doc)
                        print(f"         ✅ Página {i+1}: {len(texto_limpio)} caracteres extraídos")
                    else:
                        print(f"         ⚠️ Página {i+1}: poco texto detectado")
                        
                except Exception as e:
                    print(f"         ❌ Error OCR página {i+1}: {e}")
                    continue
                    
        except Exception as e:
            raise Exception(f"Error en conversión PDF a imágenes: {e}")
        
        return documentos
    
    def _limpiar_texto_ocr(self, texto):
        """Limpia y mejora el texto extraído por OCR"""
        if not texto:
            return ""
        
        # Normalizar espacios y saltos de línea
        lineas = []
        for linea in texto.split('\n'):
            linea_limpia = ' '.join(linea.split())  # Normalizar espacios
            if linea_limpia:  # Solo agregar líneas no vacías
                lineas.append(linea_limpia)
        
        # Unir líneas con salto de línea
        texto_limpio = '\n'.join(lineas)
        
        # Filtros adicionales para tablas nutricionales
        # Reemplazar caracteres comunes mal reconocidos
        reemplazos = {
            '|': 'I',  # Barras verticales por I
            '0': 'O',  # Ceros por O cuando sea apropiado en contexto
            'kcal': 'kcal',  # Asegurar unidades
            'mg': 'mg',
            'µg': 'μg',
        }
        
        for viejo, nuevo in reemplazos.items():
            if viejo in texto_limpio:
                # Solo reemplazar en contextos específicos
                texto_limpio = texto_limpio.replace(viejo, nuevo)
        
        return texto_limpio
    
    def _generar_hash_archivo(self, archivo_pdf):
        """Genera un hash único para el archivo PDF basado en su contenido y metadata"""
        # Obtener información del archivo
        stat = os.stat(archivo_pdf)
        archivo_info = f"{archivo_pdf.name}_{stat.st_size}_{stat.st_mtime}"
        
        # Generar hash
        hash_obj = hashlib.md5(archivo_info.encode())
        return hash_obj.hexdigest()
    
    def _obtener_cache_path(self, archivo_pdf):
        """Obtiene la ruta del archivo de cache para un PDF"""
        hash_archivo = self._generar_hash_archivo(archivo_pdf)
        return self.cache_folder / f"{hash_archivo}.json"
    
    def _guardar_en_cache(self, archivo_pdf, documentos):
        """Guarda los documentos procesados en cache"""
        cache_path = self._obtener_cache_path(archivo_pdf)
        
        # Convertir documentos a formato serializable
        cache_data = {
            "archivo": str(archivo_pdf),
            "timestamp": os.path.getmtime(archivo_pdf),
            "documentos": [
                {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in documentos
            ]
        }
        
        try:
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
            print(f"      💾 Cache guardado: {len(documentos)} páginas")
        except Exception as e:
            print(f"      ⚠️ Error guardando cache: {e}")
    
    def _cargar_desde_cache(self, archivo_pdf):
        """Carga documentos desde cache si existe y está actualizado"""
        cache_path = self._obtener_cache_path(archivo_pdf)
        
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            # Verificar que el cache esté actualizado
            archivo_timestamp = os.path.getmtime(archivo_pdf)
            cache_timestamp = cache_data.get("timestamp", 0)
            
            if archivo_timestamp > cache_timestamp:
                print("      ⚠️ Cache desactualizado, reprocesando...")
                return None
            
            # Reconstruir documentos
            from langchain.schema import Document
            documentos = [
                Document(
                    page_content=doc_data["page_content"],
                    metadata=doc_data["metadata"]
                )
                for doc_data in cache_data["documentos"]
            ]
            
            print(f"      ✅ Cache cargado: {len(documentos)} páginas")
            return documentos
            
        except Exception as e:
            print(f"      ⚠️ Error cargando cache: {e}")
            return None
    
    def procesar_documentos(self, documentos: List):
        """Divide los documentos en chunks y crea el vectorstore"""
        print("🔍 Verificando cache de vectorDB...")
        
        # Verificar si podemos reutilizar el vectorstore existente
        if self._vectordb_cache_valido(documentos):
            print("✅ Cargando vectorstore desde cache...")
            try:
                # Para langchain-chroma, usar collection_name en lugar de persist_directory
                self.vectorstore = Chroma(
                    persist_directory=str(self.vectordb_folder),
                    embedding_function=self.embeddings,
                    collection_name="nutrition_docs"
                )
                print("✅ Vectorstore cargado desde cache exitosamente!")
                return
            except Exception as e:
                print(f"⚠️ Error cargando vectorstore desde cache: {e}")
                print("   Regenerando vectorstore...")
        
        # Si no hay cache válido, procesar documentos normalmente
        print("Dividiendo documentos en chunks...")
        chunks = self.text_splitter.split_documents(documentos)
        print(f"Total de chunks creados: {len(chunks)}")
        
        if not chunks:
            raise ValueError("No se pudieron crear chunks de los documentos")
        
        print("Probando conexión con modelo de embeddings...")
        try:
            # Probar que los embeddings funcionen con un texto de prueba
            test_embedding = self.embeddings.embed_query("prueba")
            if not test_embedding or len(test_embedding) == 0:
                raise ValueError("El modelo de embeddings no está generando vectores válidos")
            print(f"✅ Embeddings funcionando correctamente (dimensión: {len(test_embedding)})")
        except Exception as e:
            raise ValueError(f"Error con el modelo de embeddings: {e}")
        
        print("Creando vectorstore con ChromaDB...")
        try:
            # Filtrar chunks vacíos
            chunks_validos = [chunk for chunk in chunks if chunk.page_content.strip()]
            print(f"Chunks válidos después del filtrado: {len(chunks_validos)}")
            
            if not chunks_validos:
                raise ValueError("No hay chunks válidos para procesar")
            
            # Limpiar vectorstore anterior si existe
            import shutil
            if self.vectordb_folder.exists():
                shutil.rmtree(self.vectordb_folder)
            
            # Crear vectorstore con múltiples estrategias de fallback
            self.vectorstore = self._crear_vectorstore_con_fallback(chunks_validos)
            
            # Guardar información del cache
            self._guardar_vectordb_cache_info(documentos)
            
            print("Vectorstore creado exitosamente!")
        except Exception as e:
            raise ValueError(f"Error al crear vectorstore: {e}")
    
    def _crear_vectorstore_con_fallback(self, chunks_validos):
        """Crea vectorstore con fallback para diferentes versiones de ChromaDB"""
        errors = []
        
        # Estrategia 1: Usar langchain-chroma (nueva API)
        if USING_NEW_CHROMA:
            try:
                print("   Intentando con langchain-chroma (nueva API)...")
                vectorstore = Chroma.from_documents(
                    documents=chunks_validos,
                    embedding=self.embeddings,
                    persist_directory=str(self.vectordb_folder),
                    collection_name="nutrition_docs"
                )
                print("   ✅ Éxito con langchain-chroma")
                return vectorstore
            except Exception as e:
                error_msg = f"langchain-chroma falló: {e}"
                errors.append(error_msg)
                print(f"   ⚠️ {error_msg}")
        
        # Estrategia 2: Usar API básica sin collection_name
        try:
            print("   Intentando con API básica...")
            vectorstore = Chroma.from_documents(
                documents=chunks_validos,
                embedding=self.embeddings,
                persist_directory=str(self.vectordb_folder)
            )
            print("   ✅ Éxito con API básica")
            return vectorstore
        except Exception as e:
            error_msg = f"API básica falló: {e}"
            errors.append(error_msg)
            print(f"   ⚠️ {error_msg}")
        
        # Estrategia 3: Usar ChromaDB directamente y luego envolver con LangChain
        try:
            print("   Intentando con ChromaDB directo...")
            import chromadb
            
            # Crear cliente ChromaDB directamente
            client = chromadb.PersistentClient(path=str(self.vectordb_folder))
            collection = client.get_or_create_collection(
                name="nutrition_docs",
                metadata={"hnsw:space": "cosine"}
            )
            
            # Agregar documentos manualmente
            print("   Agregando documentos a ChromaDB directo...")
            for i, chunk in enumerate(chunks_validos):
                # Generar embedding
                embedding = self.embeddings.embed_query(chunk.page_content)
                
                # Agregar a la colección
                collection.add(
                    embeddings=[embedding],
                    documents=[chunk.page_content],
                    metadatas=[chunk.metadata],
                    ids=[f"doc_{i}"]
                )
            
            print(f"   ✅ Agregados {len(chunks_validos)} documentos directamente")
            
            # Crear wrapper de LangChain
            vectorstore = Chroma(
                client=client,
                collection_name="nutrition_docs",
                embedding_function=self.embeddings
            )
            print("   ✅ Wrapper LangChain creado")
            return vectorstore
            
        except Exception as e:
            error_msg = f"ChromaDB directo falló: {e}"
            errors.append(error_msg)
            print(f"   ⚠️ {error_msg}")
        
        # Si todo falla, lanzar error con todos los intentos
        raise ValueError(f"No se pudo crear vectorstore. Errores: {'; '.join(errors)}")
        
    def configurar_qa_chain(self):
        """Configura la cadena de pregunta-respuesta"""
        
        # Template personalizado para consultas nutricionales
        template = """Eres un asistente especializado en nutrición y composición de alimentos. 
Utiliza la siguiente información de la tabla de composición de alimentos para responder la pregunta.

Contexto de la tabla de alimentos:
{context}

Pregunta: {question}

Instrucciones:
- Proporciona información precisa basada únicamente en los datos de la tabla
- Si mencionas valores nutricionales, incluye las unidades correspondientes
- Si no encuentras información específica en la tabla, indícalo claramente
- Sé conciso pero informativo

Respuesta:"""
        
        prompt = PromptTemplate.from_template(template)
        
        # Crear retriever
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})
        
        # Crear la cadena RAG usando LCEL (LangChain Expression Language)
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.qa_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("Cadena QA configurada!")
    
    def inicializar(self):
        """Inicializa todo el sistema RAG"""
        print("=== Iniciando Sistema RAG de Nutrición ===")
        
        # Cargar y procesar documentos (el cache se maneja automáticamente)
        documentos = self.cargar_documentos()
        if not documentos:
            raise ValueError("No se encontraron documentos PDF en la carpeta inputs")
            
        self.procesar_documentos(documentos)
        self.configurar_qa_chain()
        
        print("=== Sistema RAG listo para usar ===")
    
    def consultar(self, pregunta: str) -> str:
        """
        Realiza una consulta al sistema RAG
        
        Args:
            pregunta: Pregunta sobre nutrición/alimentos
            
        Returns:
            Respuesta del sistema RAG
        """
        if not self.qa_chain:
            raise ValueError("El sistema no ha sido inicializado. Ejecuta inicializar() primero.")
            
        print(f"\n📝 Pregunta: {pregunta}")
        print("🔍 Buscando información relevante...")
        
        resultado = self.qa_chain.invoke(pregunta)
        
        print(f"💡 Respuesta: {resultado}")
        return resultado
    
    def consultar_silencioso(self, pregunta: str) -> dict:
        """
        Realiza una consulta al sistema RAG sin mostrar el proceso de razonamiento
        
        Args:
            pregunta: Pregunta sobre nutrición/alimentos
            
        Returns:
            Dict con 'respuesta' (texto limpio) y 'razonamiento' (contenido de tags think)
        """
        if not self.qa_chain:
            raise ValueError("El sistema no ha sido inicializado. Ejecuta inicializar() primero.")
            
        resultado = self.qa_chain.invoke(pregunta)
        
        # Extraer razonamiento y limpiar respuesta
        respuesta_data = self._separar_respuesta_y_razonamiento(resultado)
        
        return respuesta_data
    
    def consultar_solo_respuesta(self, pregunta: str) -> str:
        """
        Realiza una consulta y retorna solo la respuesta limpia (compatibilidad)
        
        Args:
            pregunta: Pregunta sobre nutrición/alimentos
            
        Returns:
            Solo la respuesta limpia como string
        """
        resultado = self.consultar_silencioso(pregunta)
        return resultado['respuesta']
    
    # === NUEVAS FUNCIONES DE AGENTE / RECETAS ===
    def buscar_ingredientes_receta(self, nombre_receta: str, max_results: int = 6) -> dict:
        """Busca en la web ingredientes típicos de una receta usando DuckDuckGo.
        Requiere el paquete duckduckgo-search.
        
        Args:
            nombre_receta: Nombre de la receta (ej. 'tortilla de papas')
            max_results: Número de resultados de búsqueda a analizar
        Returns:
            Dict con claves: receta, ingredientes (lista), fuentes (lista de URLs), texto_fuente (raw)
        """
        try:
            from duckduckgo_search import DDGS  # type: ignore
        except ImportError:
            raise ImportError("Falta dependencia duckduckgo-search. Instala con: pip install duckduckgo-search")
        resultados_texto = []
        fuentes = []
        query = f"receta {nombre_receta} ingredientes"
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    if not r:
                        continue
                    snippet = r.get('body') or r.get('snippet') or ''
                    title = r.get('title') or ''
                    url = r.get('href') or r.get('url') or ''
                    if snippet:
                        resultados_texto.append(f"{title}. {snippet}")
                    if url:
                        fuentes.append(url)
        except Exception as e:
            raise RuntimeError(f"Error en búsqueda DuckDuckGo: {e}")
        texto_concatenado = "\n".join(resultados_texto)
        ingredientes = self._extraer_ingredientes_de_texto(texto_concatenado)
        return {
            'receta': nombre_receta,
            'ingredientes': ingredientes,
            'fuentes': fuentes,
            'texto_fuente': texto_concatenado
        }
    
    def _extraer_ingredientes_de_texto(self, texto: str):
        """Heurística simple para extraer ingredientes de texto crudo de resultados.
        Devuelve lista única normalizada (minúsculas)."""
        import re
        if not texto:
            return []
        # Separar en posibles líneas/listas detectando palabras clave
        candidatos_brutos = []
        # Intentar detectar fragmentos después de 'ingredientes'
        for bloque in re.split(r'ingredientes?[:\-]\s', texto, flags=re.IGNORECASE)[1:]:
            linea = bloque.split('\n')[0]
            candidatos_brutos.append(linea)
        # También dividir por puntos y comas
        candidatos_brutos.extend(re.split(r'[\.;]\s', texto))
        # Tokenizar por comas para listas
        tokens = []
        for c in candidatos_brutos:
            if any(u in c.lower() for u in ['g ', ' gr', 'cuchar', 'taza', 'ml', 'unidad', 'huevo', 'harina', 'aceite', 'sal', 'azúcar', 'papa', 'patata', 'pollo', 'arroz']):
                parts = [p.strip() for p in c.split(',') if 2 <= len(p.strip()) <= 80]
                tokens.extend(parts)
        # Limpiar cantidad/unidades al inicio
        ingredientes = []
        for t in tokens:
            t_clean = re.sub(r'^[-*•\d/]+\s*', '', t)
            t_clean = re.sub(r'^(\d+\s*(g|gr|gramos|ml|cucharadas?|cditas?|cdas?|tazas?))\s+', '', t_clean, flags=re.IGNORECASE)
            t_clean = re.sub(r'\b(de|del|la|el)\b', ' ', t_clean, flags=re.IGNORECASE)
            t_clean = ' '.join(t_clean.split()).lower()
            # Filtrar cadenas demasiado genéricas
            if 2 < len(t_clean) < 45 and not t_clean.startswith('http') and ' ' in t_clean:
                ingredientes.append(t_clean)
        # Normalizar y deduplicar conservando orden
        vistos = set()
        unicos = []
        for ing in ingredientes:
            if ing not in vistos:
                vistos.add(ing)
                unicos.append(ing)
        return unicos[:25]
    
    def consultar_con_contexto(self, pregunta: str, contexto_extra: str) -> dict:
        """Consulta RAG añadiendo contexto adicional (ingredientes, etc.).
        Retorna mismo formato que consultar_silencioso."""
        pregunta_extendida = f"Contexto adicional:\n{contexto_extra}\n\nPregunta: {pregunta}".strip()
        return self.consultar_silencioso(pregunta_extendida)
    
    def consultar_receta(self, nombre_receta: str, pregunta_nutricional: str) -> dict:
        """Pipeline agente: 1) Buscar ingredientes 2) Consultar RAG con ellos.
        Returns dict con: ingredientes, fuentes, respuesta, razonamiento."""
        datos = self.buscar_ingredientes_receta(nombre_receta)
        ingredientes = datos.get('ingredientes', [])
        lista_ing = ', '.join(ingredientes) if ingredientes else 'No encontrados'
        contexto = f"Receta: {nombre_receta}\nIngredientes detectados: {lista_ing}"
        resultado = self.consultar_con_contexto(pregunta_nutricional, contexto)
        resultado.update({
            'ingredientes': ingredientes,
            'fuentes_busqueda': datos.get('fuentes', [])
        })
        # Agregar análisis nutricional de ingredientes
        try:
            analisis = self.analizar_ingredientes(ingredientes)
            resultado['analisis_ingredientes'] = analisis
        except Exception as e:
            resultado['analisis_ingredientes'] = {"error": str(e)}
        return resultado
    # === FIN NUEVAS FUNCIONES ===
    
    # === NUEVA FUNCIÓN: análisis nutricional de ingredientes ===
    def analizar_ingredientes(self, ingredientes, max_ingredientes: int = 10):
        """Genera un análisis nutricional básico por ingrediente usando el RAG.
        Limita a max_ingredientes para evitar latencia alta.
        Retorna dict con lista por_ingrediente y totals."""
        if not ingredientes:
            return {"por_ingrediente": [], "totales": {}}
        if not self.qa_chain:
            raise ValueError("Sistema no inicializado")
        import json
        import re
        campos = ["energia_kcal","proteinas_g","grasas_g","carbohidratos_g","fibra_g","hierro_mg","calcio_mg","vitamina_c_mg"]
        resultados = []
        for ing in ingredientes[:max_ingredientes]:
            pregunta = ("Para el alimento '" + ing + "' proporciona SI ESTÁ EN LA TABLA un JSON estrictamente con campos: "
                        "ingrediente, energia_kcal, proteinas_g, grasas_g, carbohidratos_g, fibra_g, hierro_mg, calcio_mg, vitamina_c_mg. "
                        "Usa números decimales con punto. Si un valor no está disponible, usa null. Unidades: energia_kcal en kcal/100g; "
                        "proteinas_g, grasas_g, carbohidratos_g, fibra_g en g/100g; hierro_mg, calcio_mg, vitamina_c_mg en mg/100g. "
                        "Responde SOLO el JSON.")
            bruto = self.qa_chain.invoke(pregunta)
            # Extraer JSON
            json_txt = bruto
            match = re.search(r'\{.*\}', bruto, flags=re.DOTALL)
            if match:
                json_txt = match.group(0)
            try:
                data = json.loads(json_txt)
            except Exception:
                # Heurística simple: intentar extraer números
                data = {"ingrediente": ing}
                for c in campos:
                    data[c] = None
            # Normalizar campos faltantes
            data['ingrediente'] = data.get('ingrediente', ing)
            for c in campos:
                val = data.get(c, None)
                if isinstance(val, str):
                    # Quitar unidades y convertir
                    val_clean = re.sub(r'[^0-9.,-]', '', val)
                    val_clean = val_clean.replace(',', '.')
                    try:
                        val = float(val_clean)
                    except Exception:
                        val = None
                if isinstance(val, (int, float)):
                    data[c] = float(val)
                else:
                    data[c] = None
            resultados.append(data)
        # Calcular totales (solo suma si todos tienen dato?) -> sumar presentes
        totales = {c: 0.0 for c in campos}
        counts = {c: 0 for c in campos}
        for d in resultados:
            for c in campos:
                if d[c] is not None:
                    totales[c] += d[c]
                    counts[c] += 1
        # Promedio opcional podría añadirse; mantenemos suma y disponibilidad
        disponibilidad = {c: counts[c] for c in campos}
        return {"por_ingrediente": resultados, "totales": totales, "disponibilidad": disponibilidad}
    # === FIN ANÁLISIS INGREDIENTES ===
    
    def _limpiar_respuesta(self, texto: str) -> str:
        """
        Limpia una respuesta del modelo removiendo tags de razonamiento y contenido extra
        
        Args:
            texto: Texto de respuesta del modelo
            
        Returns:
            Texto limpio sin tags de razonamiento
        """
        import re
        
        # Remover contenido entre tags <think> y </think>
        texto_limpio = re.sub(r'<think>.*?</think>', '', texto, flags=re.DOTALL | re.IGNORECASE)
        
        # Remover otros tags de razonamiento comunes si existen
        texto_limpio = re.sub(r'<reasoning>.*?</reasoning>', '', texto_limpio, flags=re.DOTALL | re.IGNORECASE)
        texto_limpio = re.sub(r'<analysis>.*?</analysis>', '', texto_limpio, flags=re.DOTALL | re.IGNORECASE)
        
        # Limpiar espacios en blanco extra y saltos de línea múltiples
        texto_limpio = re.sub(r'\n\s*\n', '\n\n', texto_limpio)  # Normalizar saltos de línea
        texto_limpio = texto_limpio.strip()
        
        return texto_limpio
    
    def _separar_respuesta_y_razonamiento(self, texto: str) -> dict:
        """
        Separa la respuesta del razonamiento en tags think
        
        Args:
            texto: Texto completo de respuesta del modelo
            
        Returns:
            Dict con 'respuesta' y 'razonamiento'
        """
        import re
        
        # Extraer contenido entre tags <think> y </think>
        think_matches = re.findall(r'<think>(.*?)</think>', texto, flags=re.DOTALL | re.IGNORECASE)
        razonamiento = '\n'.join(think_matches).strip() if think_matches else ""
        
        # Limpiar la respuesta removiendo todos los tags de razonamiento
        respuesta_limpia = self._limpiar_respuesta(texto)
        
        return {
            'respuesta': respuesta_limpia,
            'razonamiento': razonamiento
        }
    
    def _obtener_hash_documentos(self, documentos):
        """Genera un hash basado en el contenido de todos los documentos"""
        # Crear un string único con información de todos los documentos
        doc_info = []
        for doc in documentos:
            # Incluir contenido, fuente y página para detectar cambios
            info = f"{doc.page_content[:100]}|{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}"
            doc_info.append(info)
        
        # Agregar información de configuración que afecta el vectorstore
        config_info = f"|chunk_size:{self.text_splitter._chunk_size}|overlap:{self.text_splitter._chunk_overlap}"
        
        combined_info = "|".join(sorted(doc_info)) + config_info
        return hashlib.md5(combined_info.encode()).hexdigest()
    
    def _guardar_vectordb_cache_info(self, documentos):
        """Guarda información del cache de vectorDB"""
        cache_info = {
            "timestamp": int(time.time()),
            "hash_documentos": self._obtener_hash_documentos(documentos),
            "model_name": self.model_name,
            "num_documentos": len(documentos),
            "chunk_size": self.text_splitter._chunk_size,
            "chunk_overlap": self.text_splitter._chunk_overlap
        }
        
        try:
            with open(self.vectordb_cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_info, f, ensure_ascii=False, indent=2)
            print("      💾 Cache de vectorDB guardado")
        except Exception as e:
            print(f"      ⚠️ Error guardando cache vectorDB: {e}")
    
    def _vectordb_cache_valido(self, documentos):
        """Verifica si el cache de vectorDB es válido"""
        if not self.vectordb_cache_file.exists() or not self.vectordb_folder.exists():
            return False
        
        try:
            with open(self.vectordb_cache_file, 'r', encoding='utf-8') as f:
                cache_info = json.load(f)
            
            # Verificar que el hash de documentos coincida
            hash_actual = self._obtener_hash_documentos(documentos)
            hash_cache = cache_info.get("hash_documentos", "")
            
            if hash_actual != hash_cache:
                print("      ⚠️ Documentos han cambiado, invalidando cache vectorDB")
                return False
            
            # Verificar configuración
            if (cache_info.get("model_name") != self.model_name or
                cache_info.get("chunk_size") != self.text_splitter._chunk_size or
                cache_info.get("chunk_overlap") != self.text_splitter._chunk_overlap):
                print("      ⚠️ Configuración ha cambiado, invalidando cache vectorDB")
                return False
            
            print("      ✅ Cache de vectorDB válido")
            return True
            
        except Exception as e:
            print(f"      ⚠️ Error verificando cache vectorDB: {e}")
            return False
    
    def limpiar_cache(self, incluir_ocr=False, incluir_vectordb=False):
        """
        Limpia los diferentes tipos de cache
        
        Args:
            incluir_ocr: Si limpiar el cache de OCR
            incluir_vectordb: Si limpiar el cache de vectorDB
        """
        import shutil
        
        if incluir_vectordb:
            if self.vectordb_folder.exists():
                print("🗑️ Limpiando cache de vectorDB...")
                shutil.rmtree(self.vectordb_folder)
            
            if self.vectordb_cache_file.exists():
                self.vectordb_cache_file.unlink()
                
        if incluir_ocr:
            if self.cache_folder.exists():
                print("🗑️ Limpiando cache de OCR...")
                shutil.rmtree(self.cache_folder)
                self.cache_folder.mkdir(exist_ok=True)
        
        print("✅ Cache limpiado")


def main():
    """Función principal para probar el sistema"""
    
    # Crear instancia del sistema RAG
    rag = NutricionRAG()
    
    try:
        # Inicializar el sistema
        rag.inicializar()
        
        # Preguntas de ejemplo
        preguntas_ejemplo = [
            "¿Cuál es el contenido de proteínas en el pollo?",
            "¿Qué alimentos tienen más hierro?",
            "¿Cuáles son las calorías por 100g de arroz?",
            "¿Qué alimentos son ricos en vitamina C?",
            "¿Cuál es la composición nutricional de los huevos?"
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
        print("Asegúrate de que:")
        print("1. Ollama esté ejecutándose")
        print("2. El modelo qwen3:1.7b esté instalado (ollama pull qwen3:1.7b)")
        print("3. Existan archivos PDF en la carpeta 'inputs'")


if __name__ == "__main__":
    main()
