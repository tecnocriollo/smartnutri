#!/bin/bash

echo "🔧 Configurando OCR para el sistema RAG..."

# Verificar si tesseract está instalado
if command -v tesseract &> /dev/null; then
    echo "✅ Tesseract ya está instalado"
    tesseract --version
else
    echo "📦 Instalando Tesseract OCR..."
    
    # Detectar sistema operativo
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v apt &> /dev/null; then
            sudo apt update
            sudo apt install -y tesseract-ocr tesseract-ocr-spa tesseract-ocr-eng
        elif command -v yum &> /dev/null; then
            sudo yum install -y tesseract tesseract-langpack-spa tesseract-langpack-eng
        elif command -v pacman &> /dev/null; then
            sudo pacman -S tesseract tesseract-data-spa tesseract-data-eng
        else
            echo "❌ Sistema de paquetes no soportado. Instala tesseract manualmente."
            exit 1
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if command -v brew &> /dev/null; then
            brew install tesseract tesseract-lang
        else
            echo "❌ Homebrew no encontrado. Instala tesseract manualmente."
            exit 1
        fi
    else
        echo "❌ Sistema operativo no soportado: $OSTYPE"
        exit 1
    fi
fi

# Verificar instalación
if command -v tesseract &> /dev/null; then
    echo "✅ Tesseract instalado correctamente"
    echo "📋 Idiomas disponibles:"
    tesseract --list-langs
else
    echo "❌ Error en la instalación de Tesseract"
    exit 1
fi

echo ""
echo "🚀 Configuración OCR completada!"
echo "Ahora puedes usar el sistema RAG con PDFs escaneados."
