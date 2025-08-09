#!/usr/bin/env bash
set -euo pipefail

# smartnutri Quick Start Script
# Uso: ./quickstart.sh [--no-browser] [--port 8501] [--system-deps]

PORT=8501
OPEN_BROWSER=1
PYTHON_BIN="python3"
INSTALL_SYSTEM_DEPS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-browser)
      OPEN_BROWSER=0; shift ;;
    --port)
      PORT="$2"; shift 2 ;;
    --system-deps)
      INSTALL_SYSTEM_DEPS=1; shift ;;
    *) echo "Argumento desconocido: $1"; exit 1 ;;
  esac
done

log(){ echo -e "\033[1;32m[smartnutri]\033[0m $*"; }
warn(){ echo -e "\033[1;33m[smartnutri]\033[0m $*"; }
err(){ echo -e "\033[1;31m[smartnutri]\033[0m $*"; }

# --- Sección: instalación opcional de dependencias del sistema (OCR + toolchain) ---
install_system_deps(){
  if command -v apt-get >/dev/null 2>&1; then
    log "Detectado Debian/Ubuntu. Instalando toolchain + OCR..."
    sudo apt-get update -y
    sudo apt-get install -y build-essential python3-dev rustc cargo \
      poppler-utils tesseract-ocr tesseract-ocr-spa tesseract-ocr-eng || \
      warn "Fallo instalando deps con apt"
  elif command -v dnf >/dev/null 2>&1; then
    log "Detectado Fedora/RHEL (dnf). Instalando toolchain + OCR..."
    sudo dnf groupinstall -y "Development Tools" || true
    sudo dnf install -y gcc gcc-c++ make python3-devel rust cargo \
      poppler-utils tesseract tesseract-langpack-spa tesseract-langpack-eng || \
      warn "Fallo instalando deps con dnf"
  elif command -v yum >/dev/null 2>&1; then
    log "Detectado RHEL/CentOS (yum). Instalando toolchain + OCR..."
    sudo yum groupinstall -y "Development Tools" || true
    sudo yum install -y gcc gcc-c++ make python3-devel \
      poppler-utils tesseract || warn "Fallo instalando deps con yum"
    # Idiomas tesseract pueden requerir repos EPEL adicionales
  elif command -v pacman >/dev/null 2>&1; then
    log "Detectado Arch (pacman). Instalando toolchain + OCR..."
    sudo pacman -Sy --noconfirm base-devel python rust \
      poppler tesseract tesseract-data-spa tesseract-data-eng || \
      warn "Fallo instalando deps con pacman"
  else
    warn "No se detectó gestor apt/dnf/yum/pacman. Instala manualmente: gcc g++ make python dev headers rustc cargo poppler-utils tesseract."
  fi
  # Verificaciones rápidas
  command -v g++ >/dev/null 2>&1 || warn "g++ no encontrado (compilaciones podrían fallar)"
  command -v rustc >/dev/null 2>&1 || warn "rustc no encontrado (tiktoken podría compilar más lento o fallar)"
  command -v pdftoppm >/dev/null 2>&1 || warn "pdftoppm (poppler-utils) no disponible (OCR de PDFs escaneados fallará)"
  command -v tesseract >/dev/null 2>&1 || warn "tesseract no disponible (OCR no funcionará)"
}

if (( INSTALL_SYSTEM_DEPS )); then
  install_system_deps
else
  MISSING=()
  command -v g++ >/dev/null 2>&1 || MISSING+=("g++ (toolchain)")
  command -v rustc >/dev/null 2>&1 || MISSING+=("rustc (para tiktoken)")
  command -v pdftoppm >/dev/null 2>&1 || MISSING+=("poppler-utils")
  command -v tesseract >/dev/null 2>&1 || MISSING+=("tesseract")
  if (( ${#MISSING[@]} )); then
    warn "Dependencias del sistema potencialmente faltantes: ${MISSING[*]}"
    warn "Ejecuta ./quickstart.sh --system-deps para intentar instalarlas automáticamente."
  fi
fi
# --- Fin sección deps sistema ---

if ! command -v $PYTHON_BIN >/dev/null 2>&1; then
  err "Python no encontrado. Instala Python 3.10+"; exit 1
fi

PY_VERSION=$($PYTHON_BIN -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
REQ_MAJOR=3; REQ_MINOR=10
MAJOR=${PY_VERSION%.*}; MINOR=${PY_VERSION#*.}
if (( MAJOR < REQ_MAJOR )) || { (( MAJOR == REQ_MAJOR )) && (( MINOR < REQ_MINOR )); }; then
  err "Se requiere Python 3.10+, encontrado $PY_VERSION"; exit 1
fi

# Crear venv si no existe
if [[ ! -d .venv ]]; then
  log "Creando entorno virtual (.venv)..."
  $PYTHON_BIN -m venv .venv
fi

# Activar venv
# shellcheck disable=SC1091
source .venv/bin/activate

log "Actualizando pip..."
pip install --upgrade pip wheel setuptools >/dev/null

log "Instalando dependencias (requirements.txt)..."
pip install -r requirements.txt

# Verificar Ollama
if ! command -v ollama >/dev/null 2>&1; then
  warn "Ollama no está instalado. Instálalo desde https://ollama.com y ejecuta 'ollama serve' en otra terminal."
else
  if ! pgrep -x ollama >/dev/null 2>&1; then
    warn "Ollama parece no estar ejecutándose. Inicia 'ollama serve' en otra terminal si hay errores luego."
  fi
  for MODEL in qwen3:1.7b nomic-embed-text; do
    if ! ollama list | grep -q "^$MODEL"; then
      log "Descargando modelo $MODEL ..."
      ollama pull "$MODEL" || warn "No se pudo descargar $MODEL; verifica Ollama manualmente."
    fi
  done
fi

# Verificar PDFs
if [[ ! -d inputs ]]; then
  warn "Carpeta 'inputs' no existe. Creándola..."
  mkdir -p inputs
fi
shopt -s nullglob
PDFS=(inputs/*.pdf)
if (( ${#PDFS[@]} == 0 )); then
  warn "========================================"
  warn "⚠️  NO HAY PDFs EN inputs/"
  warn "========================================"
  warn "Para usar smartnutri necesitas descargar datos de composición de alimentos:"
  warn ""
  warn "🔗 Fuente recomendada: INTA - Universidad de Chile"
  warn "   Sitio: https://inta.cl/"
  warn "   Buscar: 'Tabla de Composición de Alimentos'"
  warn ""
  warn "📁 Coloca el PDF descargado en: ./inputs/"
  warn ""
  warn "La aplicación se iniciará pero mostrará error hasta que agregues datos."
  warn "========================================"
fi
shopt -u nullglob

log "Iniciando Streamlit en puerto ${PORT}..."
export STREAMLIT_SERVER_PORT=$PORT

# Lanzar Streamlit de forma estándar (sin paréntesis) para que $! siempre exista
set +u
streamlit run app_streamlit.py --server.port "$PORT" &> smartnutri_streamlit.log &
STREAMLIT_BG_PID=$!
set -u
if [[ -z ${STREAMLIT_BG_PID:-} ]]; then
  err "No se pudo obtener PID de Streamlit (background no iniciado)."
  exit 1
fi
STREAMLIT_PID=$STREAMLIT_BG_PID
log "Streamlit PID: $STREAMLIT_PID (log: smartnutri_streamlit.log)"

sleep 4

if (( OPEN_BROWSER )); then
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:$PORT" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then
    open "http://localhost:$PORT" || true
  else
    warn "No se pudo abrir navegador automáticamente. URL: http://localhost:$PORT"
  fi
fi

log "Listo. Presiona Ctrl+C para finalizar (esto no mata el proceso de Streamlit automáticamente)."
if [[ -n "$STREAMLIT_PID" ]]; then
  wait "$STREAMLIT_PID" || true
fi
