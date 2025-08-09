#!/usr/bin/env bash
set -euo pipefail

# smartnutri Quick Start Script
# Uso: ./quickstart.sh [--no-browser] [--port 8501]

PORT=8501
OPEN_BROWSER=1
PYTHON_BIN="python3"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-browser)
      OPEN_BROWSER=0; shift ;;
    --port)
      PORT="$2"; shift 2 ;;
    *) echo "Argumento desconocido: $1"; exit 1 ;;
  esac
done

log(){ echo -e "\033[1;32m[smartnutri]\033[0m $*"; }
warn(){ echo -e "\033[1;33m[smartnutri]\033[0m $*"; }
err(){ echo -e "\033[1;31m[smartnutri]\033[0m $*"; }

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

# Instalar dependencias
log "Instalando dependencias (requirements.txt)..."
pip install -r requirements.txt

# Verificar Ollama
if ! command -v ollama >/dev/null 2>&1; then
  warn "Ollama no está instalado. Instálalo desde https://ollama.com y ejecuta 'ollama serve' en otra terminal."
else
  if ! pgrep -x ollama >/dev/null 2>&1; then
    warn "Ollama parece no estar ejecutándose. Inicia 'ollama serve' en otra terminal si hay errores luego."
  fi
  # Verificar modelos
  NEED_PULL=()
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
  warn "No hay PDFs en inputs/. Añade al menos uno antes de consultar."
fi
shopt -u nullglob

log "Iniciando Streamlit en puerto ${PORT}..."
export STREAMLIT_SERVER_PORT=$PORT

# Lanzar streamlit (sin bloquear apertura de navegador)
(streamlit run app_streamlit.py --server.port "$PORT" &> smartnutri_streamlit.log &) 
STREAMLIT_PID=$!
log "Streamlit PID: $STREAMLIT_PID (log: smartnutri_streamlit.log)"

# Esperar a que arranque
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
wait $STREAMLIT_PID || true
