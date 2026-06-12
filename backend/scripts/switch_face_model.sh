#!/usr/bin/env bash
# Toggle face recognition model via .env and restart guidance.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_FILE="$ROOT/.env"
CKPT="$ROOT/data/outputs_final/arcface_ir18_best.pth"
ONNX_OUT="$ROOT/models/arcface_scratch_ir18.onnx"

usage() {
  cat <<'EOF'
Usage:
  ./backend/scripts/switch_face_model.sh status
  ./backend/scripts/switch_face_model.sh export
  ./backend/scripts/switch_face_model.sh insightface
  ./backend/scripts/switch_face_model.sh custom

Commands:
  status      Show current .env model + whether ONNX/checkpoints exist
  export      Export data/outputs_final/arcface_ir18_best.pth to models/arcface_scratch_ir18.onnx
  insightface Set FACE_REC_MODEL=insightface (uses data/face_db)
  custom      Set FACE_REC_MODEL=custom (uses data/face_db_custom)

After switching, restart the API:
  uvicorn backend.api.server:app --host 0.0.0.0 --port 8000

Register students in the gallery for the active model if that gallery is empty.
EOF
}

read_env_model() {
  if [[ -f "$ENV_FILE" ]]; then
    grep -E '^FACE_REC_MODEL=' "$ENV_FILE" | tail -n1 | cut -d= -f2- || true
  fi
}

set_env_model() {
  local model="$1"
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "FACE_REC_MODEL=$model" >> "$ENV_FILE"
    return
  fi
  if grep -q '^FACE_REC_MODEL=' "$ENV_FILE"; then
    sed -i "s/^FACE_REC_MODEL=.*/FACE_REC_MODEL=$model/" "$ENV_FILE"
  else
    printf '\nFACE_REC_MODEL=%s\n' "$model" >> "$ENV_FILE"
  fi
}

cmd="${1:-}"
case "$cmd" in
  status)
    echo "FACE_REC_MODEL=$(read_env_model || echo insightface)"
    echo "InsightFace ONNX: $HOME/.insightface/models/buffalo_l/w600k_r50.onnx"
    echo "Custom checkpoint: $CKPT"
    echo "Custom ONNX:       $ONNX_OUT"
    echo "InsightFace DB:    $ROOT/data/face_db"
    echo "Custom DB:         $ROOT/data/face_db_custom"
    ;;
  export)
    if [[ ! -f "$CKPT" ]]; then
      echo "Missing checkpoint: $CKPT"
      exit 1
    fi
    python "$ROOT/backend/scripts/training_scratch/export_onnx.py" \
      --ckpt "$CKPT" \
      --out "$ONNX_OUT"
    ;;
  insightface)
    set_env_model insightface
    echo "Set FACE_REC_MODEL=insightface"
    echo "Uses ONNX: ~/.insightface/.../w600k_r50.onnx"
    echo "Uses DB:   $ROOT/data/face_db"
    echo "Restart the API."
    ;;
  custom)
    if [[ ! -f "$ONNX_OUT" ]]; then
      echo "Custom ONNX not found. Run: $0 export"
      exit 1
    fi
    set_env_model custom
    echo "Set FACE_REC_MODEL=custom"
    echo "Uses ONNX: $ONNX_OUT"
    echo "Uses DB:   $ROOT/data/face_db_custom"
    echo "Restart the API, then register students into the custom gallery if needed."
    ;;
  *)
    usage
    exit 1
    ;;
esac
