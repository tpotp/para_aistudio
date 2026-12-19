#!/usr/bin/env bash
set -euo pipefail

input="$1"
output="$2"
variant="$3"
ffmpeg="$(command -v ffmpeg)"

if [[ "$variant" != "horizontal" && "$variant" != "vertical" ]]; then
  echo "Formato desconocido: $variant" >&2
  exit 2
fi
# Este módulo ya no inserta rótulos ni modifica el audio; conserva el resultado.
"$ffmpeg" -y -v error -i "$input" \
  -map 0:v:0 -map 0:a? -c copy -movflags +faststart "$output"
