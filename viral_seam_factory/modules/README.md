# Módulos de transformación para Kaggle

Un módulo es un ZIP con `module.json` y `run.sh` (Bash) o `run.py` (Python) en la raíz. Se carga desde la pestaña **Módulos** del panel; luego se activa y el siguiente trabajo lo ejecuta en Kaggle después de Seam Carving (si está activo), tanto para el horizontal como para el vertical.

- **¿Bash (`run.sh`) o Python (`run.py`)?** Usa `runtime: "bash"` + `run.sh` para efectos con `ffmpeg` o para encadenar herramientas Linux; usa `runtime: "python"` + `run.py` (con `requirements.txt` opcional) para filtros con OpenCV, PyTorch o IA.

Para convertir tus `.ps1`/`.bat`/`.py` con una IA, usa el prompt en [PROMPT_CONVERSION.md](PROMPT_CONVERSION.md) junto con el script y sus archivos necesarios.

`run.sh` o `run.py` recibe tres argumentos:

```bash
./run.sh entrada.mp4 salida.mp4 horizontal
python3 run.py entrada.mp4 salida.mp4 vertical
```

Debe escribir un MP4 en la ruta de salida y conservar la resolución y una duración dentro de ±1 segundo. Puede usar `install.sh` opcional para preparar dependencias en cada sesión Kaggle. Para SAM3, el script puede comprobar CUDA (`python -c 'import torch; print(torch.cuda.is_available())'`) y usar los archivos incluidos en el ZIP o descargar los pesos que necesite.

Ejemplo de `module.json`:

```json
{
  "id": "mi-modulo",
  "name": "Mi transformación",
  "version": "1.0.0",
  "runtime": "bash",
  "entrypoint": "run.sh"
}
```

El panel solo acepta módulos del usuario autenticado. El contenido de `run.sh` y `install.sh` se ejecuta en el notebook Kaggle: revisa el código antes de activarlo y no incluyas credenciales. Los scripts no reciben variables de entorno cuyo nombre indique token, secreto, clave o contraseña.
