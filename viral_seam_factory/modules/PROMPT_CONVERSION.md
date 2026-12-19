# Prompt to convert a PowerShell or BAT video script

Paste this prompt into the AI along with the `.ps1`/`.bat` file and any source files it needs:

```text
Convert the attached Windows video-processing script into one uploadable Linux module for my Kaggle video pipeline.

Return a ZIP package with:
- module.json at the ZIP root: id, name, version, runtime ("bash" or "python"), entrypoint ("run.sh" or "run.py").
- run.sh (for bash) or run.py (for python), which accepts: input.mp4 output.mp4 horizontal|vertical.
- install.sh and/or requirements.txt only if Linux packages or Python dependencies must be installed in a Kaggle session.
- any small source/config assets that the script actually requires.

Port the behavior, not the Windows commands: replace PowerShell, .bat, drive-letter paths, and .exe assumptions with Bash, Python, and Kaggle's ffmpeg/Linux tools. Preserve the input audio, resolution, and duration within one second. Write the finished MP4 to the exact output argument. Do not access my PC, local files, YouTube, Kaggle secrets, or credentials. If the original script generates unrelated footage instead of transforming its input, explain that and adapt only the useful effect to the input/output contract. For GPU work, check torch.cuda.is_available(), use the Kaggle GPU when available, and keep a CPU fallback where practical. Keep downloads and model weights inside the module/work directory. At the end, list the files in the ZIP and state any features that could not be ported faithfully.
```
