# Kaggle — resumen

La guía completa (subir, ejecutar en GPU T4 x2 con sesiones encadenadas y descargar) está
en [`../kaggle/README.md`](../kaggle/README.md). En corto, desde tu PC:

```bash
pip install -U kaggle                                   # y el token de API
python scripts/kaggle_ops.py check --user TU_USUARIO
python scripts/kaggle_ops.py upload-code                # dataset privado energia-2-code
python scripts/kaggle_ops.py push e0      && python scripts/kaggle_ops.py download e0
python scripts/kaggle_ops.py push pilot   && python scripts/kaggle_ops.py download pilot
python scripts/kaggle_ops.py push main                  # repetir hasta "BENCHMARK TERMINADO"
python scripts/kaggle_ops.py download main --light      # o sin --light para todo
```

Dos GPUs: 4 workers (2 por T4) sobre una cola compartida (`scripts/run_parallel.py`), sin
`DataParallel`. Estado entre sesiones: `ram_experiments.sessions` (`pack-state`,
`restore-state`, `progress`). Presupuesto: `budget --session-hours`.
