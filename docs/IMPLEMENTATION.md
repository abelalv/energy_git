# Implementación — mapa, estado y límites

Protocolo: `RAM-2026-10-13-v1`. Este documento distingue con precisión lo **implementado y
probado** de lo que sigue **pendiente de ejecución** o de implementación.

## Estado real (29 de octubre de 2026, tras la auditoría)

| Bloque | Estado | Evidencia |
|--------|:------:|-----------|
| Estructura del proyecto (`uv`, Ruff, pre-commit, Makefile) | ✅ | `make check` en verde en CPU. |
| Núcleo matemático (Ω, energía de grafo, D, rango efectivo) | ✅ | `tests/test_e0.py`. |
| Proyección conjunta nuclear (sort + float64, tau=0, interior, idempotencia) | ✅ | `tests/test_e0.py`; oráculo CVXPY/CLARABEL. |
| Proyección espectral y por capas | ✅ | `tests/test_e0.py`. |
| Gradiente NUC por autograd | ✅ | `tests/test_e0.py`. |
| Spectral norm (pesos efectivos vs originales) | ✅ | `tests/test_e0.py`. |
| Reglas ADMM: fases, `tau0`, `rho`, doble reescalado | ✅ | `tests/test_e0.py`, `tests/test_training.py`. |
| PSGD-M (proyección en entrada de época y tras cada minibatch) | ✅ | `tests/test_training.py`. |
| N workers en 1–2 GPUs con cola compartida | ✅ | `scripts/run_parallel.py` (`run_dual_gpu.py` reenvía a él); no usa `DataParallel`. |
| Precalentamiento de referencias STD | ✅ | `run --methods STD` + fase 1 del script. |
| Split determinista, prefijos piloto, normalización | ✅ | `tests/test_training.py`. |
| Manifiesto 36 piloto / 540 E2 + 60 E4 + 10 continuaciones | ✅ | `tests/test_training.py`. |
| Reanudación checkpoint ↔ run continuo | ✅ | `tests/test_training.py`; ADMM con presupuesto activo en `tests/test_audit_fixes.py`. |
| Guardia de huella de código del manifiesto | ✅ | `runner.fingerprint_report`; antes nunca se evaluaba (A01). |
| Medición de SN sin iteraciones de potencia | ✅ | `models.measurement_mode` (A02). |
| Snapshots 0/3/8/15/25, `failure_state.pt`, estado previo a la adaptación | ✅ | `train.py` (A03, A06). |
| Remedición float32 + reintento de la proyección | ✅ | `projection.project_joint_torch` (A05). |
| Registro E3 por época (ambos τ, certificados, gradiente completo como diagnóstico) | 🟡 | `epochs.jsonl`; faltan CSV y figuras (A07, P03). |
| Legion: contenedor PhysicsNeMo, `env-check`, N workers con cola compartida | ✅ (sin GPU real aún) | `legion/`, `hardware.py`, `scripts/run_parallel.py`. |
| Exportación `.mdlus` de PhysicsNeMo | ✅ | `integrations/physicsnemo.py`; ida y vuelta bit a bit. |
| Entorno local `uv` con GPU (`uv.lock` con torch CUDA de PyPI) y `make local-*` | ✅ (sin GPU real aún) | `docs/escritorio_uv.md`; `env-check --require-cuda`. |
| Sesiones acotadas en el escritorio (`make local-session`): límite de horas, registro térmico, parada por temperatura, bloqueo de `WORKERS`/`THREADS` | ✅ (probado en CPU: corte por tiempo, Ctrl+C y parada térmica dan pesos y métricas idénticos bit a bit a una corrida sin cortes) | `scripts/legion_session.sh`; `docs/escritorio_uv.md` §5. |
| Kaggle T4 x2: 4 workers, sesiones encadenadas, operador `kaggle_ops.py` | ✅ (simulado en local, sin correr en Kaggle) | `sessions.py`, `scripts/kaggle_ops.py`, `tests/test_kaggle_sessions.py`; encadenado = sin cortes bit a bit. |
| E1: SC, QG sin unicidad, caso sharpness | ✅ (casos analíticos) | `tests/test_e1.py`. |
| E1: diagnóstico ADMM controlado con solución oráculo | ⏳ | Pendiente; requiere implementar el caso cuadrático completo. |
| Piloto de 36 runs | ⏳ | Código listo; **no ejecutado** (requiere datos/GPU). |
| E2–E4 (benchmark) | ⏳ | Runner listo; **no ejecutado**. |
| E3/E5/E6 (análisis, figuras, compresión) | 🟡 | Se exportan métricas y certificados; faltan figuras y compresión. |
| Evaluación final de test | 🔒 | Bloqueada por diseño (`evaluate-test` exige selección congelada). |
| Notebooks Kaggle | ✅ (generados) | `kaggle/`; no ejecutados en Kaggle desde esta máquina. |

**No hay resultados de benchmark en este repositorio.** Cualquier tabla o figura del
manuscrito sigue siendo provisional hasta ejecutar E0/E1, el piloto y el benchmark.

## Mapa especificación → módulos

| Sección de la especificación | Módulo | Funciones clave |
|------------------------------|--------|-----------------|
| §1 Objetos, Ω, A(W), E(A), D | `energy.py` | `omega`, `graph_adjacency`, `graph_energy`, `spectral_dimension` |
| §2 Proyección conjunta | `projection.py` | `project_joint`, `project_joint_torch`, `ProjectionPolicy` |
| §3 Operaciones espectrales | `projection.py`, `energy.py` | `project_spectral`, `spectral_summary`, `effective_rank` |
| §4 ADMM y schedule | `methods.py`, `train.py` | `budget_phase`, `adapt_rho`, `initial_tau0`, `train_run` |
| §5 PSGD-M y asignación por capas | `projection.py`, `train.py` | `allocate_radii`, `project_layerwise` |
| §6 Modelos y certificados | `evaluate.py` | `spectral_report`, `feasibility_report`, `evaluation_record` |
| §7 KKT / estabilidad | `evaluate.py`, `tests/test_e1.py` | cotas de perturbación y QG |
| §8 Interfaz pendiente | `train.py`, `runner.py`, `cli.py` | `train_run`, `execute_manifest` |
| Split y datos | `data.py` | `prepare_dataset`, `build_bundles`, `load_bundle` |
| Inventario y deduplicación | `manifest.py` | `generate_main_manifest`, `validate_manifest` |
| Ejecución con presupuesto | `runner.py` | `execute_manifest`, `RunOutcome` |
| Dos GPUs | `scripts/run_parallel.py` | workers por GPU, `CUDA_VISIBLE_DEVICES`, `--claim-dir`, `--order cost` |

## Convenciones numéricas

- Entrenamiento en `float32`, sin AMP y con TF32 desactivado; `set_determinism` fija
  semillas y `torch.use_deterministic_algorithms(..., warn_only=True)`.
- Proyección en CPU con perfil `float32` por defecto (enmienda 2026-10-30; `float64`
  disponible con `manifest --projection-dtype float64`). Umbral siempre acumulado en
  float64; auditoría espectral siempre en float64. Antes: proyección en `float64`, y conversión
  de vuelta al dtype/dispositivo de entrenamiento. Este perfil se registra en cada run.
- Tolerancia primaria: `1e-6 + 1e-5 * max(1, |tau|)`. En E0 float64:
  `1e-10 + 1e-10 * max(1, tau)`.
- La proyección es una aproximación de punto flotante, **no** una cota rigurosa de
  redondeo. Si el resultado float32 no es factible, se reintenta una vez en float64 y se
  registra; si persiste, la run falla como `numerical_failure`.
- Nunca se usa SVD truncada en el suite principal.

## Decisiones de implementación que deben revisarse antes del benchmark

1. **`tau` para métodos sin presupuesto.** STD, WD, NUC y SN se entrenan una sola vez
   (no dependen de `alpha`) y se evalúan contra `Omega(W_STD)` (escala `alpha=1`). El
   análisis multi-`alpha` se hará reutilizando checkpoints, sin reentrenar.
2. **`tau0` de PSGD-M.** Se inicializa al final de la época 3 como
   `max(Omega(W^3), tau_final)`, igual que ADMM; así la transición 4–8 está bien definida.
3. **Proyección de PSGD-M en CPU, perfil float32.** La especificación pedía float64; la
   enmienda del 2026-10-30 adopta float32 (umbral en float64, cota certificada por minibatch,
   medición exacta float64 por época), 1.6–2.0× más rápido por proyección. Ver
   `docs/ENMIENDA_2026-10-30_proyeccion_float32.md`. La proyección en GPU no está
   implementada: sería otro perfil y exigiría E0 en ese dispositivo.
4. **Selección WD/NUC.** `analyze` selecciona un coeficiente por
   dataset/arquitectura/alpha con la media de `|Omega/tau - 1|` sobre las cinco semillas,
   empates dentro de 1e-12 → menor pérdida de validación → menor coeficiente, y marca
   `energy_match_within_5pct`. Las comparaciones por pareja de E2 siguen pendientes.
5. **E4 continuación 25→100.** Copia el checkpoint padre y reanuda con `epochs=100`; exige
   que E2 esté completo. El runner falla con un mensaje claro si falta el padre.

## Qué falta para cerrar el trabajo

- Ejecutar `make e0` en CPU float64 y archivar `E0/E0_E1_report.json`.
- Ejecutar el piloto de 36 runs y medir tiempo/memoria por celda.
- Acordar el presupuesto y congelar `configs/main_manifest.jsonl`.
- Ejecutar E2 (540), E4 (60 + 10 continuaciones) en shards de Kaggle.
- Implementar E3/E5/E6: figuras, certificados por época, ratios E(A)/Ω, compresión real.
- Cerrar la selección por validación y **solo entonces** evaluar test una vez.
- Actualizar el manuscrito con resultados; no adelantar conclusiones.
