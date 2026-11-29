# Auditoría código ↔ artículo — 29 de octubre de 2026

Protocolo `RAM-2026-10-13-v1`. Rama `feat/legion-physicsnemo`, sobre `main@bcd77eb`.

**Pregunta auditada.** ¿El paquete `ram_experiments` implementa lo que afirma el
manuscrito revisado (`manuscript/manuscrito_RAM.tex` y `sections/01–03`) y lo que
fijan los documentos que lo operacionalizan (`MATHEMATICAL_IMPLEMENTATION_SPECIFICATION.md`,
`EXPERIMENTAL_PROTOCOL.md`, `CLAIMS_AND_EVIDENCE_MATRIX.md`)?

**Veredicto corto.** El núcleo matemático coincide con el artículo: Ω, A(W), E(A), la
proyección conjunta (Prop. 6), la proyección espectral (Prop. 7), el ADMM escalado con su
orden de actualización y el reescalado del dual (§5), los certificados de la Prop. 9, el
calendario 3/5/17 y el inventario 540 + 60 + 10. Las desviaciones encontradas estaban en
la **instrumentación** (medición, checkpoints, fallos, identidad de los runs) y en la
**severidad de E0**, no en las fórmulas. Las de impacto alto o medio quedaron corregidas
en esta rama; lo que falta es trabajo de análisis (E3–E6) ya marcado como pendiente.

No hay resultados de benchmark: nada de esta auditoría es evidencia sobre ADMM.

---

## 1. Qué se hizo y con qué

| Paso | Detalle |
|---|---|
| Integridad del paquete de traspaso | Los 41 archivos de `SHA256SUMS.json` coinciden; `recorded_results.json` registra 227/227 comprobaciones aprobadas. |
| Lectura cruzada | Manuscrito (secciones 1–7), especificación §1–§8, protocolo E0–E6, matriz AF01–AF15 contra los 12 módulos de `src/`. |
| Suite original | 39/39 pruebas aprobadas sobre `bcd77eb`. |
| Sondas dirigidas | Script que ejecuta sobre el código original cada sospecha (SN, NaN, copia float32, fallo numérico, checkpoints). Resultados en §4. |
| Suite tras los cambios | 59/59 pruebas: E0 24 (4 casos de oráculo CVXPY), E1 4, regresiones de auditoría 17, entrenamiento 13, humo 1. Ruff limpio. |
| Entorno de verificación | CPU x86-64, Python 3.11, PyTorch 2.15.0 (rueda de PyPI; el índice CPU de `uv.lock` no era accesible desde el entorno de auditoría), NumPy 2.4.6, CVXPY 1.9.3, nvidia-physicsnemo 2.2.2. |
| **No verificado** | Ejecución en la RTX 5060, el contenedor Docker de PhysicsNeMo y datos MNIST/Fashion-MNIST reales. Eso lo cubre `make legion-check` + `make legion-e0` en el Legion (ver `docs/legion.md`). |

---

## 2. Lo que coincide con el artículo

| Elemento del artículo | Dónde | Código | Estado |
|---|---|---|---|
| Ω(W) = 2 Σ‖W_ℓ‖_*, τ = 2 ⇒ Σ‖W_ℓ‖_* ≤ 1 | ec. (2), §3 | `energy.omega`, `test_factor_of_two_in_budget` | ✅ |
| A(W) simétrica, con signo, bloques consecutivos, sin biases; E(A) = ‖A‖_* | ec. (1)–(2) | `energy.graph_adjacency`, `graph_energy` | ✅ |
| Ω/2 ≤ E(A) ≤ Ω; contraejemplo E = 2√2, Ω = 4 | Prop. 1 | `test_graph_energy_counterexample`, `test_energy_bounds_and_dimension_counts` | ✅ |
| D = 394, 554, 730; parámetros 235 146 / 248 682 / 266 618 | §3, Tabla 1 | `energy.dimension_counts` (recalculado) | ✅ |
| Proyección conjunta: umbral común, casos interior / τ = 0 / borde, j\* por ordenamiento | Prop. 6 y ec. de j\* | `projection._project_singular_values` | ✅ |
| t = 2ν/ρ y convención registrada | §4 | `threshold_convention` en cada registro | ✅ |
| Proyección espectral = recorte de valores singulares, ≠ reescalado | Prop. 7 | `project_spectral`, `test_spectral_projection_diag_2_1` | ✅ |
| Rango efectivo por entropía, r_eff(0) = 0 | §4 | `energy.spectral_summary` | ✅ |
| Lagrangiano escalado; orden W,b → Z = Π(W+u) → u ← u + r; sin W ← Z | ec. (augmented), Alg. 1 | `train_run` (bloque ADMM) | ✅ |
| r = W − Z, s = ρ(Z − Z_old) con el ρ usado en la época | Alg. 1 | `methods.residual_norms` | ✅ |
| u ← (ρ_k/ρ_{k+1})·(u + r) con el ρ real tras recorte | §5 | `methods.adapt_rho` + `test_rho_limits_preserve_scaled_dual` | ✅ |
| Cotas de factibilidad: directa ≤ nuclear ≤ dimensional | Prop. 9 | `evaluate.feasibility_report` (ahora en float64, ver A08) | ✅ |
| PSGD-M: momentum 0.9, proyección en la entrada de cada época activa y tras cada minibatch, sin proyectar el buffer | §5, E2 | `train_run` (bloque PSGD-M) | ✅ |
| WD sobre pesos **y** biases; NUC con autograd y sin biases; SN con 1 iteración de potencia, eps 1e-12 | protocolo, métodos | `methods.py`, `models.apply_spectral_norm` | ✅ |
| Calendario 3 calentamiento / 5 transición / 17 fijo; τ0 = max(Ω(W³), τ_final) congelado | espec. §4 | `methods.budget_phase`, `initial_tau0` | ✅ |
| Semillas 42, 123, 456, 789, 1024; split PCG64(20261013); normalización solo con train | protocolo | `config.py`, `data.py` | ✅ |
| Batch 64, LR 0.01, momentum 0.9, sin Nesterov, float32 sin AMP ni TF32 | protocolo | `TrainConfig`, `set_determinism` | ✅ |
| Tolerancias 1e-6 + 1e-5·max(1,\|τ\|) (float32) y 1e-10 + 1e-10·max(1,τ) (E0) | §6, espec. §2 | `config.feasibility_tolerance`, `strict_tolerance` | ✅ |
| Inventario 540 E2 + 60 E4 + 10 continuaciones; piloto 36 | §6.3, protocolo | `manifest.py` | ✅ |
| Modelo primario = W de la última época; Z y P(W) secundarios con los mismos biases | §6.3, E3 | `_write_final_artifacts` | ✅ |

---

## 3. Desviaciones encontradas

Severidad: **Alta** = puede invalidar la identidad o la trazabilidad de los runs;
**Media** = incumple la especificación y altera artefactos o diagnósticos;
**Baja** = incumplimiento sin efecto numérico relevante o mejora de robustez.

| ID | Sev. | Hallazgo (código original) | Referencia | Estado |
|---|---|---|---|---|
| A01 | Alta | La huella de código del manifiesto **nunca se comprobaba**: `execute_manifest` pasaba `fingerprint_mismatch=False` fijo y `skip_fingerprint_check` no se usaba. Un manifiesto viejo podía correr con código distinto bajo el mismo `run_id`. | protocolo, "Identity…" | ✅ Corregido: se compara antes de ejecutar; `--skip-fingerprint-check` explícito y registrado. |
| A02 | Media | SN: leer `layer.weight` en modo `train` ejecuta una iteración de potencia. El registro de cada época (Ω(W), espectros) mutaba `_u`/`_v` y alteraba la trayectoria de SN. Confirmado por sonda. | espec. §3; E3 ("el registro no altera el estado") | ✅ Corregido: `measurement_mode` (eval + no_grad, restaura el modo). |
| A03 | Media | Ante `numerical_failure` u OOM se sobrescribía `checkpoint.pt` con el estado a mitad de época, etiquetado como la última época completa. Reanudar partía de un estado mal etiquetado. | tabla de fallos | ✅ Corregido: `failure_state.pt` aparte; `checkpoint.pt` queda en la última frontera válida. |
| A04 | Media | Un SVD no convergente o un NaN en la proyección terminaba como `status="error"` genérico; Z infactible en ADMM no se declaraba fallo. | tabla de fallos; espec. §2 | ✅ Corregido: `ProjectionError` → `numerical_failure`; Z infactible tras el reintento → fallo. |
| A05 | Media | No se remedía la copia float32 realmente devuelta ni se reintentaba (`retry_on_violation` existía sin uso); se medía la salida float64. | espec. §2, "Numerical implementation" | ✅ Corregido. Riesgo práctico era bajo (§4: exceso 1.7e-8–5.3e-7 frente a tolerancias 2.6e-3–6.2e-3). De paso se elimina una SVD redundante: 2 por proyección en vez de 3. |
| A06 | Media | Solo existía `checkpoint.pt` (sobrescrito): no había checkpoints en 0, 3, 8, 15, 25 ni espectros de la época 0; el checkpoint no guardaba Z_old, u_old, ρ_usado. E3 (diagnósticos en 3, 8, 15, 25) y E5 (épocas 0 y 25) no eran realizables. | protocolo "Identity…", E3, E5; espec. §4 | ✅ Corregido: `checkpoints/epoch_XXX.pt` + espectros de época 0 + estado previo a la adaptación. |
| A07 | Media | Registro E3 por época incompleto: faltaban violaciones de W y Z respecto a ambos τ, Σ‖W−Z‖_*, los dos certificados de la Prop. 9, el máximo de violación tras las proyecciones de PSGD-M y el gradiente completo con e, s, r (Prop. 10). | E3; Prop. 9–10 | 🟡 Parcial: todo eso se registra en `epochs.jsonl` (gradiente completo en 3, 8, 15, 25 como **diagnóstico**, `stationarity_certificate_applicable=false`). Faltan CSV/figuras E3 y evaluar Z y P(W) en train/val cada época. |
| A08 | Baja | `feasibility_report` calculaba Σ‖W−Z‖_* en float32 (el resto en float64). | espec. §2 (auditoría espectral en float64) | ✅ Corregido. |
| A09 | Baja | Una caída entre escribir `epochs.jsonl` y guardar el checkpoint duplicaba registros al reanudar. | reanudación | ✅ Corregido. |
| A10 | Baja | En CUDA, `use_deterministic_algorithms(warn_only=True)` sin `CUBLAS_WORKSPACE_CONFIG` deja cuBLAS no determinista con solo una advertencia. | perfil numérico | ✅ Corregido + `env-check` comprueba igualdad bit a bit en 20 pasos. |
| A11 | Baja | Calibración WD/NUC: empates exactos (no "dentro de 1e-12") y `no_energy_match` solo cuando no había candidatos elegibles, sin la banda del 5 %. | protocolo, calibración | ✅ Corregido: regla con tolerancia y bandera `energy_match_within_5pct` sobre la media de \|Ω/τ − 1\|. Las comparaciones por pareja/semilla siguen pendientes en E2. |
| A12 | Baja | `ProjectionPolicy.device` se registraba, pero la SVD siempre corría en NumPy/CPU: un perfil "cuda" habría quedado mal etiquetado. | espec. §8 (perfiles) | ✅ Corregido: solo se acepta `cpu`. |
| A13 | Baja | E4: el caso de referencia nula (q_ℓ = 1/m) no se registraba; la proyección por capas no remedía la copia devuelta ni la factibilidad por capa. | espec. §5 | ✅ Corregido. |
| A14 | Baja | E0 más laxo que la especificación: holgura ×10 sobre la tolerancia estricta; el oráculo aceptaba `OPTIMAL_INACCURATE` con tolerancia 1e-6 y un solo caso. | protocolo E0; espec. §2 | ✅ Corregido: tolerancia estricta, idempotencia, ceros exactos; oráculo con estado `OPTIMAL`, 1e-7·max(1,‖Y‖_F) y 4 casos (≤ 4×4). |
| A15 | — | Rendimiento: `DataLoader` por muestra y 4–5 sincronizaciones GPU por minibatch. | — | ✅ Lotes residentes en el dispositivo, **idénticos bit a bit** a los del `DataLoader` (probado) y 1 sincronización por paso. No cambia el algoritmo. |

### Pendientes (no corregidos en esta rama)

| ID | Qué falta | Referencia |
|---|---|---|
| P01 | `verify` guarda solo la salida de pytest; faltan `E0/projection_oracle.csv`, `counterexamples.csv`, `gradient_check.csv`. | protocolo E0, "Outputs" |
| P02 | Caso E1 de ADMM controlado con oráculo P_C(W\*). | protocolo E1 (ya marcado ⏳) |
| P03 | E3: CSV `dynamics`, `feasibility_certificates`, `stationarity_applicability` y figuras; evaluar Z y P_final(W) en train/val cada época. | E3 |
| P04 | STD/WD/NUC/SN se evalúan en `final_evaluation.json` solo contra τ(α=1). El análisis debe calcular la violación contra los tres τ (los pesos están guardados; no requiere reentrenar). | espec. §6 ("All methods … against the three final budgets") |
| P05 | E5 sobre checkpoints (ratios E(A)/Ω) y E6 (costos por etapa y compresión con artefacto real). | E5, E6 |
| P06 | `run --allow-test` permite evaluar test durante el entrenamiento sin selección congelada. Recomendación: retirarlo o exigir `--confirm-frozen`. | protocolo, paso 6 |
| P07 | Los snapshots por época aumentan el disco (estimación: 10–15 GB para la suite completa). Sin problema en el Legion; vigilar el límite de `/kaggle/working`. | — |

### Observaciones sobre el manuscrito (editoriales)

| ID | Observación |
|---|---|
| M01 | §6.1 cita `comprobaciones/verificar_matematica.py`; en el repositorio el script es `mathematical_checks/verify_mathematics.py`. |
| M02 | τ0 = max(Ω(W³), τ_final) también se usa en PSGD-M (decisión de implementación, `CONSTITUTION.md` §9). No está escrito ni en la especificación ni en el manuscrito, y define la transición de PSGD-M; conviene declararlo. |
| M03 | El Alg. 1 inicializa Z⁰ = Π_{C_τ}(W⁰). La implementación inicializa Z = W³ con τ0 ≥ Ω(W³), que es exactamente Π_{C_τ0}(W³): es consistente, pero el texto debería describir el calentamiento y la regla de τ0 para que el experimento sea reproducible desde el artículo. |
| M04 | La pérdida de entrenamiento por época en `epochs.jsonl` es una media móvil durante la época (ahora etiquetada `train_loss_kind`). La brecha de generalización debe usar la pasada completa de `final_evaluation.json`, como pide §6.3. |
| M05 | La declaración de IA del manuscrito describe la revisión matemática. Si el código y la auditoría experimental también se apoyan en asistentes de IA, los autores pueden querer mencionarlo al actualizar esa declaración. |

---

## 4. Evidencia de las sondas (código original `bcd77eb`)

| Sonda | Resultado |
|---|---|
| Huella del manifiesto vs. fuentes | coincidía (`b2bc92b1…`), pero el guardia que la comprobaría no se ejecutaba (A01). |
| SN: leer pesos en `train` | `_u` cambia (**sí**); en `eval` no cambia. |
| NaN en `project_joint` | `LinAlgError: SVD did not converge` (no trazado como `numerical_failure`). |
| Copia float32 tras proyectar (3L/9L, α = 0.6/0.8, pesos iniciales) | exceso sobre τ de 1.7e-8 a 5.3e-7; tolerancias 2.6e-3 a 6.2e-3. |
| Fallo numérico forzado (LR = 1e6) | `checkpoint.pt` con `epoch=0` pero pesos de mitad de la época 1. |
| Archivos tras 3 épocas | sin `spectra_epoch_000`, sin checkpoints por época. |

---

## 5. Cómo reproducir esta auditoría

```bash
make check                                  # lint + formato + pruebas
uv run python -m ram_experiments.cli verify --suite E0,E1,AUDIT --out E0
# En el Legion, además, la parte que aquí no se pudo ejecutar:
make legion-up && make legion-check && make legion-e0
```

**Actualización 2026-10-30.** La proyección pasó al perfil float32 (ver
`docs/ENMIENDA_2026-10-30_proyeccion_float32.md`); E0 se repitió para ese perfil y la suite
tiene ahora 90 pruebas (incluidas las de Kaggle y del entorno `uv` con GPU). Los manifiestos
se regeneraron de nuevo.

Los manifiestos `configs/*.jsonl` se regeneraron con la huella del código de esta rama
(`36200f4a…`). Cualquier cambio posterior en `src/`, `pyproject.toml` o `uv.lock` exige
regenerarlos: el runner ahora se niega a ejecutar un manifiesto desfasado.
