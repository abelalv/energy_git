# Enmienda 2026-10-30 — proyección nuclear en float32

Protocolo `RAM-2026-10-13-v1`. Enmienda del **perfil numérico**, hecha antes de
cualquier entrenamiento del benchmark y antes de cualquier acceso al test.

## Qué cambia

| | Antes (especificación §2) | Ahora (perfil por defecto) |
|---|---|---|
| Entrenamiento | float32, sin AMP ni TF32 | **igual** |
| SVD y reconstrucción de la proyección conjunta (PSGD-M, paso Z de ADMM, P(W) final, E4 por capas) | float64, NumPy/LAPACK, CPU | **float32**, PyTorch/LAPACK, CPU |
| Cálculo del umbral común `t` | acumulación float64 | **igual** (float64) |
| Factibilidad tras cada minibatch de PSGD-M | SVD float64 de la copia devuelta | **cota superior certificada en float64**, sin segunda SVD; si no basta, medición exacta float64 |
| Factibilidad en la entrada de cada época activa, paso Z de ADMM, P(W) final | SVD float64 de la copia devuelta | **igual** (medición exacta float64) |
| Auditoría espectral: Ω(W), Ω(Z), E(A), espectros, certificados de la Prop. 9, evaluación final | float64 | **igual** (float64) |
| Tolerancia primaria | `1e-6 + 1e-5·max(1,|τ|)` | **igual** |
| Etiqueta del perfil (`numerical_profile`) | `float32-train_float64-cpu-projection` | `float32-train_float32-cpu-projection` |

El perfil forma parte del `config_hash`: todos los `run_id` cambian y los manifiestos
se regeneraron. El perfil float64 sigue disponible y probado:

```bash
python -m ram_experiments.cli manifest --stage main --projection-dtype float64 --out configs/main_manifest.jsonl
```

## Por qué

El costo dominante del benchmark es la proyección de PSGD-M: unas 1.55 millones de
proyecciones conjuntas (90 runs × 22 épocas activas × 783). Medido en una CPU Xeon de
2.8 GHz con 1 hilo, una proyección completa (SVD + reconstrucción + medición) cuesta:

| Arquitectura | float64 (antes) | float32 + cota (ahora) | Aceleración |
|---|---:|---:|---:|
| 3L | 77.6 ms | 38.8 ms | 2.0× |
| 6L | 74.3 ms | 41.2 ms | 1.8× |
| 9L | 77.4 ms | 49.7 ms | 1.6× |

La mitad de la ganancia viene de la SVD float32 de PyTorch; la otra mitad, de sustituir
la segunda SVD de verificación por la cota certificada. Con matrices de este tamaño
(la mayor es 784×256), pasar a float32 con NumPy/OpenBLAS **no** acelera la SVD.

## La cota certificada

Para cada capa, con los factores realmente usados `Q`, `c`, `Vh` (float32) y la copia
devuelta `Z`, se reconstruye `Ẑ = Q·diag(c)·Vh` en float64 y se usa

$$
\|Z\|_* \le \sum_i c_i\,\|q_i\|_2\,\|v_i\|_2 + \sqrt{\min(m,n)}\,\|Z-\hat Z\|_F ,
$$

que sale de la desigualdad triangular sobre los términos de rango uno y de
$\|M\|_* \le \sqrt{\operatorname{rank} M}\,\|M\|_F$. No supone que los factores float32
sean exactamente ortogonales y no necesita otra SVD. Se suma una holgura de `1e-12`
(relativa y absoluta) por el redondeo de la propia evaluación en float64. Si
`cota − τ` supera la tolerancia, se mide Ω exactamente en float64 y, si aún la supera,
se reintenta una vez con un radio conservador (`τ − 2·violación`), igual que antes.

Esto cumple el protocolo E3: "after every PSGD-M projection, save the violation…; at
least at the beginning/end of each phase, perform a complete float64 measurement". La
violación por minibatch es una cota superior (conservadora) y se mide exactamente en
float64 en la entrada de cada época activa y al final de todas las épocas.

## Evidencia (E0 repetido para el perfil nuevo)

`tests/test_e0.py` (bloque "Enmienda 2026-10-30") y `tests/test_audit_fixes.py`:

- Las 6 formas de E0 × 5 radios (0, 0.1, 0.8, 1.0, 1.2 Ω) × 2 modos de medición:
  distancia a la proyección float64 de referencia ≤ `1e-5·max(1,‖Y‖_F)`, factibilidad
  medida en float64 dentro de la tolerancia primaria, ceros exactos con τ = 0 e
  identidad bit a bit en el interior.
- 3L, 6L y 9L con pesos iniciales y α ∈ {0.6, 0.8, 1.0, 1.1}: la cota nunca queda por
  debajo de Ω exacto. En la frontera, la copia float32 excede τ en 1–4·10⁻⁵, alrededor
  del 1 % de la tolerancia, y la cota queda a ≈ 3 % de la tolerancia, independiente de
  la escala de los pesos (probado también con pesos ×3).
- 50 casos con factores aleatorios no ortogonales: la cota sigue siendo cota superior.
- Proyección por capas (E4) en float32 frente a float64.
- Ruta de reintento, validación de la etiqueta del perfil, manifiestos float32/float64
  con identidades disjuntas, PSGD-M con presupuesto activo factible tras cada
  proyección en ambos perfiles, y trayectorias float32/float64 cercanas.

El oráculo CVXPY de E0 sigue comparando la implementación de referencia float64; el
perfil float32 se valida contra ella.

## Qué no cambia en el artículo

El manuscrito (§6.3) dice: "For the primary float32 training outputs, spectral
measurements are reevaluated in float64 and feasibility uses 1e-6+1e-5 max(1,|τ|)". Eso
sigue siendo cierto. Conviene añadir en la descripción de la evaluación una frase como:
"The projection is computed in single precision with a common threshold accumulated in
double precision; feasibility after each projection is certified by a double-precision
upper bound on Ω, and an exact double-precision measurement is taken at every epoch."

`MATHEMATICAL_IMPLEMENTATION_SPECIFICATION.md` (§2, "Numerical implementation") pertenece
al paquete de traspaso con hashes (`SHA256SUMS.json`) y no se modifica: esta enmienda lo
complementa.
