"""Exact joint nuclear-norm projection and related spectral operations.

Dos perfiles numéricos declarados (forman parte del ``config_hash``):

* ``float64`` (referencia de la especificación §2): SVD y reconstrucción en float64
  con NumPy/LAPACK; se remide en float64 cada copia devuelta.
* ``float32`` (enmienda 2026-10-30, perfil por defecto): SVD y reconstrucción en
  float32 con PyTorch/LAPACK en CPU; el umbral se acumula en float64. Tras cada
  minibatch se registra una **cota superior certificada en float64** de Omega de la
  copia devuelta (sin una segunda SVD); si la cota no basta, se mide exactamente en
  float64. En la entrada de cada época activa, en el paso Z de ADMM y en la
  proyección final se mide siempre exactamente en float64.

En ambos casos es una aproximación de punto flotante a la proyección exacta, no una
prueba con cotas rigurosas de redondeo. Cada llamada devuelve un registro trazable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ram_experiments.config import feasibility_tolerance


class ProjectionError(RuntimeError):
    """SVD no convergente o entrada no finita.

    Nunca se sustituye por ceros, ruido ni la entrada sin proyectar: el bucle de
    entrenamiento la registra como ``numerical_failure`` (protocolo, tabla de fallos).
    """


@dataclass(frozen=True)
class ProjectionPolicy:
    """Numerical policy for the projection step.

    Solo se implementa la proyección en CPU (``device="cpu"``); ``dtype`` es
    ``"float64"`` (referencia) o ``"float32"``. Otro dispositivo sería un perfil
    numérico distinto que este código no ejecuta, así que se rechaza en lugar de
    registrarse con una etiqueta falsa.
    """

    device: str = "cpu"
    dtype: str = "float64"
    retry_on_violation: bool = True
    tolerance_mode: str = "primary"


def _checked_svd(matrix: np.ndarray, *, compute_uv: bool = True, dtype: Any = np.float64) -> Any:
    """SVD económica con todos los valores singulares y errores trazables."""
    array = np.asarray(matrix, dtype=dtype)
    if not np.all(np.isfinite(array)):
        raise ProjectionError(f"non-finite entries in a matrix of shape {array.shape}")
    try:
        return np.linalg.svd(array, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError as error:  # pragma: no cover - depende de LAPACK
        raise ProjectionError(f"SVD did not converge for shape {array.shape}: {error}") from error


def _omega_checked(matrices: Sequence[np.ndarray]) -> float:
    """``Omega`` en float64 con la misma política de errores que la proyección."""
    return float(2.0 * sum(float(_checked_svd(m, compute_uv=False).sum()) for m in matrices))


def _frobenius_distance(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> float:
    return float(
        np.sqrt(
            sum(
                np.sum((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
                for a, b in zip(left, right, strict=True)
            )
        )
    )


def _project_singular_values(values: np.ndarray, radius: float) -> tuple[np.ndarray, float, str]:
    """Project non-negative singular values onto ``{z >= 0, sum(z) <= radius}``."""
    values = np.asarray(values, dtype=np.float64)
    if radius < 0.0:
        raise ValueError("tau must be non-negative")
    total = float(values.sum())
    if total <= radius:
        return values.copy(), 0.0, "interior"
    if radius == 0.0:
        threshold = float(values.max()) if values.size else 0.0
        return np.zeros_like(values), threshold, "zero_radius"

    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered)
    indices = np.arange(1, ordered.size + 1, dtype=np.float64)
    candidates = (cumulative - radius) / indices
    active = ordered > candidates
    j_star = 1 if not np.any(active) else int(np.nonzero(active)[0].max() + 1)
    threshold = float((cumulative[j_star - 1] - radius) / j_star)
    threshold = max(threshold, 0.0)
    projected = np.maximum(values - threshold, 0.0)
    return projected, threshold, "boundary"


PROJECTION_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _validate_policy(
    policy: ProjectionPolicy, allowed: tuple[str, ...] = ("float32", "float64")
) -> None:
    if policy.device != "cpu":
        raise ValueError(
            "only CPU/LAPACK projection is implemented; "
            f"projection_device={policy.device!r} would be an undeclared numerical profile"
        )
    if policy.dtype not in allowed:
        raise ValueError(f"projection dtype must be one of {allowed}, got {policy.dtype!r}")


def _project_joint_float64(
    matrices: Sequence[np.ndarray], tau: float
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Paso central en float64: SVD completa, umbral común, reconstrucción.

    No mide la salida; quien llama decide en qué dtype se mide lo devuelto.
    """
    singular_values = []
    decompositions = []
    for matrix in matrices:
        q, sigma, vt = _checked_svd(matrix)
        decompositions.append((q, vt))
        singular_values.append(sigma)
    concatenated = np.concatenate(singular_values) if singular_values else np.zeros(0)
    radius = tau / 2.0
    projected_values, threshold, mode = _project_singular_values(concatenated, radius)

    if mode == "interior":
        projected = [matrix.copy() for matrix in matrices]
    else:
        projected = []
        offset = 0
        for (q, vt), sigma in zip(decompositions, singular_values, strict=True):
            size = sigma.size
            clipped = projected_values[offset : offset + size]
            offset += size
            projected.append((q * clipped) @ vt)
    core = {
        "tau": float(tau),
        "radius_tau_over_2": float(radius),
        "threshold_t": float(threshold),
        "threshold_convention": "t = 2*nu/rho for objective (1/2)||Z-Y||^2",
        "mode": mode,
        # Mismos valores singulares usados para el umbral: no hace falta otra SVD.
        "omega_before": float(2.0 * concatenated.sum()),
        "n_singular_values": int(concatenated.size),
    }
    return projected, core


def _feasibility_fields(omega_after: float, tau: float) -> dict[str, Any]:
    raw_violation = max(omega_after - tau, 0.0)
    tolerance = feasibility_tolerance(tau)
    return {
        "omega_after": float(omega_after),
        "raw_violation": float(raw_violation),
        "signed_slack": float(omega_after - tau),
        "relative_violation": float(raw_violation / max(1.0, abs(tau))),
        "feasible": bool(raw_violation <= tolerance),
        "tolerance": float(tolerance),
    }


def project_joint(
    weights: Sequence[np.ndarray],
    tau: float,
    *,
    policy: ProjectionPolicy | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Project ``W`` onto ``C_tau = {W : 2 sum_l ||W_l||_* <= tau}`` (float64 reference).

    The singular vectors are retained; only the concatenated singular values are
    projected. The output is a new list of float64 arrays and never mutates the
    input. The returned float64 matrices are remeasured in float64. Es la
    implementación de referencia de E0; el perfil float32 usa
    :func:`project_joint_torch`.
    """
    policy = policy or ProjectionPolicy()
    _validate_policy(policy, allowed=("float64",))
    if tau < 0:
        raise ValueError("tau must be non-negative")
    matrices = [np.asarray(weight, dtype=np.float64) for weight in weights]
    if not matrices:
        raise ValueError("at least one weight matrix is required")

    projected, core = _project_joint_float64(matrices, tau)
    omega_after = core["omega_before"] if core["mode"] == "interior" else _omega_checked(projected)
    record = {
        **core,
        **_feasibility_fields(omega_after, tau),
        "distance_frobenius": _frobenius_distance(matrices, projected),
        "projection_device": policy.device,
        "projection_dtype": policy.dtype,
        "measured_dtype": "float64",
        "measurement": "exact_float64",
        "retry": None,
    }
    return projected, record


# --- Perfil float32 ------------------------------------------------------------


def _torch_svd(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not bool(torch.isfinite(matrix).all()):
        raise ProjectionError(f"non-finite entries in a matrix of shape {tuple(matrix.shape)}")
    try:
        return torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError as error:  # pragma: no cover - torch._C._LinAlgError
        raise ProjectionError(
            f"SVD did not converge for shape {tuple(matrix.shape)}: {error}"
        ) from error


def _project_joint_torch_core(
    inputs: Sequence[torch.Tensor], tau: float
) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict]:
    """SVD y reconstrucción en el dtype de ``inputs``; umbral acumulado en float64.

    Devuelve las salidas, los factores ``(Q, c, Vh)`` realmente usados (``c`` son
    los valores singulares recortados en el dtype de trabajo; en el interior, los
    originales) y el registro base.
    """
    factors = [_torch_svd(matrix) for matrix in inputs]
    sigma64 = np.concatenate([s.detach().double().numpy() for _, s, _ in factors])
    radius = tau / 2.0
    projected_values, threshold, mode = _project_singular_values(sigma64, radius)
    outputs: list[torch.Tensor] = []
    used: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    offset = 0
    for matrix, (q, s, vh) in zip(inputs, factors, strict=True):
        size = int(s.numel())
        if mode == "interior":
            outputs.append(matrix.clone())
            used.append((q, s, vh))
        else:
            clipped = torch.from_numpy(projected_values[offset : offset + size].copy()).to(s.dtype)
            outputs.append((q * clipped) @ vh)
            used.append((q, clipped, vh))
        offset += size
    core = {
        "tau": float(tau),
        "radius_tau_over_2": float(radius),
        "threshold_t": float(threshold),
        "threshold_convention": "t = 2*nu/rho for objective (1/2)||Z-Y||^2",
        "mode": mode,
        "omega_before": float(2.0 * sigma64.sum()),
        "omega_before_kind": "float64 sum of working-dtype singular values",
        "n_singular_values": int(sigma64.size),
    }
    return outputs, used, core


#: Holgura para el redondeo float64 al evaluar la cota (relativa y absoluta).
BOUND_SLACK = 1e-12


def omega_upper_bound(
    returned: Sequence[torch.Tensor],
    factors: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> float:
    """Cota superior de ``Omega`` de las matrices devueltas, evaluada en float64.

    Para cada capa, con ``Zhat = Q diag(c) Vh`` reconstruida en float64 desde los
    factores realmente usados y ``d = min(m, n)``:

    ``||Z||_* <= ||Zhat||_* + ||Z - Zhat||_* <= sum_i c_i ||q_i|| ||v_i||
    + sqrt(d) ||Z - Zhat||_F``

    (desigualdad triangular sobre los términos de rango uno y
    ``||M||_* <= sqrt(rank M) ||M||_F``). No supone ortogonalidad exacta de los
    factores float32 ni necesita otra SVD. Se añade una holgura ``BOUND_SLACK`` por
    el redondeo de la propia evaluación en float64.
    """
    total = 0.0
    for matrix, (q, c, vh) in zip(returned, factors, strict=True):
        q64, c64, vh64 = q.double(), c.double(), vh.double()
        reconstruction = (q64 * c64) @ vh64
        rank_one = float(
            (
                c64 * torch.linalg.vector_norm(q64, dim=0) * torch.linalg.vector_norm(vh64, dim=1)
            ).sum()
        )
        residual = float(torch.linalg.vector_norm(matrix.double() - reconstruction))
        total += rank_one + math.sqrt(min(matrix.shape)) * residual
    bound = 2.0 * total
    return float(bound * (1.0 + BOUND_SLACK) + BOUND_SLACK)


def _omega_exact64(tensors: Sequence[torch.Tensor]) -> float:
    return _omega_checked([tensor.detach().double().numpy() for tensor in tensors])


def project_joint_torch(
    weights: Sequence[torch.Tensor],
    tau: float,
    *,
    policy: ProjectionPolicy | None = None,
    measurement: str = "exact",
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Proyección conjunta para tensores de entrenamiento (perfil float32 o float64).

    * ``float64``: especificación §2 tal cual: cálculo en float64, conversión al
      dtype de entrenamiento y **remedición en float64 de la copia devuelta**.
    * ``float32``: SVD y reconstrucción en float32 (umbral en float64). Con
      ``measurement="exact"`` se mide Omega de la copia devuelta en float64; con
      ``measurement="bound"`` se usa :func:`omega_upper_bound` y, solo si la cota
      supera la tolerancia, se mide exactamente.

    Si la copia devuelta excede la tolerancia de factibilidad, se repite una vez el
    cálculo (sin ruido) con un radio más conservador y se registran la corrección y
    la distancia a la primera salida. Si la violación persiste, ``feasible`` queda
    en ``False`` y quien llama declara el fallo.
    """
    policy = policy or ProjectionPolicy()
    _validate_policy(policy)
    if measurement not in {"exact", "bound"}:
        raise ValueError("measurement must be 'exact' or 'bound'")
    if tau < 0:
        raise ValueError("tau must be non-negative")
    references = list(weights)
    if not references:
        raise ValueError("at least one weight matrix is required")
    if policy.dtype == "float64":
        return _project_joint_torch_float64(references, tau, policy)

    working = PROJECTION_DTYPES[policy.dtype]
    original_dtypes = [tensor.dtype for tensor in references]
    original_devices = [tensor.device for tensor in references]
    inputs = [tensor.detach().to(device="cpu", dtype=working) for tensor in references]

    def attempt(target_tau: float, mode: str) -> tuple[list[torch.Tensor], dict[str, Any]]:
        projected, factors, core = _project_joint_torch_core(inputs, target_tau)
        returned = [
            tensor.to(dtype=dtype) for tensor, dtype in zip(projected, original_dtypes, strict=True)
        ]
        info: dict[str, Any] = {}
        if mode == "bound" and all(dtype == working for dtype in original_dtypes):
            bound = omega_upper_bound(returned, factors)
            info["omega_upper_bound"] = bound
            if bound - tau <= feasibility_tolerance(tau):
                info["omega_after"] = bound
                info["measurement"] = "float64_upper_bound"
                return returned, {**core, **info}
        info["omega_after"] = _omega_exact64(returned)
        info["measurement"] = "exact_float64"
        return returned, {**core, **info}

    returned, core = attempt(tau, measurement)
    record = {
        **{key: value for key, value in core.items() if key != "omega_after"},
        "tau": float(tau),
        **_feasibility_fields(core["omega_after"], tau),
        "distance_frobenius": _frobenius_distance(
            [x.double() for x in inputs], [y.double() for y in returned]
        ),
        "projection_device": policy.device,
        "projection_dtype": policy.dtype,
        "measured_dtype": "float64",
        "retry": None,
    }
    if not record["feasible"] and policy.retry_on_violation and tau > 0.0:
        first_violation = record["raw_violation"]
        first_threshold = record["threshold_t"]
        retry_tau = max(tau - 2.0 * first_violation, 0.0)
        retry_returned, retry_core = attempt(retry_tau, "exact")
        retry_fields = _feasibility_fields(retry_core["omega_after"], tau)
        record.update(
            {
                "threshold_t": retry_core["threshold_t"],
                "mode": retry_core["mode"],
                "measurement": retry_core["measurement"],
                **retry_fields,
                "distance_frobenius": _frobenius_distance(
                    [x.double() for x in inputs], [y.double() for y in retry_returned]
                ),
                "retry": {
                    "reason": "returned-dtype copy exceeded the feasibility tolerance",
                    "first_raw_violation": float(first_violation),
                    "first_threshold_t": float(first_threshold),
                    "conservative_tau": float(retry_tau),
                    "correction": float(tau - retry_tau),
                    "distance_from_first_output": _frobenius_distance(
                        [x.double() for x in returned], [y.double() for y in retry_returned]
                    ),
                    "feasible_after_retry": bool(retry_fields["feasible"]),
                },
            }
        )
        returned = retry_returned
    outputs = [
        tensor.to(device=device) for tensor, device in zip(returned, original_devices, strict=True)
    ]
    return outputs, record


def _project_joint_torch_float64(
    references: list[torch.Tensor], tau: float, policy: ProjectionPolicy
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Perfil float64 de referencia (especificación §2), sin cambios de algoritmo."""
    original_dtypes = [tensor.dtype for tensor in references]
    original_devices = [tensor.device for tensor in references]
    inputs = [
        tensor.detach().to(device="cpu", dtype=torch.float64).numpy() for tensor in references
    ]

    def attempt(target_tau: float) -> tuple[list[torch.Tensor], list[np.ndarray], dict[str, Any]]:
        projected64, core = _project_joint_float64(inputs, target_tau)
        outputs = [
            torch.as_tensor(array, dtype=dtype, device=device)
            for array, dtype, device in zip(
                projected64, original_dtypes, original_devices, strict=True
            )
        ]
        returned = [tensor.detach().to("cpu", torch.float64).numpy() for tensor in outputs]
        if core["mode"] == "interior":
            # Se devuelve la entrada sin reconstruir; float32 -> float64 -> float32 es
            # exacto, así que su Omega es el de los mismos valores singulares.
            omega_returned = core["omega_before"]
        else:
            omega_returned = _omega_checked(returned)
        return outputs, returned, {**core, "omega_returned": omega_returned}

    outputs, returned, core = attempt(tau)
    record = {
        **{key: value for key, value in core.items() if key != "omega_returned"},
        "tau": float(tau),
        **_feasibility_fields(core["omega_returned"], tau),
        "distance_frobenius": _frobenius_distance(inputs, returned),
        "projection_device": policy.device,
        "projection_dtype": policy.dtype,
        "measured_dtype": "float64 remeasure of "
        + ",".join(sorted({str(dtype).replace("torch.", "") for dtype in original_dtypes})),
        "measurement": "exact_float64",
        "retry": None,
    }

    if not record["feasible"] and policy.retry_on_violation and tau > 0.0:
        first_violation = record["raw_violation"]
        first_threshold = record["threshold_t"]
        retry_tau = max(tau - 2.0 * first_violation, 0.0)
        retry_outputs, retry_returned, retry_core = attempt(retry_tau)
        retry_fields = _feasibility_fields(retry_core["omega_returned"], tau)
        record.update(
            {
                "threshold_t": retry_core["threshold_t"],
                "mode": retry_core["mode"],
                **retry_fields,
                "distance_frobenius": _frobenius_distance(inputs, retry_returned),
                "retry": {
                    "reason": "returned-dtype copy exceeded the feasibility tolerance",
                    "first_raw_violation": float(first_violation),
                    "first_threshold_t": float(first_threshold),
                    "conservative_tau": float(retry_tau),
                    "correction": float(tau - retry_tau),
                    "distance_from_first_output": _frobenius_distance(returned, retry_returned),
                    "feasible_after_retry": bool(retry_fields["feasible"]),
                },
            }
        )
        outputs = retry_outputs
    return outputs, record


def project_spectral(matrix: np.ndarray, radius: float) -> np.ndarray:
    """Frobenius projection onto ``||Z||_2 <= radius`` by clipping singular values."""
    if radius < 0:
        raise ValueError("radius must be non-negative")
    array = np.asarray(matrix, dtype=np.float64)
    q, sigma, vt = np.linalg.svd(array, full_matrices=False)
    return (q * np.minimum(sigma, radius)) @ vt


def project_layerwise(
    weights: Sequence[np.ndarray],
    radii: Sequence[float],
    dtype: str = "float64",
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Project each layer onto its own nuclear-norm ball ``||Z_l||_* <= r_l``.

    ``dtype`` sigue el perfil numérico (SVD y reconstrucción); el umbral se acumula
    en float64 y la factibilidad se mide siempre en float64.
    """
    working = np.dtype(dtype)
    matrices = [np.asarray(weight, dtype=working) for weight in weights]
    if len(matrices) != len(radii):
        raise ValueError("one radius per layer is required")
    projected = []
    thresholds = []
    for matrix, radius in zip(matrices, radii, strict=True):
        if radius < 0:
            raise ValueError("radii must be non-negative")
        q, sigma, vt = _checked_svd(matrix, dtype=working)
        clipped, threshold, _ = _project_singular_values(sigma.astype(np.float64), radius)
        projected.append((q * clipped.astype(working)) @ vt)
        thresholds.append(float(threshold))
    record = layerwise_record(projected, radii)
    record["thresholds"] = thresholds
    return projected, record


def layerwise_record(matrices: Sequence[np.ndarray], radii: Sequence[float]) -> dict[str, Any]:
    """Mide la factibilidad global y por capa de ``prod_l {||Z_l||_* <= r_l}``."""
    nuclear = [float(_checked_svd(z, compute_uv=False).sum()) for z in matrices]
    tau = 2.0 * float(sum(radii))
    raw_violation = max(2.0 * sum(nuclear) - tau, 0.0)
    tolerance = feasibility_tolerance(tau)
    layer_violations = [max(n - float(r), 0.0) for n, r in zip(nuclear, radii, strict=True)]
    layer_tolerances = [feasibility_tolerance(2.0 * float(r)) / 2.0 for r in radii]
    return {
        "radii": [float(r) for r in radii],
        "layer_nuclear_norms": nuclear,
        "layer_violations": layer_violations,
        "layers_feasible": bool(
            all(v <= t for v, t in zip(layer_violations, layer_tolerances, strict=True))
        ),
        "omega_after": float(2.0 * sum(nuclear)),
        "sum_radii": float(sum(radii)),
        "tau": tau,
        "raw_violation": float(raw_violation),
        "feasible": bool(raw_violation <= tolerance),
        "tolerance": float(tolerance),
        "mode": "layerwise",
    }


def allocation_proportions(
    reference_weights: Sequence[np.ndarray],
    mode: str = "weights",
) -> tuple[list[float], bool]:
    """Proporciones ``q_l`` de E4 y si se usó el caso degenerado ``q_l = 1/m``.

    Especificación §5: si la referencia es enteramente cero se usa ``1/m`` **y se
    registra**; por eso se devuelve la bandera junto con las proporciones.
    """
    matrices = [np.asarray(weight, dtype=np.float64) for weight in reference_weights]
    if not matrices:
        raise ValueError("at least one layer is required")
    if mode == "weights":
        scores = np.array([matrix.size for matrix in matrices], dtype=np.float64)
    elif mode == "reference":
        scores = np.array(
            [_checked_svd(matrix, compute_uv=False).sum() for matrix in matrices],
            dtype=np.float64,
        )
    elif mode == "uniform":
        scores = np.ones(len(matrices), dtype=np.float64)
    else:
        raise ValueError(f"unknown allocation mode: {mode}")
    total = float(scores.sum())
    if total == 0.0:
        return [1.0 / len(matrices)] * len(matrices), True
    return [float(value) for value in scores / total], False


def allocate_radii(
    reference_weights: Sequence[np.ndarray],
    tau: float,
    mode: str = "weights",
) -> list[float]:
    """Split ``tau/2`` across layers by parameter count or reference energy."""
    if tau < 0:
        raise ValueError("tau must be non-negative")
    proportions, _fallback = allocation_proportions(reference_weights, mode)
    return [float(value * (tau / 2.0)) for value in proportions]


#: Dónde/cómo se calcula la SVD de la penalización NUC (perfil numérico declarado).
#: "train": ``svdvals`` en el dispositivo de entrenamiento (por defecto); "cpu": la matriz
#: se copia a CPU con ``.to("cpu")`` (diferenciable: el gradiente vuelve a la GPU);
#: "cuda-gesvd"/"cuda-gesvdj": driver de cuSOLVER explícito en GPU.
NUC_SVD_BACKENDS: tuple[str, ...] = ("train", "cpu", "cuda-gesvd", "cuda-gesvdj")


def nuclear_norm_torch(matrix: torch.Tensor, backend: str = "train") -> torch.Tensor:
    """Differentiable nuclear norm for the NUC objective (autograd preserved).

    Todas las variantes calculan la misma cantidad y el mismo gradiente
    ``U V^T`` (salvo redondeo); solo cambia dónde corre la SVD. El resultado vuelve
    al dispositivo de ``matrix``.
    """
    if backend == "train":
        return torch.linalg.svdvals(matrix).sum()
    if backend == "cpu":
        if matrix.device.type == "cpu":
            return torch.linalg.svdvals(matrix).sum()
        return torch.linalg.svdvals(matrix.to("cpu")).sum().to(matrix.device)
    if backend in {"cuda-gesvd", "cuda-gesvdj"}:
        if not matrix.is_cuda:
            return torch.linalg.svdvals(matrix).sum()
        driver = backend.removeprefix("cuda-")
        return torch.linalg.svd(matrix, full_matrices=False, driver=driver)[1].sum()
    raise ValueError(f"unknown NUC SVD backend {backend!r}; expected one of {NUC_SVD_BACKENDS}")


def omega_torch(weights: Sequence[torch.Tensor]) -> torch.Tensor:
    """Differentiable ``Omega`` along the training path."""
    total = torch.zeros((), dtype=weights[0].dtype, device=weights[0].device)
    for weight in weights:
        total = total + nuclear_norm_torch(weight)
    return 2.0 * total
