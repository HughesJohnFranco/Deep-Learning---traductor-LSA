import os
import numpy as np
from datetime import datetime

# ---------------------------------------------------------------------
# Suavizado -- derivadas -- resample
# ---------------------------------------------------------------------


def ema_series(x: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Exponential Moving Average sobre una secuencia (T, D)."""
    if x.size == 0:
        return x
    out = np.empty_like(x)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = alpha * x[t] + (1.0 - alpha) * out[t - 1]
    return out


def suavizar_senal(
    x: np.ndarray,
    window: int = 7,
    poly: int = 2,
    alpha_ema: float = 0.35,
) -> np.ndarray:
    if len(x) < 3:
        return x

    try:
        from scipy.signal import savgol_filter  # type: ignore

        if len(x) >= window and window % 2 == 1:
            return savgol_filter(
                x,
                window_length=window,
                polyorder=poly,
                axis=0,
                mode="interp",
            )
    except Exception:
        pass

    return ema_series(x, alpha=alpha_ema)


def derivada_central(x: np.ndarray) -> np.ndarray:
    #Derivada central por diferencias finitas sobre una secuencia
    if len(x) == 0:
        return x
    T, D = x.shape
    v = np.zeros_like(x)
    if T == 1:
        return v
    v[0] = x[1] - x[0]
    v[-1] = x[-1] - x[-2]
    if T > 2:
        v[1:-1] = (x[2:] - x[:-2]) * 0.5
    return v


def interpolar_secuencia(secuencia: np.ndarray, longitud_objetivo: int) -> np.ndarray:
    #Re-muestrea una secuencia (T, D) a longitud_objetivo usando interp 1D.
    if len(secuencia) == longitud_objetivo:
        return np.asarray(secuencia, dtype=np.float32)
    if len(secuencia) == 0:
        return np.zeros(
            (longitud_objetivo, secuencia.shape[1]), dtype=np.float32
        )
    secuencia = np.asarray(secuencia, dtype=np.float32)
    x0 = np.linspace(0.0, 1.0, len(secuencia))
    x1 = np.linspace(0.0, 1.0, longitud_objetivo)
    return np.stack(
        [np.interp(x1, x0, secuencia[:, d]) for d in range(secuencia.shape[1])],
        axis=1,
    )


def clamp(x: np.ndarray, v: float = 5.0) -> np.ndarray:
    return np.clip(x, -v, v)


# ---------------------------------------------------------------------
# Extracción de keypoints (vector frame) desde resultados de Holistic
# ---------------------------------------------------------------------


def extraer_puntos(resultados, cara_refinada_por_defecto: bool = True):
    """
    Convierte los landmarks de MediaPipe Holistic en un vector 1D:
    [cara_xyz, pose_xyzw, mano_izq_xyz, mano_der_xyz]
    """
    def lms_a_xyz(lms, incluir_vis=False):
        if lms is None:
            return None
        out = []
        for lm in lms.landmark:
            if incluir_vis:
                out.extend([lm.x, lm.y, lm.z, lm.visibility])
            else:
                out.extend([lm.x, lm.y, lm.z])
        return np.array(out, dtype=np.float32)

    cara_arr = lms_a_xyz(resultados.face_landmarks, incluir_vis=False)
    if cara_arr is not None:
        cant_puntos_cara = cara_arr.shape[0] // 3
    else:
        cant_puntos_cara = 478 if cara_refinada_por_defecto else 468
        cara_arr = np.zeros(cant_puntos_cara * 3, np.float32)

    pose_arr = lms_a_xyz(resultados.pose_landmarks, incluir_vis=True)
    if pose_arr is None:
        pose_arr = np.zeros(33 * 4, np.float32)

    mano_izq_arr = lms_a_xyz(resultados.left_hand_landmarks, incluir_vis=False)
    if mano_izq_arr is None:
        mano_izq_arr = np.zeros(21 * 3, np.float32)

    mano_der_arr = lms_a_xyz(resultados.right_hand_landmarks, incluir_vis=False)
    if mano_der_arr is None:
        mano_der_arr = np.zeros(21 * 3, np.float32)

    vector = np.concatenate([cara_arr, pose_arr, mano_izq_arr, mano_der_arr], axis=0)
    return vector, cant_puntos_cara


# ---------------------------------------------------------------------
# Normalización por torso y manos locales
# ---------------------------------------------------------------------


def _bloques_offsets(D_face_pts: int):
    off_face = D_face_pts * 3
    off_pose = off_face
    len_pose = 33 * 4
    off_lh = off_pose + len_pose
    len_lh = 21 * 3
    off_rh = off_lh + len_lh
    len_rh = 21 * 3
    return off_face, off_pose, len_pose, off_lh, len_lh, off_rh, len_rh


def _presence_from_block(block: np.ndarray) -> float:
    return float(np.any(np.abs(block) > 1e-8))


def normalizar_por_torso_por_frame(
    frame_vec: np.ndarray,
    cant_puntos_cara: int,
    vis_thr: float = 0.5,
    eps: float = 1e-6,
):
    v = frame_vec.copy()
    (
        off_face,
        off_pose,
        len_pose,
        off_lh,
        len_lh,
        off_rh,
        len_rh,
    ) = _bloques_offsets(cant_puntos_cara)

    pose = v[off_pose : off_pose + len_pose].reshape(33, 4)
    L_SH, R_SH = 11, 12
    L_HIP, R_HIP = 23, 24

    vis_sh = 0.5 * (pose[L_SH, 3] + pose[R_SH, 3])
    vis_hip = 0.5 * (pose[L_HIP, 3] + pose[R_HIP, 3])

    if vis_sh >= vis_thr:
        pL, pR = pose[L_SH, :3], pose[R_SH, :3]
    elif vis_hip >= vis_thr:
        pL, pR = pose[L_HIP, :3], pose[R_HIP, :3]
    else:
        return v, vis_sh, vis_hip, 0.0, 0.0

    centro = 0.5 * (pL + pR)
    escala = float(np.linalg.norm(pL - pR) + eps)

    vis_mask = np.zeros_like(v, dtype=bool)
    for k in range(33):
        vis_mask[off_pose + k * 4 + 3] = True

    D = v.shape[0]
    i = 0
    while i < D:
        if vis_mask[i]:
            i += 1
            continue
        for j in range(3):
            if i + j < D and not vis_mask[i + j]:
                v[i + j] = (v[i + j] - centro[j]) / escala
        i += 3

    return v, vis_sh, vis_hip, escala if vis_sh >= vis_thr else 0.0, escala if vis_hip >= vis_thr else 0.0


def normalizar_por_torso(
    secuencia: np.ndarray,
    cant_puntos_cara: int,
    valor_clamp: float = 5.0,
    vis_thr: float = 0.5,
):
    T, D = secuencia.shape
    arr_out = np.empty_like(secuencia)
    stats = np.zeros((T, 6), dtype=np.float32)

    (
        off_face,
        off_pose,
        len_pose,
        off_lh,
        len_lh,
        off_rh,
        len_rh,
    ) = _bloques_offsets(cant_puntos_cara)

    for t in range(T):
        v = secuencia[t]
        v_norm, vis_sh, vis_hip, esc_sh, esc_hip = normalizar_por_torso_por_frame(
            v,
            cant_puntos_cara,
            vis_thr=vis_thr,
        )
        arr_out[t] = clamp(v_norm, valor_clamp)
        pres_lh = _presence_from_block(v[off_lh : off_lh + len_lh])
        pres_rh = _presence_from_block(v[off_rh : off_rh + len_rh])
        stats[t] = np.array(
            [vis_sh, vis_hip, pres_lh, pres_rh, esc_sh, esc_hip],
            dtype=np.float32,
        )

    return arr_out, stats


def _mano_local_from_block(block_xyz: np.ndarray) -> np.ndarray:
    pts = block_xyz.reshape(21, 3)
    if np.all(np.abs(pts) < 1e-8):
        return np.zeros_like(pts)
    wrist = pts[0]
    p_idx = pts[5]
    p_pky = pts[17]
    u = p_idx - wrist
    v = p_pky - wrist
    if np.linalg.norm(u) < 1e-8 or np.linalg.norm(v) < 1e-8:
        return pts - wrist
    e1 = u / (np.linalg.norm(u) + 1e-8)
    w = np.cross(u, v)
    if np.linalg.norm(w) < 1e-8:
        return pts - wrist
    e3 = w / (np.linalg.norm(w) + 1e-8)
    e2 = np.cross(e3, e1)
    e2 = e2 / (np.linalg.norm(e2) + 1e-8)
    R = np.stack([e1, e2, e3], axis=1)
    centered = pts - wrist
    local = centered @ R
    return local


def manos_locales(arr_norm: np.ndarray, cant_puntos_cara: int) -> np.ndarray:
    """Devuelve coordenadas mano-céntricas izquierda y derecha."""
    T, D = arr_norm.shape
    (
        off_face,
        off_pose,
        len_pose,
        off_lh,
        len_lh,
        off_rh,
        len_rh,
    ) = _bloques_offsets(cant_puntos_cara)
    out = np.zeros((T, len_lh + len_rh), dtype=np.float32)
    for t in range(T):
        lh = arr_norm[t, off_lh : off_lh + len_lh]
        rh = arr_norm[t, off_rh : off_rh + len_rh]
        lh_loc = _mano_local_from_block(lh).reshape(-1)
        rh_loc = _mano_local_from_block(rh).reshape(-1)
        out[t, :len_lh] = lh_loc
        out[t, len_lh:] = rh_loc
    return out


# ---------------------------------------------------------------------
# Guardado de clip a .npz (dataset)
# ---------------------------------------------------------------------


def guardar_clip(
    ruta: str,
    secuencia,
    longitud_secuencia: int,
    fps: int,
    etiqueta: str,
    cant_puntos_cara: int,
    id_sujeto=None,
    etiqueta_camara=None,
    iluminacion=None,
    suavizado_window: int = 7,
    suavizado_poly: int = 2,
    ema_alpha: float = 0.35,
    clamp_val: float = 5.0,
):
    arr = np.stack(secuencia, axis=0).astype(np.float32)
    arr_norm, stats = normalizar_por_torso(
        arr,
        cant_puntos_cara,
        valor_clamp=clamp_val,
    )
    arr_smooth = suavizar_senal(
        arr_norm,
        window=suavizado_window,
        poly=suavizado_poly,
        alpha_ema=ema_alpha,
    )
    arr_L = interpolar_secuencia(arr_smooth, longitud_secuencia)
    stats_L = interpolar_secuencia(stats, longitud_secuencia)
    vel = derivada_central(arr_L)
    acc = derivada_central(vel)
    feats = np.concatenate([arr_L, vel, acc], axis=1).astype(np.float32)
    hands_local = manos_locales(arr_L, cant_puntos_cara).astype(np.float32)

    meta = {
        "fps": np.array([fps], dtype=np.int32),
        "etiqueta": np.array([etiqueta.upper()]),
        "longitud_secuencia": np.array([longitud_secuencia], dtype=np.int32),
        "cant_puntos_cara": np.array([cant_puntos_cara], dtype=np.int32),
        "creado": np.array([datetime.now().isoformat()]),
    }
    if id_sujeto is not None:
        meta["id_sujeto"] = np.array([str(id_sujeto)])
    if etiqueta_camara is not None:
        meta["etiqueta_camara"] = np.array([str(etiqueta_camara)])
    if iluminacion is not None:
        meta["iluminacion"] = np.array([str(iluminacion)])

    os.makedirs(os.path.dirname(ruta), exist_ok=True)

    np.savez_compressed(
        ruta,
        keypoints=arr_L.astype(np.float32),
        features=feats.astype(np.float32),
        hand_local=hands_local,
        stats=stats_L.astype(np.float32),
        **meta,
    )
