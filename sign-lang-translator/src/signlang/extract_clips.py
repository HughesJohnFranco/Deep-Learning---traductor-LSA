import os
import time
import argparse
import cv2
from datetime import datetime
from mediapipe.python.solutions.holistic import Holistic

from .mediapipe_utils import mediapipe_detection, draw_keypoints
from .features import extraer_puntos, guardar_clip

cv2.setNumThreads(0)


def asegurar_directorio(ruta: str):
    os.makedirs(ruta, exist_ok=True)


def proxima_ruta_indice(directorio, prefijo="internet", ext=".npz"):
    asegurar_directorio(directorio)
    existentes = [
        f
        for f in os.listdir(directorio)
        if f.startswith(prefijo) and f.endswith(ext)
    ]
    nums = []
    for f in existentes:
        base = f[len(prefijo) : -len(ext)]
        try:
            nums.append(int(base))
        except Exception:
            pass
    n = (max(nums) + 1) if nums else 1
    return os.path.join(directorio, f"{prefijo}{n:03d}{ext}")


def dibujar_cruz_central(
    imagen, color=(0, 255, 255), grosor=1, alpha=0.35
):
    """Dibuja cruz en el centro de la imagen para que tomemos referencia de posicion."""
    h, w = imagen.shape[:2]
    cx, cy = w // 2, h // 2
    overlay = imagen.copy()
    cv2.line(
        overlay,
        (cx, 0),
        (cx, h),
        color,
        grosor,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        overlay,
        (0, cy),
        (w, cy),
        color,
        grosor,
        lineType=cv2.LINE_AA,
    )
    cv2.addWeighted(overlay, alpha, imagen, 1 - alpha, 0, dst=imagen)
    return imagen


def main():
    ap = argparse.ArgumentParser("LSA extractor dinamico (multi-clips)")
    ap.add_argument("--etiqueta", default="INTERNET")
    ap.add_argument("--directorio_salida", default="dataset")
    ap.add_argument("--prefijo", default="internet")
    ap.add_argument("--longitud_secuencia", type=int, default=48)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--suavizado", type=float, default=0.35)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "v4l2"],
        default="auto",
    )
    ap.add_argument("--ancho", type=int, default=640)
    ap.add_argument("--alto", type=int, default=480)
    ap.add_argument("--inicio_auto", action="store_true")
    ap.add_argument("--fin_auto", action="store_true")
    ap.add_argument("--frames_inicio_presencia", type=int, default=5)
    ap.add_argument("--frames_fin_ausencia", type=int, default=10)
    ap.add_argument("--refinar_cara", action="store_true")
    ap.add_argument("--id_sujeto", default=None)
    ap.add_argument("--etiqueta_camara", default=None)
    ap.add_argument("--iluminacion", default=None)
    ap.add_argument("--depuracion", action="store_true")

    # Aliases
    ap.add_argument("--label", dest="etiqueta")
    ap.add_argument("--out_dir", dest="directorio_salida")
    ap.add_argument("--prefix", dest="prefijo")
    ap.add_argument("--seq_len", dest="longitud_secuencia", type=int)
    ap.add_argument("--camera", dest="camara", type=int)
    ap.add_argument("--width", dest="ancho", type=int)
    ap.add_argument("--height", dest="alto", type=int)
    ap.add_argument("--autostart", dest="inicio_auto", action="store_true")
    ap.add_argument("--autostop", dest="fin_auto", action="store_true")
    ap.add_argument(
        "--presence_start_frames",
        dest="frames_inicio_presencia",
        type=int,
    )
    ap.add_argument(
        "--absence_stop_frames",
        dest="frames_fin_ausencia",
        type=int,
    )
    ap.add_argument(
        "--refine_face", dest="refinar_cara", action="store_true"
    )
    ap.add_argument("--subject_id", dest="id_sujeto")
    ap.add_argument("--camera_tag", dest="etiqueta_camara")
    ap.add_argument("--lighting", dest="iluminacion")
    ap.add_argument("--debug", dest="depuracion", action="store_true")

    args = ap.parse_args()

    SG_WINDOW = int(os.getenv("SG_WINDOW", "7"))
    SG_POLY = int(os.getenv("SG_POLY", "2"))
    CLAMP_VAL = float(os.getenv("CLAMP_VAL", "5.0"))

    # backend cámara
    flag_backend = 0
    if args.backend == "dshow":
        flag_backend = cv2.CAP_DSHOW
    elif args.backend == "msmf":
        flag_backend = cv2.CAP_MSMF
    elif args.backend == "v4l2":
        flag_backend = cv2.CAP_V4L2

    cap = (
        cv2.VideoCapture(args.camara, flag_backend)
        if flag_backend != 0
        else cv2.VideoCapture(args.camara)
    )
    if not cap.isOpened():
        print(
            f"[ERROR] No se pudo abrir la camara {args.camara} "
            f"(backend={args.backend})."
        )
        print(
            "Sugerencias: probar otro --camara (0/1) y en Windows usar "
            "--backend dshow."
        )
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.alto)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    etiqueta = (args.etiqueta or "CONDUCIR").upper()
    directorio_guardado = os.path.join(
        args.directorio_salida or "dataset", etiqueta
    )

    def nuevo_nombre():
        return proxima_ruta_indice(
            directorio_guardado,
            prefijo=(args.prefijo or "conducir").lower(),
            ext=".npz",
        )

    ruta_guardado = nuevo_nombre()

    holistic = Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=bool(args.refinar_cara),
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    print("Controles: [R]=grabar  [S]=guardar   [C]=cancelar   [ESC]=salir")
    print(
        f"Etiqueta: {etiqueta}  → próximo archivo: "
        f"{os.path.basename(ruta_guardado)}"
    )
    if args.inicio_auto:
        print(
            f"Auto-REC ON ({args.frames_inicio_presencia} frames con manos)"
        )
    if args.fin_auto:
        print(
            f"Auto-STOP ON ({args.frames_fin_ausencia} frames sin manos)"
        )
    print(f"refine_face_landmarks = {bool(args.refinar_cara)}")
    print(
        f"Suavizado: {'Savitzky–Golay' if 'scipy' in globals() else f'EMA(alpha={args.suavizado})'} "
        f"(SG_WINDOW={SG_WINDOW}, SG_POLY={SG_POLY})"
    )

    grabando = False
    secuencia = []
    frames_grabados = 0
    conteo_presencia = 0
    conteo_ausencia = 0
    cant_puntos_cara_usada = None
    t0 = time.time()
    frames_mostrados = 0

    def reset_clip_state(nuevo=True):
        nonlocal grabando, secuencia, frames_grabados
        nonlocal conteo_presencia, conteo_ausencia, ruta_guardado
        grabando = False
        secuencia = []
        frames_grabados = 0
        conteo_presencia = 0
        conteo_ausencia = 0
        if nuevo:
            ruta_guardado = nuevo_nombre()
            print(
                f"[READY] Próximo archivo: {os.path.basename(ruta_guardado)}"
            )

    def save_current_clip():
        nonlocal secuencia, cant_puntos_cara_usada
        if len(secuencia) > 4:
            guardar_clip(
                ruta_guardado,
                secuencia,
                args.longitud_secuencia,
                args.fps,
                etiqueta,
                cant_puntos_cara_usada
                if cant_puntos_cara_usada is not None
                else (478 if args.refinar_cara else 468),
                id_sujeto=args.id_sujeto,
                etiqueta_camara=args.etiqueta_camara,
                iluminacion=args.iluminacion,
                suavizado_window=SG_WINDOW,
                suavizado_poly=SG_POLY,
                ema_alpha=args.suavizado,
                clamp_val=CLAMP_VAL,
            )
            D_face = (
                cant_puntos_cara_usada
                if cant_puntos_cara_usada is not None
                else (478 if args.refinar_cara else 468)
            )
            D_base = D_face * 3 + 33 * 4 + 21 * 3 + 21 * 3
            print(
                f"[OK] Guardado: {ruta_guardado} | T={len(secuencia)} | "
                f"D_base={D_base} -> features={D_base*3}"
            )
        else:
            print("[WARN] Clip demasiado corto, descartado.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] No se pudo leer frame.")
                break

            frame = cv2.flip(frame, 1)
            resultados = mediapipe_detection(frame, holistic)
            imagen = frame.copy()
            draw_keypoints(imagen, resultados)
            dibujar_cruz_central(imagen, color=(0, 0, 0), grosor=1, alpha=0.35)

            cara_ok = resultados.face_landmarks is not None
            mano_i_ok = resultados.left_hand_landmarks is not None
            mano_d_ok = resultados.right_hand_landmarks is not None
            pose_ok = resultados.pose_landmarks is not None

            if mano_i_ok or mano_d_ok:
                conteo_presencia += 1
                conteo_ausencia = 0
            else:
                conteo_ausencia += 1
                conteo_presencia = 0

            if (
                args.inicio_auto
                and not grabando
                and conteo_presencia >= args.frames_inicio_presencia
            ):
                print("Auto-REC: manos detectadas.")
                grabando = True
                secuencia = []
                frames_grabados = 0

            vector, cant_puntos_cara = extraer_puntos(
                resultados,
                cara_refinada_por_defecto=bool(args.refinar_cara),
            )
            if cant_puntos_cara_usada is None:
                cant_puntos_cara_usada = cant_puntos_cara
            elif cant_puntos_cara != cant_puntos_cara_usada:
                print(
                    f"[WARN] cant_puntos_cara cambió "
                    f"{cant_puntos_cara_usada}→{cant_puntos_cara}; "
                    f"mantengo {cant_puntos_cara_usada}"
                )

            if grabando:
                secuencia.append(vector.astype(np.float32))
                frames_grabados += 1

            if (
                args.fin_auto
                and grabando
                and conteo_ausencia >= args.frames_fin_ausencia
            ):
                print("Auto-STOP: manos ausentes, guardando clip...")
                save_current_clip()
                reset_clip_state(nuevo=True)

            color = (0, 255, 0) if grabando else (255, 255, 255)
            cv2.putText(
                imagen,
                f"{etiqueta} -> {os.path.basename(ruta_guardado)}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
            cv2.putText(
                imagen,
                "REC" if grabando else "LISTO",
                (10, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if grabando else (200, 200, 200),
                2,
            )
            cv2.putText(
                imagen,
                f"Frames: {frames_grabados if grabando else 0}",
                (10, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            estado = (
                f"CARA:{'Y' if cara_ok else 'N'}  "
                f"MI:{'Y' if mano_i_ok else 'N'}  "
                f"MD:{'Y' if mano_d_ok else 'N'}  "
                f"POSE:{'Y' if pose_ok else 'N'}"
            )
            cv2.putText(
                imagen,
                estado,
                (10, 104),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 255, 200),
                2,
            )
            cv2.putText(
                imagen,
                "[R] REC  [S] Guardar  [C] Cancelar   [ESC] Salir",
                (10, 132),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
            )

            cv2.imshow("Extracción LSA (multi-clips, refine-aware)", imagen)
            frames_mostrados += 1

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("r") and not grabando:
                print("REC manual...")
                grabando = True
                secuencia = []
                frames_grabados = 0
            elif tecla == ord("s"):
                if grabando:
                    print("Guardando clip...")
                    save_current_clip()
                    reset_clip_state(nuevo=True)
                else:
                    print("[INFO] No hay clip en curso. Iniciá con [R].")
            elif tecla == ord("c"):
                if grabando:
                    print("Cancelado clip (descartado).")
                    reset_clip_state(nuevo=False)
                else:
                    print("[INFO] No hay clip para cancelar.")
            elif tecla == ord("n"):
                if not grabando:
                    ruta_guardado = nuevo_nombre()
                    print(
                        f"[NEXT] Nuevo nombre preparado: "
                        f"{os.path.basename(ruta_guardado)}"
                    )
                else:
                    print(
                        "[WARN] No se cambia nombre mientras estás grabando."
                    )
            elif tecla in (27, ord("x"), ord("q")):
                print("Salida solicitada por usuario.")
                break

            if args.depuracion and frames_mostrados % 30 == 0:
                dt = max(time.time() - t0, 1e-6)
                fps_med = frames_mostrados / dt
                print(
                    f"[DEBUG] FPS~{fps_med:.1f} | grabando={grabando} | "
                    f"presencia={conteo_presencia} ausencia={conteo_ausencia}"
                )

    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            holistic.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
