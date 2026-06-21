"""
Extrae SOLO los frames de rearranque puros (speed < 0.02 AND accel >= 0.8)
de los 4 datasets de peaton parado nuevo, sin contexto previo,
y los multiplica x50, generando 4 episodios (uno por dataset).

Resultado:
  rearranques_x50_cilv2/
    episode_001/  (peaton_parado_nuevo_carril_ext, ~34850 frames)
    episode_002/  (peaton_parado_nuevo_carril_int, ~35700 frames)
    episode_003/  (peaton_parado_brusco_nuevo_carril_ext, ~36950 frames)
    episode_004/  (peaton_parado_brusco_nuevo_carril_int, ~38550 frames)

  Total: ~146050 frames

Para multiplicar mantenemos los mismos ficheros pero generamos N timestamps
distintos por cada copia, para que el dataloader los trate como frames separados
dentro del mismo episodio.
"""

import os
import json
import shutil
import argparse
import re


def parse_timestamp(filename):
    m = re.search(r"cmd_fix_bus_(\d+)\.json", filename)
    if m:
        return int(m.group(1))
    return None


def get_frames_ordenados(episode_dir):
    """Devuelve lista de (timestamp, json_filename, png_filename) ordenada por timestamp"""
    jsons = [f for f in os.listdir(episode_dir) if f.startswith("cmd_fix_bus_") and f.endswith(".json")]
    frames = []
    for jf in jsons:
        ts = parse_timestamp(jf)
        if ts is None:
            continue
        png = f"img1_{ts}.png"
        png_path = os.path.join(episode_dir, png)
        if not os.path.exists(png_path):
            continue
        frames.append((ts, jf, png))
    frames.sort(key=lambda x: x[0])
    return frames


def extraer_rearranques(episode_dir, speed_max=0.02, accel_min=0.8):
    """Devuelve solo los frames que cumplen los criterios de rearranque"""
    frames = get_frames_ordenados(episode_dir)
    rearranque_frames = []
    for ts, jf, png in frames:
        with open(os.path.join(episode_dir, jf), "r") as f:
            data = json.load(f)
        speed = float(data.get("speed", 0))
        accel = float(data.get("acceleration", 0))
        if speed < speed_max and accel >= accel_min:
            rearranque_frames.append((ts, jf, png, data))
    return rearranque_frames


def procesar_dataset_a_un_episodio(input_dataset_dir, output_episode_dir, n_multiply, label):
    """Procesa un dataset entero, extrae los rearranques puros, multiplica x N
    y los guarda todos en un solo episodio de salida"""
    print(f"\n{'=' * 80}")
    print(f"Procesando: {label}")
    print(f"{'=' * 80}")

    ep_src = os.path.join(input_dataset_dir, "episode_001")
    if not os.path.exists(ep_src):
        print(f"ATENCION: no existe {ep_src}, salto.")
        return 0

    rearranque_frames = extraer_rearranques(ep_src)
    n_frames_unicos = len(rearranque_frames)
    print(f"Frames de rearranque puros: {n_frames_unicos}")
    print(f"Multiplicando x{n_multiply}")
    print(f"Frames de salida esperados: {n_frames_unicos * n_multiply}")

    os.makedirs(output_episode_dir, exist_ok=True)

    # generar las N copias dentro del mismo episodio
    # para que el dataloader los vea como distintos, usamos timestamps unicos
    # estrategia: ts_original + (copia * 10^13) → cada copia tiene rango propio

    written = 0
    timestamp_offset_step = 10 ** 13  # offset grande para que no choquen

    for copia in range(n_multiply):
        offset = copia * timestamp_offset_step
        for ts, jf, png, data in rearranque_frames:
            new_ts = ts + offset
            new_png = f"img1_{new_ts}.png"
            new_json = f"cmd_fix_bus_{new_ts}.json"

            # copiar el PNG
            src_png = os.path.join(ep_src, png)
            dst_png = os.path.join(output_episode_dir, new_png)
            shutil.copy2(src_png, dst_png)

            # crear el JSON con los mismos datos (no se modifica nada salvo el nombre)
            dst_json = os.path.join(output_episode_dir, new_json)
            with open(dst_json, "w") as f:
                json.dump(data, f, indent=2)

            written += 1

        if (copia + 1) % 10 == 0:
            print(f"  Procesadas {copia + 1}/{n_multiply} copias ({written} frames escritos)")

    print(f"Total frames escritos: {written}")
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", required=True,
                        help="Carpeta que contiene los 4 datasets de peaton parado")
    parser.add_argument("--output", required=True,
                        help="Carpeta destino del nuevo dataset multiplicado")
    parser.add_argument("--multiply", type=int, default=50, help="Factor de multiplicacion (default 50)")
    args = parser.parse_args()

    datasets = [
        ("peaton_parado_nuevo_carril_ext_cilv2", "episode_001"),
        ("peaton_parado_nuevo_carril_int_cilv2", "episode_002"),
        ("peaton_parado_brusco_nuevo_carril_ext_cilv2", "episode_003"),
        ("peaton_parado_brusco_nuevo_carril_int_cilv2", "episode_004"),
    ]

    os.makedirs(args.output, exist_ok=True)

    total_written = 0
    for ds, output_ep in datasets:
        ds_path = os.path.join(args.base_dir, ds)
        if not os.path.exists(ds_path):
            print(f"ATENCION: no existe {ds_path}, salto.")
            continue
        output_ep_path = os.path.join(args.output, output_ep)
        written = procesar_dataset_a_un_episodio(
            ds_path,
            output_ep_path,
            n_multiply=args.multiply,
            label=ds,
        )
        total_written += written

    print()
    print("=" * 80)
    print("RESUMEN FINAL")
    print("=" * 80)
    print(f"Total frames escritos: {total_written}")
    print(f"Carpeta de salida: {args.output}")
    print()
    print("Estructura resultante:")
    print(f"  {args.output}/")
    print(f"    episode_001/  (peaton_parado_nuevo_carril_ext)")
    print(f"    episode_002/  (peaton_parado_nuevo_carril_int)")
    print(f"    episode_003/  (peaton_parado_brusco_nuevo_carril_ext)")
    print(f"    episode_004/  (peaton_parado_brusco_nuevo_carril_int)")
    print()
    print("Siguiente paso: subir esta carpeta al cluster con scp.")


if __name__ == "__main__":
    main()