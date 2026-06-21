"""
histogram_matching_parallel.py

Aplica histogram matching en paralelo usando multiprocessing.
Genera versiones poca luz de los datasets nuevos.

Uso:
    py -3 histogram_matching_parallel.py
"""

import os
import shutil
import numpy as np
from PIL import Image
from multiprocessing import Pool, cpu_count


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REFERENCE_DATASETS = [
    "referencia_luz_examen_cilv2",
    "referencia_luz_examen_carril_ext_cilv2",
]

TARGET_DATASETS = [
    "normal_dir1_cilv2",
    "normal_carril_ext_dir2_cilv2",
    "normal_dir2_mirrored_cilv2",
    "normal_carril_ext_dir1_mirrored_cilv2",
    "peaton_parado_nuevo_carril_ext_cilv2",
    "peaton_parado_nuevo_carril_int_cilv2",
    "peaton_parado_brusco_nuevo_carril_ext_cilv2",
    "peaton_parado_brusco_nuevo_carril_int_cilv2",
    "overtake_obstaculo_parcial_carril_int_x2_5_cilv2",
    "overtake_obstaculo_parcial_carril_ext_x2_5_cilv2",
    "recovery_esquina_carril_int_x12000_cilv2",
    "recovery_esquina_carril_ext_x12000_cilv2",
    "recovery_lateral_carril_int_x12000_cilv2",
    "recovery_lateral_carril_ext_x12000_cilv2"
]

N_WORKERS = max(1, cpu_count() - 1)


def compute_cdfs(episode_dir, max_images=500):
    pngs = sorted([f for f in os.listdir(episode_dir) if f.endswith(".png")])[:max_images]
    counts = [np.zeros(256, dtype=np.int64) for _ in range(3)]
    for fname in pngs:
        img = np.array(Image.open(os.path.join(episode_dir, fname)).convert("RGB"))
        for c in range(3):
            counts[c] += np.bincount(img[:, :, c].ravel(), minlength=256)
    cdfs = []
    for c in range(3):
        cdf = counts[c].cumsum().astype(np.float64)
        cdf /= cdf[-1]
        cdfs.append(cdf)
    return cdfs


def compute_reference_cdfs():
    counts = [np.zeros(256, dtype=np.int64) for _ in range(3)]
    for dataset_name in REFERENCE_DATASETS:
        episode_dir = os.path.join(BASE_DIR, dataset_name, "episode_001")
        if not os.path.exists(episode_dir):
            print(f"  [SKIP] No encontrado: {episode_dir}")
            continue
        pngs = sorted([f for f in os.listdir(episode_dir) if f.endswith(".png")])[:500]
        for fname in pngs:
            img = np.array(Image.open(os.path.join(episode_dir, fname)).convert("RGB"))
            for c in range(3):
                counts[c] += np.bincount(img[:, :, c].ravel(), minlength=256)
    cdfs = []
    for c in range(3):
        cdf = counts[c].cumsum().astype(np.float64)
        cdf /= cdf[-1]
        cdfs.append(cdf)
    return cdfs


def compute_luts(src_cdfs, ref_cdfs):
    return [np.searchsorted(ref_cdfs[c], src_cdfs[c]).astype(np.uint8) for c in range(3)]


def process_single_image(args):
    src_path, dst_path, luts = args
    img = np.array(Image.open(src_path).convert("RGB"))
    matched = np.stack([luts[c][img[:, :, c]] for c in range(3)], axis=2)
    Image.fromarray(matched).save(dst_path)


def process_dataset(dataset_name, ref_cdfs):
    src_dir  = os.path.join(BASE_DIR, dataset_name, "episode_001")
    dst_name = dataset_name.replace("_cilv2", "_poca_luz_cilv2")
    dst_dir  = os.path.join(BASE_DIR, dst_name, "episode_001")

    if not os.path.exists(src_dir):
        print(f"[SKIP] No encontrado: {src_dir}")
        return

    if os.path.exists(dst_dir):
        print(f"[SKIP] Ya existe: {dst_name}")
        return

    os.makedirs(dst_dir, exist_ok=True)
    print(f"[MATCH] {dataset_name} → {dst_name}")

    files = os.listdir(src_dir)
    pngs  = sorted([f for f in files if f.endswith(".png")])
    jsons = [f for f in files if f.endswith(".json")]

    src_cdfs = compute_cdfs(src_dir, max_images=500)
    luts = compute_luts(src_cdfs, ref_cdfs)

    tasks = [
        (
            os.path.join(src_dir, fname),
            os.path.join(dst_dir, fname),
            luts
        )
        for fname in pngs
    ]

    with Pool(processes=N_WORKERS) as pool:
        for i, _ in enumerate(pool.imap_unordered(process_single_image, tasks, chunksize=50)):
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(pngs)} imagenes...")

    for fname in jsons:
        shutil.copy2(os.path.join(src_dir, fname), os.path.join(dst_dir, fname))

    print(f"  Hecho. {len(pngs)} imagenes + {len(jsons)} JSONs.\n")


def main():
    print(f"Usando {N_WORKERS} workers en paralelo.\n")
    print("Calculando CDFs de referencia (poca luz)...")
    ref_cdfs = compute_reference_cdfs()
    print("  CDFs listas.\n")

    for dataset_name in TARGET_DATASETS:
        process_dataset(dataset_name, ref_cdfs)

    print("Todos los datasets procesados.")
    print("Nuevas carpetas creadas con sufijo '_poca_luz_cilv2'.")


if __name__ == "__main__":
    main()
