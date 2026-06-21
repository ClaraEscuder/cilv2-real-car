"""
augment_datasets.py

1. Duplica los datasets de overtake con sufijo _duplicado
2. Multiplica los frames de los datasets de recovery hasta llegar a 7000 frames

Uso:
    py -3 augment_datasets.py
"""

import os
import json
import shutil


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_FRAMES = 12000

OVERTAKE_DATASETS = [
    "overtake_estatico_dir1_cilv2",
    "overtake_estatico_carril_ext_dir2_cilv2",
]

RECOVERY_DATASETS = [
    "recovery_esquina_carril_ext_cilv2",
    "recovery_esquina_carril_int_cilv2",
    "recovery_lateral_carril_ext_cilv2",
    "recovery_lateral_carril_int_cilv2",
    "recovery_lateral_perpendicular_cilv2",
    "recovery_lateral_perpendicular_carril_ext_cilv2",
    "recovery_lateral_perpendicular_carril_ext_fuera_cilv2",
]


def duplicate_overtake(dataset_name):
    src_dir = os.path.join(BASE_DIR, dataset_name, "episode_001")
    dst_name = dataset_name.replace("_cilv2", "_duplicado_cilv2")
    dst_dir = os.path.join(BASE_DIR, dst_name, "episode_001")

    if not os.path.exists(src_dir):
        print(f"[SKIP] No encontrado: {src_dir}")
        return

    if os.path.exists(dst_dir):
        print(f"[SKIP] Ya existe: {dst_name}")
        return

    print(f"[DUPLICAR] {dataset_name} → {dst_name}")
    shutil.copytree(src_dir, dst_dir)
    files = len(os.listdir(dst_dir))
    print(f"  Hecho. {files} archivos copiados.\n")


def multiply_recovery(dataset_name):
    src_dir = os.path.join(BASE_DIR, dataset_name, "episode_001")
    dst_name = dataset_name.replace("_cilv2", "_x12000_cilv2")
    dst_dir = os.path.join(BASE_DIR, dst_name, "episode_001")

    if not os.path.exists(src_dir):
        print(f"[SKIP] No encontrado: {src_dir}")
        return

    if os.path.exists(dst_dir):
        print(f"[SKIP] Ya existe: {dst_name}")
        return

    os.makedirs(dst_dir, exist_ok=True)

    pngs  = sorted([f for f in os.listdir(src_dir) if f.endswith(".png")])
    jsons = sorted([f for f in os.listdir(src_dir) if f.endswith(".json")])

    if len(pngs) == 0:
        print(f"[SKIP] Sin imágenes en: {src_dir}")
        return

    print(f"[MULTIPLICAR] {dataset_name} ({len(pngs)} frames) → {dst_name} (~{TARGET_FRAMES} frames)")

    copied = 0
    rep = 0
    while copied < TARGET_FRAMES:
        for png, jsn in zip(pngs, jsons):
            if copied >= TARGET_FRAMES:
                break

            new_name = f"{copied:06d}"
            shutil.copy2(
                os.path.join(src_dir, png),
                os.path.join(dst_dir, f"img1_{new_name}.png")
            )
            with open(os.path.join(src_dir, jsn), "r") as f:
                data = json.load(f)
            with open(os.path.join(dst_dir, f"cmd_fix_bus_{new_name}.json"), "w") as f:
                json.dump(data, f, indent=2)

            copied += 1

        rep += 1

    print(f"  Hecho. {copied} frames generados ({rep} repeticiones).\n")


def main():
    print("=== DUPLICANDO OVERTAKES ===\n")
    for dataset_name in OVERTAKE_DATASETS:
        duplicate_overtake(dataset_name)

    print("=== MULTIPLICANDO RECOVERY ===\n")
    for dataset_name in RECOVERY_DATASETS:
        multiply_recovery(dataset_name)

    print("Augmentación completada.")


if __name__ == "__main__":
    main()
