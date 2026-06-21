"""
mirror_datasets.py

Aplica mirror horizontal a las imagenes y invierte el steering
de los episodios indicados. Opera sobre el formato CILv2 (PNG + JSON).

Uso:
    py -3 mirror_datasets.py
"""

import os
import json
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TO_MIRROR = [
    "normal_dir2_cilv2",
    "normal_carril_ext_dir1_cilv2",
    "peaton_parado_dir2_cilv2",
    "peaton_parado_carril_ext_dir1_cilv2",
    "peaton_cruzando_dir2_cilv2",
    "poca_luz_dir2_cilv2",
]


def mirror_episode(episode_dir):
    for fname in os.listdir(episode_dir):
        fpath = os.path.join(episode_dir, fname)

        if fname.endswith(".png"):
            img = Image.open(fpath)
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img.save(fpath)

        elif fname.startswith("cmd_fix_bus_") and fname.endswith(".json"):
            with open(fpath, "r") as f:
                data = json.load(f)
            data["steer"] = -data["steer"]
            with open(fpath, "w") as f:
                json.dump(data, f, indent=2)


def main():
    for dataset_name in TO_MIRROR:
        dataset_path = os.path.join(BASE_DIR, dataset_name, "episode_001")

        if not os.path.exists(dataset_path):
            print(f"[SKIP] No encontrado: {dataset_path}")
            continue

        print(f"[MIRROR] {dataset_name}...")
        mirror_episode(dataset_path)
        print(f"  Hecho.")

    print("\nTodos los datasets procesados.")


if __name__ == "__main__":
    main()
