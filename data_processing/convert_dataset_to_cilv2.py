import os
import json
import csv
import argparse
import shutil
from PIL import Image


def convert_dataset(input_dir, output_dir, force_direction=4.0):
    csv_path = os.path.join(input_dir, "labels.csv")
    images_dir = os.path.join(input_dir, "images")

    if not os.path.exists(csv_path):
        raise FileNotFoundError("No encuentro labels.csv en " + csv_path)
    if not os.path.exists(images_dir):
        raise FileNotFoundError("No encuentro la carpeta images en " + images_dir)

    #crear carpeta de salida
    episode_dir = os.path.join(output_dir, "episode_001")
    os.makedirs(episode_dir, exist_ok=True)

    # leer el csv
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print("Total frames en CSV:", len(rows))

    converted = 0
    skipped = 0

    for i, row in enumerate(rows):
        timestamp = row["timestamp"].strip()
        image_file = row["image_file"].strip()
        accel = float(row["acceleration"])
        steer = float(row["steering"])
        speed = float(row["speed"])

        direction = force_direction

        #ruta de la imagen original:
        src_img = os.path.join(images_dir, image_file)
        if not os.path.exists(src_img):
            skipped += 1
            continue

        #convertir jpg --> png
        dst_img = os.path.join(episode_dir, "img1_" + timestamp + ".png")
        try:
            img = Image.open(src_img).convert("RGB")
            img.save(dst_img, "PNG")
        except Exception as e:
            print("Error con la imagen", src_img, ":", e)
            skipped += 1
            continue

        # generar el json con los 4
        json_data = {
            "speed": speed,
            "steer": steer,
            "acceleration": accel,
            "direction": direction,
        }
        json_path = os.path.join(episode_dir, "cmd_fix_bus_" + timestamp + ".json")
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)

        converted += 1
        if converted % 500 == 0:
            print("  procesados", converted, "frames...")

    print("---------")
    print("Convertidos:", converted)
    print("Saltados:", skipped)
    print("Output en:", episode_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Carpeta con labels.csv y images/")
    parser.add_argument("--output", required=True, help="Carpeta destino (se crea sola)")
    parser.add_argument("--direction", type=float, default=4.0, help="Direction a forzar (default 4.0 = LaneFollow)")
    args = parser.parse_args()

    convert_dataset(args.input, args.output, force_direction=args.direction)


if __name__ == "__main__":
    main()
