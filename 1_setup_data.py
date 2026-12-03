import os
import zipfile
import tarfile
import gdown


def main():
    os.makedirs("./data", exist_ok=True)

    file_id = "18yTJe0l_vnW5MXoOJiCZqlicbY0R8RkV"
    output_path = "./data/dataset_hotel.csv"

    url = f"https://drive.google.com/uc?id={file_id}"
    print("Descargando dataset desde Google Drive hacia ./data/ ...")
    downloaded = gdown.download(url, output_path, quiet=False, fuzzy=True)

    if not downloaded or not os.path.exists(output_path):
        raise FileNotFoundError("Error: No se pudo descargar el dataset desde Google Drive.")

    # Si el archivo en Drive estuviera comprimido (.zip o .tar.gz), descomprimir en ./data/
    if zipfile.is_zipfile(output_path):
        with zipfile.ZipFile(output_path, "r") as zf:
            zf.extractall("./data")
    elif tarfile.is_tarfile(output_path):
        with tarfile.open(output_path, "r:*") as tf:
            tf.extractall("./data")

    print(f"Dataset preparado exitosamente en {output_path}")


if __name__ == "__main__":
    main()
