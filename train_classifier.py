import numpy as np
from PIL import Image
import os
import cv2


def train_classifier(base_dir="data", classifier_path="classifier.yml"):
    """
    Train classifier LBPH dari data wajah.

    Args:
        base_dir: Folder berisi subfolder per orang
        classifier_path: Path untuk menyimpan model classifier

    Returns:
        dict: {'success': bool, 'message': str, 'persons_count': int}
    """
    faces = []
    ids = []

    # Validasi folder base_dir
    if not os.path.isdir(base_dir):
        return {
            'success': False,
            'message': f"Error: Folder {base_dir} tidak ditemukan.",
            'persons_count': 0
        }

    # Kumpulkan semua subfolder di base_dir dan urutkan abjad
    subdirs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])

    if not subdirs:
        return {
            'success': False,
            'message': f"Error: Tidak ada subfolder gambar sama sekali di dalam {base_dir}",
            'persons_count': 0
        }

    print(f"Ditemukan {len(subdirs)} orang untuk ditraining:")

    for i, folder_name in enumerate(subdirs, start=1):
        print(f"  [{i}] Memproses gambar untuk: {folder_name.capitalize()}")
        folder_path = os.path.join(base_dir, folder_name)
        paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(".jpg")]

        for image_path in paths:
            # Baca gambar, ubah ke grayscale
            img = Image.open(image_path).convert("L")
            imageNp = np.array(img, "uint8")

            # Gunakan ID 'i' yang berkorespondensi dengan urutan folder (1, 2, 3...)
            faces.append(imageNp)
            ids.append(i)

    if not faces:
        return {
            'success': False,
            'message': "Error: Tidak ada file gambar (.jpg) yang bisa dibaca.",
            'persons_count': 0
        }

    ids = np.array(ids)

    # Train LBPH face recognizer dan simpan ke classifier.yml
    print("\nMelatih model (ini mungkin butuh beberapa saat)...")
    try:
        clf = cv2.face.LBPHFaceRecognizer_create()
        clf.train(faces, ids)
        clf.write(classifier_path)
        print(f"Training berhasil! Model disimpan sebagai '{classifier_path}'.")

        return {
            'success': True,
            'message': f"Training berhasil! Model disimpan sebagai '{classifier_path}'.",
            'persons_count': len(subdirs)
        }
    except Exception as e:
        return {
            'success': False,
            'message': f"Error saat training: {str(e)}",
            'persons_count': 0
        }


def get_id_to_name_mapping(base_dir="data"):
    """
    Dapatkan mapping ID ke nama berdasarkan urutan abjad folder.

    Returns:
        dict: {id: name} misal {1: 'Fatih', 2: 'Budi'}
    """
    id_to_name = {}
    if os.path.isdir(base_dir):
        subdirs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
        for i, nama_folder in enumerate(subdirs, start=1):
            id_to_name[i] = nama_folder.capitalize()
    return id_to_name


if __name__ == "__main__":
    result = train_classifier("data")
    if result['success']:
        print(f"\n✓ {result['message']}")
        print(f"  Total orang: {result['persons_count']}")
    else:
        print(f"\n{result['message']}")
