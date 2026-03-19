import cv2
import os


def generate_dataset(DATA_DIR, img, user_id, img_id):
    """
    Menyimpan ROI wajah sebagai file gambar ke DATA_DIR.
    Format nama file: data.<user_id>.<img_id>.jpg
    """
    filename = os.path.join(DATA_DIR, f"data.{user_id}.{img_id}.jpg")
    cv2.imwrite(filename, img)


def draw_boundary(img, classifier, scaleFactor, minNeighbors, color, text):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = classifier.detectMultiScale(gray, scaleFactor, minNeighbors)
    coords = []
    for (x, y, w, h) in features:
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, text, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        coords = [x, y, w, h]
    return coords, img


def detect(img, faceCascade, DATA_DIR, save_count):
    """
    save_count: nomor urut untuk file yang disimpan (hanya naik saat wajah tersimpan).
    Returns: (img, next_save_count atau None). next_save_count = save_count + 1 jika baru simpan.
    """
    color = {
        "blue": (255, 0, 0),
        "red": (0, 0, 255),
        "green": (0, 255, 0),
    }
    coords, img = draw_boundary(img, faceCascade, 1.1, 10, color["blue"], "ini muka ya")

    if len(coords) == 4:
        roi_img = img[coords[1]:coords[1]+coords[3], coords[0]:coords[0]+coords[2]]
        user_id = 1
        generate_dataset(DATA_DIR, roi_img, user_id, save_count)
        return img, save_count + 1
    return img, None


def run_collect_data(nama_folder, base_dir="data", face_cascade_path="haarcascade_frontalface_default.xml"):
    """
    Jalankan modul pengumpulan data wajah.
    Mengembalikan jumlah gambar yang tersimpan.
    """
    DATA_DIR = os.path.join(base_dir, nama_folder)
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"Dataset akan disimpan di: {os.path.abspath(DATA_DIR)}")

    faceCascade = cv2.CascadeClassifier(face_cascade_path)
    if faceCascade.empty():
        raise RuntimeError(f"Gagal memuat haarcascade dari: {face_cascade_path}")

    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        raise RuntimeError("Kamera tidak bisa dibuka. Coba ganti index (misal 1) atau cek izin kamera.")

    save_count = 1
    print(f"Mulai mendeteksi wajah untuk '{nama_folder}'. Tekan 'q' untuk keluar.")

    try:
        while True:
            ret, img = video_capture.read()
            if not ret:
                print("Error: Gagal membaca frame dari kamera.")
                break

            img, next_save = detect(img, faceCascade, DATA_DIR, save_count)
            if next_save is not None:
                save_count = next_save
                print(f"Gambar tersimpan: {save_count - 1}")

            cv2.imshow("face detection", img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        return save_count - 1

    finally:
        video_capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Untuk menjalankan secara standalone
    BASE_DATA_DIR = "data"
    nama_folder = input("Masukkan nama folder penyimpanan dataset (contoh: fatih): ").strip()

    if not nama_folder:
        print("Error: Nama folder tidak boleh kosong!")
    else:
        try:
            total = run_collect_data(nama_folder, BASE_DATA_DIR)
            print(f"Selesai! Total {total} gambar tersimpan di: {os.path.abspath(os.path.join(BASE_DATA_DIR, nama_folder))}")
        except Exception as e:
            print(f"Error: {e}")
