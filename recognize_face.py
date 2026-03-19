import cv2
import os
from train_classifier import get_id_to_name_mapping


# Confidence LBPH: di bawah ini dianggap "cocok" (terdaftar)
CONFIDENCE_THRESHOLD = 75
# Skala tampilan: LBPH mengembalikan nilai 0-100+ (bukan %). Kita map ke 70-100%
CONFIDENCE_DISPLAY_MIN = 70


def detect(img, faceCascade, clf, id_to_name):
    """Deteksi dan kenali wajah dari frame."""
    color = {"red": (0, 0, 255), "green": (0, 255, 0)}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Mendapatkan fitur wajah langsung dari gambar grayscale
    features = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10)

    for (x, y, w, h) in features:
        roi_gray = gray[y : y + h, x : x + w]
        id_pred, confidence = clf.predict(roi_gray)

        # Terdaftar = id terdeteksi ada di dataset mapping DAN errornya cukup rendah (confidence < threshold)
        terdaftar = id_pred in id_to_name and confidence < CONFIDENCE_THRESHOLD

        if terdaftar:
            box_color = color["green"]
            # LBPH: nilai rendah = lebih cocok
            p = min(1.0, confidence / CONFIDENCE_THRESHOLD)
            kecocokan = CONFIDENCE_DISPLAY_MIN + (1 - p) * (100 - CONFIDENCE_DISPLAY_MIN)
            kecocokan = max(CONFIDENCE_DISPLAY_MIN, min(100, round(kecocokan)))
            label = f"{id_to_name[id_pred]} ({kecocokan:.0f}%)"
        else:
            box_color = color["red"]
            label = "lu bukan golongan kita"

        cv2.rectangle(img, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    return img


def run_recognition(classifier_path="classifier.yml", data_dir="data", face_cascade_path="haarcascade_frontalface_default.xml"):
    """
    Jalankan modul pengenalan wajah.

    Args:
        classifier_path: Path ke file classifier yang sudah di-train
        data_dir: Folder berisi subfolder per orang
        face_cascade_path: Path ke file haarcascade

    Returns:
        dict: {'success': bool, 'message': str}
    """
    # Cek file classifier
    if not os.path.exists(classifier_path):
        return {
            'success': False,
            'message': f"Error: {classifier_path} tidak ditemukan. Jalankan training terlebih dahulu."
        }

    # Load classifier
    try:
        clf = cv2.face.LBPHFaceRecognizer_create()
        clf.read(classifier_path)
    except Exception as e:
        return {
            'success': False,
            'message': f"Error gagal memuat classifier: {str(e)}"
        }

    # Dapatkan mapping ID ke nama
    id_to_name = get_id_to_name_mapping(data_dir)

    if not id_to_name:
        return {
            'success': False,
            'message': "Error: Folder data/ kosong atau tidak ada. Tidak bisa mengenali wajah."
        }

    # Load haarcascade
    faceCascade = cv2.CascadeClassifier(face_cascade_path)
    if faceCascade.empty():
        return {
            'success': False,
            'message': f"Error gagal memuat haarcascade dari: {face_cascade_path}"
        }

    # Buka kamera
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        return {
            'success': False,
            'message': "Error: Kamera tidak bisa dibuka."
        }

    print(f"Mendeteksi wajah untuk {len(id_to_name)} orang... Tekan 'q' untuk keluar.")

    try:
        while True:
            ret, img = video_capture.read()
            if not ret:
                print("Error: Gagal membaca frame dari kamera.")
                break

            img = detect(img, faceCascade, clf, id_to_name)
            cv2.imshow("face recognition", img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        return {'success': True, 'message': 'Selesai.'}

    finally:
        video_capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    result = run_recognition()
    if not result['success']:
        print(result['message'])
