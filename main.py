"""
Main.py - Face Recognition System
Menghubungkan semua komponen sistem pengenalan wajah dengan validasi lengkap
"""

import cv2
import os
import sys


class FaceRecognitionSystem:
    def __init__(self):
        self.classifier_path = "classifier.yml"
        self.data_dir = "data"
        self.face_cascade_path = "haarcascade_frontalface_default.xml"
        self.face_cascade = None

    def validate_system(self):
        """Validasi komponen sistem yang diperlukan"""
        issues = []

        # Cek file haarcascade
        if not os.path.exists(self.face_cascade_path):
            issues.append(f"File haarcascade tidak ditemukan: {self.face_cascade_path}")
        else:
            self.face_cascade = cv2.CascadeClassifier(self.face_cascade_path)
            if self.face_cascade.empty():
                issues.append("Gagal memuat haarcascade classifier")

        return issues

    def check_camera(self):
        """Validasi kamera"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            return False, "Kamera tidak bisa dibuka. Cek koneksi atau coba index lain (1, 2, dll)"

        # Coba baca frame
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return False, "Gagal membaca frame dari kamera"

        return True, "Kamera siap digunakan"

    def get_existing_persons(self):
        """Dapatkan daftar orang yang sudah ada di folder data"""
        if not os.path.isdir(self.data_dir):
            return []

        subdirs = sorted([d for d in os.listdir(self.data_dir)
                         if os.path.isdir(os.path.join(self.data_dir, d))])
        return subdirs

    def validate_data_for_training(self):
        """Validasi apakah data cukup untuk training"""
        issues = []

        if not os.path.isdir(self.data_dir):
            issues.append(f"Folder data tidak ditemukan: {self.data_dir}")
            return issues

        persons = self.get_existing_persons()

        if not persons:
            issues.append("Tidak ada folder orang di dalam folder data")
            return issues

        valid_persons = []
        for person in persons:
            person_path = os.path.join(self.data_dir, person)
            images = [f for f in os.listdir(person_path) if f.lower().endswith(".jpg")]
            if images:
                valid_persons.append((person, len(images)))
            else:
                issues.append(f"Folder '{person}' tidak memiliki gambar .jpg")

        if not valid_persons:
            issues.append("Tidak ada gambar training yang valid ditemukan")
        else:
            print(f"✓ Data valid ditemukan untuk {len(valid_persons)} orang:")
            for person, count in valid_persons:
                print(f"  - {person.capitalize()}: {count} gambar")

        return issues

    def validate_classifier_for_recognition(self):
        """Validasi classifier untuk pengenalan wajah"""
        issues = []

        if not os.path.exists(self.classifier_path):
            issues.append(f"File classifier tidak ditemukan: {self.classifier_path}")
            issues.append("Jalankan training terlebih dahulu")
            return issues

        # Coba memuat classifier
        try:
            clf = cv2.face.LBPHFaceRecognizer_create()
            clf.read(self.classifier_path)
        except Exception as e:
            issues.append(f"Gagal memuat classifier: {str(e)}")

        return issues

    def collect_data(self):
        """Menu 1: Kumpulkan data wajah"""
        print("\n" + "="*60)
        print("MODUL PENGUMPULAN DATA WAJAH")
        print("="*60)

        # Validasi sistem
        print("Validasi sistem...")
        issues = self.validate_system()
        if issues:
            print("❌ Masalah ditemukan:")
            for issue in issues:
                print(f"  - {issue}")
            return False

        # Validasi kamera
        print("Memeriksa kamera...")
        camera_ok, camera_msg = self.check_camera()
        if not camera_ok:
            print(f"❌ {camera_msg}")
            return False

        print(f"✓ {camera_msg}")

        # Input nama folder
        print("\nMasukkan nama untuk menyimpan dataset wajah")
        print("(Ini akan menjadi nama orang yang dikenali)")
        nama_folder = input("Nama folder (contoh: fatih): ").strip()

        if not nama_folder:
            print("❌ Nama folder tidak boleh kosong!")
            return False

        # Cek apakah folder sudah ada
        folder_path = os.path.join(self.data_dir, nama_folder)
        if os.path.exists(folder_path):
            print(f"\n⚠️  Folder '{nama_folder}' sudah ada!")
            choice = input("Lanjutkan menambahkan data ke folder yang sudah ada? (y/n): ").strip().lower()
            if choice != 'y':
                print("Batal mengumpulkan data.")
                return False

        print(f"\nDataset akan disimpan di: {os.path.abspath(folder_path)}")
        print("Ingin memulai pengambilan data? (y/n): ", end="")
        if input().strip().lower() != 'y':
            print("Batal.")
            return False

        # Jalankan modul pengumpulan data
        print("\nMemulai pengambilan data...")
        try:
            from collect_face_data import run_collect_data

            total_images = run_collect_data(
                nama_folder=nama_folder,
                base_dir=self.data_dir,
                face_cascade_path=self.face_cascade_path
            )

            print(f"\n✓ Selesai! Total {total_images} gambar tersimpan")
            return True

        except Exception as e:
            print(f"Error saat mengumpulkan data: {str(e)}")
            return False

    def train_model(self):
        """Menu 2: Training model"""
        print("\n" + "="*60)
        print("MODUL TRAINING MODEL")
        print("="*60)

        # Validasi data untuk training
        print("Validasi data training...")
        issues = self.validate_data_for_training()
        if issues:
            print("\n Masalah ditemukan:")
            for issue in issues:
                print(f"  - {issue}")
            print("\nTips: Kumpulkan data wajah terlebih dahulu menggunakan menu 1")
            return False

        print("\nMulai proses training...")
        try:
            from train_classifier import train_classifier

            result = train_classifier(
                base_dir=self.data_dir,
                classifier_path=self.classifier_path
            )

            if result['success']:
                print(f"\n✓ {result['message']}")
                print(f"  Total orang: {result['persons_count']}")
                return True
            else:
                print(f"\n❌ {result['message']}")
                return False

        except Exception as e:
            print(f"❌ Error saat training: {str(e)}")
            return False

    def recognize_faces(self):
        """Menu 3: Pengenalan wajah"""
        print("\n" + "="*60)
        print("MODUL PENGENALAN WAJAH")
        print("="*60)

        # Validasi classifier
        print("Validasi model...")
        issues = self.validate_classifier_for_recognition()
        if issues:
            print("\n❌ Masalah ditemukan:")
            for issue in issues:
                print(f"  - {issue}")
            print("\nTips: Training model terlebih dahulu menggunakan menu 2")
            return False

        # Validasi kamera
        print("Memeriksa kamera...")
        camera_ok, camera_msg = self.check_camera()
        if not camera_ok:
            print(f"❌ {camera_msg}")
            return False

        print(f"✓ {camera_msg}")

        # Tampilkan orang yang terdaftar
        persons = self.get_existing_persons()
        print(f"\nOrang yang terdaftar: {', '.join([p.capitalize() for p in persons])}")

        print("\nIngin memulai pengenalan wajah? (y/n): ", end="")
        if input().strip().lower() != 'y':
            print("Batal.")
            return False

        print("\nMemulai pengenalan wajah...")
        try:
            from recognize_face import run_recognition

            result = run_recognition(
                classifier_path=self.classifier_path,
                data_dir=self.data_dir,
                face_cascade_path=self.face_cascade_path
            )

            if result['success']:
                print("\n✓ Pengenalan wajah selesai.")
                return True
            else:
                print(f"\n❌ {result['message']}")
                return False

        except Exception as e:
            print(f"❌ Error saat pengenalan wajah: {str(e)}")
            return False

    def show_status(self):
        """Menu 4: Tampilkan status sistem"""
        print("\n" + "="*60)
        print("STATUS SISTEM")
        print("="*60)

        # Status kamera
        camera_ok, camera_msg = self.check_camera()
        camera_status = "✓ Aktif" if camera_ok else "❌ Tidak aktif"
        print(f"Kamera: {camera_status}")
        if not camera_ok:
            print(f"  {camera_msg}")

        # Status classifier
        classifier_status = "✓ Tersedia" if os.path.exists(self.classifier_path) else "❌ Tidak tersedia"
        print(f"Model (classifier.yml): {classifier_status}")
        if os.path.exists(self.classifier_path):
            from datetime import datetime
            mod_time = datetime.fromtimestamp(os.path.getmtime(self.classifier_path))
            print(f"  Terakhir update: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")

        # Status data
        persons = self.get_existing_persons()
        print(f"\nData training:")
        if persons:
            print(f"  Jumlah orang: {len(persons)}")
            for person in persons:
                person_path = os.path.join(self.data_dir, person)
                images = [f for f in os.listdir(person_path) if f.lower().endswith(".jpg")]
                print(f"  - {person.capitalize()}: {len(images)} gambar")
        else:
            print("  ❌ Tidak ada data")

        # Status komponen sistem
        print(f"\nKomponen sistem:")
        print(f"  Haarcascade: {'✓ Tersedia' if os.path.exists(self.face_cascade_path) else '❌ Tidak tersedia'}")

    def run(self):
        """Jalankan menu utama"""
        print("="*60)
        print("     SISTEM PENGENALAN WAJAH")
        print("="*60)
        print("1. Kumpulkan Data Wajah")
        print("2. Training Model")
        print("3. Pengenalan Wajah")
        print("4. Status Sistem")
        print("0. Keluar")
        print("="*60)

        while True:
            try:
                choice = input("\nPilih menu (0-4): ").strip()

                if choice == "0":
                    print("Terima kasih! Sampai jumpa.")
                    break
                elif choice == "1":
                    self.collect_data()
                elif choice == "2":
                    self.train_model()
                elif choice == "3":
                    self.recognize_faces()
                elif choice == "4":
                    self.show_status()
                else:
                    print("❌ Pilihan tidak valid. Pilih 0-4.")

                input("\nTekan Enter untuk melanjutkan...")

            except KeyboardInterrupt:
                print("\n\nTerima kasih! Sampai jumpa.")
                break
            except Exception as e:
                print(f"❌ Error: {str(e)}")


def main():
    """Fungsi utama"""
    try:
        system = FaceRecognitionSystem()
        system.run()
    except Exception as e:
        print(f"❌ Fatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
