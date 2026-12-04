import cv2
import numpy as np
from collections import deque, Counter

riwayat = deque(maxlen=7)

def deteksi_bentuk(frame):
    tinggi, lebar = frame.shape[:2]

    # Membuat area deteksi di tengah kamera
    x1 = int(lebar * 0.20)
    x2 = int(lebar * 0.80)
    y1 = int(tinggi * 0.20)
    y2 = int(tinggi * 0.80)

    area = frame[y1:y2, x1:x2]

    # Pengolahan citra
    abu = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(abu, (7, 7), 0)
    tepi = cv2.Canny(blur, 50, 150)

    kernel = np.ones((5, 5), np.uint8)
    tepi = cv2.morphologyEx(
        tepi, cv2.MORPH_CLOSE, kernel
    )

    kontur, _ = cv2.findContours(
        tepi, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    nama_tampil = "Letakkan benda di tengah"

    # Memilih kontur terbesar di dalam kotak
    kontur_valid = [
        c for c in kontur
        if cv2.contourArea(c) > 1500
    ]

    if kontur_valid:
        bentuk = max(kontur_valid, key=cv2.contourArea)

        luas = cv2.contourArea(bentuk)
        keliling = cv2.arcLength(bentuk, True)

        if keliling > 0:
            pendekatan = cv2.approxPolyDP(
                bentuk, 0.02 * keliling, True
            )

            sudut = len(pendekatan)
            kebulatan = 4 * np.pi * luas / (keliling ** 2)

            if sudut == 3:
                nama = "Segitiga"

            elif sudut == 4:
                x, y, w, h = cv2.boundingRect(pendekatan)
                rasio = w / float(h)

                if 0.85 <= rasio <= 1.15:
                    nama = "Persegi"
                else:
                    nama = "Persegi Panjang"

            elif kebulatan > 0.80:
                nama = "Lingkaran"

            else:
                nama = "Tidak Dikenal"

            # Stabilisasi hasil deteksi
            if nama != "Tidak Dikenal":
                riwayat.append(nama)

            if riwayat:
                hasil = Counter(riwayat).most_common(1)[0]

                if hasil[1] >= 4:
                    nama_tampil = hasil[0]
                else:
                    nama_tampil = "Mendeteksi..."

            # Menggambar kontur pada posisi kamera
            pendekatan[:, 0, 0] += x1
            pendekatan[:, 0, 1] += y1

            cv2.drawContours(
                frame, [pendekatan], -1,
                (0, 255, 0), 3
            )

    else:
        riwayat.clear()

    # Kotak area deteksi
    cv2.rectangle(
        frame, (x1, y1), (x2, y2),
        (255, 0, 0), 2
    )

    cv2.putText(
        frame, nama_tampil,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    return frame


# Membuka kamera
kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")

else:
    print("Kamera aktif! Tekan Q untuk keluar.")

    while True:
        berhasil, frame = kamera.read()

        if not berhasil:
            break

        hasil = deteksi_bentuk(frame)

        cv2.imshow("Deteksi Bentuk Benda", hasil)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

kamera.release()
cv2.destroyAllWindows()

print("Kamera ditutup.")
