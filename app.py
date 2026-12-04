# Mengimpor Flask untuk membuat aplikasi website
from flask import Flask, render_template, request, Response

# Mengimpor OpenCV untuk pengolahan citra dan deteksi bentuk
import cv2

# Mengimpor NumPy untuk mengolah data gambar
import numpy as np

# Membuat objek aplikasi Flask
app = Flask(__name__)


# Membuat fungsi untuk mendeteksi bentuk benda
def deteksi_bentuk(frame):

    # Mengubah gambar berwarna menjadi grayscale
    abu = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Mengurangi noise atau gangguan pada gambar  
    blur = cv2.GaussianBlur(abu, (5, 5), 0)

    # Mendeteksi garis tepi pada objek menggunakan Canny
    tepi = cv2.Canny(blur, 50, 150)

    # Mencari kontur atau garis batas terluar objek
    kontur, _ = cv2.findContours(
        tepi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Melakukan pemeriksaan terhadap setiap kontur
    for bentuk in kontur:

        # Mengabaikan objek yang luasnya terlalu kecil
        if cv2.contourArea(bentuk) < 1500:
            continue

        # Menghitung panjang keliling kontur
        keliling = cv2.arcLength(bentuk, True)

        # Menyederhanakan kontur menjadi titik-titik sudut
        pendekatan = cv2.approxPolyDP(
            bentuk, 0.03 * keliling, True
        )

        # Menghitung jumlah titik sudut objek
        sudut = len(pendekatan)

        # Jika memiliki 3 sudut, objek dikenali sebagai segitiga
        if sudut == 3:
            nama = "Segitiga"

        # Jika memiliki 4 sudut, periksa bentuknya lebih lanjut
        elif sudut == 4:

            # Mengambil koordinat dan ukuran kotak pembatas objek
            x, y, w, h = cv2.boundingRect(pendekatan)

            # Jika perbandingan lebar dan tinggi hampir sama, berarti persegi
            if 0.9 <= w / float(h) <= 1.1:
                nama = "Persegi"

            # Jika tidak, objek dikenali sebagai persegi panjang
            else:
                nama = "Persegi Panjang"

        # Jika memiliki lebih dari 7 sudut, dianggap sebagai lingkaran
        elif sudut > 7:
            nama = "Lingkaran"

        # Jika tidak memenuhi kondisi, bentuk tidak dikenali
        else:
            nama = "Tidak Dikenal"

        # Menggambar garis kontur berwarna hijau pada objek
        cv2.drawContours(
            frame, [pendekatan], -1, (0, 255, 0), 3
        )

        # Mengambil posisi dan ukuran objek
        x, y, w, h = cv2.boundingRect(pendekatan)

        # Menampilkan nama bentuk di atas objek
        cv2.putText(
            frame, nama, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 255, 0), 2
        )

    # Mengembalikan gambar yang sudah diberi hasil deteksi
    return frame


# Membuat route halaman utama website
@app.route("/")
def index():

    # Menampilkan file index.html dari folder templates
    return render_template("index.html")


# Membuat route untuk menerima gambar dari kamera
@app.route("/deteksi", methods=["POST"])
def deteksi():

    # Membaca gambar yang dikirim oleh browser
    gambar = request.files["gambar"].read()

    # Mengubah data gambar menjadi array NumPy
    array_gambar = np.frombuffer(gambar, np.uint8)

    # Mengubah array menjadi gambar yang dapat diproses OpenCV
    frame = cv2.imdecode(array_gambar, cv2.IMREAD_COLOR)

    # Memanggil fungsi untuk melakukan deteksi bentuk
    hasil = deteksi_bentuk(frame)

    # Mengubah hasil deteksi menjadi format JPEG
    sukses, buffer = cv2.imencode(".jpg", hasil)

    # Mengirimkan hasil gambar kembali ke browser
    return Response(
        buffer.tobytes(),
        mimetype="image/jpeg"
    )


# Memeriksa apakah file dijalankan secara langsung
if __name__ == "__main__":

    # Menjalankan server Flask dalam mode debug
    app.run(debug=True)
