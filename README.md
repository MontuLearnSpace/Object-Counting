# Mini Project 2 — Object Counting (Hitung Jumlah Mobil)

### **Nama & NRP** :
Nama: Rizki Farhan Nabil
NRP : 5024221046
---

### **Jumlah mobil** :
14 Terhitung, Tetapi yang benar hanya 6 dari 29 mobil
---

### **Penjelasan pipeline** :
Pendekatan yang digunakan yaitu Edge-Based, dengan melakukan teknik Grayscale -> Canny Edges -> Dilated & Closed Edges -> Final Output

Input Image
    │
    ▼
Load Image (cv2.imread)
    │
    ▼
Convert to Grayscale
(cv2.cvtColor)
    │
    ▼
Gaussian Blur
(cv2.GaussianBlur)
    │
    ▼
Canny Edge Detection
(cv2.Canny)
    │
    ▼
Dilation
(cv2.dilate)
    │
    ▼
Morphological Closing
(cv2.morphologyEx)
    │
    ▼
Contour Detection
(cv2.findContours)
    │
    ▼
Area Filtering
(area > 2000)
    │
    ▼
Aspect Ratio Filtering
(0.4 < w/h < 2.5)
    │
    ▼
Object Counting
(car_count += 1)
    │
    ▼
Bounding Box Visualization
(cv2.rectangle)
    │
    ▼
Final Result
(Jumlah Mobil Terdeteksi)
---

### **Visualisasi tahapan** :
![Hasil Edge Based](output/steps/tes_edge_based/output.png)
---

### **Analisis** :
## kendala dan akurasi:
1. pada saat percobaan color-based, hanya melakukan klasifikasi terhadap warna dimana pada 1 mobil dapat terhitung menjadi 2 (kap mesin mobil dan bagian atap mobil), dan hanya dapat melakukan klasifikasi setiap warna
2. pada saat percobaan threshold-based, sedikit yang terhitung, dan hanya mobil berwarna gelap yang dapat terhitung
3. pada saat percobana edge-based terdapat beberapa miss pada penghitungan (garis marka, dan lainnya) tetapi ada 6 dari 29 mobil dapat dihitung dengan baik
4. pada saat percobaan hybrid-based tidak ada yang terhitung

## hal yang bisa ditingkatkan:
1. Color-Based (Mobil Terbelah): Kaca hitam memutus deteksi warna bodi. Solusi: Perbesar ukuran kernel MORPH_CLOSE (misal ke 25x25) untuk memaksa bodi yang terbelah agar menyatu kembali.
2. Threshold-Based (Hanya Deteksi Mobil Gelap): Mobil terang tersamar dengan aspal jika memakai Grayscale. Solusi: Jangan pakai Grayscale, ganti dengan channel Saturation (S) dari format HSV untuk thresholding.
3. Edge-Based (Kotak Raksasa & Garis Marka Ikut): Efek penebalan (dilatasi) membuat mobil menyatu dengan garis parkir. Solusi: Kurangi nilai dilatasi (misal kernel 3x3) dan batasi luas maksimal (max area) menjadi < 15000.
4. Hybrid-Based (0 Deteksi): Efek domino dari nomor 3. Kotak yang menyatu jadi raksasa otomatis ditolak oleh filter max area, sehingga hasilnya 0. Solusi: Terapkan solusi nomor 3 terlebih dahulu agar fondasi awalnya benar.
---

### **Cara menjalankan** :
Python versi 3.11.0
pip install opencv-python numpy ultralytics
cd mp-2-object-counting
py counting.py
