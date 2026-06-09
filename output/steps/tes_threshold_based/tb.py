import cv2
import numpy as np

def count_cars_threshold_connected(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Gambar tidak ditemukan!")
        return

    output_img = img.copy()

    # ==========================================
    # 1. GRAYSCALE & PRE-PROCESSING
    # ==========================================
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gaussian Blur dengan kernel cukup besar untuk menyamarkan tekstur aspal
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    # ==========================================
    # 2. ADAPTIVE THRESHOLDING
    # ==========================================
    # THRESH_BINARY_INV membuat objek (mobil) menjadi putih dan aspal (background) menjadi hitam
    # Block size 31 dan konstanta C=5 di-tuning untuk mengatasi bayangan
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 31, 5)

    # (Alternatif) Jika ingin mencoba Otsu Threshold, gunakan kode ini:
    # _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # ==========================================
    # 3. MORPHOLOGY (Membuat Blob Solid)
    # ==========================================
    # Kita buat kernel berbentuk kotak (RECT) agar sesuai dengan bentuk mobil
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Closing: Menutup lubang/area hitam di dalam bodi mobil (seperti atap putih atau kaca)
    mask_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
    
    # Opening: Menghapus noise titik-titik putih kecil di aspal
    mask_cleaned = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel_open)

    # ==========================================
    # 4. CONNECTED COMPONENTS
    # ==========================================
    # connectivity=8 artinya mengecek tetangga piksel ke arah horizontal, vertikal, dan diagonal
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_cleaned, 8, cv2.CV_32S)
    
    car_count = 0

    # Iterasi dimulai dari 1. Label 0 SELALU merupakan background (aspal hitam)
    for i in range(1, num_labels):
        # Mengambil data statistik dari komponen ke-i
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # Filter 1: Area (Saring noise kecil atau blok bayangan raksasa)
        if 2000 < area < 25000:
            aspect_ratio = float(w) / h
            
            # Filter 2: Rasio bentuk untuk mengabaikan garis parkir
            if 0.4 < aspect_ratio < 2.5:
                car_count += 1
                
                # Menggambar di atas gambar asli
                cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
                
                # Menambahkan titik pusat (diambil langsung dari variabel 'centroids')
                cx, cy = int(centroids[i][0]), int(centroids[i][1])
                cv2.circle(output_img, (cx, cy), 5, (0, 0, 255), -1)
                
                cv2.putText(output_img, f"ID:{car_count}", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(output_img, f"Total Mobil: {car_count}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # ==========================================
    # 5. VISUALISASI PIPELINE (GRID 2x2)
    # ==========================================
    target_dim = (600, 450)
    
    # Siapkan dan resize gambar
    img_gray = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), target_dim)
    img_thresh = cv2.resize(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR), target_dim)
    img_mask = cv2.resize(cv2.cvtColor(mask_cleaned, cv2.COLOR_GRAY2BGR), target_dim)
    img_out = cv2.resize(output_img, target_dim)

    # Gabungkan menjadi grid
    top_row = np.hstack((img_gray, img_thresh))
    bottom_row = np.hstack((img_mask, img_out))
    final_grid = np.vstack((top_row, bottom_row))

    # Teks label untuk grid
    cv2.putText(final_grid, "1. Grayscale", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "2. Adaptive Thresholding", (610, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "3. Morphological Clean", (10, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "4. Connected Components Output", (610, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Threshold & Connected Components Pipeline', final_grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Jalankan fungsinya
count_cars_threshold_connected('input/parking.jpg')