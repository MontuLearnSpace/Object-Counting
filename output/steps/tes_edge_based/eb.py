import cv2
import numpy as np

def count_cars_edge_based(image_path):
    # Baca gambar
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Gambar tidak ditemukan di path '{image_path}'")
        return

    # Buat salinan untuk digambar
    output_img = img.copy()

    # ==========================================
    # 1. GRAYSCALE
    # ==========================================
    # Mengubah citra ke format keabuan untuk membuang informasi warna
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ==========================================
    # 2. PRE-PROCESSING (BLURRING) - SANGAT PENTING
    # ==========================================
    # Gaussian Blur digunakan untuk menghaluskan tekstur aspal
    # Ukuran kernel (5,5) bisa dinaikkan ke (7,7) jika aspal sangat kasar
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # ==========================================
    # 3. EDGE DETECTION (CANNY)
    # ==========================================
    # Mencari garis tepi. Nilai 50 (minVal) dan 150 (maxVal) adalah threshold.
    # Pixel dengan gradien > 150 pasti jadi tepi. < 50 dibuang.
    edges = cv2.Canny(blurred, 50, 150)

    # ==========================================
    # 4. MORFOLOGI (MENYAMBUNGKAN GARIS YANG PUTUS)
    # ==========================================
    # Seringkali garis tepi bodi mobil tidak menyambung sempurna.
    # Kita gunakan operasi Closing (Dilatasi diikuti Erosi) untuk menutup celah tersebut.
    kernel = np.ones((5, 5), np.uint8)
    # Dilatasi ekstra untuk menebalkan garis tepi agar membentuk blok yang solid
    dilated_edges = cv2.dilate(edges, kernel, iterations=2)
    closed_edges = cv2.morphologyEx(dilated_edges, cv2.MORPH_CLOSE, kernel)

    # ==========================================
    # 5. CONTOUR FINDING & COUNTING
    # ==========================================
    # RETR_EXTERNAL: Hanya mengambil kontur paling luar (mengabaikan garis di dalam mobil)
    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    car_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Filter 1: Luas Area (Mengabaikan daun, kerikil, atau garis kecil)
        # Angka 2000 perlu disesuaikan dengan resolusi foto 'parking.jpg'
        if area > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Filter 2: Aspect Ratio (Mengabaikan garis pembatas parkir yang panjang & tipis)
            aspect_ratio = float(w) / h
            
            # Asumsi mobil terparkir vertikal/horizontal memiliki rasio bentuk wajar
            if 0.4 < aspect_ratio < 2.5:
                car_count += 1
                
                # Gambar Bounding Box
                cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
                # Beri label ID mobil
                cv2.putText(output_img, f"Car {car_count}", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Tampilkan total
    cv2.putText(output_img, f"Total Mobil Terdeteksi: {car_count}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # ==========================================
    # 6. VISUALISASI PIPELINE
    # ==========================================
    # Resize untuk display jika gambar terlalu besar
    target_dim = (600, 450)
    img_gray_res = cv2.resize(gray, target_dim)
    img_edges_res = cv2.resize(edges, target_dim)
    img_closed_res = cv2.resize(closed_edges, target_dim)
    img_out_res = cv2.resize(output_img, target_dim)

    # Ubah format grayscale/binary ke BGR agar bisa digabung dengan output_img
    img_gray_bgr = cv2.cvtColor(img_gray_res, cv2.COLOR_GRAY2BGR)
    img_edges_bgr = cv2.cvtColor(img_edges_res, cv2.COLOR_GRAY2BGR)
    img_closed_bgr = cv2.cvtColor(img_closed_res, cv2.COLOR_GRAY2BGR)

    # Buat Grid 2x2 untuk melihat prosesnya
    top_row = np.hstack((img_gray_bgr, img_edges_bgr))
    bottom_row = np.hstack((img_closed_bgr, img_out_res))
    final_grid = np.vstack((top_row, bottom_row))

    # Beri teks penanda pada grid untuk mempermudah analisis
    cv2.putText(final_grid, "1. Grayscale", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "2. Canny Edges (Raw)", (610, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "3. Dilated & Closed Edges", (10, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "4. Final Output", (610, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Edge-Based Detection Pipeline', final_grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Jalankan fungsi
count_cars_edge_based('input/parking.jpg')