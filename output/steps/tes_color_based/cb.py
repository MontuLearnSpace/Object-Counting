import cv2
import numpy as np

def count_and_combine_colors(image_path):
    img = cv2.imread(image_path)
    if img is None: 
        print("Gambar tidak ditemukan!")
        return

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Siapkan 4 kanvas untuk masing-masing output
    img_red = img.copy()
    img_black = img.copy()
    img_white = img.copy()
    img_combined = img.copy() # Kanvas untuk semua warna sekaligus

    # ==========================================
    # 1. PARAMETER HSV
    # ==========================================
    # Merah
    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255])),
        cv2.inRange(hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
    )
    # Hitam
    mask_black = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))
    # Putih
    mask_white = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))

    # ==========================================
    # 2. FUNGSI PROSES, COUNTING & GAMBAR KOTAK
    # ==========================================
    def process_color(mask, target_img, combined_img, color_name, box_color):
        kernel = np.ones((5, 5), np.uint8)
        mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        count = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 800:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / h
                
                # Filter rasio bentuk untuk mengabaikan garis putih aspal
                if 0.3 < aspect_ratio < 3.0:
                    count += 1
                    # Gambar di kanvas individu
                    cv2.rectangle(target_img, (x, y), (x+w, y+h), box_color, 3)
                    # Gambar di kanvas gabungan
                    cv2.rectangle(combined_img, (x, y), (x+w, y+h), box_color, 3)

        # Beri label teks di pojok kiri atas pada kanvas individu
        cv2.putText(target_img, f"{color_name}: {count}", (30, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2, box_color, 5)
        return count

    # Eksekusi fungsi untuk ketiga warna
    count_r = process_color(mask_red, img_red, img_combined, "Merah", (0, 0, 255))
    count_b = process_color(mask_black, img_black, img_combined, "Hitam", (0, 255, 255)) 
    count_w = process_color(mask_white, img_white, img_combined, "Putih", (255, 0, 0))

    # Beri label pada gambar gabungan (All in One)
    cv2.putText(img_combined, f"Total Gabungan: {count_r + count_b + count_w}", (30, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)

    # ==========================================
    # 3. MENGGABUNGKAN GAMBAR (NUMPY ARRAY MANIPULATION)
    # ==========================================
    # Lakukan resize sebelum digabung agar tidak pecah/terlalu besar di layar
    # Misalnya kita kecilkan jadi resolusi 600x450 per gambar
    target_dim = (600, 450)
    img_r_res = cv2.resize(img_red, target_dim)
    img_b_res = cv2.resize(img_black, target_dim)
    img_w_res = cv2.resize(img_white, target_dim)
    img_comb_res = cv2.resize(img_combined, target_dim)

    # Susun baris pertama (Horizontal: Merah, Hitam)
    row1 = np.hstack((img_r_res, img_b_res))
    # Susun baris kedua (Horizontal: Putih, Gabungan)
    row2 = np.hstack((img_w_res, img_comb_res))

    # Susun baris pertama dan kedua (Vertikal) menjadi 1 Grid Utama
    final_grid = np.vstack((row1, row2))

    # ==========================================
    # 4. TAMPILKAN HASIL AKHIR
    # ==========================================
    cv2.imshow('Hasil Analisis Grid 2x2', final_grid)
    
    # Opsional: Simpan hasil grid ini menjadi file gambar baru
    # cv2.imwrite('output_grid_parking.jpg', final_grid)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Jalankan kode
count_and_combine_colors('input/parking.jpg')