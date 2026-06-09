import cv2
import numpy as np

def hybrid_car_counter(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Gambar tidak ditemukan!")
        return

    output_img = img.copy()
    
    # Pre-processing awal
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # ==========================================
    # FASE 1: DETEKSI STRUKTURAL (EDGE + THRESHOLD)
    # ==========================================
    
    # A. Edge Detection (Canny)
    edges = cv2.Canny(blurred, 40, 120)
    kernel_edge = np.ones((5, 5), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel_edge, iterations=2)

    # B. Adaptive Thresholding
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 31, 5)

    # C. Penggabungan Dua Pendekatan (Hybrid Mask)
    # Bitwise OR: Jika terdeteksi oleh Edge ATAU Threshold, jadikan putih
    hybrid_mask = cv2.bitwise_or(edges_dilated, thresh)

    # D. Morfologi Pembersihan Masker Hibrida
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    
    mask_closed = cv2.morphologyEx(hybrid_mask, cv2.MORPH_CLOSE, kernel_close)
    final_structural_mask = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel_open)

    # ==========================================
    # FASE 2: DETEKSI LOKASI (CONNECTED COMPONENTS)
    # ==========================================
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(final_structural_mask, 8, cv2.CV_32S)
    
    # Statistik Warna
    counts = {"Merah": 0, "Putih": 0, "Hitam": 0, "Lainnya": 0}

    for i in range(1, num_labels):
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                     stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # Filter berdasarkan area dan aspek rasio
        if 2000 < area < 25000 and 0.4 < (float(w) / h) < 2.5:
            
            # ==========================================
            # FASE 3: KLASIFIKASI WARNA PADA ROI (HSV)
            # ==========================================
            # Ambil potongan gambar (Region of Interest) khusus pada kotak mobil ini
            roi_hsv = hsv_img[y:y+h, x:x+w]
            
            # Buat Masker HSV untuk ROI ini saja
            mask_red = cv2.bitwise_or(
                cv2.inRange(roi_hsv, np.array([0, 120, 70]), np.array([10, 255, 255])),
                cv2.inRange(roi_hsv, np.array([170, 120, 70]), np.array([180, 255, 255]))
            )
            mask_white = cv2.inRange(roi_hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))
            mask_black = cv2.inRange(roi_hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))

            # Hitung jumlah piksel putih pada masing-masing warna di ROI
            red_pixels = cv2.countNonZero(mask_red)
            white_pixels = cv2.countNonZero(mask_white)
            black_pixels = cv2.countNonZero(mask_black)

            # Tentukan warna dominan
            max_pixels = max(red_pixels, white_pixels, black_pixels)
            
            # Threshold warna: Minimal warna tersebut menutupi 15% dari kotak ROI
            min_pixel_requirement = (w * h) * 0.15 
            
            if max_pixels > min_pixel_requirement:
                if max_pixels == red_pixels:
                    color_label = "Merah"
                    box_color = (0, 0, 255)
                elif max_pixels == white_pixels:
                    color_label = "Putih"
                    box_color = (255, 0, 0) # Biru untuk label putih agar terlihat
                else:
                    color_label = "Hitam"
                    box_color = (0, 255, 255) # Kuning untuk label hitam
            else:
                color_label = "Lainnya"
                box_color = (0, 255, 0) # Hijau untuk lainnya

            # Update counter
            counts[color_label] += 1

            # Gambar visualisasinya
            cv2.rectangle(output_img, (x, y), (x+w, y+h), box_color, 3)
            cv2.putText(output_img, color_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    # Tampilkan rekapitulasi data di pojok kiri atas
    y_offset = 40
    cv2.putText(output_img, "=== REKAP HYBRID ===", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
    for color, total in counts.items():
        y_offset += 35
        cv2.putText(output_img, f"{color}: {total}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # ==========================================
    # VISUALISASI PIPELINE HYBRID (GRID 2x2)
    # ==========================================
    target_dim = (600, 450)
    
    img_edges = cv2.resize(cv2.cvtColor(edges_dilated, cv2.COLOR_GRAY2BGR), target_dim)
    img_thresh = cv2.resize(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR), target_dim)
    img_hybrid_mask = cv2.resize(cv2.cvtColor(final_structural_mask, cv2.COLOR_GRAY2BGR), target_dim)
    img_out = cv2.resize(output_img, target_dim)

    # Susun Grid
    top_row = np.hstack((img_edges, img_thresh))
    bottom_row = np.hstack((img_hybrid_mask, img_out))
    final_grid = np.vstack((top_row, bottom_row))

    # Teks Grid
    cv2.putText(final_grid, "1. Edge Detection (Canny)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "2. Adaptive Thresholding", (610, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "3. HYBRID MASK (Combined)", (10, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(final_grid, "4. Output + Color Classification", (610, 480), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Hybrid Vision Architecture', final_grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Eksekusi fungsi
hybrid_car_counter('input/parking.jpg')