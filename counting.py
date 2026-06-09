import cv2
import numpy as np

def count_cars_edge_based_final(image_path):
    # 1. Baca gambar
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Gambar tidak ditemukan di path '{image_path}'")
        return

    # Salinan gambar untuk digambar bounding box
    output_img = img.copy()

    # 2. Grayscale & Blurring (Sangat penting untuk edge detection)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Edge Detection (Canny)
    edges = cv2.Canny(blurred, 50, 150)

    # 4. Operasi Morfologi (Menyatukan garis tepi yang putus)
    kernel = np.ones((5, 5), np.uint8)
    dilated_edges = cv2.dilate(edges, kernel, iterations=2)
    closed_edges = cv2.morphologyEx(dilated_edges, cv2.MORPH_CLOSE, kernel)

    # 5. Mencari Kontur & Menghitung Mobil
    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    car_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Filter berdasarkan luas area
        if area > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h
            
            # Filter berdasarkan proporsi bentuk (Aspect Ratio)
            if 0.4 < aspect_ratio < 2.5:
                car_count += 1
                
                # Gambar kotak hijau dan teks ID mobil
                cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
                cv2.putText(output_img, f"Car {car_count}", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Tambahkan teks total mobil di sudut kiri atas
    cv2.putText(output_img, f"Total Mobil: {car_count}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # 6. TAMPILKAN HASIL FINAL SAJA
    # Menggunakan WINDOW_NORMAL agar jendela bisa dibesar-kecilkan (di-resize)
    cv2.namedWindow('Hasil Final Edge-Based', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Hasil Final Edge-Based', 800, 600) 
    
    # Hanya menampilkan array output_img
    cv2.imshow('Hasil Final Edge-Based', output_img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Eksekusi fungsi
count_cars_edge_based_final('input/parking.jpg')