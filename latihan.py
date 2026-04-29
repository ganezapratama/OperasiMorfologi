import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================
# MEMBACA CITRA
# ==============================
imgA = cv2.imread('teks.jpeg')  # citra teks noise
imgB = cv2.imread('koin.jpeg')  # citra objek saling menempel

grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

# ==============================
# FUNGSI STRUCTURING ELEMENT
# ==============================
def get_kernel(shape, size):
    if shape == 'square':
        return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    elif shape == 'cross':
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (size, size))
    elif shape == 'ellipse':
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

# ==============================
# FUNGSI VISUALISASI
# ==============================
def show(title, image):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

# ==============================
# OPERASI DASAR MORFOLOGI
# ==============================
def erosi(img, kernel, iterasi=1):
    return cv2.erode(img, kernel, iterations=iterasi)

def dilasi(img, kernel, iterasi=1):
    return cv2.dilate(img, kernel, iterations=iterasi)

# ==============================
# OPERASI MAJEMUK MORFOLOGI
# ==============================
def opening(img, kernel):
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

def closing(img, kernel):
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

def gradient(img, kernel):
    return cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)

def tophat(img, kernel):
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)

def blackhat(img, kernel):
    return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)

# ==============================
# EKSPERIMEN STRUCTURING ELEMENT
# ==============================
sizes = [3, 5, 7]
shapes = ['square', 'cross', 'ellipse']

for size in sizes:
    for shape in shapes:
        kernel = get_kernel(shape, size)

        hasil_erosi = erosi(grayA, kernel)
        hasil_dilasi = dilasi(grayA, kernel)

        show(f"Erosi - {shape} {size}x{size}", hasil_erosi)
        show(f"Dilasi - {shape} {size}x{size}", hasil_dilasi)

# ==============================
# OPERASI MAJEMUK (CITRA A)
# ==============================
kernel = get_kernel('ellipse', 5)

hasil_open = opening(grayA, kernel)     # menghilangkan noise kecil
hasil_close = closing(grayA, kernel)    # menutup lubang pada objek
hasil_grad = gradient(grayA, kernel)    # menampilkan batas objek
hasil_top = tophat(grayA, kernel)       # menonjolkan bagian terang
hasil_black = blackhat(grayA, kernel)   # menonjolkan bagian gelap

show("Opening", hasil_open)
show("Closing", hasil_close)
show("Gradient", hasil_grad)
show("Top Hat", hasil_top)
show("Black Hat", hasil_black)

# ==============================
# PREPROCESSING TEKS (TANPA OCR)
# ==============================
# langkah: noise removal -> enhancement -> threshold

kernel = get_kernel('ellipse', 3)

clean = opening(grayA, kernel)        # menghilangkan noise
enhance = tophat(clean, kernel)       # memperjelas teks

_, thresh = cv2.threshold(enhance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

show("Hasil Preprocessing Teks", thresh)

# ==============================
# COUNTING OBJEK (WATERSHED)
# ==============================
start = time.time()

# threshold awal
_, threshB = cv2.threshold(grayB, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# menghilangkan noise kecil
kernel = np.ones((3,3), np.uint8)
openingB = cv2.morphologyEx(threshB, cv2.MORPH_OPEN, kernel, iterations=2)

# background pasti
sure_bg = cv2.dilate(openingB, kernel, iterations=3)

# foreground pasti
dist_transform = cv2.distanceTransform(openingB, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)

sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(sure_bg, sure_fg)

# penandaan objek
_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0

# watershed
img_color = imgB.copy()
markers = cv2.watershed(img_color, markers)

# boundary diberi warna
img_color[markers == -1] = [255, 0, 0]

end = time.time()

# menghitung jumlah objek
jumlah_objek = len(np.unique(markers)) - 2


show("Citra Asli", grayB)
show("Threshold", threshB)
show("Opening", openingB)
show("Hasil Segmentasi Watershed", img_color)

print("Jumlah objek terdeteksi:", jumlah_objek)
print("Waktu komputasi:", end - start, "detik")
