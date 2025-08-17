import cv2
import numpy as np
from matplotlib import pyplot as plt

# 1. Read Image
img = cv2.imread("./3_pic_2.jpeg")  # Replace with your file
cv2.imshow("Original", img)

# 2. Transformations

# 2.1 Translation (shifting image)
rows, cols = img.shape[:2]
translation_matrix = np.float32([[1, 0, 50], [0, 1, 30]])  # Shift 50px right, 30px down
translated = cv2.warpAffine(img, translation_matrix, (cols, rows))
cv2.imshow("Translated", translated)

# 2.2 Rotation
rotation_matrix = cv2.getRotationMatrix2D((cols/2, rows/2), 45, 1)  # Rotate 45 degrees
rotated = cv2.warpAffine(img, rotation_matrix, (cols, rows))
cv2.imshow("Rotated", rotated)

# 2.3 Scaling
scaled = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
cv2.imshow("Scaled", scaled)

# 2.4 Affine Transformation
pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
pts2 = np.float32([[10, 100], [200, 50], [100, 250]])
affine_matrix = cv2.getAffineTransform(pts1, pts2)
affine_transformed = cv2.warpAffine(img, affine_matrix, (cols, rows))
cv2.imshow("Affine Transformation", affine_transformed)

# -------------------------------
# 3. Thresholding
# -------------------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 3.1 Simple Threshold
_, thresh1 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 3.2 Inverse Threshold
_, thresh2 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

# 3.3 Adaptive Threshold
thresh3 = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 11, 2
)

cv2.imshow("Threshold - Binary", thresh1)
cv2.imshow("Threshold - Binary Inverse", thresh2)
cv2.imshow("Adaptive Threshold", thresh3)

# -------------------------------
# 4. Histograms
# -------------------------------

# 4.1 Grayscale Histogram
plt.figure(figsize=(6,4))
plt.title("Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.hist(gray.ravel(), 256, [0,256])
plt.show()

# 4.2 Color Histogram
colors = ('b', 'g', 'r')
plt.figure(figsize=(6,4))
for i, col in enumerate(colors):
    hist = cv2.calcHist([img], [i], None, [256], [0,256])
    plt.plot(hist, color=col)
    plt.xlim([0, 256])
plt.title("Color Histogram")
plt.show()

cv2.waitKey(2000)
cv2.destroyAllWindows()
