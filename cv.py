import cv2   #The OpenCV library for computer vision tasks.
import numpy as np   #NumPy for numerical operations, especially with arrays

img = cv2.imread("./3_pic_2.jpeg")   #Load an image from the path
cv2.imshow("Original Image", img)     #Display the original image in a window


resized = cv2.resize(img, (300, 300))  # Resize the image 
cv2.imshow("Resized", resized)       

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)    # Convert the image to grayscale
cv2.imshow("Gray", gray)                        

# 4. Draw Shapes
img_shapes = img.copy()
cv2.line(img_shapes, (50, 50), (200, 50), (255, 0, 0), 3)       # Blue line
cv2.rectangle(img_shapes, (50, 100), (200, 200), (0, 255, 0), 2) # Green rectangle
cv2.circle(img_shapes, (150, 300), 40, (0, 0, 255), -1)         # Red filled circle
cv2.putText(img_shapes, "OpenCV!", (50, 280),                 # add text
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imshow("Shapes", img_shapes)

# 5. Apply Gaussian Blur
blurred = cv2.GaussianBlur(img, (7, 7), 0)            # Apply Gaussian blur
cv2.imshow("Blurred", blurred)

# 6. Edge Detection
edges = cv2.Canny(img, 100, 200)                   # Detect edges
cv2.imshow("Edges", edges)

# 7. Webcam Access (Press 'q' to quit)
'''cap = cv2.VideoCapture(0)  # 0 means default webcam
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()'''
cv2.waitKey(5000) ;    # Wait for 5000 milliseconds (5 seconds) before closing the windows

cv2.destroyAllWindows()
