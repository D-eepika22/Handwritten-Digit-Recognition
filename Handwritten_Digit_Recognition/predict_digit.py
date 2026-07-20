import cv2
import numpy as np
import tensorflow as tf
model = tf.keras.models.load_model("Models/digit_model.keras")
img = cv2.imread("1_image.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

cnt = max(contours, key=cv2.contourArea)

x, y, w, h = cv2.boundingRect(cnt)

digit = thresh[y:y+h, x:x+w]

digit = cv2.copyMakeBorder(
    digit,
    20,20,20,20,
    cv2.BORDER_CONSTANT,
    value=0
)

digit = cv2.resize(digit, (28,28))

cv2.imshow("Digit", cv2.resize(digit, (280,280), interpolation=cv2.INTER_NEAREST))

digit = digit.astype("float32") / 255.0
digit = digit.reshape(1,28,28,1)

prediction = model.predict(digit, verbose=0)

print("Predicted Digit:", np.argmax(prediction))
print("Confidence:", np.max(prediction)*100)

cv2.waitKey(0)
cv2.destroyAllWindows()