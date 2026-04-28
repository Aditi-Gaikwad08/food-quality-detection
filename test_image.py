import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("fruit_model.h5")

img = cv2.imread("test.jpg")  # put any fruit image
img_resized = cv2.resize(img, (224,224)) / 255.0
img_resized = np.expand_dims(img_resized, axis=0)

pred = model.predict(img_resized)[0][0]

if pred > 0.5:
    label = f"Rotten ({pred*100:.2f}%)"
else:
    label = f"Fresh ({(1-pred)*100:.2f}%)"

cv2.putText(img, label, (20,50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()