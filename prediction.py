import tensorflow as tf
import numpy as np
import cv2

IMG_SIZE = 150

model = tf.keras.models.load_model("cat_dog_model.h5")

img_path = input("Enter image path: ")

img = cv2.imread(img_path)
img = cv2.resize(img, (150,150))
img = img / 255.0
img = np.reshape(img, (1,150,150,3))

prediction = model.predict(img)

if prediction[0][0] > 0.5:
    print("🐶 Dog")
else:
    print("🐱 Cat")
    import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("cat_dog_model.h5")

img_path = input("Enter image path: ")

img = cv2.imread(img_path)

if img is None:
    print("❌ Image not found")
    exit()

img_resized = cv2.resize(img, (150,150))
img_array = img_resized / 255.0
img_array = np.reshape(img_array, (1,150,150,3))

prediction = model.predict(img_array)

label = "Dog 🐶" if prediction[0][0] > 0.5 else "Cat 🐱"

# 🔥 Show image with result
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title(f"Prediction: {label}")
plt.axis('off')
plt.show()