from flask import Flask, render_template, request
import tensorflow as tf
import cv2
import numpy as np
import os

app = Flask(__name__)

model = tf.keras.models.load_model("cat_dog_model.h5")

UPLOAD_FOLDER = "static"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        img = cv2.imread(filepath)

        if img is None:
            return "Image not loaded ❌"

        img = cv2.resize(img, (150,150))
        img = img / 255.0
        img = np.reshape(img, (1,150,150,3))

        prediction = model.predict(img, verbose=0)
        confidence = prediction[0][0]

        if confidence > 0.5:
            result = f"Dog 🐶 ({confidence*100:.2f}%)"
        else:
            result = f"Cat 🐱 ({(1-confidence)*100:.2f}%)"

        return render_template("result.html", result=result, image=filepath)


if __name__ == "__main__":
    app.run(debug=True)