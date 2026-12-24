import tensorflow as tf
import numpy as np
import keras
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import urllib.request
import io
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# ==========================================================
# 1. PREPROCESSING FUNCTION
# ==========================================================
def load_nd_process_pic(image_url):
    req = urllib.request.Request(image_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        image_bytes = io.BytesIO(response.read())
        img = Image.open(image_bytes)

        # Handle PNG transparency
        if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
            background = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'RGBA':
                background.paste(img, mask=img.split()[3])
            else:
                background.paste(img)
            img = background
        else:
            img = img.convert('RGB')

        img_gray = img.convert('L')
        img_resized = img_gray.resize((28, 28))
        img_array = np.array(img_resized)

        # Auto-invert if background is white
        corners = [img_array[0,0], img_array[0,27], img_array[27,0], img_array[27,27]]
        if (sum(corners) / 4.0) > 128:
            img_resized = ImageOps.invert(img_resized)

        img_array = np.array(img_resized) / 255.0
        img_array[img_array < 0.2] = 0.0

        # CNN expects shape: (1, 28, 28, 1) -> includes color channel
        return np.expand_dims(img_array, axis=(0, -1)), img_array


# ==========================================================
# 2. CONVOLUTIONAL NEURAL NETWORK (CNN)
# ==========================================================
model_cnn = Sequential([
    # First Conv Block: Scans for edges & lines
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    
    # Second Conv Block: Scans for shapes (sleeves, collars)
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    # Fully-Connected Classifier
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.25),
    Dense(10, activation='linear')
], name="CNN_Clothing_Classifier")

# Load Data & Reshape for CNN (adds channel dimension)
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train = np.expand_dims(x_train / 255.0, axis=-1)
x_test = np.expand_dims(x_test / 255.0, axis=-1)

clothes_types = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

model_cnn.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy"]
)

model_cnn.summary()

print("\n--- Training CNN Model (91%+ Accuracy) ---")
model_cnn.fit(x_train, y_train, epochs=5, batch_size=32)


# ==========================================================
# 3. TEST ON INTERNET T-SHIRT
# ==========================================================
test_internet_pic = "https://i5.walmartimages.com/seo/Classic-Combat-Jump-Style-Boots-with-All-Leather-Upper_0b1e1821-c024-417e-a945-b4997e8e7033_1.031dd2bac1bf68d6f08ea8ba069fc207.jpeg"
input_batch, display_img = load_nd_process_pic(test_internet_pic)

logits = model_cnn.predict(input_batch, verbose=0)
probabilities = keras.ops.softmax(logits).numpy()[0]
estimated_label = int(np.argmax(probabilities))

print("\n--- Internet Image Prediction Results ---")
print(f"Predicted Item : {clothes_types[estimated_label]}")
print(f"Confidence     : {probabilities[estimated_label]*100:.2f}%")

plt.imshow(display_img, cmap="gray")
plt.title(f"CNN Prediction: {clothes_types[estimated_label]} ({probabilities[estimated_label]*100:.1f}%)")
plt.axis('off')
plt.show()