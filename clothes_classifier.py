import tensorflow as tf
import numpy as np
import keras
from keras.models import Sequential
from keras.layers import Dense,Softmax,Flatten
import urllib.request
from PIL import Image,ImageOps
import matplotlib.pyplot as plt

#Function to test up internet pics with url
def load_nd_process_pic(image_url):
    req = urllib.request.Request(image_url,headers={"User-agent":"Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        img = Image.open(response)

        # Convert to Grayscale
        img_gray = img.convert('L')

        # Resize to 28x28 pixels
        img_resized = img_gray.resize((28, 28))

        # IMPORTANT: Fashion-MNIST uses WHITE clothes on a BLACK background.
        # Most internet images have WHITE backgrounds, so we invert colors.
        img_inverted = ImageOps.invert(img_resized)

        # Convert to numpy array and normalize to [0.0, 1.0]
        img_array = np.array(img_inverted) / 255.0

        # Return reshaped with batch dimension: (1, 28, 28)
        return np.expand_dims(img_array, axis=0), img_array

model_beta= Sequential([
    Flatten(input_shape=(28,28)),
    Dense(units=128,activation="relu",name="L1"),
    Dense(units=128,activation="relu",name="L2"),
    Dense(units=10,activation="linear",name="L3"),
],name="model_for_clothing"
)
(x_train,y_train),(x_test,y_test)=keras.datasets.fashion_mnist.load_data()

#used for normalizing de data between 0 and 1
x_train = x_train/255.0
x_test = x_test/255.0

clothes_types=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

model_beta.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy"]
)
model_beta.summary()
model_beta.fit(x_train,y_train,epochs=5,batch_size=32)
attempt_loss,accuracy = model_beta.evaluate(x_test,y_test,verbose=0)
print(f"\n The accurancy of the model is {accuracy*100:.2f}% ")

sample=x_test[0:1]
logits= model_beta.predict(sample)
probabilities= keras.ops.softmax(logits).numpy()[0]
estimated_label= int(np.argmax(probabilities))
print("\n--- Prediction Results ---")
print(f"Actual Item: {clothes_types[y_test[0]]}")
print(f"Predicted Item: {clothes_types[estimated_label]} ({probabilities[estimated_label]*100:.2f}% confidence)")



####TESTING ZONE WITH RANDOM INTERNET PICS
test_internet_pic="https://pics.clipartpng.com/midle/Blue_T_Shirt_PNG_Clipart-2346.png"
input_batch, display_img = load_nd_process_pic(test_internet_pic)

###Trying in the model
logits= model_beta.predict(input_batch)
probabilities= keras.ops.softmax(logits).numpy()[0]
estimated_label= int(np.argmax(probabilities))
print("\n--- Prediction Results ---")
print(f"Predicted Item: {clothes_types[estimated_label]} ({probabilities[estimated_label]*100:.2f}% confidence)")

#display pic
plt.imshow(display_img,cmap="gray")
plt.title(f"Prediction: {clothes_types[estimated_label]} ({probabilities[estimated_label]*100:.2f}%)")
plt.axis('off')
plt.show()
