import tensorflow as tf
import keras
import numpy as np
from keras.models import Sequential
from keras.layers import Dense

# Clean, unified Keras 3 code
model1 = Sequential([
    Dense(units=25, activation="sigmoid", input_shape=(400,),kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    Dense(units=25, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    Dense(units=10, activation="softmax", kernel_regularizer=tf.keras.regularizers.l2(0.01))
])

model1.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True)
)

model1.summary()

#Clean softmax classification algorithm
model2 = Sequential([
    Dense(units=25,activation="relu",kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
    Dense(units=15,activation="relu",kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
    Dense(units=3,activation="linear",kernel_regularizer=tf.keras.regularizers.l2(0.0001))
])
model2.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=keras.optimizers.Adam(learning_rate=0.001)
)
model2.summary()

###Model example for cathegorizing a stock of pieces according to class 0 Premium A, 1 Regular B, 2 Common C according to the features
## Reflection Index 0-1    Circuit Board Resistance Thickness and Operating System Temperature shift

number_of_examples=300
class_0= np.random.normal(loc=[0.85,10,2.5,1.2],scale=[0.05,0.5,0.05,0.2], size=(number_of_examples,4))
y_0= np.zeros(number_of_examples)

class_1= np.random.normal(loc=[0.65,12.5,2.4,2.5],scale=[0.06,0.8,0.08,0.4],size=(number_of_examples,4))
y_1= np.ones(number_of_examples)

class_2= np.random.normal(loc=[0.35,18,2.1,5],scale=[0.1,1.5,0.15,0.8],size=(number_of_examples,4))
y_2= np.full(number_of_examples,2)

x_train= np.vstack((class_0,class_1,class_2))
y_train= np.concatenate((y_0,y_1,y_2))

shuffle = np.random.permutation(len(y_train))
x_train= x_train[shuffle]
y_train= y_train[shuffle]

print(f"Dataset examples.... X={x_train} Y={y_train}")

model2.fit(x_train,y_train,epochs=100)
new_piece=np.array([[0.88, 10.2, 2.51, 1.1]])
logits=model2.predict(new_piece)
probabilities_for_new_piece=keras.ops.softmax(logits).numpy()[0]
most_probable=np.argmax(probabilities_for_new_piece)

classes=["CLASS A TOP TIER","CLASS B MEDIUM TIER","CLASS C LOW TIER"]
print("\n--- Factory Inspection Prediction Result ---")
for i,classname in enumerate(classes):
    print(f"{classname} : {probabilities_for_new_piece[i]*100:.2f}% confidence")
print(f"\nFinal Sorting Decision: {classes[most_probable]}") 