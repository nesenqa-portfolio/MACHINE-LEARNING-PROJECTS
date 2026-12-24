import tensorflow as tf
import numpy as np
x = np.array([[200,17],[200,17],[200,17],[200,17],[200,17],[200,17],[200,17],[200,17],[200,17]])
y= np.array([[1,0,0,1]])
layer_1= tf.keras.layers.Dense(units=3,activation='sigmoid')


model=tf.keras.models.Sequential([layer_1])
norm_l = tf.keras.layers.Normalization(axis=-1)
norm_l.adapt(x)
Xn = norm_l(x)

model = tf.keras.Sequential(
    [               
        tf.keras.Input(shape=(400,)),    #specify input size
        ### START CODE HERE ### 
        tf.keras.layers.Dense(units=25,activation="sigmoid",name="layer1"),
        tf.keras.layers.Dense(units=15,activation="sigmoid",name="layer2"),
        tf.keras.layers.Dense(units=1,activation="sigmoid",name="layer3")
        
        
        ### END CODE HERE ### 
    ], name = "my_model" 
)     

model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(),
    optimizer=tf.keras.optimizers.Adam(0.001),
)

model.fit(
    X,y,
    epochs=20
)

# UNQ_C2
# GRADED FUNCTION: my_dense

def my_dense(a_in, W, b, g):
    """
    Computes dense layer
    Args:
      a_in (ndarray (n, )) : Data, 1 example 
      W    (ndarray (n,j)) : Weight matrix, n features per unit, j units
      b    (ndarray (j, )) : bias vector, j units  
      g    activation function (e.g. sigmoid, relu..)
    Returns
      a_out (ndarray (j,))  : j units
    """
    units = W.shape[1]
    a_out = np.zeros(units)
### START CODE HERE ### 
    for j in range(units):
        a_out[j]= a_out[j] + np.dot(a_in,W[:,j])+b[j]
    a_out= g(a_out)     
        
        
### END CODE HERE ### 
    return(a_out)
def my_sequential(x, W1, b1, W2, b2, W3, b3):
    a1 = my_dense(x,  W1, b1, sigmoid)
    a2 = my_dense(a1, W2, b2, sigmoid)
    a3 = my_dense(a2, W3, b3, sigmoid)
    return(a3)
W1_tmp,b1_tmp = layer1.get_weights()
W2_tmp,b2_tmp = layer2.get_weights()
W3_tmp,b3_tmp = layer3.get_weights()

# UNQ_C3
# UNGRADED FUNCTION: my_dense_v

def my_dense_v(A_in, W, b, g):
    """
    Computes dense layer
    Args:
      A_in (ndarray (m,n)) : Data, m examples, n features each
      W    (ndarray (n,j)) : Weight matrix, n features per unit, j units
      b    (ndarray (1,j)) : bias vector, j units  
      g    activation function (e.g. sigmoid, relu..)
    Returns
      A_out (tf.Tensor or ndarray (m,j)) : m examples, j units
    """
### START CODE HERE ### 
    B=np.array([b])
    Z = np.matmul(A_in,W)+B
    A_out=g(Z)
    
    
### END CODE HERE ### 
    return(A_out)

model.compile(loss=tf.keras.losses.BinaryCrossentropy)
model.fit(x,y,epochs=1000)
model.summary()


##Softmax last layer uses activation ="softmax"
model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy())
logit =  model(x)
f_x= tf.sigmoid(logit)
##Improved last layer uses linear
model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
logits = model(x)
f_x1=tf.nn.softmax(logits)

def my_softmax(z):  
    """ Softmax converts a vector of values to a probability distribution.
    Args:
      z (ndarray (N,))  : input data, N features
    Returns:
      a (ndarray (N,))  : softmax of z
    """    
    ### START CODE HERE ### 
    sum_z = 0
    features= len(z)
    a = np.zeros(features)
    for i in range (features):
        sum_z = sum_z + np.exp(z[i])
    for j in range (features):
        a[j] = a[j]+np.exp(z[j])/sum_z
    
    
    
        

    
    ### END CODE HERE ### 
    return a