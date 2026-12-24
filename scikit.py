from sklearn.linear_model import LogisticRegression
import numpy as np
x = np.array([[1,2,3],[3,4,5],[5,6,7],[7,8,9],[9,10,11],[11,12,13]])
y = np.array([0,0,1,1,1,1])
lr_model = LogisticRegression()
lr_model.fit(x,y)
y_pred = lr_model.predict(x)

print("Prediction on training set:", y_pred)
print("Accuracy on training set:", lr_model.score(x, y))
