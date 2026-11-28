"""
Linear Regression is a supervised Machine Learning Algo,
it tries to establish a relationship between independan (X) and dependant (Y) variables
The general equation: y = mx + c where: y = predicted output
                                        x = input variable
                                        m = slope of line
                                        c = y intercept
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = {
    "Hours": [1,2,3,4,5],
    "Marks": [35,40,50,55,65]
}
df = pd.DataFrame(data)
print(df)

X = df["Hours"].values
Y = df["Marks"].values
X_mean = np.mean(X)
Y_mean = np.mean(Y)

num = np.sum((X - X_mean)*(Y - Y_mean))
den = np.sum((X - X_mean)**2)
slope = num/den
intercept = Y_mean - slope * X_mean
print(slope)
print(intercept)

Y_pred = slope * X + intercept
print("Predicted values: ", Y_pred)

plt.scatter(X,Y,label="Actual Data")
plt.plot(X,Y_pred,label="Regression Line",color="blue")
plt.xlabel("Study hours")
plt.ylabel("Marks")
plt.legend()
plt.show()

#RMSE = root mean squared error
rmse = np.sqrt(np.mean((Y-Y_pred)**2))
print(rmse)