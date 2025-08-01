import pandas as pd
import numpy as np
import matplotlib as mtlp
from sklearn.tree import DecisionTreeClassifier

#Read CSV
iris_df=pd.read_csv('/Users/hossein.allahdadi/Downloads/ML kaggle/iris.data.csv')
#setting features and target
X= iris_df.drop(columns=["Iris-setosa"])
y= iris_df["Iris-setosa"]

#training a DecisionTreeClassifier model
model=DecisionTreeClassifier()
model.fit(X, y)

#Test for prediction
mysample= pd.DataFrame([[4.8,3.1,1.3,0.2]],columns=X.columns)
prediction = model.predict(mysample)
print(prediction)
