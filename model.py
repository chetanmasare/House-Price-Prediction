#1. Import necessary libraries
from flask import Flask
from sklearn.linear_model import LinearRegression
import pandas as pd
import pickle

#2. Load the cleaned dataset
df = pd.read_csv('house_price_dataset.csv')

#3. Extract features (X)
X = df[["Size (sq. ft.)","Bedrooms","Bathrooms","Age of House (Years)","Distance to City Center (Miles)"]]

#4.Extract Target Variable (y)
y = df['Price']

#5. Create the linear Regression model
model = LinearRegression()

#6.Fit/Train the model to the data
model.fit(X, y)

#7.Mandatorily check the output of the model by making a sample prediction once
#pred_price = model.predict([[1200,3,3,2,4]])
#print(pred_price)

fh = open('trained_model.pkl', 'wb')
pickle.dump(model, fh)
fh.close()