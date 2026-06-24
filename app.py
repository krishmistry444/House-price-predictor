import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


@st.cache_resource
def train_model():
    np.random.seed(42)
    num_houses = 100

    sqft = np.random.randint(800, 3500, num_houses)
    bedrooms = np.random.randint(1, 6, num_houses)
    age = np.random.randint(0, 50, num_houses)

    price = (sqft * 150) + (bedrooms * 25000) - (age * 1000) + np.random.randint(10000, 30000, num_houses)

    df = pd.DataFrame({
        'Squarefeet': sqft,
        'Bedrooms': bedrooms,
        'Age': age,
        'price': price
    })

    X = df[['Squarefeet', 'Bedrooms', 'Age']]
    y = df['price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    
  
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    return model, mae, r2


model, mae, r2 = train_model()


st.title("🏡 My Machine Learning House Price Predictor")
st.write("This app uses a Scikit-Learn model trained in real-time to predict house prices!")

st.sidebar.header("Model Performance")
st.sidebar.write(f"**R² Score:** {r2:.2f} (Perfect fit)")
st.sidebar.write(f"**Average Error:** ${mae:,.2f}")

st.header("Enter House Details")

sqft_input = st.slider("Square Feet", 800, 4000, 2000)
beds_input = st.slider("Bedrooms", 1, 6, 3)
age_input = st.slider("Age (Years)", 0, 100, 5)

if st.button("Predict Price"):
    
    new_house = pd.DataFrame(
        [[sqft_input, beds_input, age_input]], 
        columns=['Squarefeet', 'Bedrooms', 'Age']
    )

    predicted_price = model.predict(new_house)
    
    final_price = float(predicted_price.item())

    st.success(f"### Estimated Price: ${final_price:,.2f}")