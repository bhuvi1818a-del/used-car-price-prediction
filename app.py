
import pandas as pd 
import numpy as np 
import pickle as pk 
import streamlit as st
import base64
import time

def set_bg(image):
    with open(image, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}

        .glass {{
        background: rgba(0,0,0,0.65);
        backdrop-filter: blur(10px);
        padding: 25px;
        border-radius: 20px;
        margin-bottom: 20px;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.4);
        }}


        h1,h2,h3,label,p {{
            color:white !important;
        }}

        .price-card {{
        background: rgba(255,255,255,0.15);
        padding: 15px;
        border-radius: 15px;
        margin: 10px 0;
        font-size: 22px;
        color: #00ffcc;
        font-weight: bold;
    }}

    .best {{
        background: linear-gradient(135deg,#ff512f,#dd2476);
        padding: 25px;
        border-radius: 20px;
        font-size: 30px;
        text-align:center;
        font-weight: bold;
        color: white;
        margin-top: 20px;
    }}

        .stButton>button {{
            background: linear-gradient(90deg,#ff512f,#dd2476);
            color:white;
            border-radius:15px;
            font-size:18px;
            height:50px;
            border:none;
            padding: 0 30px;
        }}

        .card {{
            background: rgba(0,0,0,0.7);
            padding: 18px;
            border-radius: 15px;
            text-align:center;
            font-size:20px;
            margin:10px;
            color:yellow;
      
        }}

        .results-box {{
        background: rgba(0,0,0,0.85);
        padding: 25px;
        border-radius: 20px;
        margin-top: 20px;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.6);
    }}

    .result-line {{
        font-size: 22px;
        margin: 12px 0;
        color: #00ffcc;
        font-weight: bold;
    }}

     .best-result {{
        background: linear-gradient(135deg,#ff512f,#dd2476);
        padding: 22px;
        border-radius: 18px;
        font-size: 28px;
        text-align: center;
        margin-top: 20px;
        font-weight: bold;
        color: white;
    }}

        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("cars12.jpg")


model = pk.load(open('model.pkl','rb'))
linear = pk.load(open('linear.pkl','rb'))
rf = pk.load(open('random_forest.pkl','rb'))
lasso = pk.load(open('lasso.pkl','rb'))
gb = pk.load(open('gradient_boost.pkl','rb'))
scaler = pk.load(open('scaler.pkl','rb'))
pca11 = pk.load(open('pca11.pkl','rb'))




st.markdown("<h1 style='text-align:center;'>🚗 Used Car Price Prediction</h1>", unsafe_allow_html=True)


cars_data = pd.read_csv('Cardetails.csv')

def get_brand_name(car_name):
    car_name = car_name.split(' ')[0]
    return car_name.strip()
cars_data['name'] = cars_data['name'].apply(get_brand_name)

st.markdown("<div class='glass'>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    name = st.selectbox('Select Car Brand', cars_data['name'].unique())
    year = st.slider('Car Manufactured Year', 1994,2024)
    km_driven = st.slider('No of kms Driven', 11,200000)
    fuel = st.selectbox('Fuel type', cars_data['fuel'].unique())
    seller_type = st.selectbox('Seller  type', cars_data['seller_type'].unique())

with col2:
    transmission = st.selectbox('Transmission type', cars_data['transmission'].unique())
    owner = st.selectbox('Seller  type', cars_data['owner'].unique())
    mileage = st.slider('Car Mileage', 10,40)
    engine = st.slider('Engine CC', 700,5000)
    max_power = st.slider('Max Power', 0,200)
    seats = st.slider('No of Seats', 5,10)

st.markdown("</div>", unsafe_allow_html=True)
 

if st.button("Predict"):
    with st.spinner("Calculating best car value..."):
        time.sleep(1.3)


    input_data_model = pd.DataFrame(
    [[name,year,km_driven,fuel,seller_type,transmission,owner,mileage,engine,max_power,seats]],
    columns=['name','year','km_driven','fuel','seller_type','transmission','owner','mileage','engine','max_power','seats'])
    
    input_data_model['owner'].replace(['First Owner', 'Second Owner', 'Third Owner',
       'Fourth & Above Owner', 'Test Drive Car'],
                           [1,2,3,4,5], inplace=True)
    input_data_model['fuel'].replace(['Diesel', 'Petrol', 'LPG', 'CNG'],[1,2,3,4], inplace=True)
    input_data_model['seller_type'].replace(['Individual', 'Dealer', 'Trustmark Dealer'],[1,2,3], inplace=True)
    input_data_model['transmission'].replace(['Manual', 'Automatic'],[1,2], inplace=True)
    input_data_model['name'].replace(['Maruti', 'Skoda', 'Honda', 'Hyundai', 'Toyota', 'Ford', 'Renault',
       'Mahindra', 'Tata', 'Chevrolet', 'Datsun', 'Jeep', 'Mercedes-Benz',
       'Mitsubishi', 'Audi', 'Volkswagen', 'BMW', 'Nissan', 'Lexus',
       'Jaguar', 'Land', 'MG', 'Volvo', 'Daewoo', 'Kia', 'Fiat', 'Force',
       'Ambassador', 'Ashok', 'Isuzu', 'Opel'],
                          [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]
                          ,inplace=True)
    
lr_price = linear.predict(input_data_model)[0]
input_scaled = scaler.transform(input_data_model)
input_pca = pca11.transform(input_scaled)
rf_price = rf.predict(input_pca)[0]
lasso_price = lasso.predict(input_data_model)[0]
gb_price = gb.predict(input_data_model)[0]

lr_price = abs(lr_price)
rf_price = abs(rf_price)
lasso_price = abs(lasso_price)
gb_price = abs(gb_price)

MIN_PRICE = 50000

lr_price = max(MIN_PRICE, lr_price)
rf_price = max(MIN_PRICE, rf_price)
lasso_price = max(MIN_PRICE, lasso_price)
gb_price = max(MIN_PRICE, gb_price)



def format_price(price):
    return "₹{:,.0f}".format(price)

st.markdown("<div class='results-box'>", unsafe_allow_html=True)
st.markdown("<h2>📈Predicted Car Prices</h2>",unsafe_allow_html=True)


st.markdown(f"<div class='result-line'>Linear Regression: {format_price(lr_price)}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='result-line'>PCA + Random Forest: {format_price(rf_price)}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='result-line'>Lasso Regression: {format_price(lasso_price)}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='result-line'>Gradient Boosting: {format_price(gb_price)}</div>", unsafe_allow_html=True)


best_model_price = rf_price   # because Random Forest is best

st.success("Best Model (PCA+Random Forest) Estimated Price: " + format_price(best_model_price))



