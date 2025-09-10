import streamlit as st
from pickle import load
import numpy as np

# Load the trained model
model = load(open('logistic_model.pkl', 'rb'))

st.title("Titanic Survival Predictor")

# Collecting inputs
pclass = st.selectbox("Pclass (Passenger Class)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 100, 30)
sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)

# Encoding inputs as per training
# One-hot encoding for Pclass
pclass_1 = 1 if pclass == 1 else 0
pclass_2 = 1 if pclass == 2 else 0
pclass_3 = 1 if pclass == 3 else 0

# One-hot encoding for Sex
sex_male = 1 if sex == 'male' else 0
sex_female = 0 if sex == 'female' else 0

# Feature vector in the correct order
input_data = np.array([[pclass_1, pclass_2, pclass_3,
                        sex_male, sex_female,
                        age, sibsp, parch]])

if st.button("Predict"):
    pred = model.predict(input_data)
    result = " Survived!" if pred[0] == 1 else "Not Survived."
    st.success(result)
