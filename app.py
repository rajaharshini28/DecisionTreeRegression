import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn import tree
import matplotlib.pyplot as plt

# Dataset inside code
data = {
    "Weight": [50,55,60,65,70,75,80,85,90,95,100,105],
    "WorkoutTime": [20,25,30,35,40,45,50,55,60,65,70,75],
    "HeartRate": [90,95,100,105,110,115,120,125,130,135,140,145],
    "Calories": [150,180,220,260,300,350,400,460,520,580,640,700]
}

df = pd.DataFrame(data)

# Features and target
X = df.drop("Calories", axis=1)
y = df["Calories"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- HYPERPARAMETERS ----------------
max_depth = st.sidebar.slider("Max Depth", 1, 10, 4)
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 10, 2)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 5, 1)

# Train model
model = DecisionTreeRegressor(
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)

# ---------------- STREAMLIT UI ----------------
st.title("Gym Calories Burn Prediction")

weight = st.number_input("Weight", 40, 150, 60)
time = st.number_input("Workout Time", 10, 120, 30)
heart = st.number_input("Heart Rate", 60, 200, 100)

if st.button("Predict Calories"):

    result = model.predict([[weight, time, heart]])

    st.success(
        f"Estimated Calories Burned: {round(result[0],2)}"
    )

# Error
st.subheader("Model Error")
st.write("Mean Absolute Error:", round(mae, 2))

# Tree Visualization
fig, ax = plt.subplots(figsize=(12,8))

tree.plot_tree(
    model,
    feature_names=X.columns,
    filled=True
)

st.pyplot(fig)