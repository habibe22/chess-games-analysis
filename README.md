# ♟️ Chess Games Analysis & Winner Prediction

This project focuses on exploratory data analysis (EDA) and binary classification
using a real-world chess games dataset.  
The goal is to analyze game characteristics and build a machine learning model
that predicts the winning side (White or Black) based on numerical features.

---

## 📊 Dataset Overview

- **Number of games:** ~20,000
- **Number of features:** 16
- **Target variable:** `winner` (White / Black)
- **Removed cases:** Draws (for binary classification)

Key features include:
- Number of turns
- Player ratings (white & black)
- Opening depth (`opening_ply`)
- Game timestamps

---

## 🔍 Exploratory Data Analysis (EDA)

The following analyses were performed:

- Distribution of number of moves (`turns`)
- Outlier detection and removal using the top 1% quantile
- Most frequently played chess openings
- Win distribution between White and Black
- Correlation analysis between numerical features and number of turns

📈 Visualizations were created using **Matplotlib** and **Seaborn**.

---

## 🤖 Machine Learning Model

A **binary classification model** was built using **TensorFlow / Keras**.

### Model details:
- Architecture: Fully Connected Neural Network
- Activation functions: ReLU & Sigmoid
- Loss function: Binary Crossentropy
- Optimizer: Adam
- Early Stopping to prevent overfitting

### Preprocessing steps:
- Removal of data leakage columns
- Min-Max Scaling
- Train/Test split (70% / 30%)

---

## 📉 Model Evaluation

- Accuracy on test set: **High and stable**
- Training and validation loss curves show no significant overfitting
- Confusion matrix and classification report were used for evaluation

---

## 🛠️ Technologies Used

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- TensorFlow / Keras

---

## 🚀 Conclusion

This project demonstrates a complete data science workflow:
from data exploration and visualization to machine learning modeling and evaluation.

It was developed as part of self-study using **BTK Akademi – Data Science with Python & TensorFlow**.

---

## 📌 Author

**Habibe Bayındır**  
GitHub: [habibe22](https://github.com/habibe22)
