# House Price Prediction System

An end-to-end machine learning web application built with **Python**, **Pandas**, **NumPy**, **Scikit-learn**, and **Streamlit** to predict house prices from property features.

## Features
- **Data Cleaning & Preprocessing:** Handles missing values, duplicates, and feature scaling/encoding cleanly.
- **Exploratory Data Analysis (EDA):** Inspects feature relationships and correlations with house prices.
- **Machine Learning Model:** Trains and evaluates a **Linear Regression** model using **MAE**, **RMSE**, and **R²** metrics.
- **Model Persistence:** Saves the trained model and feature metadata for fast inference.
- **Interactive Web App:** Provides a **Streamlit** UI to enter property details and get instant price predictions.

## Project Structure
```text
house-price-predictor/
├── train.py          # Data loading, cleaning, EDA, Linear Regression training & evaluation
├── app.py            # Streamlit web application for real-time predictions
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation