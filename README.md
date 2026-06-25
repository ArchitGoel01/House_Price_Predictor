# House Price Prediction using Machine Learning

## Project Overview

This project is a machine learning application that predicts house prices using the California Housing dataset. It demonstrates a complete end-to-end machine learning workflow, including data preprocessing, feature engineering, model training, evaluation, model persistence, and inference on new data.

## Features

* Data preprocessing and cleaning
* Stratified train-test split based on income categories
* Numerical feature scaling using a preprocessing pipeline
* Training multiple machine learning models:

  * Linear Regression
  * Decision Tree Regressor
  * Random Forest Regressor
* Model evaluation using RMSE and 10-fold Cross Validation
* Model and pipeline serialization using Joblib
* Predict house prices from new input data
* Export prediction results to Excel (`output.xlsx`)

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* OpenPyXL

## Project Workflow

1. Load and explore the California Housing dataset.
2. Create income categories for stratified sampling.
3. Split the dataset into training and testing sets.
4. Preprocess numerical and categorical features.
5. Train and compare multiple regression models.
6. Evaluate model performance using RMSE and Cross Validation.
7. Save the trained model and preprocessing pipeline.
8. Load new input data and generate house price predictions.
9. Export prediction results to an Excel file.

## Results

Among the trained models, the Random Forest Regressor achieved the best predictive performance with the lowest RMSE, making it the final model used for inference.
