# Rainfall Prediction Using Machine Learning

## Overview
This is a Machine Learning project to predict whether or not it will rain based on historical weather data. The project relies on foundational data science techniques and is implemented entirely using Python data science libraries.

## Problem Statement
Predicting rainfall is crucial for agriculture, water resource management, and daily planning. This project aims to build a predictive model that uses daily weather features (such as temperature, humidity, pressure, and wind speed) to predict the occurrence of rain.

## Dataset
The dataset contains 366 days of weather observations.
- Target Variable: `rainfall` (1 for Rain, 0 for No Rain)

## Features
- `pressure`: Atmospheric pressure
- `dewpoint`: Dew point temperature
- `humidity`: Relative humidity percentage
- `cloud`: Cloud cover percentage
- `sunshine`: Hours of sunshine
- `winddirection`: Wind direction in degrees
- `windspeed`: Wind speed
*(Highly correlated redundant features such as `maxtemp`, `temparature`, and `mintemp` have been dropped during preprocessing).*

## Machine Learning Approach
- **Algorithm**: Random Forest Classifier
- **Hyperparameter Tuning**: GridSearchCV
- **Cross-Validation**: 5-Fold Cross Validation

## Data Preprocessing
- Missing values in `winddirection` were filled using the mode.
- Missing values in `windspeed` were filled using the median.
- The `day` column was dropped since it provides no sequential or temporal context in the absence of year/month data.

## Class Balancing
Since the dataset had an imbalance between rainy and non-rainy days, the majority class was downsampled to match the minority class. This resampling was done **only** on the training set after splitting the data to ensure the test set remains representative of unseen, real-world data and to prevent data leakage.

## Random Forest & Hyperparameter Tuning
A Random Forest Classifier was chosen for its robustness against overfitting and ability to capture non-linear relationships. GridSearchCV was used to find the optimal hyperparameters: `max_depth`, `max_features`, `min_samples_leaf`, `min_samples_split`, and `n_estimators`.

## Model Evaluation
The model's performance on the untouched test set is evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

## Sample Prediction
The project includes a demonstration of loading the saved model and performing a sample prediction to classify whether a given set of weather features predicts rainfall.

## Technologies Used
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib
- Jupyter Notebook

## Project Structure
```text
rainfall-prediction/
├── rainfall_prediction.ipynb       # Main Jupyter Notebook
├── Rainfall.csv                    # Dataset
├── rainfall_random_forest.joblib   # Saved Random Forest Model
├── README.md                       # Project Documentation
├── requirements.txt                # Python Dependencies
└── .gitignore                      # Git Ignore file
```

## How to Run
1. Install the required dependencies: `pip install -r requirements.txt`
2. Open `rainfall_prediction.ipynb` in Jupyter Notebook.
3. Run the cells sequentially to preprocess the data, train the model, evaluate the results, and make predictions.

## Limitations
- The dataset is relatively small (366 rows), meaning the model may not generalize perfectly to other climates or regions.
- The project is a static prediction tool based on learned classes, not a real-time forecasting or live weather monitoring application.

## Future Improvements
- Expand the dataset to include multiple years of data to capture long-term seasonal trends.
- Engineer time-series features if chronological data becomes available.
