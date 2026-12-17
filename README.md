"""# Leak-Free Titanic Classification Pipeline

## What this project does

This notebook uses the Titanic dataset from OpenML to predict passenger survival with logistic regression.

It uses a scikit-learn pipeline to handle missing values, scale numeric features, encode categorical features, and fit the classifier. The notebook evaluates the pipeline with stratified 5-fold cross-validation on the training set, then checks it once on a held-out test set.

## Decisions

I selected passenger class, sex, age, number of siblings/spouses aboard, number of parents/children aboard, fare, and embarkation port. I excluded fields such as lifeboat and body-identification information because they can reveal information recorded after the outcome.

Numeric missing values are filled with the median and scaled with RobustScaler. Categorical missing values are filled with the most frequent value and encoded with OneHotEncoder. These preprocessing steps stay inside the pipeline so each cross-validation fold learns them from its training portion.

## How to run

Open `leak-free-titanic-pipeline.ipynb` in Google Colab and choose **Runtime → Run all**. The notebook downloads the dataset from OpenML on its first run, so an internet connection is needed.

## Limitations

This is an educational example. It uses a limited set of features, and accuracy does not describe every kind of prediction error.
"""
