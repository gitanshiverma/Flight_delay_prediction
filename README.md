# ✈️ Flight Delay Prediction & Smart Travel Recommendation System

An AI-powered flight analytics application that predicts flight delays using Machine Learning and provides personalized travel recommendations using Generative AI (Google Gemini).

## 📌 Overview

Flight delays create inconvenience for passengers and can affect travel plans. This project aims to predict potential flight delays in advance and provide useful travel recommendations to help passengers make informed decisions.

The system combines Machine Learning models with Generative AI to transform flight data into understandable predictions and actionable travel advice through an interactive Streamlit web application.

## 🎯 Project Objectives

- Predict flight delays in minutes using Regression.
- Classify flights into different delay categories using Classification.
- Analyze historical flight and operational data.
- Compare multiple Machine Learning algorithms.
- Generate personalized travel recommendations using Google Gemini.
- Provide an interactive dashboard for users through Streamlit.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Generative AI | Google Gemini API |
| Web Application | Streamlit |
| Visualization | Matplotlib, Seaborn |

## 📊 Dataset

The project uses the **PIA 2026 Advanced Kaggle Dataset**, containing flight operational information.

- Total Records: 800
- Total Features: 22
- Learning Type: Supervised Machine Learning
- Missing Values: None

Dataset: [PIA Airlines Flight Dataset](https://www.kaggle.com/datasets/guriya79/pia-airlines)

### Feature Engineering

Two additional features were created:

- **Feedback_Sentiment:** Extracts sentiment information from customer feedback.
- **Route_Avg_Delay_Hist:** Calculates historical average delay for individual routes using training data only to prevent data leakage.

## 🧠 Machine Learning Models

Two prediction approaches were implemented.

**1. Regression – Predicting Delay Minutes**

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

**2. Classification – Predicting Delay Categories**

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

The models were evaluated using metrics such as MAE, RMSE, R², Accuracy, Precision, Recall and F1-score.

## 📈 Model Performance

**Best Regression Model: Random Forest Regressor**

| Metric | Result |
|---|---:|
| MAE | 65.72 minutes |
| RMSE | 75.96 minutes |
| R² | -0.08 |

**Best Classification Model: Random Forest Classifier**

| Metric | Result |
|---|---:|
| Accuracy | 45.0% |
| Macro Precision | 0.342 |
| Macro Recall | 0.269 |
| Macro F1-score | 0.270 |

*Note: The results reflect the experimental dataset and current model limitations. The negative regression R² and class imbalance indicate that further improvements are needed.*

## 🤖 Generative AI Integration

Google Gemini is integrated into the application to convert machine learning predictions into easy-to-understand travel recommendations.

The recommendation layer considers:
- Predicted flight delay.
- Delay category.
- Historical route statistics.
- Aircraft-related statistics.

It generates suggestions related to rebooking advice, buffer time and better-performing alternatives.

A rule-based Natural Language Generation (NLG) fallback is also implemented to maintain functionality when the Gemini API is unavailable.

## 🔄 Project Workflow

1. Load the PIA Airlines flight dataset.
2. Perform data preprocessing and feature engineering.
3. Split the dataset into training and testing sets.
4. Train regression and classification models.
5. Evaluate and select the best-performing models.
6. Pass predictions and historical statistics to Google Gemini.
7. Generate travel recommendations.
8. Display predictions and recommendations through Streamlit.

## 📁 Repository Structure

```text
Flight_delay_prediction/
│
├── mlproject.py
