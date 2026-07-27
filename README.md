# House Price Prediction using Linear Regression

## Project Overview

This project uses a Linear Regression model to predict house prices based on various property features such as area, number of bedrooms, bathrooms, stories, parking availability, and furnishing status. The dataset is preprocessed, the model is trained using Scikit-learn, and its performance is evaluated using standard regression metrics.

## Technologies Used

* Python 3
* Pandas
* Matplotlib
* Scikit-learn

## Dataset

**Dataset:** `Housing.csv`

The dataset contains information about different houses and their corresponding prices. It includes both numerical and categorical features.

## Project Workflow

1. Load the dataset using Pandas.
2. Explore the dataset by displaying:

   * First five rows
   * Dataset shape
   * Column names
   * Dataset information
   * Missing values
   * Statistical summary
3. Convert categorical columns into numerical values.
4. Split the dataset into training and testing sets.
5. Train a Linear Regression model.
6. Predict house prices using the trained model.
7. Evaluate the model using:

   * Mean Absolute Error (MAE)
   * Mean Squared Error (MSE)
   * R² Score
8. Visualize Actual vs Predicted House Prices using a scatter plot.

## Model Performance

* **Mean Absolute Error (MAE):** 979679.69
* **Mean Squared Error (MSE):** 1771751116594.03
* **R² Score:** 0.6495

## Output

The project generates:

* Console output showing dataset analysis and evaluation metrics.
* A graph named **actual_vs_predicted.png** comparing actual and predicted house prices.

## Project Structure

```
QSkill_House_Price_Prediction/
│
├── data/
│   └── Housing.csv
├── house_prediction.py
├── actual_vs_predicted.png
├── README.md
└── requirements.txt
```

## Conclusion

The Linear Regression model successfully predicts house prices using multiple housing features. The achieved R² score indicates that the model explains a significant portion of the variation in house prices, making it a good baseline regression model for this dataset.
