# Crop Yield Prediction System

An end-to-end machine learning project designed to predict agricultural crop yield using historical agricultural and environmental data. The project implements a structured machine learning pipeline encompassing data preprocessing, exploratory data analysis, model comparison, hyperparameter optimization, and performance evaluation.

The final model utilizes an optimized Extra Trees Regressor to estimate crop yield based on geographical and agricultural factors.

## Project Objectives

- Analyze historical agricultural data.
- Understand relationships between agricultural factors and crop yield.
- Compare multiple machine learning regression algorithms.
- Optimize model performance through hyperparameter tuning.
- Evaluate temporal generalization using chronological validation.
- Develop a reusable machine learning prediction pipeline.

## Dataset Overview

The dataset contains historical agricultural observations between 1990 and 2013.

| Dataset Information | Value |
|---|---:|
| Original records | 28,242 |
| Cleaned records | 13,130 |
| Countries | 101 |
| Crop types | 10 |
| Distinct years | 23 |
| Training samples | 10,504 |
| Testing samples | 2,626 |
| Train-test split | 80:20 |

### Input Features

| Feature | Description |
|---|---|
| Area | Country or geographical area |
| Item | Agricultural crop type |
| Annual Rainfall | Average annual rainfall in millimeters |
| Pesticide Usage | Pesticide consumption in tonnes |

### Target Variable

Crop yield measured in hectograms per hectare (hg/ha).

The Year feature is retained for chronological validation, while average temperature is evaluated separately through feature analysis.

## Machine Learning Workflow

1. Data collection and inspection.
2. Data cleaning and consistency validation.
3. Training and testing data separation.
4. Exploratory data analysis.
5. Feature preprocessing and transformation.
6. Model comparison using cross-validation.
7. Best model selection.
8. Hyperparameter optimization.
9. Model performance evaluation.
10. Chronological validation.
11. Error analysis.
12. Model serialization.

## Data Preprocessing

The dataset undergoes multiple preprocessing steps to improve data quality and maintain consistency during model training.

- Missing value detection.
- Duplicate record removal.
- Redundant column removal.
- Country-crop-year consistency validation.
- Aggregation of repeated observations.
- Categorical feature encoding.
- Numerical feature scaling where required.
- Feature and target separation.

Scikit-learn's Pipeline and ColumnTransformer are used to integrate preprocessing and model training, ensuring consistent transformations during training and inference.

One-Hot Encoding and Standard Scaling are applied to Linear Regression and KNN, while Ordinal Encoding is used for tree-based models.

## Exploratory Data Analysis

Exploratory Data Analysis is performed to understand dataset characteristics, feature distributions, and relationships between agricultural variables.

- Descriptive statistical analysis.
- Feature distribution analysis.
- Histograms and boxplots.
- Scatter plots.
- Correlation analysis.
- Crop-wise yield analysis.

## Machine Learning Models

Seven regression models are evaluated using five-fold cross-validation, with R² as the primary model selection metric.

| Model | Mean Validation R² |
|---|---:|
| Extra Trees Regressor | **0.939317** |
| K-Nearest Neighbors | 0.939162 |
| Random Forest Regressor | 0.938272 |
| Decision Tree Regressor | 0.916746 |
| Gradient Boosting Regressor | 0.754365 |
| Linear Regression | 0.714481 |
| Dummy Regressor | -0.000529 |

Extra Trees Regressor achieved the highest mean validation R² and was selected for hyperparameter optimization.

## Hyperparameter Optimization

GridSearchCV is used to optimize the selected Extra Trees Regressor.

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 200 |
| Minimum samples per leaf | 3 |
| Random state | 42 |

**Optimized cross-validation R²: 0.9404**

## Model Performance

The final model is evaluated using three regression metrics:

- Coefficient of Determination (R²).
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).

| Evaluation Metric | Training Set | Testing Set |
|---|---:|---:|
| R² Score | 0.9601 | **0.9449** |
| MAE (hg/ha) | 8,099.58 | 9,304.84 |
| RMSE (hg/ha) | 15,742.84 | 18,818.62 |

### Baseline Comparison

| Metric | Dummy Regressor | Extra Trees Regressor |
|---|---:|---:|
| R² Score | -0.0007 | **0.9449** |
| MAE (hg/ha) | 58,346.79 | **9,304.84** |
| RMSE (hg/ha) | 80,233.50 | **18,818.62** |

The optimized Extra Trees Regressor substantially outperforms the baseline model on the held-out test dataset.

## Temperature Feature Analysis

An additional experiment evaluates the impact of average temperature on model performance.

| Feature Configuration | Validation R² |
|---|---:|
| Without average temperature | 0.9393 |
| With average temperature | 0.9414 |

Including average temperature provides a marginal improvement in validation performance. The four-feature configuration is retained to maintain a simpler prediction pipeline.

## Chronological Validation

Chronological validation is performed separately to assess model generalization across different time periods.

- Training period: Records before 2009.
- Testing period: Records from 2009 onward.
- Model: Extra Trees Regressor with 100 estimators.

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.9099 |
| MAE (hg/ha) | 13,558.96 |
| RMSE (hg/ha) | 26,208.84 |

This experiment provides an additional assessment of temporal generalization using a separate model configuration from the optimized final model.

## Error Analysis

Additional evaluation techniques are implemented to understand prediction errors and model behavior.

- Actual versus predicted yield analysis.
- Residual analysis.
- Crop-wise prediction error analysis.
- Baseline performance comparison.
- Training and testing performance comparison.

## Model Serialization

The trained machine learning pipeline is serialized using Joblib for future inference and reuse.

| Attribute | Description |
|---|---|
| Final model | Extra Trees Regressor |
| Model file | yield_pipeline.joblib |
| Approximate model size | 13 MB |
| Serialization library | Joblib |
| Prediction inputs | Four features |

The serialized pipeline contains both preprocessing transformations and the trained regression model, allowing predictions without retraining.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## Project Structure

| File | Description |
|---|---|
| final_yield.ipynb | Complete machine learning implementation |
| yield_df.csv | Historical agricultural dataset |
| yield_pipeline.joblib | Serialized machine learning pipeline |
| requirements.txt | Project dependencies |
| .gitignore | Git exclusion configuration |
| README.md | Project documentation |

The serialized model file is generated after executing the training notebook.

## Getting Started

1. Clone the repository to your local system.
2. Create and activate a Python virtual environment.
3. Install the dependencies listed in requirements.txt.
4. Launch Jupyter Notebook.
5. Open final_yield.ipynb.
6. Execute all notebook cells sequentially.
7. Evaluate the generated results and trained model.

## Conclusion

The Crop Yield Prediction System demonstrates the practical application of supervised machine learning to agricultural yield estimation through a structured and reproducible machine learning pipeline.

The optimized Extra Trees Regressor achieves a held-out test R² score of **0.9449**, demonstrating strong predictive performance on the evaluated dataset.

The project incorporates model comparison, hyperparameter optimization, baseline evaluation, feature analysis, chronological validation, and error analysis to provide a comprehensive assessment of model performance.

## Author

**Yash Thakur**

B.Tech Computer Science and Engineering — Artificial Intelligence and Machine Learning

- GitHub: [thakuryash060](https://github.com/thakuryash060)
- LinkedIn: [Yash Thakur](https://www.linkedin.com/in/yash-thakur-999064287/)
