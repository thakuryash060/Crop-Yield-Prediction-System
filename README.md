# Crop Yield Prediction System

A Machine Learning-based web application designed to predict agricultural crop yield using historical agricultural and environmental data. The system implements an end-to-end machine learning pipeline, including data preprocessing, exploratory data analysis, model comparison, hyperparameter tuning, evaluation, and web application integration using Flask.

## Project Overview

Agricultural productivity depends on several environmental and geographical factors. This project leverages supervised machine learning to estimate crop yield based on country, crop type, annual rainfall, and pesticide usage.

The final model uses an optimized Extra Trees Regressor selected through comparative analysis and cross-validation.

## Key Features

- End-to-end machine learning pipeline.
- Data cleaning and exploratory data analysis.
- Comparative evaluation of seven regression models.
- Five-fold cross-validation.
- Hyperparameter optimization using GridSearchCV.
- Temperature feature analysis.
- Chronological validation.
- Residual analysis and crop-wise error evaluation.
- Model serialization using Joblib.
- Interactive Flask-based web application.

## Dataset

The dataset contains historical agricultural observations between 1990 and 2013.

| Dataset Information | Value |
|---|---:|
| Original records | 28,242 |
| Records after cleaning | 13,130 |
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
| Item | Type of agricultural crop |
| average_rain_fall_mm_per_year | Annual rainfall in millimeters |
| pesticides_tonnes | Pesticide usage in tonnes |

### Target Variable

`hg/ha_yield` — Agricultural crop yield measured in hectograms per hectare.

The Year column is retained for chronological validation, while average temperature is evaluated separately through feature analysis.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Historical Agricultural Dataset] --> B[Data Cleaning]
    B --> C[Train-Test Split]
    C --> D[Exploratory Data Analysis]
    D --> E[Data Preprocessing]
    E --> F[Model Comparison]
    F --> G[Cross-Validation]
    G --> H[Best Model Selection]
    H --> I[Hyperparameter Tuning]
    I --> J[Model Evaluation]
    J --> K[Model Serialization]
    K --> L[Flask Web Application]
```

## Data Preprocessing

The following preprocessing techniques are implemented:

- Missing value detection.
- Duplicate record removal.
- Redundant column removal.
- Country-crop-year consistency validation.
- Aggregation of repeated observations.
- Categorical feature encoding.
- Numerical feature scaling where required.
- Feature and target separation.
- Training and testing data separation.

Scikit-learn's Pipeline and ColumnTransformer are used to integrate preprocessing and model training, ensuring consistent transformations during training and inference.

One-Hot Encoding and Standard Scaling are applied to Linear Regression and KNN. Ordinal Encoding is used for tree-based models without numerical scaling.

## Exploratory Data Analysis

EDA is performed on the training dataset to understand feature distributions, relationships, and potential data quality issues.

The analysis includes:

- Histograms.
- Boxplots.
- Scatter plots.
- Correlation heatmaps.
- Residual analysis.
- Crop-wise prediction error analysis.

## Model Comparison

Multiple regression algorithms are evaluated using five-fold cross-validation with R² as the model selection metric.

| Machine Learning Model | Mean Validation R² |
|---|---:|
| Extra Trees Regressor | **0.939317** |
| K-Nearest Neighbors | 0.939162 |
| Random Forest Regressor | 0.938272 |
| Decision Tree Regressor | 0.916746 |
| Gradient Boosting Regressor | 0.754365 |
| Linear Regression | 0.714481 |
| Dummy Regressor | -0.000529 |

Extra Trees Regressor achieved the highest mean validation R² and was selected for hyperparameter optimization.

The top three models achieved comparable scores; the observed differences do not establish statistical superiority.

## Hyperparameter Tuning

GridSearchCV is used to identify the best hyperparameter configuration for the selected model.

| Hyperparameter | Optimized Value |
|---|---:|
| n_estimators | 200 |
| min_samples_leaf | 3 |
| random_state | 42 |

**Optimized cross-validation R²: 0.9404**

## Model Performance

The final model is evaluated using R², Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).

| Evaluation Metric | Training Set | Testing Set |
|---|---:|---:|
| R² Score | 0.9601 | **0.9449** |
| MAE (hg/ha) | 8,099.58 | 9,304.84 |
| RMSE (hg/ha) | 15,742.84 | 18,818.62 |

### Baseline Comparison

| Evaluation Metric | Dummy Regressor | Extra Trees |
|---|---:|---:|
| R² Score | -0.0007 | **0.9449** |
| MAE (hg/ha) | 58,346.79 | **9,304.84** |
| RMSE (hg/ha) | 80,233.50 | **18,818.62** |

The final model substantially outperforms the mean-prediction baseline on the held-out test dataset.

## Temperature Feature Analysis

An additional experiment is conducted to evaluate the impact of average temperature on model performance.

| Feature Configuration | Validation R² |
|---|---:|
| Without average temperature | 0.9393 |
| With average temperature | 0.9414 |

Including temperature provides a small improvement in cross-validation performance. The four-feature configuration is retained for compatibility with the web application's input interface.

## Chronological Validation

A separate chronological validation experiment is conducted to assess model generalization across different time periods.

- Training data: Records before 2009.
- Testing data: Records from 2009 onward.
- Model: Extra Trees Regressor with 100 estimators.

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.9099 |
| MAE (hg/ha) | 13,558.96 |
| RMSE (hg/ha) | 26,208.84 |

This experiment provides an additional assessment of temporal generalization. It is separate from the evaluation of the optimized final model.

## System Architecture

```mermaid
flowchart TD
    A[User Input] --> B[HTML and CSS Interface]
    B --> C[Flask Backend]
    C --> D[Pandas DataFrame]
    D --> E[Preprocessing Pipeline]
    E --> F[Extra Trees Regressor]
    F --> G[Crop Yield Prediction]
    G --> H[Result Page]
```

The user provides agricultural input parameters through the web interface. The Flask backend passes the input to the trained machine learning pipeline, which performs preprocessing and generates the estimated crop yield.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Backend | Flask |
| Frontend | HTML, CSS |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## Project Structure

```text
Crop-Yield-Prediction-System/
│
├── app.py
├── final_yield.ipynb
├── yield_df.csv
├── yield_pipeline.joblib
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates/
│   └── HTML templates
│
└── static/
    └── Application assets
```

The `yield_pipeline.joblib` file is generated after executing the training notebook.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/thakuryash060/Crop-Yield-Prediction-System.git
cd Crop-Yield-Prediction-System
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the machine learning model

```bash
jupyter notebook
```

Open `final_yield.ipynb` and execute all cells.

The trained preprocessing and regression pipeline will be saved as:

```text
yield_pipeline.joblib
```

### 6. Run the Flask application

```bash
python app.py
```

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

## Model Serialization

The trained machine learning pipeline is serialized using Joblib.

- Model file: `yield_pipeline.joblib`
- Approximate model size: 13 MB
- Includes preprocessing and trained regression model.
- Prediction consistency is verified after reloading the serialized pipeline.

## Limitations

- The model relies on historical agricultural data.
- Country-level data limits farm-level prediction accuracy.
- Soil quality, irrigation, humidity, and fertilizer usage are not considered.
- Annual rainfall does not capture seasonal rainfall distribution.
- Tree-based models have limited extrapolation capabilities.
- Ordinal encoding introduces artificial ordering among categorical features.
- Random cross-validation may overestimate future-year performance.
- Predictions do not include uncertainty intervals.
- The system does not integrate real-time weather information.

## Future Improvements

- Integration of real-time weather data.
- Inclusion of soil quality and irrigation parameters.
- Region-specific and farm-level crop yield prediction.
- Independent chronological hyperparameter optimization.
- Improved categorical feature encoding.
- Prediction uncertainty estimation.
- Enhanced input validation and error handling.
- Production-ready application deployment.
- Automated model monitoring and retraining.

## Conclusion

The Crop Yield Prediction System demonstrates the practical application of supervised machine learning in agriculture through a structured and reproducible development pipeline.

The optimized Extra Trees Regressor achieves a held-out test R² score of 0.9449, while a separate chronological validation experiment provides additional insight into temporal generalization.

The integration of machine learning with Flask provides an accessible interface for generating agricultural yield estimates.

## Author

**Yash Thakur**

B.Tech Computer Science and Engineering — Artificial Intelligence and Machine Learning

- GitHub: [thakuryash060](https://github.com/thakuryash060)
- LinkedIn: [Yash Thakur](https://www.linkedin.com/in/yash-thakur-999064287/)
