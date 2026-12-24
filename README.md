# 🚗 Global AutoValue
### Smart Used Car Price Prediction

Global AutoValue is a Machine Learning project designed to estimate the market value of used cars based on their specifications and characteristics.

The project uses a **Random Forest Regressor** to predict used car prices and provides an interactive web application built with **Streamlit**.

## 🎯 Project Objectives

- Predict used car prices based on vehicle specifications.
- Analyze the factors that influence car prices.
- Compare different Machine Learning regression algorithms.
- Build an interactive application for price estimation.

## 📊 Dataset

- Source: [Hugging Face – European Used Cars](https://huggingface.co/datasets/KTHESAT/european-used-cars-100k-sample)
- Original dataset: 200,000 rows.
- After removing duplicate records: 100,000 rows.
- Final modeling dataset: 99,500 rows.

## ⚙️ Technologies & Tools

- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## 🧠 Machine Learning Workflow

1. Data Loading and Exploration
2. Data Cleaning and Preprocessing
3. Handling Missing Values
4. Categorical Encoding
5. Feature Scaling
6. Train, Validation, and Test Splitting
7. Model Training and Comparison
8. Hyperparameter Tuning
9. Model Evaluation
10. Feature Importance Analysis

## 🤖 Models Evaluated

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Final Selected Model:** Random Forest Regressor (100 estimators).

## 📈 Model Performance

Final evaluation on the independent test set:

| Metric | Result |
|---|---:|
| R² Score | 0.9246 |
| MAE | €3,907.33 |
| RMSE | €9,265.64 |
| Prediction Accuracy (±10%) | 50.26% |

The model achieved an R² score of approximately 92.46% on the test set.

*Note: Prediction Accuracy (±10%) represents the percentage of predictions within 10% of the actual price. It is a project-specific evaluation metric, not the standard accuracy metric for regression.*

## 🔍 Feature Importance

The most influential features according to the trained model include:

- Engine Power (power_hp)
- Mileage (mileage_km)
- First Registration Year
- Car Make
- Car Model

## 🌐 Model Repository

The trained model and its artifacts are hosted on Hugging Face:

[Global AutoValue – Hugging Face Model](https://huggingface.co/anaselremaly2006/Global-AutoValue-Model)

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/anaselremaly-cmyk/Global-AutoValue.git
cd Global-AutoValue
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download `global_autovalue_model.pkl` from the Hugging Face repository and place it in the project root directory.

Run the application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Global-AutoValue/
│
├── Car_price_prediction_.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 👨‍💻 Author

**Anas Elremaly**

Computer Science Student | AI & Machine Learning Enthusiast

[GitHub](https://github.com/anaselremaly-cmyk)

---

*Global AutoValue – Turning vehicle data into intelligent price estimates.*
