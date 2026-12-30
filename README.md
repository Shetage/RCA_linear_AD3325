# CIE - Activity: Multiple Linear Regression

**Student Name:** Atharva Shetage
**Roll Number:** [AD3325]  
**Course:** Regression and Classification Algorithms (T.Y. B.Tech AI & DS, Semester V)  
**Department:** Artificial Intelligence & Data Science, Zeal College of Engineering and Research, Pune  
**Submission GitHub ID:** https://github.com/complexiota  

# House Price Prediction using Linear Regression

## 📌 Project Overview
This project focuses on building a regression Machine Learning model using **Multiple Linear Regression** to predict residential house prices based on property characteristics and available amenities.  
Developed as part of a Regression and Classification Algorithms (RCA) coursework project, this implementation emphasizes clean preprocessing, quantitative evaluation, model serialization, and interactive web deployment using Python, scikit-learn, and Streamlit.

## 📊 Dataset Description
The dataset used is `Housing_1.csv` (545 rows, 13 columns).

### Features Breakdown:
1. `area`: Total area of the house (in sq ft)
2. `bedrooms`: Number of bedrooms
3. `bathrooms`: Number of bathrooms
4. `stories`: Number of stories (floors)
5. `mainroad`: Connected to a main road (`yes` = 1, `no` = 0)
6. `guestroom`: Has a guest room (`yes` = 1, `no` = 0)
7. `basement`: Has a basement (`yes` = 1, `no` = 0)
8. `hotwaterheating`: Has hot water heating (`yes` = 1, `no` = 0)
9. `airconditioning`: Has air conditioning (`yes` = 1, `no` = 0)
10. `parking`: Number of parking spaces
11. `prefarea`: Located in a preferred area (`yes` = 1, `no` = 0)
12. `furnishingstatus`: Furnishing status (`furnished` = 2, `semi-furnished` = 1, `unfurnished` = 0)
13. `price` *(Target)*: Price of the house

## ⚙️ Key Technical Workflow
1. **Data Cleaning & Deduplication:** Removed duplicate and missing rows to prevent data leakage and ensure data quality.
2. **Categorical Encoding:** Mapped binary features (`yes`/`no` → `1`/`0`) and ordinal furnishing status (`furnished` → `2`, `semi-furnished` → `1`, `unfurnished` → `0`).
3. **Train-Test Split:** Partitioned the dataset into 80% training and 20% testing subsets (`random_state=42`).
4. **Model Training:** Trained a `LinearRegression` baseline model using scikit-learn.
5. **Evaluation & Serialization:** Evaluated performance using MAE, RMSE, and $R^2$ score, then saved the trained model as `house_price_model.pkl` via `joblib`.
6. **Web Deployment:** Built an interactive Streamlit interface (`app.py`) for real-time house price estimation from custom property inputs.

## 🚀 Getting Started

### Prerequisites
Ensure Python 3.8+ is installed along with the required libraries:
```bash
pip install -r requirements.txt
