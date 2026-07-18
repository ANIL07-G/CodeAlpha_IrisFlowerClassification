# Iris Flower Classification Web Studio

An interactive Web Studio for studying supervised machine learning classification using the custom **Kaggle Iris CSV Dataset** downloaded on-the-fly via list calls.

This playground implements training, hyperparameter exploration, decision region visualizations, and live predictive checks using Scikit-Learn models.

## 🚀 Key Features

*   **Interactive Dataset Explorer**: 2D scatter plots of Iris features with customizable X and Y axes.
*   **Multi-Model Training**: Select between **K-Nearest Neighbors (KNN)**, **Decision Trees**, **Logistic Regression**, and **Support Vector Machines (SVM)**.
*   **Real-time Decision Boundaries**: A custom Chart.js rendering plugin computes and displays 2D classification region maps as you adjust hyperparameters.
*   **Evaluation Performance Metrics**: Live metrics (Accuracy, Precision, Recall, F1-Scores) along with a confusion matrix heatmap.
*   **Real-time Predictor**: Slide custom flower dimensions (Sepal Length/Width, Petal Length/Width) and view predicted classifications with confidence percentage bars instantly.

---

## 🛠️ Tech Stack & Libraries
*   **Backend**: Flask, Pandas, NumPy, Scikit-learn, kagglehub
*   **Frontend**: Vanilla HTML5/CSS3 (Modern dark-mode glassmorphism interface), Vanilla JavaScript, Chart.js

---

## 💻 Setup & Installation

### 1. Pre-requisites
Ensure you have Python 3.10+ installed.

### 2. Install Dependencies
Install all library components:
```bash
pip install flask pandas numpy scikit-learn kagglehub
```

### 3. Run the Studio Dashboard
Start the local server:
```bash
python app.py
```

### 4. View in Browser
Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) in your web browser.

---

## 📘 Machine Learning Concepts Included
*   **Train-Test Split**: Divides input items to evaluate the model's accuracy on unseen test data.
*   **Hyperparameter Tuning**: Real-time evaluation of how boundaries shift based on neighbor counts ($K$), tree depth limits, or margin constraints ($C$).
*   **Performance Metrics Matrix**: Multi-class weighted Precision, Recall, and Confusion Matrix charts.