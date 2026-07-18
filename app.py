import os
import numpy as np
from flask import Flask, request, jsonify, render_template
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

app = Flask(__name__)

import kagglehub
import pandas as pd

# Load Iris dataset from Kaggle via kagglehub
try:
    dataset_path = kagglehub.dataset_download("saurabh00007/iriscsv")
    csv_file = [f for f in os.listdir(dataset_path) if f.endswith('.csv')][0]
    df = pd.read_csv(os.path.join(dataset_path, csv_file))
    
    # Map species string labels directly to integer targets 0, 1, 2
    species_map = {
        'Iris-setosa': 0,
        'Iris-versicolor': 1,
        'Iris-virginica': 2
    }
    
    # Extract features corresponding to standard dimensions
    X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].values
    y = df['Species'].map(species_map).values
    
    feature_names = ['sepal length', 'sepal width', 'petal length', 'petal width']
    target_names = ['setosa', 'versicolor', 'virginica']
except Exception as e:
    # Safe robust fallback to scikit-learn datasets in case of download failure
    print(f"Kaggle download failed. Falling back to sklearn iris. Error: {e}")
    from sklearn.datasets import load_iris
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = [name.replace(" (cm)", "") for name in iris.feature_names]
    target_names = list(iris.target_names)

# In-memory dictionary to store the current trained model and split details
# to run predictions on demand.
current_model_data = {
    'model': None,
    'model_type': None,
    'X_train': None,
    'X_test': None,
    'y_train': None,
    'y_test': None,
    'test_size': 0.3,
    'random_state': 42
}

# Pre-train a default KNN model on start so predicting works immediately
default_model = KNeighborsClassifier(n_neighbors=5)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
default_model.fit(X_train, y_train)
current_model_data.update({
    'model': default_model,
    'model_type': 'knn',
    'X_train': X_train,
    'X_test': X_test,
    'y_train': y_train,
    'y_test': y_test
})

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/dataset', methods=['GET'])
def get_dataset():
    """Retrieve raw Iris dataset for exploration charts."""
    data = []
    for i in range(len(X)):
        data.append({
            'id': i,
            'sepal_length': X[i, 0],
            'sepal_width': X[i, 1],
            'petal_length': X[i, 2],
            'petal_width': X[i, 3],
            'species': target_names[y[i]],
            'species_id': int(y[i])
        })
    
    # Calculate dataset stats
    stats = {}
    for i, name in enumerate(feature_names):
        col = X[:, i]
        stats[name.replace(" ", "_")] = {
            'min': float(col.min()),
            'max': float(col.max()),
            'mean': float(col.mean()),
            'std': float(col.std())
        }
        
    return jsonify({
        'data': data,
        'features': [name.replace(" ", "_") for name in feature_names],
        'original_features': feature_names,
        'species': target_names,
        'stats': stats
    })

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train selected model with specified hyperparameters."""
    req_data = request.json or {}
    model_type = req_data.get('model_type', 'knn')
    test_size = float(req_data.get('test_size', 0.3))
    random_state = int(req_data.get('random_state', 42))
    
    # Extract model hyperparameters
    params = req_data.get('parameters', {})
    
    # Instantiating model based on parameters
    if model_type == 'knn':
        n_neighbors = int(params.get('n_neighbors', 5))
        weights = params.get('weights', 'uniform')
        model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
    elif model_type == 'decision_tree':
        max_depth = params.get('max_depth', None)
        if max_depth is not None:
            max_depth = int(max_depth)
        criterion = params.get('criterion', 'gini')
        model = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=random_state)
    elif model_type == 'logistic_regression':
        C = float(params.get('C', 1.0))
        model = LogisticRegression(C=C, max_iter=1000, random_state=random_state)
    elif model_type == 'svm':
        C = float(params.get('C', 1.0))
        kernel = params.get('kernel', 'rbf')
        model = SVC(C=C, kernel=kernel, probability=True, random_state=random_state)
    else:
        return jsonify({'error': f'Unsupported model type: {model_type}'}), 400
        
    # Split data and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model.fit(X_train, y_train)
    
    # Save parameters for predicting later
    current_model_data.update({
        'model': model,
        'model_type': model_type,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'test_size': test_size,
        'random_state': random_state
    })
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Calculate precision, recall, f1 for overall and per-class
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    per_class_p, per_class_r, per_class_f1, per_class_support = precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    
    cm = confusion_matrix(y_test, y_pred)
    
    # Package per-class metrics
    class_metrics = {}
    for idx, name in enumerate(target_names):
        class_metrics[name] = {
            'precision': float(per_class_p[idx]),
            'recall': float(per_class_r[idx]),
            'f1': float(per_class_f1[idx]),
            'support': int(per_class_support[idx])
        }
        
    # Calculate test sample predictions for list view
    test_samples = []
    for idx in range(len(X_test)):
        sample_x = X_test[idx]
        actual_val = int(y_test[idx])
        pred_val = int(y_pred[idx])
        
        # Try to get prediction probabilities
        probs = [0.0, 0.0, 0.0]
        try:
            p_dist = model.predict_proba([sample_x])[0]
            probs = [float(p) for p in p_dist]
        except AttributeError:
            # Model does not support predict_proba, fallback to one-hot for class prediction
            probs[pred_val] = 1.0
            
        test_samples.append({
            'sepal_length': float(sample_x[0]),
            'sepal_width': float(sample_x[1]),
            'petal_length': float(sample_x[2]),
            'petal_width': float(sample_x[3]),
            'actual': target_names[actual_val],
            'actual_id': actual_val,
            'predicted': target_names[pred_val],
            'predicted_id': pred_val,
            'probabilities': probs,
            'correct': bool(actual_val == pred_val)
        })
        
    return jsonify({
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist(),
        'class_metrics': class_metrics,
        'test_samples': test_samples,
        'model_type': model_type
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict input values from real-time classification panel."""
    req_data = request.json or {}
    try:
        sepal_length = float(req_data.get('sepal_length'))
        sepal_width = float(req_data.get('sepal_width'))
        petal_length = float(req_data.get('petal_length'))
        petal_width = float(req_data.get('petal_width'))
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid float input values provided.'}), 400
        
    model = current_model_data['model']
    if model is None:
        return jsonify({'error': 'No model trained yet.'}), 500
        
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = int(model.predict(features)[0])
    
    # Try probabilities
    probabilities = [0.0, 0.0, 0.0]
    try:
        p_dist = model.predict_proba(features)[0]
        probabilities = [float(p) for p in p_dist]
    except AttributeError:
        # Fallback to decision function or one-hot
        probabilities[prediction] = 1.0
        
    return jsonify({
        'prediction': target_names[prediction],
        'prediction_id': prediction,
        'probabilities': probabilities,
        'model_type': current_model_data['model_type']
    })

@app.route('/api/decision_boundary', methods=['POST'])
def decision_boundary():
    """Generate 2D decision boundary mesh for a pair of selected features."""
    req_data = request.json or {}
    feat_x_idx = int(req_data.get('x_idx', 2)) # Default petal_length index
    feat_y_idx = int(req_data.get('y_idx', 3)) # Default petal_width index
    
    model = current_model_data['model']
    if model is None:
        return jsonify({'error': 'No model trained yet.'}), 500
        
    # Get range of selected features
    x_min, x_max = X[:, feat_x_idx].min() - 0.5, X[:, feat_x_idx].max() + 0.5
    y_min, y_max = X[:, feat_y_idx].min() - 0.5, X[:, feat_y_idx].max() + 0.5
    
    # Fixed averages for non-selected features
    means = X.mean(axis=0)
    
    # Create mesh
    resolution = 40
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution), 
                         np.linspace(y_min, y_max, resolution))
    
    # Prepare mesh points for prediction
    mesh_points = np.zeros((resolution * resolution, 4))
    for idx in range(4):
        if idx == feat_x_idx:
            mesh_points[:, idx] = xx.ravel()
        elif idx == feat_y_idx:
            mesh_points[:, idx] = yy.ravel()
        else:
            mesh_points[:, idx] = means[idx]
            
    # Run prediction
    try:
        Z = model.predict(mesh_points)
        Z_grid = Z.reshape(xx.shape).tolist()
    except Exception as e:
        return jsonify({'error': f'Failed to compute: {str(e)}'}), 500
        
    return jsonify({
        'x_coords': np.linspace(x_min, x_max, resolution).tolist(),
        'y_coords': np.linspace(y_min, y_max, resolution).tolist(),
        'predictions': Z_grid,
        'x_name': feature_names[feat_x_idx],
        'y_name': feature_names[feat_y_idx]
    })

if __name__ == '__main__':
    # Running Flask app on port 5000
    app.run(debug=True, port=5000)
