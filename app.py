"""
Flask Web Application for Network Intrusion Detection System
"""
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3
import pickle
import warnings
import pandas as pd
import numpy as np
import os
from datetime import datetime
import json
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.tree import BaseDecisionTree

app = Flask(__name__)


def _patch_legacy_tree_monotonic_cst(estimator):
    """Trees pickled with sklearn < 1.2 lack monotonic_cst; sklearn 1.8 expects it on predict."""
    if hasattr(estimator, "estimators_"):
        for sub in np.ravel(estimator.estimators_):
            _patch_legacy_tree_monotonic_cst(sub)
        return
    if isinstance(estimator, BaseDecisionTree) and not hasattr(estimator, "monotonic_cst"):
        estimator.monotonic_cst = None


def confidences_percent_from_proba(probabilities):
    """Map predict_proba rows to display confidence in [0, 100].

    Handles unit probabilities (sum ~1), values already in 0–100, or unnormalized rows.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    max_per_row = np.max(p, axis=1)
    if max_per_row.size == 0:
        return np.array([], dtype=np.float64)
    global_max = float(np.max(max_per_row))
    if global_max <= 1.0 + 1e-6:
        out = max_per_row * 100.0
    elif global_max <= 100.0 + 1e-3:
        out = max_per_row
    else:
        row_sums = np.sum(p, axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        out = np.max(p / row_sums, axis=1) * 100.0
    return np.clip(out, 0.0, 100.0)


def max_confidence_percent(proba_row):
    """Single predict_proba row -> confidence percent in [0, 100]."""
    return float(confidences_percent_from_proba(np.asarray(proba_row, dtype=np.float64).ravel())[0])


app.secret_key = 'your-secret-key-change-this-in-production'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Database initialization
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

# Load models and preprocessing objects
def load_models():
    try:
        # Pickles were saved with an older sklearn; 1.8 can load them but warns.
        # Re-export models with the current sklearn when you retrain.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            with open('models/random_forest_model.pkl', 'rb') as f:
                rf_model = pickle.load(f)
            with open('models/decision_tree_model.pkl', 'rb') as f:
                dt_model = pickle.load(f)
            with open('models/min_max_scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            with open('models/feature_label_encoders.pkl', 'rb') as f:
                label_encoders = pickle.load(f)
            with open('models/target_label_encoder.pkl', 'rb') as f:
                target_encoder = pickle.load(f)
            with open('models/selected_features.pkl', 'rb') as f:
                selected_features = pickle.load(f)

        _patch_legacy_tree_monotonic_cst(rf_model)
        _patch_legacy_tree_monotonic_cst(dt_model)
        
        # Get target column name from dataset
        df = pd.read_csv('Combined.csv', nrows=1)
        target_column = 'Label' if 'Label' in df.columns else df.columns[-1]
        
        return {
            'rf': rf_model,
            'dt': dt_model,
            'scaler': scaler,
            'label_encoders': label_encoders,
            'selected_features': selected_features,  # Only 14 features
            'target_column': target_column,
            'target_encoder': target_encoder
        }
    except FileNotFoundError as e:
        print(f"Error loading models: {e}")
        return None

# Preprocess data for prediction
def preprocess_data(df, models):
    """
    Preprocesses input data for prediction.
    Accepts CSV with ANY number of features, processes them, then selects the 14 important ones.
    """
    original_cols = df.columns.tolist()
    
    # Remove target column if it exists
    if models['target_column'] in df.columns:
        df = df.drop(columns=[models['target_column']])
        print(f"  Removed target column: {models['target_column']}")
    
    print(f"  Input features: {len(df.columns)}")
    
    # Handle categorical features FIRST (before selecting features)
    if models['label_encoders']:
        print(f"  Encoding {len(models['label_encoders'])} categorical features...")
        for col, encoder in models['label_encoders'].items():
            if col in df.columns:
                df[col] = df[col].astype(str)
                # Handle unseen labels - use most common class
                df[col] = df[col].apply(lambda x: x if x in encoder.classes_ else encoder.classes_[0])
                df[col] = encoder.transform(df[col])
    
    # Fill missing values with 0
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"  Filling {missing_count} missing values with 0")
        df = df.fillna(0)
    
    # NOW select only the 14 important features
    selected_features = models['selected_features']
    print(f"  Selecting {len(selected_features)} important features from {len(df.columns)} total")
    
    # Check which selected features are missing and add them with 0
    missing_features = []
    for feature in selected_features:
        if feature not in df.columns:
            df[feature] = 0
            missing_features.append(feature)
    
    if missing_features:
        print(f"  ⚠️  Added {len(missing_features)} missing features with zeros: {missing_features[:5]}...")
    
    # Keep ONLY the selected 14 features (important!)
    df = df[selected_features]
    print(f"  Final feature count: {len(df.columns)} (using only selected features)")
    
    # Scale the 14 selected features
    df_scaled = pd.DataFrame(models['scaler'].transform(df), columns=df.columns)
    
    return df_scaled

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        # Validate inputs
        if not username or not email or not password:
            flash('All fields are required!', 'error')
            return redirect(url_for('signup'))
        
        # Hash password
        hashed_password = generate_password_hash(password)
        
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                     (username, email, hashed_password))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'error')
            return redirect(url_for('signup'))
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password!', 'error')
            return redirect(url_for('login'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    return render_template('dashboard.html', username=session['username'])

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded!', 'error')
            return redirect(url_for('upload'))
        
        file = request.files['file']
        model_choice = request.form.get('model', 'rf')
        
        if file.filename == '':
            flash('No file selected!', 'error')
            return redirect(url_for('upload'))
        
        if file and file.filename.endswith('.csv'):
            # Load models
            models = load_models()
            if models is None:
                flash('Models not trained yet! Please train models first.', 'error')
                return redirect(url_for('upload'))
            
            try:
                # Read CSV
                df = pd.read_csv(file)
                original_df = df.copy()
                
                # Preprocess
                df_processed = preprocess_data(df, models)
                
                # Make predictions
                if model_choice == 'rf':
                    predictions = models['rf'].predict(df_processed)
                    probabilities = models['rf'].predict_proba(df_processed)
                else:
                    predictions = models['dt'].predict(df_processed)
                    probabilities = models['dt'].predict_proba(df_processed)
                
                # Decode predictions if target encoder exists
                if models['target_encoder']:
                    predictions = models['target_encoder'].inverse_transform(predictions)
                
                # Create results dataframe
                results_df = original_df.copy()
                results_df['Prediction'] = predictions
                conf_pct = confidences_percent_from_proba(probabilities)
                results_df['Confidence'] = conf_pct
                
                # Save results
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                results_filename = f"results_{timestamp}.csv"
                results_path = os.path.join(app.config['UPLOAD_FOLDER'], results_filename)
                results_df.to_csv(results_path, index=False)
                
                # Calculate statistics
                pred_counts = pd.Series(predictions).value_counts().to_dict()
                stats = {
                    'total_samples': len(predictions),
                    'predictions': pred_counts,
                    'avg_confidence': float(np.mean(conf_pct)),
                    'model_used': 'Random Forest' if model_choice == 'rf' else 'Decision Tree',
                    'results_file': results_filename
                }
                
                return render_template('upload.html', 
                                     results=results_df.head(50).to_dict('records'),
                                     stats=stats,
                                     show_results=True)
            
            except Exception as e:
                flash(f'Error processing file: {str(e)}', 'error')
                return redirect(url_for('upload'))
        else:
            flash('Please upload a CSV file!', 'error')
            return redirect(url_for('upload'))
    
    return render_template('upload.html', show_results=False)

@app.route('/simulation')
def simulation():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    return render_template('simulation.html')

# Global variable to cache simulation data
simulation_data_cache = {}

@app.route('/api/simulation/start', methods=['POST'])
def start_simulation():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    try:
        model_choice = request.json.get('model', 'rf')
        
        # Load models
        models = load_models()
        if models is None:
            return jsonify({'error': 'Models not trained'}), 500
        
        # Try to load test_sample.csv first, fall back to Combined.csv with limit
        try:
            if os.path.exists('test_sample.csv'):
                print("Loading test_sample.csv for simulation...")
                df = pd.read_csv('test_sample.csv')
                data_source = 'test_sample.csv'
            else:
                print("test_sample.csv not found, loading first 1000 rows from Combined.csv...")
                df = pd.read_csv('Combined.csv', nrows=1000)
                data_source = 'Combined.csv (first 1000 rows)'
        except Exception as e:
            return jsonify({'error': f'Error loading data: {str(e)}'}), 500
        
        # Cache the data globally with user_id
        user_id = session['user_id']
        simulation_data_cache[user_id] = {
            'data': df,
            'source': data_source,
            'total': len(df)
        }
        
        return jsonify({
            'success': True,
            'total_samples': len(df),
            'data_source': data_source,
            'message': 'Simulation ready'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/simulation/predict/<int:index>', methods=['GET'])
def simulate_predict(index):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    try:
        model_choice = request.args.get('model', 'rf')
        user_id = session['user_id']
        
        # Check if data is cached
        if user_id not in simulation_data_cache:
            return jsonify({'error': 'Simulation not started. Please start simulation first.'}), 400
        
        # Get cached data
        df = simulation_data_cache[user_id]['data']
        
        # Load models
        models = load_models()
        if models is None:
            return jsonify({'error': 'Models not trained'}), 500
        
        if index >= len(df):
            return jsonify({'error': 'Index out of range', 'completed': True}), 400
        
        # Get single row
        row = df.iloc[[index]]
        original_row = row.copy()
        
        # Check if there's actual label
        actual_label = None
        if models['target_column'] in original_row.columns:
            actual_label = original_row[models['target_column']].values[0]
        
        # Preprocess
        row_processed = preprocess_data(row, models)
        
        # Make prediction
        if model_choice == 'rf':
            prediction = models['rf'].predict(row_processed)[0]
            probability = models['rf'].predict_proba(row_processed)[0]
        else:
            prediction = models['dt'].predict(row_processed)[0]
            probability = models['dt'].predict_proba(row_processed)[0]
        
        # Decode prediction
        if models['target_encoder']:
            prediction = models['target_encoder'].inverse_transform([prediction])[0]
        
        confidence = max_confidence_percent(probability)
        
        return jsonify({
            'index': index,
            'prediction': str(prediction),
            'actual': str(actual_label) if actual_label is not None else 'Unknown',
            'confidence': confidence,
            'correct': str(prediction) == str(actual_label) if actual_label is not None else None,
            'total': len(df)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    init_db()
    print("\n" + "="*60)
    print("Network Intrusion Detection System - Web Application")
    print("="*60)
    print("\nStarting Flask server...")
    print("Access the application at: http://127.0.0.1:5000")
    print("\nPress CTRL+C to quit\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
