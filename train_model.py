"""
Network Intrusion Detection System - Model Training with Feature Selection
Reduces features from 52 to 14 most important features using feature importance
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

# Constants
N_FEATURES_TO_SELECT = 14  # Target: 14 most important features

def print_header(text):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def select_top_features(X, y, n_features=14):
    """
    Select top N features using multiple methods and combine results
    Uses: Random Forest importance, Mutual Information, and F-statistic
    """
    print(f"\n  Using ensemble feature selection to identify top {n_features} features...")
    
    # Method 1: Random Forest Feature Importance
    print("  ⏳ Method 1: Random Forest Feature Importance...")
    rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_temp.fit(X, y)
    feature_importance_rf = pd.DataFrame({
        'feature': X.columns,
        'importance_rf': rf_temp.feature_importances_
    }).sort_values('importance_rf', ascending=False)
    
    # Method 2: Mutual Information
    print("  ⏳ Method 2: Mutual Information Score...")
    mi_scores = mutual_info_classif(X, y, random_state=42)
    feature_importance_mi = pd.DataFrame({
        'feature': X.columns,
        'importance_mi': mi_scores
    }).sort_values('importance_mi', ascending=False)
    
    # Method 3: F-statistic (ANOVA)
    print("  ⏳ Method 3: F-statistic (ANOVA)...")
    f_scores, _ = f_classif(X, y)
    feature_importance_f = pd.DataFrame({
        'feature': X.columns,
        'importance_f': f_scores
    }).sort_values('importance_f', ascending=False)
    
    # Combine all methods (weighted voting)
    print("  ⏳ Combining results from all methods...")
    
    # Get top features from each method
    top_rf = set(feature_importance_rf.head(20)['feature'])
    top_mi = set(feature_importance_mi.head(20)['feature'])
    top_f = set(feature_importance_f.head(20)['feature'])
    
    # Features that appear in multiple methods get higher priority
    feature_scores = {}
    for feature in X.columns:
        score = 0
        if feature in top_rf:
            score += feature_importance_rf[feature_importance_rf['feature'] == feature]['importance_rf'].values[0] * 3
        if feature in top_mi:
            score += feature_importance_mi[feature_importance_mi['feature'] == feature]['importance_mi'].values[0] * 2
        if feature in top_f:
            score += feature_importance_f[feature_importance_f['feature'] == feature]['importance_f'].values[0] * 1
        feature_scores[feature] = score
    
    # Sort by combined score and select top N
    selected_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)[:n_features]
    selected_feature_names = [f[0] for f in selected_features]
    
    print(f"\n  ✓ Selected {len(selected_feature_names)} features\n")
    return selected_feature_names

def train_and_save_models():
    """
    Main training function with feature selection
    """
    print_header("NETWORK IDS - MODEL TRAINING WITH FEATURE SELECTION")
    
    # ========== DATA LOADING ==========
    print_header("Step 1: Loading Dataset")
    try:
        df = pd.read_csv('Combined.csv')
        print(f"✓ Dataset loaded successfully")
        print(f"  Shape: {df.shape}")
        print(f"  Total Features: {len(df.columns) - 1}")  # -1 for target
        print(f"  Rows: {len(df):,}")
    except FileNotFoundError:
        print("✗ Error: Combined.csv not found!")
        return
    except Exception as e:
        print(f"✗ Error loading dataset: {str(e)}")
        return
    
    # ========== PREPROCESSING ==========
    print_header("Step 2: Data Preprocessing")
    
    # Remove duplicates
    original_size = len(df)
    df_processed = df.drop_duplicates()
    duplicates_removed = original_size - len(df_processed)
    print(f"✓ Removed {duplicates_removed:,} duplicate rows")
    
    # Identify target column
    if 'Label' in df_processed.columns:
        target_col = 'Label'
    else:
        target_col = df_processed.columns[-1]
    
    print(f"✓ Target column: '{target_col}'")
    
    # Show target distribution
    print(f"\n  Target Distribution:")
    target_dist = df_processed[target_col].value_counts()
    for label, count in target_dist.items():
        percentage = (count / len(df_processed)) * 100
        print(f"    {label}: {count:,} ({percentage:.2f}%)")
    
    # Separate features and target
    X = df_processed.drop(columns=[target_col])
    y = df_processed[target_col]
    
    print(f"\n✓ Initial features: {X.shape[1]}")
    
    # ========== ENCODING ==========
    print_header("Step 3: Encoding Categorical Features")
    
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    label_encoders = {}
    
    if categorical_cols:
        print(f"✓ Encoding {len(categorical_cols)} categorical columns")
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
    else:
        print("✓ No categorical columns")
    
    # Encode target
    target_encoder = None
    if y.dtype == 'object':
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)
        print(f"✓ Target encoded: {list(target_encoder.classes_)}")
    
    # ========== MISSING VALUES ==========
    print_header("Step 4: Handling Missing Values")
    
    missing_count = X.isnull().sum().sum()
    if missing_count > 0:
        print(f"✓ Found {missing_count:,} missing values - filling with 0")
        X = X.fillna(0)
    else:
        print("✓ No missing values")
    
    # ========== FEATURE SELECTION ==========
    print_header(f"Step 5: Feature Selection ({X.shape[1]} → {N_FEATURES_TO_SELECT})")
    
    # Select top features
    selected_features = select_top_features(X, y, n_features=N_FEATURES_TO_SELECT)
    
    print("  Selected Features:")
    for idx, feature in enumerate(selected_features, 1):
        print(f"    {idx:2d}. {feature}")
    
    # Keep only selected features
    X_selected = X[selected_features]
    print(f"\n✓ Feature selection complete")
    print(f"  Original: {X.shape[1]} features")
    print(f"  Selected: {X_selected.shape[1]} features")
    print(f"  Reduction: {((1 - X_selected.shape[1]/X.shape[1]) * 100):.1f}%")
    
    # ========== SCALING ==========
    print_header("Step 6: Feature Scaling")
    
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_selected), columns=X_selected.columns)
    print(f"✓ Features scaled to [0, 1]")
    
    # ========== TRAIN/TEST SPLIT ==========
    print_header("Step 7: Splitting Dataset")
    
    # Check class distribution BEFORE split
    unique, counts = np.unique(y, return_counts=True)
    print(f"\n  Original Class Distribution:")
    for cls, count in zip(unique, counts):
        percentage = (count / len(y)) * 100
        class_name = target_encoder.inverse_transform([cls])[0] if target_encoder else cls
        print(f"    {class_name}: {count:,} ({percentage:.2f}%)")
    
    # Check if dataset is imbalanced
    imbalance_ratio = max(counts) / min(counts)
    print(f"\n  Imbalance Ratio: {imbalance_ratio:.1f}:1")
    
    if imbalance_ratio > 10:
        print(f"  ⚠️  SEVERE IMBALANCE DETECTED!")
        print(f"  ✓ Will balance the dataset using SMOTE + Undersampling")
    
    # Split BEFORE balancing (to avoid data leakage)
    X_train_raw, X_test, y_train_raw, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n✓ Initial split: 80% train, 20% test")
    print(f"  Training: {X_train_raw.shape}")
    print(f"  Testing:  {X_test.shape}")
    
    # ========== BALANCE TRAINING DATA ==========
    print_header("Step 7.5: Balancing Training Data with SMOTE")
    
    # Show imbalance in training set
    train_unique, train_counts = np.unique(y_train_raw, return_counts=True)
    print(f"\n  Training Set (Before Balancing):")
    for cls, count in zip(train_unique, train_counts):
        class_name = target_encoder.inverse_transform([cls])[0] if target_encoder else cls
        print(f"    {class_name}: {count:,}")
    
    # Apply SMOTE to oversample minority class
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.pipeline import Pipeline as ImbPipeline
        
        # Strategy: Use RANDOM ratios to prevent overfitting to specific distributions
        print("\n  Applying SMOTE + Undersampling with RANDOM ratios...")
        
        # Calculate target samples with randomization
        majority_count = max(train_counts)
        minority_count = min(train_counts)
        
        # SMOTE: Randomly oversample minority to 40-60% of majority
        smote_ratio = np.random.uniform(0.4, 0.6)  # Random ratio between 40-60%
        smote_target = int(majority_count * smote_ratio)
        
        # Undersample: Create final ratio between 1.5:1 and 3:1
        final_ratio = np.random.uniform(1.5, 3.0)  # Random final ratio
        undersample_target = int(smote_target * final_ratio)
        
        print(f"  Random SMOTE ratio: {smote_ratio:.2%} of majority")
        print(f"  Random final ratio: {final_ratio:.2f}:1")
        print(f"  Target samples - Minority: {smote_target:,}, Majority: {undersample_target:,}")
        
        # Create SMOTE and undersampler
        minority_class = train_unique[train_counts.argmin()]
        majority_class = train_unique[train_counts.argmax()]
        
        smote = SMOTE(
            sampling_strategy={minority_class: smote_target}, 
            random_state=None,  # No fixed seed - truly random
            k_neighbors=5
        )
        undersample = RandomUnderSampler(
            sampling_strategy={majority_class: undersample_target}, 
            random_state=None  # No fixed seed - truly random
        )
        
        # Apply balancing
        X_train, y_train = smote.fit_resample(X_train_raw, y_train_raw)
        X_train, y_train = undersample.fit_resample(X_train, y_train)
        
        # Convert back to DataFrame
        X_train = pd.DataFrame(X_train, columns=X_train_raw.columns)
        
        print(f"\n  Training Set (After Balancing):")
        balanced_unique, balanced_counts = np.unique(y_train, return_counts=True)
        for cls, count in zip(balanced_unique, balanced_counts):
            class_name = target_encoder.inverse_transform([cls])[0] if target_encoder else cls
            percentage = (count / len(y_train)) * 100
            print(f"    {class_name}: {count:,} ({percentage:.1f}%)")
        
        actual_ratio = max(balanced_counts) / min(balanced_counts)
        print(f"\n  ✓ Actual Imbalance Ratio: {actual_ratio:.2f}:1")
        print(f"  ✓ Training samples: {len(X_train):,}")
        print(f"  ✓ Distribution is RANDOM (varies each run)")
        
    except ImportError:
        print("\n  ⚠️  imbalanced-learn not installed!")
        print("  Install with: pip install imbalanced-learn")
        print("  Continuing with class_weight='balanced' only...")
        X_train = X_train_raw
        y_train = y_train_raw
    
    # ========== RANDOM FOREST ==========
    print_header("Step 8: Training Random Forest")
    
    print("⏳ Training with class balancing...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',  # ← CRITICAL: Handles class imbalance!
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    y_pred_rf = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, y_pred_rf)
    rf_precision = precision_score(y_test, y_pred_rf, average='weighted', zero_division=0)
    rf_recall = recall_score(y_test, y_pred_rf, average='weighted', zero_division=0)
    rf_f1 = f1_score(y_test, y_pred_rf, average='weighted', zero_division=0)
    
    print(f"✓ Training complete")
    print(f"  Accuracy:  {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
    print(f"  Precision: {rf_precision:.4f}")
    print(f"  Recall:    {rf_recall:.4f}")
    print(f"  F1-Score:  {rf_f1:.4f}")
    
    # Cross-validation
    print("  ⏳ 5-Fold Cross-Validation...")
    cv_scores_rf = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"  CV Mean: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std() * 2:.4f})")
    
    # ========== DECISION TREE ==========
    print_header("Step 9: Training Decision Tree")
    
    print("⏳ Training with class balancing...")
    dt_model = DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',  # ← CRITICAL: Handles class imbalance!
        random_state=42
    )
    dt_model.fit(X_train, y_train)
    
    y_pred_dt = dt_model.predict(X_test)
    dt_accuracy = accuracy_score(y_test, y_pred_dt)
    dt_precision = precision_score(y_test, y_pred_dt, average='weighted', zero_division=0)
    dt_recall = recall_score(y_test, y_pred_dt, average='weighted', zero_division=0)
    dt_f1 = f1_score(y_test, y_pred_dt, average='weighted', zero_division=0)
    
    print(f"✓ Training complete")
    print(f"  Accuracy:  {dt_accuracy:.4f} ({dt_accuracy*100:.2f}%)")
    print(f"  Precision: {dt_precision:.4f}")
    print(f"  Recall:    {dt_recall:.4f}")
    print(f"  F1-Score:  {dt_f1:.4f}")
    
    # Cross-validation
    print("  ⏳ 5-Fold Cross-Validation...")
    cv_scores_dt = cross_val_score(dt_model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"  CV Mean: {cv_scores_dt.mean():.4f} (+/- {cv_scores_dt.std() * 2:.4f})")
    
    # ========== SAVING ==========
    print_header("Step 10: Saving Models")
    
    os.makedirs('models', exist_ok=True)
    
    with open('models/random_forest_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    print("✓ Random Forest saved")
    
    with open('models/decision_tree_model.pkl', 'wb') as f:
        pickle.dump(dt_model, f)
    print("✓ Decision Tree saved")
    
    with open('models/min_max_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("✓ Scaler saved")
    
    with open('models/feature_label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)
    print("✓ Label Encoders saved")
    
    if target_encoder:
        with open('models/target_label_encoder.pkl', 'wb') as f:
            pickle.dump(target_encoder, f)
        print("✓ Target Encoder saved")
    
    # Save selected features (IMPORTANT!)
    with open('models/selected_features.pkl', 'wb') as f:
        pickle.dump(selected_features, f)
    print("✓ Selected Features saved")
    
    # ========== SUMMARY ==========
    print_header("TRAINING COMPLETE")
    
    print(f"\n📊 Performance Summary:")
    print(f"\n  {'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score'}")
    print(f"  {'-'*68}")
    print(f"  {'Random Forest':<20} {rf_accuracy:.4f}       {rf_precision:.4f}       {rf_recall:.4f}       {rf_f1:.4f}")
    print(f"  {'Decision Tree':<20} {dt_accuracy:.4f}       {dt_precision:.4f}       {dt_recall:.4f}       {dt_f1:.4f}")
    
    best_model = "Random Forest" if rf_accuracy > dt_accuracy else "Decision Tree"
    print(f"\n🏆 Best Model: {best_model}")
    
    print(f"\n✨ Feature Selection Results:")
    print(f"  • Original features: {X.shape[1]}")
    print(f"  • Selected features: {len(selected_features)}")
    print(f"  • Reduction: {((1 - len(selected_features)/X.shape[1]) * 100):.1f}%")
    print(f"  • This helps prevent overfitting!")
    
    print("\n📁 Saved Files:")
    print("  ✓ models/random_forest_model.pkl")
    print("  ✓ models/decision_tree_model.pkl")
    print("  ✓ models/min_max_scaler.pkl")
    print("  ✓ models/feature_label_encoders.pkl")
    print("  ✓ models/selected_features.pkl  ← NEW!")
    if target_encoder:
        print("  ✓ models/target_label_encoder.pkl")
    
    print("\n🚀 Ready! Run: python app.py")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    try:
        train_and_save_models()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted")
    except Exception as e:
        print(f"\n\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
