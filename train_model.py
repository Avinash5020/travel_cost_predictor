"""
Quick Model Training Script
Trains the ML model and saves it for the Streamlit app
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

print("="*60)
print("TRAVEL COST PREDICTION - MODEL TRAINING")
print("="*60)

# Load dataset
print("\n1. Loading dataset...")
data_path = Path(__file__).parent / 'data' / 'travel_cost_dataset.csv'
df = pd.read_csv(data_path)
print(f"✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")

# Preprocess data
print("\n2. Preprocessing data...")
df_processed = df.copy()

# Encode categorical variables
le_vehicle = LabelEncoder()
le_traffic = LabelEncoder()

df_processed['vehicle_type_encoded'] = le_vehicle.fit_transform(df_processed['vehicle_type'])
df_processed['traffic_encoded'] = le_traffic.fit_transform(df_processed['traffic'])

# Drop original categorical columns
df_processed = df_processed.drop(['vehicle_type', 'traffic'], axis=1)

# Split features and target
X = df_processed.drop('travel_cost', axis=1)
y = df_processed['travel_cost']

print(f"✓ Features: {X.columns.tolist()}")
print(f"✓ Target: travel_cost")

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✓ Train set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Feature scaling completed")

# Train models
print("\n3. Training ML models...")

models = {}
results = {}

# Random Forest
print("   Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15, n_jobs=-1)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)
results['Random Forest'] = {
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
    'MAE': mean_absolute_error(y_test, y_pred_rf),
    'R2': r2_score(y_test, y_pred_rf)
}
models['Random Forest'] = rf
print(f"   ✓ Random Forest - R²: {results['Random Forest']['R2']:.4f}")

# Gradient Boosting
print("   Training Gradient Boosting...")
gb = GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=7)
gb.fit(X_train_scaled, y_train)
y_pred_gb = gb.predict(X_test_scaled)
results['Gradient Boosting'] = {
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_gb)),
    'MAE': mean_absolute_error(y_test, y_pred_gb),
    'R2': r2_score(y_test, y_pred_gb)
}
models['Gradient Boosting'] = gb
print(f"   ✓ Gradient Boosting - R²: {results['Gradient Boosting']['R2']:.4f}")

# Select best model
print("\n4. Comparing models...")
best_model_name = max(results, key=lambda x: results[x]['R2'])
best_model = models[best_model_name]

print(f"\n{'Model':<20} {'RMSE':<12} {'MAE':<12} {'R²':<10}")
print("-"*60)
for name, metrics in results.items():
    marker = "★" if name == best_model_name else " "
    print(f"{marker} {name:<18} {metrics['RMSE']:<12.2f} {metrics['MAE']:<12.2f} {metrics['R2']:<10.4f}")

# Save model and preprocessors
print(f"\n5. Saving best model ({best_model_name})...")
model_dir = Path(__file__).parent / 'saved_models'
model_dir.mkdir(exist_ok=True)

joblib.dump(best_model, model_dir / 'best_model.pkl')
joblib.dump(scaler, model_dir / 'scaler.pkl')
joblib.dump(le_vehicle, model_dir / 'vehicle_encoder.pkl')
joblib.dump(le_traffic, model_dir / 'traffic_encoder.pkl')
joblib.dump(X.columns.tolist(), model_dir / 'feature_names.pkl')

print("✓ Model saved: saved_models/best_model.pkl")
print("✓ Scaler saved: saved_models/scaler.pkl")
print("✓ Encoders saved: saved_models/vehicle_encoder.pkl, traffic_encoder.pkl")
print("✓ Feature names saved: saved_models/feature_names.pkl")

# Test the saved model
print("\n6. Testing saved model...")
loaded_model = joblib.load(model_dir / 'best_model.pkl')
test_prediction = loaded_model.predict(X_test_scaled[:1])
print(f"✓ Model loads correctly")
print(f"✓ Sample prediction: ₹{test_prediction[0]:.2f}")

print("\n" + "="*60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nNext steps:")
print("1. Run: python -m streamlit run app/streamlit_app.py")
print("2. Open: http://localhost:8501")
print("3. Make predictions in the web interface!")
print("\n" + "="*60)
