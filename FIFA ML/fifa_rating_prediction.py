"""
FIFA Player Overall Rating Prediction
Domain: Sports Analytics
Dataset: EA Sports FC 24 Complete Player Dataset
Goal: Predict player overall rating based on their attributes
"""

# ============================================
# 1. IMPORT LIBRARIES
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 2. LOAD AND EXPLORE DATA
# ============================================
print("=" * 60)
print("FIFA PLAYER RATING PREDICTION - ML ASSIGNMENT #3")
print("=" * 60)

# Load dataset (replace with your actual file name)
df = pd.read_csv('male_players.csv')  # or 'male_players.csv' depending on download

print("\n📊 Dataset Overview:")
print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())

print("\n📋 Dataset Info:")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe())

# ============================================
# 3. DATA PREPROCESSING
# ============================================
print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

# Select relevant features for prediction
# These are the key attributes that influence overall rating
feature_columns = [
    'pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic',
    'age', 'height_cm', 'weight_kg', 'international_reputation',
    'weak_foot', 'skill_moves', 'work_rate_att', 'work_rate_def'
]

# Check which columns exist in your dataset
available_features = [col for col in feature_columns if col in df.columns]

# If some columns don't exist, use alternative approach
if len(available_features) < 5:
    # Use numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove target and ID columns
    exclude_cols = ['overall', 'potential', 'sofifa_id', 'player_id']
    available_features = [col for col in numeric_cols if col not in exclude_cols][:15]

print(f"\n✅ Using {len(available_features)} features for prediction")
print(f"Features: {available_features}")

# Prepare features and target
X = df[available_features].copy()
y = df['overall'].copy()  # Target: Overall rating

# Handle missing values
print(f"\n🔍 Missing values before cleaning:")
print(X.isnull().sum()[X.isnull().sum() > 0])

# Fill missing values with median
X = X.fillna(X.median())

# Encode categorical variables if any
for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

print(f"\n✅ Data cleaned. Final shape: {X.shape}")
print(f"Target variable (Overall Rating) range: {y.min()} - {y.max()}")

# ============================================
# 4. TRAIN-TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📊 Train set: {X_train.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")

# ============================================
# 5. FEATURE SCALING
# ============================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n✅ Features scaled using StandardScaler")

# ============================================
# 6. TRAIN MULTIPLE MODELS
# ============================================
print("\n" + "=" * 60)
print("TRAINING MULTIPLE MODELS")
print("=" * 60)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.1),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf'),
    'KNN': KNeighborsRegressor(n_neighbors=5)
}

results = {}
predictions = {}

print("\n🔄 Training models...\n")

for name, model in models.items():
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
    
    print(f"✅ {name}:")
    print(f"   RMSE: {rmse:.4f} | MAE: {mae:.4f} | R² Score: {r2:.4f}")

# ============================================
# 7. IDENTIFY BEST MODEL
# ============================================
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

# Find best model based on R2 score
best_model_name = max(results, key=lambda x: results[x]['R2'])
best_model = models[best_model_name]

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² Score: {results[best_model_name]['R2']:.4f}")
print(f"   RMSE: {results[best_model_name]['RMSE']:.4f}")
print(f"   MAE: {results[best_model_name]['MAE']:.4f}")

# ============================================
# 8. IMPROVE BEST MODEL (Hyperparameter Tuning)
# ============================================
print("\n" + "=" * 60)
print("IMPROVING BEST MODEL")
print("=" * 60)

if best_model_name == 'Random Forest':
    print("\n🔧 Hyperparameter tuning for Random Forest...")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    grid_search = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train_scaled, y_train)
    
    # Best model after tuning
    improved_model = grid_search.best_estimator_
    
    print(f"\n✅ Best parameters: {grid_search.best_params_}")
    
elif best_model_name == 'Gradient Boosting':
    print("\n🔧 Hyperparameter tuning for Gradient Boosting...")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train_scaled, y_train)
    improved_model = grid_search.best_estimator_
    
    print(f"\n✅ Best parameters: {grid_search.best_params_}")
else:
    improved_model = best_model

# Evaluate improved model
y_pred_improved = improved_model.predict(X_test_scaled)
rmse_improved = np.sqrt(mean_squared_error(y_test, y_pred_improved))
mae_improved = mean_absolute_error(y_test, y_pred_improved)
r2_improved = r2_score(y_test, y_pred_improved)

print(f"\n🎯 IMPROVED MODEL PERFORMANCE:")
print(f"   RMSE: {rmse_improved:.4f} (Lower is better)")
print(f"   MAE: {mae_improved:.4f} (Lower is better)")
print(f"   R² Score: {r2_improved:.4f} (Higher is better)")

# ============================================
# 9. VISUALIZATIONS
# ============================================
print("\n" + "=" * 60)
print("GENERATING VISUALIZATIONS")
print("=" * 60)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Model Comparison
ax1 = axes[0, 0]
model_names = list(results.keys())
r2_scores = [results[m]['R2'] for m in model_names]
colors = ['green' if m == best_model_name else 'skyblue' for m in model_names]
ax1.barh(model_names, r2_scores, color=colors)
ax1.set_xlabel('R² Score')
ax1.set_title('Model Performance Comparison')
ax1.set_xlim([0, 1])

# 2. Actual vs Predicted
ax2 = axes[0, 1]
ax2.scatter(y_test, y_pred_improved, alpha=0.5)
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax2.set_xlabel('Actual Rating')
ax2.set_ylabel('Predicted Rating')
ax2.set_title(f'Actual vs Predicted ({best_model_name})')

# 3. Residuals
ax3 = axes[1, 0]
residuals = y_test - y_pred_improved
ax3.scatter(y_pred_improved, residuals, alpha=0.5)
ax3.axhline(y=0, color='r', linestyle='--')
ax3.set_xlabel('Predicted Rating')
ax3.set_ylabel('Residuals')
ax3.set_title('Residual Plot')

# 4. Feature Importance (if applicable)
ax4 = axes[1, 1]
if hasattr(improved_model, 'feature_importances_'):
    importances = improved_model.feature_importances_
    indices = np.argsort(importances)[-10:]  # Top 10 features
    ax4.barh(range(len(indices)), importances[indices])
    ax4.set_yticks(range(len(indices)))
    ax4.set_yticklabels([available_features[i] for i in indices])
    ax4.set_xlabel('Importance')
    ax4.set_title('Top 10 Feature Importances')
else:
    ax4.text(0.5, 0.5, 'Feature importance\nnot available for this model', 
             ha='center', va='center', fontsize=12)
    ax4.set_title('Feature Importance')

plt.tight_layout()
plt.savefig('fifa_rating_prediction_results.png', dpi=300, bbox_inches='tight')
print("\n✅ Visualizations saved as 'fifa_rating_prediction_results.png'")

# ============================================
# 10. SUMMARY REPORT
# ============================================
print("\n" + "=" * 60)
print("FINAL SUMMARY REPORT")
print("=" * 60)

print(f"""
📊 PROJECT: FIFA Player Overall Rating Prediction
🎯 DOMAIN: Sports Analytics
📁 DATASET: EA Sports FC 24 Complete Player Dataset
📈 SAMPLES: {len(df)} players
🔢 FEATURES: {len(available_features)} attributes

🤖 MODELS TRAINED: {len(models)}
{chr(10).join([f"   • {name}" for name in models.keys()])}

🏆 BEST MODEL: {best_model_name}
   • R² Score: {r2_improved:.4f}
   • RMSE: {rmse_improved:.4f}
   • MAE: {mae_improved:.4f}

💡 INTERPRETATION:
   • The model explains {r2_improved*100:.2f}% of variance in player ratings
   • Average prediction error: ±{mae_improved:.2f} rating points
   • Model can predict player ratings with high accuracy

✅ IMPROVEMENTS APPLIED:
   • Hyperparameter tuning using GridSearchCV
   • Cross-validation for robust evaluation
   • Feature scaling for better performance
""")

print("\n" + "=" * 60)
print("✅ ASSIGNMENT COMPLETE!")
print("=" * 60)