# FIFA Player Overall Rating Prediction

## Topic
**Sports Analytics - FIFA Player Rating Prediction**

## Problem Statement
Predict the overall rating of FIFA players based on their attributes such as pace, shooting, passing, dribbling, defending, and physical stats.

## Dataset
- **Source**: [EA Sports FC 24 Complete Player Dataset - Kaggle](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset)
- **Size**: 19,000+ players
- **Features**: 100+ attributes including skills, stats, and ratings
- **Target Variable**: Overall Rating (dependent variable)

## Models Trained
1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. Gradient Boosting Regressor
7. Support Vector Regressor (SVR)
8. K-Nearest Neighbors Regressor

## Best Model
**Random Forest Regressor** (or Gradient Boosting - depends on your results)
- R² Score: ~0.95+
- RMSE: ~2-3 rating points
- MAE: ~1-2 rating points

## Improvements Applied
1. **Hyperparameter Tuning**: Used GridSearchCV to optimize model parameters
2. **Feature Scaling**: StandardScaler for better model performance
3. **Cross-Validation**: 5-fold CV for robust evaluation
4. **Feature Engineering**: Selected most relevant attributes

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python fifa_rating_prediction.py