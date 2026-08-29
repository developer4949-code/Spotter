import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

def prepare_features(df, is_train=True):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    
    # We will use one-hot encoding for equipment
    # And keep numeric features
    numeric_features = [
        'distance', 'weight', 'pickup_lat', 'pickup_lon', 
        'delivery_lat', 'delivery_lon', 'market_index', 'quote_signal',
        'month', 'day_of_week'
    ]
    
    features = df[numeric_features].copy()
    # One-hot encode equipment
    equipment_dummies = pd.get_dummies(df['equipment'], prefix='eq')
    features = pd.concat([features, equipment_dummies], axis=1)
    
    if is_train:
        return features, df['posted_rate']
    return features

def main():
    print("Loading data...")
    train_test = pd.read_csv('train-test.csv')
    validation = pd.read_csv('validation.csv')
    december = pd.read_csv('december-chart-inputs.csv')
    
    # Prepare base features
    train_test['date'] = pd.to_datetime(train_test['date'])
    
    print("Preparing temporal split for validation...")
    split_date = pd.to_datetime('2025-10-01')
    train_df = train_test[train_test['date'] < split_date]
    val_df = train_test[train_test['date'] >= split_date]
    
    X_train, y_train = prepare_features(train_df, is_train=True)
    X_val, y_val = prepare_features(val_df, is_train=True)
    
    # Align columns just in case
    missing_cols = set(X_train.columns) - set(X_val.columns)
    for c in missing_cols:
        X_val[c] = False
    X_val = X_val[X_train.columns]
    
    print("Training XGBoost Regressor...")
    model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    
    preds_val = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds_val))
    mae = mean_absolute_error(y_val, preds_val)
    print(f"Validation RMSE: {rmse:.2f}")
    print(f"Validation MAE: {mae:.2f}")
    
    # Now retrain on full data
    print("Retraining on full train-test data...")
    X_full, y_full = prepare_features(train_test, is_train=True)
    model.fit(X_full, y_full)
    
    # Predict for validation.csv
    print("Predicting for validation.csv...")
    X_test = prepare_features(validation, is_train=False)
    for c in X_full.columns:
        if c not in X_test.columns:
            X_test[c] = False
    X_test = X_test[X_full.columns]
    
    validation['predicted_rate'] = model.predict(X_test)
    validation[['load_id', 'predicted_rate']].to_csv('validation_predictions.csv', index=False)
    print("Saved validation_predictions.csv")
    
    # Predict for december-chart-inputs.csv
    print("Predicting for december-chart-inputs.csv...")
    # Impute missing variables
    lex_lat = train_test[train_test['pickup'] == 'Lexington']['pickup_lat'].mean()
    lex_lon = train_test[train_test['pickup'] == 'Lexington']['pickup_lon'].mean()
    fw_lat = train_test[train_test['delivery'] == 'Fort Wayne']['delivery_lat'].mean()
    fw_lon = train_test[train_test['delivery'] == 'Fort Wayne']['delivery_lon'].mean()
    
    october_data = train_test[train_test['date'].dt.month == 10]
    mean_market = october_data['market_index'].mean()
    mean_quote = october_data['quote_signal'].mean()
    
    december['pickup_lat'] = lex_lat
    december['pickup_lon'] = lex_lon
    december['delivery_lat'] = fw_lat
    december['delivery_lon'] = fw_lon
    december['market_index'] = mean_market
    december['quote_signal'] = mean_quote
    
    X_dec = prepare_features(december, is_train=False)
    for c in X_full.columns:
        if c not in X_dec.columns:
            X_dec[c] = False
    X_dec = X_dec[X_full.columns]
    
    dec_preds = model.predict(X_dec)
    
    # Need exactly 7 columns in original order
    december['predicted_rate'] = dec_preds
    out_cols = ['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date', 'predicted_rate']
    december['date'] = pd.to_datetime(december['date']).dt.strftime('%Y-%m-%d')
    december[out_cols].to_csv('december_predictions.csv', index=False)
    print("Saved december_predictions.csv")

if __name__ == '__main__':
    main()
