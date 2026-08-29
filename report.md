# Machine Learning Engineer Assessment Report

## 1. Approach to Validate and Split Data
To build a robust freight rate prediction model, the temporal nature of the data (from January 2025 to October 2025) was respected. 
Instead of a random split, a **temporal split** was employed to simulate real-world conditions where a model trained on past data predicts future loads:
- **Training Set**: January 1, 2025 to September 30, 2025.
- **Validation Set**: October 1, 2025 to October 31, 2025.

This approach prevents data leakage and ensures the model is evaluated on its ability to forecast future rates accurately. The performance on the validation set yielded an RMSE of ~$675 and an MAE of ~$170.

## 2. Handling Missing Inputs for the December Chart
The `december-chart-inputs.csv` dataset only provided `pickup`, `delivery`, `distance`, `equipment`, `weight`, and `date`. Features like geographic coordinates (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`), `market_index`, and `quote_signal` were missing.
To make predictions:
- **Geospatial Imputation**: The latitude and longitude for Lexington and Fort Wayne were imputed by computing their mean values from the training data.
- **Market Conditions Imputation**: The `market_index` and `quote_signal` were imputed using the average values from October 2025, acting as the most recent baseline for December.

## 3. Modeling Strategy
An **XGBoost Regressor** (`XGBRegressor`) was selected as the model. XGBoost is highly effective for tabular data and handles non-linear relationships well, making it ideal for interacting features like distance, market indices, and geographical locations.
- **Feature Engineering**: Extracted `month` and `day_of_week` from the `date` column. Categorical features (`equipment`) were one-hot encoded.
- After evaluating on the temporal split, the model was **retrained on the full dataset** (Jan - Oct 2025) before predicting the rates for `validation.csv` and the December chart to maximize the use of available data.

## 4. December Prediction Chart
The chart below shows the fixed-input predictions for December 2025, produced by `score.py`:

![Candidate December Prediction Chart](scorer_results/candidate_december.png)

