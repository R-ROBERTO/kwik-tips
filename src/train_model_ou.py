import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def drop_leakage_columns(df):
    logger.info("Dropping leakage and non-feature columns...")
    DROP = [
        # Post-match stats — hard leakage
        'full_time_home_goals', 'full_time_away_goals', 'full_time_result',
        'hthg', 'half_time_away_goals', 'half_time_result',
        'hs', 'as', 'hst', 'ast', 'hf', 'af', 'hc', 'ac', 'hy', 'ay', 'hr', 'ar',
        # Identifiers
        'div', 'date', 'hometeam', 'awayteam', 'referee', 'match_pair', 'time', 'season',
        # Helper columns
        'ft_goals',
    ]
    df.drop(columns=[c for c in DROP if c in df.columns], inplace=True)
    logger.info(f"Dropped leakage columns, remaining: {len(df.columns)}")
    return df


def load_and_prepare_data():
    logger.info("Loading engineered features data...")
    df = pd.read_csv('/home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv')
    logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")

    # Build Over/Under 2.5 target — 1 = over 2.5 goals, 0 = under 2.5 goals
    logger.info("Building Over/Under 2.5 target...")
    df['ft_goals'] = df['full_time_home_goals'] + df['full_time_away_goals']
    df['correct_target'] = (df['ft_goals'] > 2.5).astype(int)

    target_counts = df['correct_target'].value_counts().sort_index()
    logger.info(f"Target distribution:")
    logger.info(f"  0 (Under 2.5 goals): {target_counts[0]} rows ({target_counts[0]/len(df)*100:.1f}%)")
    logger.info(f"  1 (Over 2.5 goals):  {target_counts[1]} rows ({target_counts[1]/len(df)*100:.1f}%)")

    if 'Target' in df.columns:
        df.drop(columns=['Target'], inplace=True)

    # Capture temporal split masks BEFORE dropping season
    logger.info("Creating temporal split masks...")
    train_mask = df['season'] <= '2022/2023'
    val_mask   = df['season'] == '2023/2024'
    test_mask  = df['season'] >= '2024/2025'

    logger.info(f"Train mask: {train_mask.sum()} rows")
    logger.info(f"Val mask:   {val_mask.sum()} rows")
    logger.info(f"Test mask:  {test_mask.sum()} rows")

    df_clean = drop_leakage_columns(df)

    if 'season' in df_clean.columns:
        df_clean.drop(columns=['season'], inplace=True)

    return df_clean, train_mask, val_mask, test_mask


def encode_features(df):
    logger.info("Encoding categorical features...")
    if 'league' in df.columns:
        df['league_encoded'] = LabelEncoder().fit_transform(df['league'])
        df.drop(columns=['league'], inplace=True)
        logger.info("Encoded league column: 5 unique values")
    return df


def train_lgbm_ou():
    logger.info("Training LightGBM — Over/Under 2.5 Goals...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    # Rename special characters for safety
    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    sample_weights = compute_sample_weight('balanced', y_train)

    model = LGBMClassifier(
        objective='binary',
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(50), log_evaluation(50)],
    )

    y_val_pred  = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]

    logger.info("Over/Under LightGBM Validation Results:")
    logger.info(f"Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
    logger.info(f"Macro F1: {f1_score(y_val, y_val_pred, average='macro'):.4f}")
    logger.info(f"ROC-AUC:  {roc_auc_score(y_val, y_val_proba):.4f}")
    logger.info(classification_report(y_val, y_val_pred,
                target_names=['Under 2.5', 'Over 2.5']))

    # Save test set — lock it away
    X_test.to_csv('/home/roberto/Desktop/football_model/data/processed/X_test_ou.csv', index=False)
    y_test.to_csv('/home/roberto/Desktop/football_model/data/processed/y_test_ou.csv', index=False)
    logger.info("Test set saved. Do NOT evaluate until fully done tuning.")

    joblib.dump(model, '/home/roberto/Desktop/football_model/models/lgbm_ou.pkl')
    logger.info("Model saved to models/lgbm_ou.pkl")

    return model


def evaluate_final_ou():
    logger.info("FINAL TEST SET EVALUATION — Over/Under 2.5 LightGBM")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    sample_weights = compute_sample_weight('balanced', y_train)

    model = LGBMClassifier(
        objective='binary',
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(50), log_evaluation(50)],
    )

    y_test_pred  = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]

    logger.info("=" * 60)
    logger.info("FINAL TEST SET RESULTS — Over/Under 2.5")
    logger.info("=" * 60)
    logger.info(f"Accuracy:    {accuracy_score(y_test, y_test_pred):.4f}")
    logger.info(f"Macro F1:    {f1_score(y_test, y_test_pred, average='macro'):.4f}")
    logger.info(f"Weighted F1: {f1_score(y_test, y_test_pred, average='weighted'):.4f}")
    logger.info(f"ROC-AUC:     {roc_auc_score(y_test, y_test_proba):.4f}")
    logger.info(classification_report(y_test, y_test_pred,
                target_names=['Under 2.5', 'Over 2.5']))

    joblib.dump(model, '/home/roberto/Desktop/football_model/models/lgbm_ou_FINAL.pkl')
    logger.info("Final model saved to models/lgbm_ou_FINAL.pkl")

    return model


def tune_lgbm_ou():
    logger.info("Tuning LightGBM — Over/Under 2.5 Goals...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)

    # Use only train data — do NOT touch val or test
    X_train = X[train_mask]
    y_train = y[train_mask]

    param_grid = {
        'n_estimators':      [200, 300, 500],
        'max_depth':         [4, 5, 6],
        'learning_rate':     [0.01, 0.05, 0.1],
        'subsample':         [0.7, 0.8, 0.9],
        'colsample_bytree':  [0.7, 0.8, 1.0],
        'min_child_samples': [10, 20, 50],
        'num_leaves':        [31, 63],
        'reg_alpha':         [0, 0.1, 0.5],
        'reg_lambda':        [0, 0.1, 0.5],
    }

    model = LGBMClassifier(
        objective='binary',
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )

    tscv = TimeSeriesSplit(n_splits=5)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=15,
        scoring='f1_macro',
        cv=tscv,
        verbose=2,
        random_state=42,
        n_jobs=1,
    )

    sample_weights = compute_sample_weight('balanced', y_train)
    search.fit(X_train, y_train, sample_weight=sample_weights)

    logger.info(f"Best macro F1: {search.best_score_:.4f}")
    logger.info(f"Best params:   {search.best_params_}")

    import json
    with open('/home/roberto/Desktop/football_model/models/best_ou_params.json', 'w') as f:
        json.dump(search.best_params_, f, indent=2)
    logger.info("Best params saved to models/best_ou_params.json")

    return search.best_params_


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        train_lgbm_ou()
    elif len(sys.argv) > 1 and sys.argv[1] == 'tune':
        tune_lgbm_ou()
    elif len(sys.argv) > 1 and sys.argv[1] == 'final':
        evaluate_final_ou()
    else:
        train_lgbm_ou()
        logger.info("Run 'python train_model_ou.py final' when ready to evaluate on test set.")