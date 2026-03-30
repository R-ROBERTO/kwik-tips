import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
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
        'full_time_home_goals', 'full_time_away_goals', 'full_time_result',
        'hthg', 'half_time_away_goals', 'half_time_result',
        'hs', 'as', 'hst', 'ast', 'hf', 'af', 'hc', 'ac', 'hy', 'ay', 'hr', 'ar',
        'div', 'date', 'hometeam', 'awayteam', 'referee', 'match_pair', 'time', 'season',
        'ht_goals', 'ft_goals', 'sh_goals',
    ]
    df.drop(columns=[c for c in DROP if c in df.columns], inplace=True)
    logger.info(f"Dropped leakage columns, remaining: {len(df.columns)}")
    return df

def load_and_prepare_data():
    logger.info("Loading engineered features data...")
    df = pd.read_csv('/home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv')
    logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")

    logger.info("Rebuilding target variable for half-goals prediction...")
    df['ht_goals'] = df['hthg'] + df['half_time_away_goals']
    df['ft_goals'] = df['full_time_home_goals'] + df['full_time_away_goals']
    df['sh_goals'] = df['ft_goals'] - df['ht_goals']

    def encode_target(row):
        if row['ht_goals'] > row['sh_goals']:
            return 1
        elif row['sh_goals'] > row['ht_goals']:
            return 2
        else:
            return 0

    df['correct_target'] = df.apply(encode_target, axis=1)

    target_counts = df['correct_target'].value_counts().sort_index()
    logger.info(f"Target distribution:")
    logger.info(f"  0 (Equal halves): {target_counts[0]} rows ({target_counts[0]/len(df)*100:.1f}%)")
    logger.info(f"  1 (First half more): {target_counts[1]} rows ({target_counts[1]/len(df)*100:.1f}%)")
    logger.info(f"  2 (Second half more): {target_counts[2]} rows ({target_counts[2]/len(df)*100:.1f}%)")

    if 'Target' in df.columns:
        df.drop(columns=['Target'], inplace=True)
        logger.info("Dropped old incorrect 'Target' column")

    logger.info("Creating temporal split masks...")
    train_mask = df['season'] <= '2022/2023'
    val_mask   = df['season'] == '2023/2024'
    test_mask  = df['season'] >= '2024/2025'

    logger.info(f"Train mask: {train_mask.sum()} rows")
    logger.info(f"Val mask: {val_mask.sum()} rows")
    logger.info(f"Test mask: {test_mask.sum()} rows")

    df_clean = drop_leakage_columns(df)

    if 'season' in df_clean.columns:
        df_clean.drop(columns=['season'], inplace=True)
        logger.info("Dropped 'season' column after creating masks")

    return df_clean, train_mask, val_mask, test_mask

def encode_features(df):
    logger.info("Encoding categorical features...")
    if 'league' in df.columns:
        df['league_encoded'] = LabelEncoder().fit_transform(df['league'])
        df.drop(columns=['league'], inplace=True)
        logger.info("Encoded league column: 5 unique values")
    return df

def get_top_features(model, X_train, n_features=50):
    importance = pd.Series(
        model.feature_importances_, index=X_train.columns
    ).sort_values(ascending=False)
    top_features = importance.head(n_features).index.tolist()
    logger.info(f"Top {n_features} features selected:")
    logger.info(f"{top_features}")
    return top_features

def train_model():
    logger.info("Starting model training pipeline...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    logger.info(f"Final feature set: {len(X.columns)} features")
    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    logger.info(f"Train set: {len(X_train)} samples")
    logger.info(f"Validation set: {len(X_val)} samples")
    logger.info(f"Test set: {len(X_test)} samples")

    class_weights = compute_sample_weight('balanced', y_train)

    logger.info("Training XGBoost classifier...")
    model = XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train,
              sample_weight=class_weights,
              eval_set=[(X_val, y_val)],
              verbose=False)

    logger.info("Model training completed!")
    y_val_pred = model.predict(X_val)
    logger.info("Validation Set Results:")
    logger.info(f"Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
    logger.info(f"F1-Score (macro): {f1_score(y_val, y_val_pred, average='macro'):.4f}")
    logger.info(classification_report(y_val, y_val_pred,
                target_names=['Equal', 'First Half More', 'Second Half More']))

    # RUN 2: Retrain using only top 50 features
    logger.info("Retraining with top 50 features only...")
    top_features = get_top_features(model, X_train, n_features=50)
    X_train_reduced = X_train[top_features]
    X_val_reduced   = X_val[top_features]
    X_test_reduced  = X_test[top_features]

    model_reduced = XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )

    model_reduced.fit(X_train_reduced, y_train,
                      sample_weight=class_weights,
                      eval_set=[(X_val_reduced, y_val)],
                      verbose=False)

    y_val_pred_reduced = model_reduced.predict(X_val_reduced)
    logger.info("Reduced Model Validation Results:")
    logger.info(f"Accuracy: {accuracy_score(y_val, y_val_pred_reduced):.4f}")
    logger.info(f"F1-Score (macro): {f1_score(y_val, y_val_pred_reduced, average='macro'):.4f}")
    logger.info(classification_report(y_val, y_val_pred_reduced,
                target_names=['Equal', 'First Half More', 'Second Half More']))

    joblib.dump(model_reduced,
        '/home/roberto/Desktop/football_model/models/xgb_reduced.pkl')
    logger.info("Reduced model saved.")

    X_test.to_csv('/home/roberto/Desktop/football_model/data/processed/X_test.csv', index=False)
    y_test.to_csv('/home/roberto/Desktop/football_model/data/processed/y_test.csv', index=False)
    logger.info("Test set saved. Do NOT evaluate on it until tuning is complete.")

    model_path = '/home/roberto/Desktop/football_model/models/half_goals_xgboost.pkl'
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

    return model, X_test, y_test, y_val_pred

def train_lightgbm():
    logger.info("Starting LightGBM training pipeline...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]

    logger.info(f"Train set: {len(X_train)} samples")
    logger.info(f"Validation set: {len(X_val)} samples")

    sample_weights = compute_sample_weight('balanced', y_train)

    model_lgbm = LGBMClassifier(
        objective='multiclass',
        num_class=3,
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

    model_lgbm.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(50), log_evaluation(50)],
    )

    y_val_pred = model_lgbm.predict(X_val)
    logger.info("LightGBM Validation Results:")
    logger.info(f"Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
    logger.info(f"F1-Score (macro): {f1_score(y_val, y_val_pred, average='macro'):.4f}")
    logger.info(classification_report(y_val, y_val_pred,
                target_names=['Equal', 'First Half More', 'Second Half More']))

    joblib.dump(model_lgbm,
        '/home/roberto/Desktop/football_model/models/lgbm_half_goals.pkl')
    logger.info("LightGBM model saved.")

    return model_lgbm

def analyze_results():
    logger.info("Running confusion matrix analysis...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]

    sample_weights = compute_sample_weight('balanced', y_train)

    model_lgbm = LGBMClassifier(
        objective='multiclass',
        num_class=3,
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

    model_lgbm.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(50), log_evaluation(50)],
    )

    y_val_pred = model_lgbm.predict(X_val)

    # Confusion matrix
    labels = ['Equal', 'First Half More', 'Second Half More']
    cm = confusion_matrix(y_val, y_val_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix — LightGBM Validation Set')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('/home/roberto/Desktop/football_model/models/confusion_matrix.png', dpi=150)
    logger.info("Confusion matrix saved to models/confusion_matrix.png")

    # Feature importance — top 20
    importance = pd.Series(
        model_lgbm.feature_importances_, index=X_train.columns
    ).sort_values(ascending=False).head(20)

    plt.figure(figsize=(10, 7))
    importance.plot(kind='barh')
    plt.title('Top 20 Feature Importances — LightGBM')
    plt.xlabel('Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('/home/roberto/Desktop/football_model/models/feature_importance.png', dpi=150)
    logger.info("Feature importance plot saved to models/feature_importance.png")

    logger.info(f"Confusion Matrix (Rows=Actual, Cols=Predicted):")
    logger.info(f"Labels: {labels}")
    logger.info(f"\n{cm}")

def tune_lightgbm():
    logger.info("Starting LightGBM hyperparameter tuning...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    X_train = X[train_mask]
    y_train = y[train_mask]

    param_grid = {
        'n_estimators':      [100, 200, 300],
        'max_depth':         [4, 5, 6],
        'learning_rate':     [0.05, 0.1],
        'subsample':         [0.8, 0.9],
        'colsample_bytree':  [0.8, 1.0],
        'min_child_samples': [20, 50],
        'num_leaves':        [31, 63],
    }

    model = LGBMClassifier(
        objective='multiclass',
        num_class=3,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )

    tscv = TimeSeriesSplit(n_splits=5)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=10,
        scoring='f1_macro',
        cv=tscv,
        verbose=2,
        random_state=42,
        n_jobs=1,
    )

    sample_weights = compute_sample_weight('balanced', y_train)
    search.fit(X_train, y_train, sample_weight=sample_weights)

    logger.info(f"Best macro F1: {search.best_score_:.4f}")
    logger.info(f"Best params: {search.best_params_}")

    import json
    with open('/home/roberto/Desktop/football_model/models/best_lgbm_params.json', 'w') as f:
        json.dump(search.best_params_, f, indent=2)
    logger.info("Best LightGBM params saved to best_lgbm_params.json")

    return search.best_params_

def tune_model():
    logger.info("Starting XGBoost hyperparameter tuning...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']
    X.columns = X.columns.str.replace('>', 'gt', regex=False).str.replace('<', 'lt', regex=False)

    X_train = X[train_mask]
    y_train = y[train_mask]

    param_grid = {
        'n_estimators':     [200, 300, 500],
        'max_depth':        [3, 4, 5],
        'learning_rate':    [0.01, 0.05, 0.1],
        'subsample':        [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 1.0],
        'min_child_weight': [3, 5, 10],
        'gamma':            [0, 0.1, 0.5],
    }

    model = XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1,
    )

    tscv = TimeSeriesSplit(n_splits=5)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=30,
        scoring='f1_macro',
        cv=tscv,
        verbose=2,
        random_state=42,
        n_jobs=-1,
    )

    sample_weights = compute_sample_weight('balanced', y_train)
    search.fit(X_train, y_train, sample_weight=sample_weights)

    logger.info(f"Best macro F1: {search.best_score_:.4f}")
    logger.info(f"Best params: {search.best_params_}")

    import json
    with open('/home/roberto/Desktop/football_model/models/best_params.json', 'w') as f:
        json.dump(search.best_params_, f, indent=2)
    logger.info("Best params saved to best_params.json")

    return search.best_params_

def train_mlp():
    logger.info("Starting MLP training pipeline...")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    # Create temporal splits — val only, do NOT touch test
    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]

    logger.info(f"Train set: {len(X_train)} samples")
    logger.info(f"Validation set: {len(X_val)} samples")

    # MLP requires scaling — fit on train only to avoid leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)

    model_mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=256,
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=False,
    )

    model_mlp.fit(X_train_scaled, y_train)

    y_val_pred = model_mlp.predict(X_val_scaled)
    logger.info("MLP Validation Results:")
    logger.info(f"Accuracy: {accuracy_score(y_val, y_val_pred):.4f}")
    logger.info(f"F1-Score (macro): {f1_score(y_val, y_val_pred, average='macro'):.4f}")
    logger.info(classification_report(y_val, y_val_pred,
                target_names=['Equal', 'First Half More', 'Second Half More']))

    # Save model and scaler — both needed for inference
    joblib.dump(model_mlp,
        '/home/roberto/Desktop/football_model/models/mlp_half_goals.pkl')
    joblib.dump(scaler,
        '/home/roberto/Desktop/football_model/models/mlp_scaler.pkl')
    logger.info("MLP model and scaler saved.")

    return model_mlp

def evaluate_final_model():
    logger.info("FINAL TEST SET EVALUATION — LightGBM Best Model")

    df, train_mask, val_mask, test_mask = load_and_prepare_data()
    df_encoded = encode_features(df)

    X = df_encoded.drop(columns=['correct_target'])
    y = df_encoded['correct_target']

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]

    logger.info(f"Test set: {len(X_test)} samples")

    sample_weights = compute_sample_weight('balanced', y_train)

    model_lgbm = LGBMClassifier(
        objective='multiclass',
        num_class=3,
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

    model_lgbm.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(50), log_evaluation(50)],
    )

    y_test_pred = model_lgbm.predict(X_test)

    logger.info("=" * 60)
    logger.info("FINAL TEST SET RESULTS")
    logger.info("=" * 60)
    logger.info(f"Accuracy:    {accuracy_score(y_test, y_test_pred):.4f}")
    logger.info(f"Macro F1:    {f1_score(y_test, y_test_pred, average='macro'):.4f}")
    logger.info(f"Weighted F1: {f1_score(y_test, y_test_pred, average='weighted'):.4f}")
    logger.info(classification_report(y_test, y_test_pred,
                target_names=['Equal', 'First Half More', 'Second Half More']))

    joblib.dump(model_lgbm,
        '/home/roberto/Desktop/football_model/models/lgbm_FINAL.pkl')
    logger.info("Final model saved to models/lgbm_FINAL.pkl")

    return model_lgbm

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'tune':
        tune_model()
    elif len(sys.argv) > 1 and sys.argv[1] == 'lgbm':
        train_lightgbm()
    elif len(sys.argv) > 1 and sys.argv[1] == 'tune_lgbm':
        tune_lightgbm()
    elif len(sys.argv) > 1 and sys.argv[1] == 'analyze':
        analyze_results()
    elif len(sys.argv) > 1 and sys.argv[1] == 'mlp':
        train_mlp()
    elif len(sys.argv) > 1 and sys.argv[1] == 'final':
        evaluate_final_model()
    else:
        model, X_test, y_test, y_val_pred = train_model()
        logger.info("Model training pipeline completed successfully!")