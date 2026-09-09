import pandas as pd
from xgboost import XGBClassifier
from src.settings import BASE_DIR, CONFIGS_DIR
import yaml
import logging
from src.logger_config import setup_logging
import json
setup_logging()
logger = logging.getLogger(__name__)

def train_test_split(df, train_date, valid_date):
    train = df[(df.Date< pd.to_datetime(train_date)) & df.train_selected]
    train= train[train["train_selected"] == True].copy()
    train = train.dropna(subset=["target_cls"])
    valid = df[(df.Date >= pd.to_datetime(train_date)) & (df.Date < pd.to_datetime(valid_date))]
    test = df[df.Date > pd.to_datetime(valid_date)]

    X_train, y_train = train.drop('target_cls', axis = 1), train['target_cls']
    X_valid, y_valid = valid.drop('target_cls', axis = 1), valid['target_cls']
    X_test, y_test = test.drop('target_cls', axis = 1), test['target_cls']

    return X_train, y_train, X_valid, y_valid, X_test, y_test

def xgb_train(X_train, y_train, X_valid, y_valid, model_save_path, ticker):

    drop_cols = ['Close', 'Date', 'Ticker', 'target', 'target_cls', 'train_selected']
    for col in drop_cols:
        if col in X_train.columns:
            X_train, X_valid = X_train.drop(col, axis=1), X_valid.drop(col, axis=1)

    model = XGBClassifier(
                                n_estimators=200,
                                max_depth=4,
                                learning_rate=0.05,
                                subsample=0.8,
                                colsample_bytree=0.8,
                                objective="multi:softprob",
                                num_class=3,
                                random_state=42
                            )
    model.fit(
                X_train, y_train,
                eval_set=[(X_valid, y_valid)],
                verbose=False
            )

    model.save_model(model_save_path / f"xgb_{ticker}.json")

    with open(model_save_path / f"xgb_metadata_{ticker}.json", "w") as f:
        json.dump({
            "features": X_train.columns.tolist(),
            "params": model.get_params()
        }, f)

    logger.info(f"Model saved {model_save_path / f"xgb_{ticker}.json"}")

    return model, X_train.columns.tolist()

def xgb_predict(X, ticker, model_save_path):
    model = XGBClassifier()
    model.load_model(model_save_path / f"xgb_{ticker}.json")

    with open(model_save_path / f"xgb_metadata_{ticker}.json") as f:
        meta = json.load(f)

    X = X[meta["features"]]
    drop_cols = ['Close', 'Date', 'Ticker', 'target', 'target_cls']
    for col in drop_cols:
        if col in X.columns:
            X = X.drop(col, axis=1)
    proba = model.predict_proba(X)

    return proba

