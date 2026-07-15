from flagging_data_preprocessing import (
    load_invoice_data,
    apply_lables,
    split_data,
    scale_features
)
from flagging_model_evaluation import train_random_forest, evaluate
import joblib
from pathlib import Path

features=[
    'invoice_quantity',
    'invoice_dollars',
    'invoice_freight',
    'total_item_quantity',
    'total_item_dollars'
]

target = 'flag_invoice'

def main():
    # Load data
    df = load_invoice_data()
    df = apply_lables(df)

    # Preppare data
    X_train, X_test, y_train, y_test = split_data(df, features, target)
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    # Train
    model = train_random_forest(X_train_scaled, y_train)

    # Evaluate
    evaluate(y_test, X_test_scaled, model)
    
    # save the model
    model_dir = Path('models')
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "predict_flag_invoice.pkl"
    joblib.dump(model, model_path)


if __name__=='__main__': 
    main()