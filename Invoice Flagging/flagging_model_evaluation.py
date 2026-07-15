from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def train_random_forest(X_train, y_train):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        min_samples_split=5,
        random_state=42
    )
    rf.fit(X_train, y_train)
    return rf

def evaluate(y_test, X_test_scaled, model):
    print(classification_report(y_test, model.predict(X_test_scaled)))