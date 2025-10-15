import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

def preprocess_for_ml(df: pd.DataFrame):
    data = df.copy()

    num_cols = ["Age","Scholarship","Hipertension","Diabetes","Alcoholism","Handcap","SMS_received"]
    for c in num_cols:
        if c in data.columns:
            data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0)

    for c in ["Gender","Neighbourhood","No-show"]:
        if c in data.columns:
            data[c] = data[c].astype(str).str.strip()
            data[c] = LabelEncoder().fit_transform(data[c])

    features = [c for c in num_cols + ["Gender"] if c in data.columns]
    X = data[features]
    y = data["No-show"]
    return X, y, features

def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Huấn luyện model trên CHÍNH dataframe đưa vào (full hay sample tuỳ bạn truyền vào).
    Không tự sample bên trong.
    """
    X, y, features = preprocess_for_ml(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=350,
        max_depth=None,
        n_jobs=-1,
         class_weight={0: 1, 1: 3},
        random_state=random_state
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    return model, report, cm, features
