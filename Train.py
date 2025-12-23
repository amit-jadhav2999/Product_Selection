import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# ------------------------------------
# 1. Load JSON Data
# ------------------------------------
df = pd.read_excel("Train_Data.xlsx",sheet_name='Data')

# df = pd.DataFrame(data)

# ------------------------------------
# 2. Select Input Features & Target
# ------------------------------------
features = [
    "material_type",
    "bulk_density_min",
    "bulk_density_max",
    "drying_temp_min_c",
    "drying_temp_max_c",
    "std_drying_time_hr",
    "suitable_hourly_consumption_min",
    "suitable_hourly_consumption_max",
    "hygroscopic"
]

target = "recommended_model"

X = df[features]
y = df[target]

# ------------------------------------
# 3. Encode Categorical Data
# ------------------------------------
material_encoder = LabelEncoder()
model_encoder = LabelEncoder()

X["material_type"] = material_encoder.fit_transform(X["material_type"])
y = model_encoder.fit_transform(y)

# ------------------------------------
# 4. Train-Test Split
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------
# 5. Train ML Model
# ------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------------
# 6. Evaluate Model
# ------------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# ------------------------------------
# 7. Save Model & Encoders
# ------------------------------------
joblib.dump(model, "shini_model.pkl")
joblib.dump(material_encoder, "material_encoder.pkl")
joblib.dump(model_encoder, "model_encoder.pkl")

print("ML model saved successfully!")
