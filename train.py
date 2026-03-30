# Importing required packages 
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

#  Loading data into dataframe
df = pd.read_csv("Attention_detector_data.csv")

#  Identify columns
numeric_cols = ["PhoneUsage", "Talking", "Yawning"]
categorical_cols = ["EyeContact", "WritingNotes", "HeadDown", "FacingBoard"]  

# Separate features and label FIRST 
X_raw = df.drop(columns=["Attentive"])  
y = df["Attentive"]                     

#  Encoding categorical columns
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_cat = ohe.fit_transform(X_raw[categorical_cols]) 

#  Scale numeric columns 
scaler = StandardScaler()
X_num = scaler.fit_transform(X_raw[numeric_cols])

# Combine processed features 
X = np.hstack([X_num, X_cat])  

#  Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42  
)

# Train model 
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

#  Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification Report:\n", classification_report(y_test, y_pred))