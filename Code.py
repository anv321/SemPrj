import pandas as pd
import numpy as np
df = pd.read_excel("/content/Students_Performance_data_set.xlsx")
print(df.columns)
target_col = "Student_Status"
def risk_level(cgpa):
    if cgpa < 6.0:
        return "High"      # High risk
    elif cgpa < 8.0:
        return "Medium"    # Medium risk
    else:
        return "Low"       # Low risk

df["At_Risk"] = df["What is your current CGPA?"].apply(risk_level)
X = df.drop(["At_Risk", "What is your current CGPA?"], axis=1)
y = df["At_Risk"]
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(y)
X = pd.get_dummies(X, drop_first=True)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
df["At_Risk"].value_counts()
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
df["At_Risk"].value_counts()
df["At_Risk"] = pd.qcut(
    df["What was your previous SGPA?"],
    q=3,
    labels=["High", "Medium", "Low"]
)
df["At_Risk"].value_counts()
X = df.drop(
    ["At_Risk", "What was your previous SGPA?", "What is your current CGPA?"],
    axis=1
)
y = df["At_Risk"]
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(y)
X = pd.get_dummies(X, drop_first=True)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
from sklearn.metrics import accuracy_score, classification_report

print("LR Accuracy:", accuracy_score(y_test, lr_pred))
print("RF Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))
df["At_Risk"].value_counts()
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, rf_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
disp.plot()
plt.show()
import pandas as pd

importances = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(importances.head(10))
import joblib
joblib.dump(rf, "student_risk_model.pkl")
model = joblib.load("student_risk_model.pkl")
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x=df["At_Risk"])
plt.title("Distribution of At-Risk Students")
plt.show()
from sklearn.metrics import classification_report

print(classification_report(y_test, rf_pred, target_names=le.classes_))
from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    rf, X, y, cv=5, scoring="f1_macro"
)

print("Mean F1-score:", cv_scores.mean())
print("RF F1:", cv_scores.mean(), "±", cv_scores.std())
import pandas as pd

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

importance.head(10)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Logistic Regression
lr = LogisticRegression(max_iter=1000, multi_class='multinomial')
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# Get Feature Importances
# ==============================
importances = rf.feature_importances_
features = X.columns

# Create DataFrame and sort
fi = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).reset_index(drop=True)

# ==============================
# Plot Top 15 Features
# ==============================
top_15 = fi.iloc[0:15]

plt.figure(figsize=(10, 8))
plt.barh(top_15['Feature'], top_15['Importance'])
plt.gca().invert_yaxis()

plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# ==============================
# Plot Next 15 Features (16–30)
# ==============================
next_15 = fi.iloc[15:30]

plt.figure(figsize=(10, 8))
plt.barh(next_15['Feature'], next_15['Importance'])
plt.gca().invert_yaxis()

plt.title("Feature Importances (Rank 16–30)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.show()
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Logistic Regression
lr = LogisticRegression(max_iter=1000, multi_class='multinomial')
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
model.score(X_train, y_train)
model.score(X_test, y_test)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
from sklearn.metrics import accuracy_score, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
