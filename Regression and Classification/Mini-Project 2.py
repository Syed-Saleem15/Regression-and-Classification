import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
data = pd.read_csv("diabetes.csv")
print(" Dataset Loaded Successfully!\n")
print(data.head())
print("\nDataset Info:\n")
print(data.info())

print("\nMissing Values:\n", data.isnull().sum())

cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[cols_to_fix] = data[cols_to_fix].replace(0, np.nan)

data.fillna(data.median(), inplace=True)

plt.figure(figsize=(10, 5))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

sns.countplot(x='Outcome', data=data, palette='viridis')
plt.title("Distribution of Diabetes Outcome")
plt.show()


X = data.drop('Outcome', axis=1)
y = data['Outcome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

print("\n===== Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))
print("Classification Report:\n", classification_report(y_test, y_pred_log))

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)

print("\n===== K-Nearest Neighbour =====")
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))
print("Classification Report:\n", classification_report(y_test, y_pred_knn))
models = ['Logistic Regression', 'KNN']
accuracies = [accuracy_score(y_test, y_pred_log), accuracy_score(y_test, y_pred_knn)]

plt.figure(figsize=(6, 4))
sns.barplot(x=models, y=accuracies, palette='plasma')
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()
