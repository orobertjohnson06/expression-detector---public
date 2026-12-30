import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

df = pd.read_csv("expression_landmarks.csv")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

classifier = RandomForestClassifier(n_estimators = 130, criterion = 'entropy', random_state = 0)
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)


accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))

joblib.dump(classifier, "expression_model.pkl")

print("Model saved as expression_model.pkl")