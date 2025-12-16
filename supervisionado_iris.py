import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

dados = load_iris()
X = dados.data
y = dados.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelo = RandomForestClassifier()
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Acurácia do modelo:", acc)

exemplo = np.array([[5.8, 2.7, 5.1, 1.9]])
pred = modelo.predict(exemplo)
print("Classe prevista:", dados.target_names[pred][0])