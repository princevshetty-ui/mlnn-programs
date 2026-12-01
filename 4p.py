import pandas as pd
from sklearn. model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data"
columns = ['Id', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type']
df=pd.read_csv(url, names=columns)
X=df.drop(columns=['Id', 'Type'])
y=df['Type']
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
for k in [1, 3, 5, 7]:
    model=KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred=model.predict(X_test)
    print("K =",k,accuracy_score(y_test, y_pred))
