import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# =========================
# Caminhos do projeto
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

train_path = os.path.join(DATA_DIR, "train.csv")
test_path = os.path.join(DATA_DIR, "test.csv")
submission_path = os.path.join(OUTPUT_DIR, "submission.csv")

# =========================
# Carregar dados
# =========================
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

# =========================
# Engenharia de atributos
# =========================
for df in [train, test]:
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Title"] = df["Name"].str.extract(" ([A-Za-z]+)\.", expand=False)
    df["HasCabin"] = df["Cabin"].notna().astype(int)

title_map = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
    "Jonkheer": "Rare",
    "Dona": "Rare"
}

for df in [train, test]:
    df["Title"] = df["Title"].replace(title_map)

# =========================
# Tratar valores faltantes
# =========================
train["Age"] = train["Age"].fillna(train.groupby("Title")["Age"].transform("median"))
test["Age"] = test["Age"].fillna(test.groupby("Title")["Age"].transform("median"))

train["Age"] = train["Age"].fillna(train["Age"].median())
test["Age"] = test["Age"].fillna(test["Age"].median())

train["Fare"] = train["Fare"].fillna(train["Fare"].median())
test["Fare"] = test["Fare"].fillna(test["Fare"].median())

train["Embarked"] = train["Embarked"].fillna(train["Embarked"].mode()[0])
test["Embarked"] = test["Embarked"].fillna(test["Embarked"].mode()[0])

# =========================
# Selecionar variáveis
# =========================
features = [
    "Pclass", "Sex", "Age", "Fare", "Embarked",
    "FamilySize", "IsAlone", "Title", "HasCabin"
]

X = train[features].copy()
y = train["Survived"]
X_test = test[features].copy()

# =========================
# Converter categóricas
# =========================
full = pd.concat([X, X_test], axis=0)
full = pd.get_dummies(full, columns=["Sex", "Embarked", "Title"], drop_first=False)

X = full.iloc[:len(train), :]
X_test = full.iloc[len(train):, :]

# =========================
# Modelo
# =========================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=5,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X, y)
predictions = model.predict(X_test)

# =========================
# Gerar submissão
# =========================
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": predictions
})

submission.to_csv(submission_path, index=False)
print(f"Arquivo gerado com sucesso em: {submission_path}")