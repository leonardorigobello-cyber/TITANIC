import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =========================
# Caminhos
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
GRAFICOS_DIR = os.path.join(OUTPUT_DIR, "graficos")
SUBMISSION_DIR = os.path.join(OUTPUT_DIR, "submission")

os.makedirs(GRAFICOS_DIR, exist_ok=True)
os.makedirs(SUBMISSION_DIR, exist_ok=True)

# =========================
# Leitura dos dados
# =========================
train_path = os.path.join(DATA_DIR, "train.csv")
test_path = os.path.join(DATA_DIR, "test.csv")

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Treino:")
print(train_df.head())
print("\nValores nulos no treino:")
print(train_df.isnull().sum())

# =========================
# Análise exploratória
# =========================
survival_by_sex = train_df.groupby("Sex")["Survived"].mean()
print("\nSobrevivência por sexo:")
print(survival_by_sex)

survival_by_pclass = train_df.groupby("Pclass")["Survived"].mean()
print("\nSobrevivência por classe:")
print(survival_by_pclass)

# Gráfico 1
plt.figure(figsize=(6, 4))
survival_by_sex.plot(kind="bar")
plt.title("Taxa de Sobrevivência por Sexo")
plt.ylabel("Sobrevivência média")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(GRAFICOS_DIR, "sobrevivencia_por_sexo_v2.png"))
plt.close()

# Gráfico 2
plt.figure(figsize=(6, 4))
survival_by_pclass.plot(kind="bar")
plt.title("Taxa de Sobrevivência por Classe")
plt.ylabel("Sobrevivência média")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(GRAFICOS_DIR, "sobrevivencia_por_classe_v2.png"))
plt.close()

# =========================
# Função para extrair título do nome
# =========================
def extract_title(name):
    match = re.search(r',\s*([^\.]+)\.', name)
    if match:
        return match.group(1).strip()
    return "Unknown"

# =========================
# Engenharia de atributos
# =========================
for df in [train_df, test_df]:
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Title"] = df["Name"].apply(extract_title)

# Agrupar títulos raros
title_mapping = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mrs": "Mrs",
    "Master": "Master"
}

for df in [train_df, test_df]:
    df["Title"] = df["Title"].apply(lambda x: title_mapping[x] if x in title_mapping else "Rare")

# =========================
# Tratamento de dados faltantes
# =========================
train_df["Age"] = train_df["Age"].fillna(train_df["Age"].median())
test_df["Age"] = test_df["Age"].fillna(test_df["Age"].median())

train_df["Fare"] = train_df["Fare"].fillna(train_df["Fare"].median())
test_df["Fare"] = test_df["Fare"].fillna(test_df["Fare"].median())

train_df["Embarked"] = train_df["Embarked"].fillna(train_df["Embarked"].mode()[0])
test_df["Embarked"] = test_df["Embarked"].fillna(test_df["Embarked"].mode()[0])

# =========================
# Conversão de categorias
# =========================
sex_map = {"male": 0, "female": 1}
embarked_map = {"S": 0, "C": 1, "Q": 2}
title_map = {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4}

for df in [train_df, test_df]:
    df["Sex"] = df["Sex"].map(sex_map)
    df["Embarked"] = df["Embarked"].map(embarked_map)
    df["Title"] = df["Title"].map(title_map)

# =========================
# Seleção de variáveis
# =========================
features = [
    "Pclass",
    "Sex",
    "Age",
    "Fare",
    "Embarked",
    "FamilySize",
    "IsAlone",
    "Title"
]

X = train_df[features]
y = train_df["Survived"]
X_test = test_df[features]

# =========================
# Separar treino e validação
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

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

model.fit(X_train, y_train)

y_pred = model.predict(X_val)
acc = accuracy_score(y_val, y_pred)

print(f"\nAcurácia de validação v2: {acc:.4f}")

# =========================
# Importância das variáveis
# =========================
importance_df = pd.DataFrame({
    "Variavel": features,
    "Importancia": model.feature_importances_
}).sort_values(by="Importancia", ascending=False)

print("\nImportância das variáveis:")
print(importance_df)

plt.figure(figsize=(8, 5))
plt.bar(importance_df["Variavel"], importance_df["Importancia"])
plt.title("Importância das Variáveis no Modelo")
plt.ylabel("Importância")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(GRAFICOS_DIR, "importancia_variaveis_v2.png"))
plt.close()

# =========================
# Previsão para submissão
# =========================
test_predictions = model.predict(X_test)

submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": test_predictions
})

submission_path = os.path.join(SUBMISSION_DIR, "submission_v2.csv")
submission.to_csv(submission_path, index=False)

print(f"\nArquivo de submissão salvo em: {submission_path}")