#Bloco 1: Setup
import pandas as pd
import numpy as np
import os
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
np.random.seed(42)

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, recall_score, precision_score

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

print("--- [1/9] Script de treinamento ---")

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PATH = os.path.join(project_root, "data", "gold", "pede_passos_magicos_gold.csv")
MODELS_DIR = os.path.join(project_root, "models")
REPORTS_DIR = os.path.join(project_root, "reports", "figures")

# --- Bloco 2: Carga ---
print("--- [2/9] Carregando dados... ---")
df = pd.read_csv(DATA_PATH)

#Garantias básicas
df["Ano"] = pd.to_numeric(df["Ano"], errors="coerce")
df = df.sort_values(["RA", "Ano"]).copy()

cols_indicadores = ['IDA', 'IEG', 'IPS', 'IPP', 'IPV', 'IAN', 'INDE']
cols_contexto = ['Fase', 'Idade', 'Defasagem']

if 'Delta_INDE' not in df.columns:
    df['Delta_INDE'] = df.groupby('RA')['INDE'].diff().fillna(0)

#Regra de elite
df['Aluno_Elite'] = (df['INDE'] >= 8.0).astype(int)

#Target: aumento da defasagem no próximo ano
df['Defasagem_Proximo_Ano'] = df.groupby('RA')['Defasagem'].shift(-1)

#Manter só registros em que exista próximo ano
df_ml = df.dropna(subset=['Defasagem_Proximo_Ano']).copy()

TARGET = 'Risco_Aumento_Defasagem'
df_ml[TARGET] = (
    df_ml['Defasagem_Proximo_Ano'] > df_ml['Defasagem']
).astype(int)

#Seleção de colunas do modelo
features_finais = ['IDA', 'IEG', 'IPS', 'IPP', 'IPV', 'IAN', 'INDE',
                   'Idade', 'Fase', 'Aluno_Elite', 'Delta_INDE']

#Limpeza mínima das features usadas
df_ml = df_ml[["RA", "Ano"] + features_finais + [TARGET]].copy()
df_ml = df_ml.dropna()
df_ml['Fase'] = df_ml['Fase'].astype(str)

X = df_ml[features_finais]
y = df_ml[TARGET]

print("\nDistribuição da variável-alvo:")
print(y.value_counts())
print((y.value_counts(normalize=True) * 100).round(2))

nomes_classes = ['Sem Risco', 'Em Risco']

# --- Bloco 3: Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Bloco 4: Pipeline ---
colunas_categoricas = ['Fase']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), colunas_categoricas)
    ],
    remainder='passthrough'
)

# --- Bloco 5: Validação ---
print("--- [5/9] Validação Cruzada... ---")

peso_xgb = (len(y_train) - sum(y_train)) / sum(y_train)

pipeline_rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        class_weight='balanced',
        random_state=42
    ))
])

pipeline_xgb = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', XGBClassifier(
        eval_metric='logloss',
        scale_pos_weight=peso_xgb,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    ))
])

modelos = {"Random Forest": pipeline_rf, "XGBoost": pipeline_xgb}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultados = {}

for nome, modelo in modelos.items():
    scores = cross_val_score(modelo, X_train, y_train, cv=skf, scoring='recall')
    resultados[nome] = scores.mean()

modelo_vencedor_nome = max(resultados, key=resultados.get)
modelo_vencedor_pipeline = modelos[modelo_vencedor_nome]

print(f"\nCampeão: {modelo_vencedor_nome}")

# --- Bloco 6: Treino final ---
modelo_vencedor_pipeline.fit(X_train, y_train)

# --- Bloco 7: Avaliação ---
print("--- [7/9] Avaliação com limiar ---")

y_pred_prob = modelo_vencedor_pipeline.predict_proba(X_test)[:, 1]

limiar_alarme = 0.30
y_pred_final = (y_pred_prob >= limiar_alarme).astype(int)

print("\n--- RESULTADO FINAL ---")
print(classification_report(y_test, y_pred_final, target_names=nomes_classes))

# --- Gráfico do classification report ---
report_dict = classification_report(
    y_test, y_pred_final, target_names=nomes_classes, output_dict=True
)

report_df = pd.DataFrame(report_dict).transpose()
report_df = report_df.loc[nomes_classes, ['precision', 'recall', 'f1-score']]

ax = report_df.plot(kind='bar', figsize=(8, 5))
plt.title("Desempenho do Modelo por Classe")
plt.ylabel("Score")
plt.xlabel("Classe")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, '14_classification_report_defasagem.png'))
plt.close()

# --- Feature Importance ---
modelo = modelo_vencedor_pipeline.named_steps['model']

if hasattr(modelo, 'feature_importances_'):
    importances = modelo.feature_importances_
    nomes_features = modelo_vencedor_pipeline.named_steps['preprocessor'].get_feature_names_out()

    feat_imp = pd.DataFrame({
        'feature': nomes_features,
        'importance': importances
    }).sort_values(by='importance', ascending=False)

    print("\n=== FEATURE IMPORTANCE ===")
    print(feat_imp.head(15))

# --- Matriz de confusão ---
cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(8, 5))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=nomes_classes,
    yticklabels=nomes_classes
)
plt.title(f'Matriz de Confusão ({modelo_vencedor_nome})')
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, '12_matriz_confusao_defasagem.png'))
plt.close()

# --- Salvar modelo ---
modelo_final_path = os.path.join(MODELS_DIR, "modelo_risco_pipeline.joblib")
joblib.dump(
    {
        'pipeline': modelo_vencedor_pipeline,
        'limiar': limiar_alarme,
        'target_name': TARGET
    },
    modelo_final_path
)

print("\nTREINAMENTO FINALIZADO!")

# --- Scanner de limiares ---
print("\n--- SCANNER DE LIMIARES ---")

limiares_teste = np.arange(0.20, 0.65, 0.05)
tabela_limiares = []

for limiar in limiares_teste:
    previsao = (y_pred_prob >= limiar).astype(int)

    tabela_limiares.append({
        'Limiar': f"{limiar*100:.0f}%",
        'Acurácia': round(accuracy_score(y_test, previsao), 3),
        'Recall': round(recall_score(y_test, previsao), 3),
        'Precision': round(precision_score(y_test, previsao, zero_division=0), 3)
    })

print(pd.DataFrame(tabela_limiares))