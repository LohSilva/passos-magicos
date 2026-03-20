# --- Bloco 1: Setup ---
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

print("--- [1/9] Script de treinamento V5 (Melhorado) ---")

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) 
DATA_PATH = os.path.join(project_root, "data", "gold", "pede_passos_magicos_gold.csv")
MODELS_DIR = os.path.join(project_root, "models")
REPORTS_DIR = os.path.join(project_root, "reports", "figures")

#Bloco 2: Carga
print(f"--- [2/9] Carregando dados... ---")
df = pd.read_csv(DATA_PATH)

cols_indicadores = ['IDA', 'IEG', 'IPS', 'IPP', 'IPV', 'IAN', 'INDE']
cols_contexto = ['Fase', 'Idade']

df_ml = df[['RA', 'Ano'] + cols_indicadores + cols_contexto].copy().dropna()

df_ml['Fase'] = df_ml['Fase'].astype(str)

#Ordenação temporal
df_ml = df_ml.sort_values(['RA', 'Ano'])

#Feature de tendência
df_ml['Delta_INDE'] = df_ml.groupby('RA')['INDE'].diff()
df_ml['Delta_INDE'] = df_ml['Delta_INDE'].fillna(0)

#Próximo ano
df_ml['INDE_Proximo_Ano'] = df_ml.groupby('RA')['INDE'].shift(-1)
df_ml = df_ml.dropna(subset=['INDE_Proximo_Ano'])

#Target mais robusto
TARGET = 'Risco_Queda'
df_ml[TARGET] = (df_ml['INDE_Proximo_Ano'] < (df_ml['INDE'] - 1.0)).astype(int)

#Regra de elite
df_ml['Aluno_Elite'] = (df_ml['INDE'] >= 8.0).astype(int)

features_finais = cols_indicadores + ['Idade', 'Fase', 'Aluno_Elite', 'Delta_INDE']

X = df_ml[features_finais]
y = df_ml[TARGET]

nomes_classes = ['Sem Risco (0)', 'Em Risco (1)']

#Bloco 3: Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#Bloco 4: Pipeline
colunas_numericas = cols_indicadores + ['Idade', 'Aluno_Elite', 'Delta_INDE']
colunas_categoricas = ['Fase']


preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), colunas_categoricas)
    ],
    remainder='passthrough'
)

#Bloco 5: Validação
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

#Treino do modelo vencedor na base completa de treino
modelo_vencedor_pipeline.fit(X_train, y_train)

#Bloco 7: Avaliação
print(f"--- [7/9] Avaliação com limiar ---")

y_pred_prob = modelo_vencedor_pipeline.predict_proba(X_test)[:, 1]

limiar_alarme = 0.35
y_pred_final = (y_pred_prob >= limiar_alarme).astype(int)

print("\n--- RESULTADO FINAL ---")
print(classification_report(y_test, y_pred_final, target_names=nomes_classes))

#Distribuição das probabilidades
plt.figure(figsize=(8,5))
sns.histplot(y_pred_prob, bins=30)
plt.title("Distribuição das Probabilidades de Risco")
plt.savefig(os.path.join(REPORTS_DIR, '13_distribuicao_probabilidades.png'))
plt.close()

#Feature Importance
modelo = modelo_vencedor_pipeline.named_steps['model']

if hasattr(modelo, 'feature_importances_'):
    importances = modelo.feature_importances_
    
    nomes_features = modelo_vencedor_pipeline.named_steps['preprocessor'].get_feature_names_out()
    
    feat_imp = pd.DataFrame({
        'feature': nomes_features,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    print("\n=== FEATURE IMPORTANCE ===")
    print(feat_imp.head(10))

#Matriz de confusão
cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(8,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=nomes_classes,
            yticklabels=nomes_classes)
plt.title(f'Matriz de Confusão ({modelo_vencedor_nome})')
plt.savefig(os.path.join(REPORTS_DIR, '12_matriz_confusao_risco.png'))
plt.close()

#Salvar modelo
modelo_final_path = os.path.join(MODELS_DIR, "modelo_risco_pipeline.joblib")
joblib.dump({'pipeline': modelo_vencedor_pipeline, 'limiar': limiar_alarme}, modelo_final_path)

print("\nTREINAMENTO FINALIZADO!")

#Scanner de limiares
print("\n--- SCANNER DE LIMIARES ---")

limiares_teste = np.arange(0.30, 0.65, 0.05)
tabela_limiares = []

for limiar in limiares_teste:
    previsao = (y_pred_prob >= limiar).astype(int)
    
    tabela_limiares.append({
        'Limiar': f"{limiar*100:.0f}%",
        'Acurácia': round(accuracy_score(y_test, previsao), 3),
        'Recall': round(recall_score(y_test, previsao), 3),
        'Precision': round(precision_score(y_test, previsao), 3)
    })

print(pd.DataFrame(tabela_limiares))