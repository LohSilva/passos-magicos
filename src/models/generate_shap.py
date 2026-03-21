import os
import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt

print("--- Gerando o SHAP ---")

#Caminhos
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
caminho_modelo = os.path.join(project_root, "models", "modelo_risco_pipeline.joblib")
caminho_dados = os.path.join(project_root, "data", "gold", "pede_passos_magicos_gold.csv")
REPORTS_DIR = os.path.join(project_root, "reports", "figures")

#Carga do modelo e dados
modelo_salvo = joblib.load(caminho_modelo)
pipeline = modelo_salvo["pipeline"]
modelo_xgb = pipeline.named_steps["model"]
preprocessor = pipeline.named_steps["preprocessor"]

df = pd.read_csv(caminho_dados)

#Recriando exatamente o tratamento dos dados para o SHAP
cols_indicadores = ['IDA', 'IEG', 'IPS', 'IPP', 'IPV', 'IAN', 'INDE']
cols_contexto = ['Fase', 'Idade', 'Defasagem']

#Garantir ordenação temporal
df["Ano"] = pd.to_numeric(df["Ano"], errors="coerce")
df = df.sort_values(["RA", "Ano"]).copy()

#Garantir Delta_INDE
if "Delta_INDE" not in df.columns:
    df["Delta_INDE"] = df.groupby("RA")["INDE"].diff().fillna(0)

#Criar variáveis derivadas iguais ao treino
df["Aluno_Elite"] = (df["INDE"] >= 8.0).astype(int)
df["Defasagem_Proximo_Ano"] = df.groupby("RA")["Defasagem"].shift(-1)

#Manter apenas linhas que possuem próximo ano,
#exatamente como no treino do novo target
df_ml = df.dropna(subset=["Defasagem_Proximo_Ano"]).copy()

#Seleção final das features
features_finais = ['IDA', 'IEG', 'IPS', 'IPP', 'IPV', 'IAN', 'INDE',
                   'Idade', 'Fase', 'Aluno_Elite', 'Delta_INDE']

df_ml = df_ml[["RA", "Ano"] + features_finais].copy().dropna()
df_ml["Fase"] = df_ml["Fase"].astype(str)

X = df_ml[features_finais]

#Transformação e SHAP
X_transformado = preprocessor.transform(X)
nomes_features = preprocessor.get_feature_names_out()
X_shap = pd.DataFrame(X_transformado, columns=nomes_features)

print("Calculando o SHAP (pode levar alguns segundos)...")
explainer = shap.TreeExplainer(modelo_xgb)
shap_values = explainer.shap_values(X_shap)

#Estilo claro
plt.style.use("default")
plt.figure(figsize=(10, 6))

#Gerando gráfico
shap.summary_plot(
    shap_values,
    X_shap,
    plot_type="bar",
    color="#2980b9",
    show=False
)

plt.title(
    "Variáveis mais relevantes para identificar risco de aumento da defasagem",
    fontsize=14,
    pad=20,
    color="#333333",
    fontweight="bold"
)

#Salvar
shap_path = os.path.join(REPORTS_DIR, "13_shap_feature_importance.png")
plt.savefig(shap_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()

print(f"✅ SHAP salvo com sucesso para o relatório em: {shap_path}")