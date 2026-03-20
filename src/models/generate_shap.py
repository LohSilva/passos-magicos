import os
import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt

print("--- Gerando o SHAP para a Versão 5 (Fundo Claro) ---")

#Caminhos
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) 
caminho_modelo = os.path.join(project_root, "models", "modelo_risco_pipeline.joblib")
caminho_dados = os.path.join(project_root, "data", "gold", "pede_passos_magicos_gold.csv")
REPORTS_DIR = os.path.join(project_root, "reports", "figures")

#Carga do Modelo e Dados
modelo_salvo = joblib.load(caminho_modelo)
pipeline = modelo_salvo['pipeline']
modelo_xgb = pipeline.named_steps['model']
preprocessor = pipeline.named_steps['preprocessor']

df = pd.read_csv(caminho_dados)

#Recriando exatamente o tratamento dos dados para o SHAP
cols_indicadores = ['IDA', 'IEG', 'IPS', 'IPP', 'IPV', 'IAN', 'INDE']
cols_contexto = ['Fase', 'Idade']

df_ml = df[['RA', 'Ano'] + cols_indicadores + cols_contexto].copy().dropna()
df_ml['Fase'] = df_ml['Fase'].astype(str)
df_ml = df_ml.sort_values(['RA', 'Ano'])

df_ml['Delta_INDE'] = df_ml.groupby('RA')['INDE'].diff().fillna(0)
df_ml['INDE_Proximo_Ano'] = df_ml.groupby('RA')['INDE'].shift(-1)
df_ml = df_ml.dropna(subset=['INDE_Proximo_Ano'])

df_ml['Aluno_Elite'] = (df_ml['INDE'] >= 8.0).astype(int)      

features_finais = cols_indicadores + ['Idade', 'Fase', 'Aluno_Elite', 'Delta_INDE']
X = df_ml[features_finais]

#Transformação e SHAP
X_transformado = preprocessor.transform(X)
nomes_features = preprocessor.get_feature_names_out()
X_shap = pd.DataFrame(X_transformado, columns=nomes_features)

print("Calculando o SHAP (pode levar alguns segundos)...")
explainer = shap.TreeExplainer(modelo_xgb)
shap_values = explainer.shap_values(X_shap)

#Voltamos para o estilo padrão claro do Matplotlib
plt.style.use('default') 
plt.figure(figsize=(10, 6))

#Título com cor escura para facilitar a leitura
plt.title('Raio-X do Modelo: O que mais impacta a previsão de Risco?', fontsize=14, pad=20, color='#333333', fontweight='bold')

#Gerando o gráfico com um azul mais elegante
shap.summary_plot(shap_values, X_shap, plot_type="bar", color='#2980b9', show=False)

#Salvando com fundo branco garantido
shap_path = os.path.join(REPORTS_DIR, '13_shap_feature_importance.png')
plt.savefig(shap_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"✅ SHAP salvo com sucesso para o relatório em: {shap_path}")