#  Passos Mágicos - Sistema Preditivo de Risco Educacional

Este projeto foi desenvolvido para a **Associação Passos Mágicos** com o objetivo de atuar como um radar de prevenção. Utilizando Machine Learning, o sistema identifica antecipadamente alunos com alto risco de queda severa de rendimento escolar ou evasão.

## 🏗️ Arquitetura do Projeto

O projeto foi construído com foco em escalabilidade e MLOps, dividido em dois pilares:
1. **Arquitetura Medalhão (Dados):** Fluxo de dados estruturado em camadas `Bronze` (Brutos), `Silver` (Tratados) e `Gold` (Feature Engineering e ML).
2. **Modularização (Código):** Separação clara entre os pipelines de treinamento (`src/models`) e a interface do usuário (`src/app`).

## 🛠️ Tecnologias Utilizadas
* **Linguagem:** Python 3.11
* **Machine Learning:** XGBoost, Scikit-Learn
* **Explicabilidade de IA:** SHAP Values
* **Interface Visual (Dashboard):** Streamlit, Plotly
* **Deploy e Ambiente:** Docker

## 🚀 Como Executar o Projeto

### Opção 1: Rodando Localmente (Desenvolvimento)
1. Clone este repositório: `git clone https://github.com/seu-usuario/passos-magicos.git`
2. Instale as dependências: `pip install -r requirements.txt`
3. Execute a aplicação: `streamlit run src/app/app.py`

### Opção 2: Rodando via Docker (Produção)
*(Em breve - Detalhes de build e run do container)*

---
*Desenvolvido com 💜 para transformar a educação.*

