# 🚀 Passos Mágicos - Sistema Preditivo de Risco Educacional

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fiap-datathon-fase-5.streamlit.app/)

Este projeto foi desenvolvido para a **Associação Passos Mágicos** com o objetivo de atuar como um radar de prevenção. Utilizando Machine Learning, o sistema identifica antecipadamente alunos com alto risco de aumento da defasagem educacional, permitindo que a ONG atue de forma preventiva e não apenas reativa.

## 🎯 Impacto e Resultados
* **Eficácia Preditiva:** O modelo obteve **84% de Recall**, priorizando a identificação correta de alunos em risco para não deixar ninguém para trás (75 resgates bem-sucedidos no teste).
* **Transparência (SHAP):** Uso de explicabilidade de IA para mostrar aos professores *o porquê* do risco (ex: inércia de notas, queda de engajamento), suportando a decisão pedagógica.
* **Produto Final:** Um dashboard interativo onde a equipe pode acompanhar a probabilidade de risco individual de cada aluno.

## 🏗️ Arquitetura do Projeto

O projeto foi construído com foco em escalabilidade e boas práticas de Engenharia de Dados e MLOps:
1. **Arquitetura Medalhão (Dados):** Fluxo estruturado em camadas `Bronze` (Brutos), `Silver` (Tratados) e `Gold` (Feature Engineering e ML).
2. **Modularização (Código):** Separação clara entre os pipelines de tratamento, treinamento (`src/models`) e a interface do usuário (`src/app`).

## 🛠️ Tecnologias Utilizadas
* **Linguagem:** Python 3.11
* **Machine Learning:** XGBoost, Scikit-Learn
* **Explicabilidade de IA:** SHAP Values
* **Interface Visual (Dashboard):** Streamlit
* **Deploy e Conteinerização:** Streamlit Community Cloud e Docker

## 🚀 Como Executar o Projeto

### Opção 1: Rodando via Docker (Recomendado / Produção)
Para rodar o sistema em um ambiente totalmente isolado e livre de conflitos de versão:

1. Clone este repositório:
```bash
git clone [https://github.com/LohSilva/passos-magicos](https://github.com/LohSilva/passos-magicos)
cd passos-magicos

2. Construa a imagem Docker:
docker build -t passos_magicos .

3. Execute o contêiner:
docker run -p 8501:8501 passos_magicos

4. Acesse no seu navegador: http://localhost:8501
```

### Opção 2: Rodando Localmente (Desenvolvimento)
```bash
1. Clone este repositório e entre na pasta do projeto.
2. Crie um ambiente virtual e ative-o.
3. Instale as dependências rigorosamente mapeadas:
 pip install -r requirements.txt
4. Execute a aplicação:
 streamlit run src/app/app.py
```

## 📌 Conclusão

Ao antecipar o risco de defasagem, a tecnologia deixa de ser apenas uma ferramenta de registro passivo e passa a ser uma aliada ativa na garantia do futuro de centenas de jovens. O modelo não substitui o olhar humano do professor; pelo contrário, ele direciona esse olhar para onde ele é mais urgente.

### 🚀 Próximos Passos (Roadmap)
Como o projeto foi construído em uma arquitetura modular, ele está pronto para receber melhorias futuras, tais como:
* **Integração Contínua:** Conexão direta via API com o banco de dados (ERP/LMS) da ONG para atualização em tempo real.
* **Análise de Sentimento (NLP):** Incorporar as anotações textuais e relatórios descritivos dos psicólogos e pedagogos como *features* do modelo preditivo.
* **Sistema de Recomendação:** Sugerir trilhas de aprendizado ou intervenções específicas baseadas no perfil do aluno em risco.

---