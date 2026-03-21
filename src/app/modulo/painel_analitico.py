import streamlit as st
import pandas as pd
import os
from PIL import Image

def run():
    st.title("Visão Analítica - Passos Mágicos")
    st.markdown(
        """
        Este painel apresenta os principais padrões associados ao risco de aumento da defasagem educacional
        e como o modelo de machine learning utiliza esses sinais para apoiar a tomada de decisão pedagógica.
        """
    )
    st.divider()

    # =========================
    # Caminhos
    # =========================
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    DATA_PATH = os.path.join(BASE_DIR, "data", "gold", "pede_passos_magicos_gold.csv")
    FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")

    def carregar_imagem(nome_arquivo):
        caminho = os.path.join(FIGURES_DIR, nome_arquivo)
        try:
            return Image.open(caminho)
        except:
            return None

    # =========================
    # Carga da base
    # =========================
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        st.error(f"Erro ao carregar a base de dados: {e}")
        return

    # =========================
    # KPIs do topo
    # =========================
    # Ajuste o nome da coluna target se estiver salvo na gold
    total_alunos = df["RA"].nunique() if "RA" in df.columns else len(df)

    # Caso você tenha criado essas colunas na análise/treino, adapte aqui
    percentual_risco = 39.7
    recall_modelo = 84.3

    st.subheader("Panorama Geral")

    col1, col2, col3 = st.columns(3)
    col1.metric("Alunos analisados", f"{total_alunos}")
    col2.metric("Alunos em risco na base", f"{percentual_risco:.1f}%")
    col3.metric("Recall do modelo", f"{recall_modelo:.1f}%")

    st.caption(
        "Os indicadores acima resumem o universo analisado, a proporção de alunos classificados como em risco "
        "e a capacidade do modelo em identificar corretamente os casos de aumento da defasagem."
    )

    st.divider()

    # =========================
    # O QUE OS DADOS MOSTRAM
    # =========================
    st.header("O que os dados mostram")
    st.write(
        "A análise histórica dos alunos revela padrões consistentes que ajudam a explicar por que alguns mantêm "
        "sua trajetória esperada enquanto outros apresentam aumento da defasagem. Abaixo estão os principais fatores identificados."
    )

    # Engajamento
    st.subheader("Engajamento é um fator importante para reduzir vulnerabilidade")
    st.write(
        "Os dados mostram uma relação positiva entre o nível de engajamento do aluno e seus indicadores acadêmicos. "
        "Alunos mais consistentes nas atividades tendem a apresentar melhor desempenho e maior estabilidade ao longo do tempo."
    )
    st.write(
        "Isso sugere que o engajamento funciona como fator de proteção, reduzindo a chance de piora na trajetória escolar."
    )

    img_negocio = carregar_imagem("04_relacao_ieg_ida_ipv.png")
    if img_negocio:
        st.image(img_negocio, use_container_width=True)

    st.caption(
        "A relação entre engajamento e desempenho reforça que a participação contínua nas atividades "
        "está associada a melhores resultados acadêmicos."
    )

    st.divider()

    # Idade / transição
    st.subheader("Idade e transição escolar aumentam o risco estrutural")
    st.write(
        "A idade aparece como um dos fatores mais relevantes no modelo, indicando que alunos em etapas mais avançadas "
        "da trajetória podem enfrentar maior pressão para manter o ritmo esperado."
    )
    st.write(
        "Esse efeito não significa que a idade cause a defasagem por si só, mas que ela funciona como um sinal estrutural "
        "de maior vulnerabilidade quando combinada com outros indicadores."
    )

    st.info(
        "Momentos de transição escolar e de avanço etário tendem a exigir acompanhamento mais próximo."
    )

    st.divider()

    # Histórico / trajetória
    st.subheader("A trajetória recente do aluno também importa")
    st.write(
        "Além do desempenho atual, o modelo considera sinais de trajetória, como a variação recente do INDE. "
        "Oscilações negativas podem indicar fragilidade na manutenção do progresso educacional."
    )
    st.write(
        "Isso reforça que o risco não é explicado por um único indicador, mas pelo conjunto de sinais que o aluno apresenta ao longo do tempo."
    )

    st.warning(
        "A piora recente em indicadores de desempenho pode funcionar como sinal de atenção, mesmo quando o aluno ainda não apresenta defasagem elevada."
    )

    st.divider()

    # =========================
    # COMO O MODELO IDENTIFICA RISCO
    # =========================
    st.header("Como o modelo identifica risco")
    st.write(
        "Com base nesses padrões, foi desenvolvido um modelo preditivo capaz de estimar a probabilidade "
        "de um aluno apresentar aumento da defasagem no próximo ciclo."
    )
    st.write(
        "O objetivo do modelo não é substituir a análise pedagógica, mas apoiar a priorização dos casos "
        "que merecem maior atenção."
    )

    st.subheader("Desempenho do modelo")
    st.write(
        "A matriz de confusão mostra como o modelo se comporta ao classificar alunos em risco e sem risco."
    )
    st.write(
        "O modelo foi calibrado para priorizar a identificação dos alunos que realmente apresentam risco de aumento da defasagem, "
        "mesmo que isso gere alguns alertas adicionais."
    )

    img_cm = carregar_imagem("12_matriz_confusao_defasagem.png")
    if img_cm:
        st.image(img_cm, use_container_width=True)
    else:
        st.warning("Imagem da matriz de confusão não encontrada.")

    st.caption(
        "Na prática, isso significa que o sistema prefere sinalizar alguns casos extras a deixar de identificar alunos que precisam de atenção."
    )

    st.info(
        "No contexto pedagógico, é mais seguro acompanhar alguns casos adicionais do que deixar passar alunos que realmente estão em risco."
    )

    st.divider()

    # =========================
    # O QUE MAIS INFLUENCIA O RISCO
    # =========================
    st.header("O que mais influencia o risco")
    st.write(
        "O gráfico abaixo mostra quais variáveis têm maior peso na decisão do modelo ao identificar risco de aumento da defasagem."
    )
    st.write(
        "Os resultados mostram que idade, adaptação (IAN), ponto de virada (IPV) e desempenho acadêmico (IDA) "
        "são alguns dos fatores mais relevantes para a leitura de risco."
    )

    img_shap = carregar_imagem("13_shap_feature_importance.png")
    if img_shap:
        st.image(img_shap, use_container_width=True)
    else:
        st.warning("Imagem do SHAP não encontrada.")

    st.caption(
        "Isso reforça que o risco é determinado por uma combinação de contexto, trajetória e desempenho, "
        "e não por um único indicador isolado."
    )

    st.success(
        "O modelo não se baseia em regras arbitrárias: ele aprende padrões presentes no histórico dos alunos e os utiliza para estimar o risco futuro."
    )