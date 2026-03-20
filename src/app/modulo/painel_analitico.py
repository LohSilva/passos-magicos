import streamlit as st
import pandas as pd
import os
from PIL import Image

def run():
    st.title("Visão Analítica - Passos Mágicos")
    st.markdown("Síntese dos indicadores de sucesso dos alunos e o desempenho do nosso radar de prevenção de evasão.")
    st.divider()

    #Configurações de caminhos 
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    DATA_PATH = os.path.join(BASE_DIR, "data", "gold", "pede_passos_magicos_gold.csv")
    FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")

    def carregar_imagem(nome_arquivo):
        caminho = os.path.join(FIGURES_DIR, nome_arquivo)
        try:
            return Image.open(caminho)
        except:
            return None

    #Cards com KPIs no topo
    try:
        df = pd.read_csv(DATA_PATH)
        alunos_2024 = len(df[df['Ano'] == 2024])
    except:
        alunos_2024 = "1156"

    st.subheader("Panorama Geral")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Alunos Ativos (Último Ciclo)", value=f"{alunos_2024}", delta="Base Consolidada")
    with col2:
        st.metric(label="Evolução Histórica Geral", value="55.1%", delta="Alunos com crescimento de nota", delta_color="normal")
    with col3:
        st.metric(label="Métrica de Prevenção (Radar da IA)", value="~65%", delta="Alunos em risco resgatados antecipadamente", delta_color="normal")

    st.write("") 

    #Abas executivas para insights de negócio e inteligência do modelo
    tab1, tab2 = st.tabs(["📊 Descobertas de Negócio", "🤖 Inteligência do Modelo"])

    #Aba 1: Regras de Negócio
    with tab1:
        st.markdown("### Os 4 Pilares do Desempenho Escolar")
        st.write("Nossa análise histórica dos dados revelou regras de negócio claras que ditam o sucesso ou a queda de um aluno. Essas regras embasam nossa Inteligência Artificial:")

        st.markdown("---")
        
        col1_neg, col2_neg = st.columns(2)
        
        with col1_neg:
            st.success("**1. A Força do Engajamento (A Disciplina Vence o Talento)**")
            st.write("Nosso gráfico prova: a entrega consistente de tarefas (IEG) é o maior motor de sucesso na ONG. Alunos brilhantes que não se engajam raramente chegam ao topo (Nível Topázio).")
            
            st.warning("**2. O Choque de Realidade (Fase e Idade)**")
            st.write("O perigo mora nas transições. Entrar no Ensino Médio ou chegar na idade de buscar o primeiro emprego tira o foco do aluno. A I.A. enxerga essas idades como momentos de alerta máximo.")

        with col2_neg:
            st.error("**3. A Bola de Neve (A Inércia Escolar)**")
            st.write("Uma nota não despenca do dia para a noite. Alunos que apresentaram uma leve piora no ano passado têm chances altíssimas de sofrer uma queda grave agora. O histórico avisa antes do desastre acontecer.")
            
            st.info("**4. A Ilusão da Autoavaliação (Cuidado com o IAA)**")
            st.write("O que o aluno acha de si mesmo quase nunca bate com a realidade. Alunos com notas baixas tendem a se superestimar, enquanto os excelentes sofrem de 'Síndrome do Impostor'. Por isso, nossa inteligência foca nos fatos, não nas percepções.")
        
        #Espaço opcional para colocar a imagem de dispersão do negócio, se quiser ilustrar
        img_negocio = carregar_imagem("04_relacao_ieg_ida_ipv.png")
        if img_negocio:
            st.image(img_negocio, caption="Gráfico: A correlação entre Engajamento e Nota Real", use_container_width=True)

    
    #Aba2: Modelo
    with tab2:
        st.markdown("### Como funciona o nosso Radar de Risco?")
        st.write("O objetivo da nossa I.A. não é adivinhar notas com perfeição matemática, mas atuar como um **Sistema de Alerta Antecipado**. Nós otimizamos o modelo para não deixar nenhum aluno em risco real passar despercebido.")
        
        st.markdown("---")
        
        #Explicando a Métrica (Recall de forma simples)
        st.markdown("#### A Métrica de Confiabilidade: Foco na Prevenção")
        st.write("No contexto da ONG, errar avisando que um aluno precisa de ajuda (quando ele não precisava) custa apenas cinco minutos de conversa. Mas errar ignorando um aluno que estava caindo custa o futuro dele.")
        st.info("**Resultado:** Nosso modelo entrega uma taxa de prevenção altíssima, **capturando a grande maioria das quedas severas com um ano de antecedência**, permitindo que a equipe pedagógica atue de forma proativa.")
        
        st.write("")
        
        #Imagens Lado a Lado (Matriz e SHAP)
        col_matriz, col_shap = st.columns(2)
        
        with col_matriz:
            st.markdown("**Visão de Acertos e Erros (Matriz de Confusão)**")
            img_cm = carregar_imagem("05_matriz_confusao_risco.png")
            if img_cm:
                st.image(img_cm, use_container_width=True)
            else:
                st.warning("Coloque '05_matriz_confusao_risco.png' na pasta reports/figures/")
                
            st.caption("*Leitura:* O quadrante inferior direito mostra os alunos salvos com sucesso. O quadrante superior direito mostra os 'alarmes preventivos' (alunos sinalizados para acompanhamento por precaução).")

        with col_shap:
            st.markdown("**O que a I.A. analisa? (Raio-X do Modelo)**")
            img_shap = carregar_imagem("13_shap_feature_importance.png")
            if img_shap:
                st.image(img_shap, use_container_width=True)
            else:
                st.warning("Coloque '13_shap_feature_importance.png' na pasta reports/figures/")
                
            st.caption("*Leitura:* A I.A. confirma as regras de negócio. O nível atual (INDE e IDA), a Idade e a Inércia Histórica são os fatores mais vigiados pelo radar.")