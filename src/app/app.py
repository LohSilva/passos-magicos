import streamlit as st
from modulo import sistema_risco, painel_analitico
#Configuração da Página
st.set_page_config(
    page_title="Passos Mágicos - Risco de Evasão",
    page_icon="👨‍🎓",
    layout="wide"
)

#BARRA LATERAL  
st.sidebar.title("Navegação")
st.sidebar.markdown("Selecione a Seção:")

selecao = st.sidebar.radio(
    "Selecione a Seção:",  #O st.radio precisa de um label
    options=["Sistema de Risco", "Painel Analítico"],
    label_visibility="collapsed" #Esconde o label para ficar mais limpo
)

# --- ROTEAMENTO (Decidindo qual página mostrar) ---
if selecao == "Sistema de Risco":
    sistema_risco.run() #Chame a função run() do sistema

elif selecao == "Painel Analítico":
    painel_analitico.run()  #Chame a função run() do painel_analitico