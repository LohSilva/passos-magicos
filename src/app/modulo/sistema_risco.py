import streamlit as st
import pandas as pd
import os
import joblib
import re

def run():
    st.title("Radar de Risco de Defasagem")
    st.markdown(
        """
        Este sistema estima a **probabilidade de aumento da defasagem educacional**
        no próximo ciclo, com base nos indicadores atuais do aluno.
        A leitura deve ser usada como apoio à decisão pedagógica.
        """
    )
    st.divider()

    #1. CAMINHOS
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    DATA_PATH = os.path.join(BASE_DIR, "data", "gold", "pede_passos_magicos_gold.csv")
    MODEL_PATH = os.path.join(BASE_DIR, "models", "modelo_risco_pipeline.joblib")

    @st.cache_data
    def load_data():
        return pd.read_csv(DATA_PATH)

    @st.cache_resource
    def load_model():
        return joblib.load(MODEL_PATH)

    try:
        df = load_data()
        modelo_salvo = load_model()
    except Exception as e:
        st.error(f"Erro ao carregar arquivos do sistema: {e}")
        return

    pipeline = modelo_salvo["pipeline"]
    limiar_alarme = modelo_salvo["limiar"]

    #2. PREPARAÇÃO
    df_2024 = df[df["Ano"] == 2024].copy()

    #Tratamento amigável de exibição
    if "Fase" in df_2024.columns:
        df_2024["Fase"] = df_2024["Fase"].astype("object")
    else:
        df_2024["Fase"] = None

    if "Fase Ideal" not in df_2024.columns:
        df_2024["Fase Ideal"] = None

    if "Delta_INDE" not in df_2024.columns:
        st.error("A base atual não possui a variável Delta_INDE. Atualize a camada gold.")
        return

    if "Aluno_Elite" not in df_2024.columns:
        df_2024["Aluno_Elite"] = (df_2024["INDE"] >= 8.0).astype(int)

    #Fase usada pelo modelo precisa continuar como string
    df_2024["Fase_modelo"] = df_2024["Fase"].fillna("Não informado").astype(str)

    features_modelo = [
        "IDA", "IEG", "IPS", "IPP", "IPV", "IAN", "INDE",
        "Idade", "Fase_modelo", "Aluno_Elite", "Delta_INDE"
    ]

    def extrair_numero_fase(valor):
        if pd.isna(valor):
            return None
        
        texto = str(valor).strip()
        
        # Caso venha como número simples: 1, 1.0, 2, 2.0...
        try:
            return int(float(texto))
        except ValueError:
            pass
        
        # Caso venha como texto: "Fase 1 (3° e 4° ano)"
        match = re.search(r'fase\s*(\d+)', texto, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        
        return None

    #3. SELEÇÃO DO ALUNO
    st.subheader("1. Seleção do aluno")
    lista_ras = sorted(df_2024["RA"].dropna().unique())
    ra_selecionado = st.selectbox("Selecione o Registro do Aluno (RA):", lista_ras)

    if not ra_selecionado:
        return

    aluno_real = df_2024[df_2024["RA"] == ra_selecionado].iloc[0]

    #4. VALIDAÇÃO DE DADOS
    tem_dados_faltantes = aluno_real[features_modelo].isnull().any()

    st.subheader("2. Resultado da análise")

    if tem_dados_faltantes:
        st.warning(
            "Este aluno possui indicadores pendentes ou não informados. "
            "O cálculo do risco exige um conjunto mínimo de dados para ser realizado com segurança."
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Engajamento (IEG)", f"{aluno_real['IEG']:.1f}" if pd.notna(aluno_real["IEG"]) else "Pendente")
        col2.metric("Acadêmico (IDA)", f"{aluno_real['IDA']:.1f}" if pd.notna(aluno_real["IDA"]) else "Pendente")
        col3.metric("Psicossocial (IPS)", f"{aluno_real['IPS']:.1f}" if pd.notna(aluno_real["IPS"]) else "Pendente")
        return

    #5. PREDIÇÃO
    X_aluno = pd.DataFrame([{
        "IDA": aluno_real["IDA"],
        "IEG": aluno_real["IEG"],
        "IPS": aluno_real["IPS"],
        "IPP": aluno_real["IPP"],
        "IPV": aluno_real["IPV"],
        "IAN": aluno_real["IAN"],
        "INDE": aluno_real["INDE"],
        "Idade": aluno_real["Idade"],
        "Fase_modelo": aluno_real["Fase_modelo"],
        "Aluno_Elite": aluno_real["Aluno_Elite"],
        "Delta_INDE": aluno_real["Delta_INDE"]
    }])

    #renomear para bater com o pipeline
    X_aluno.columns = [
        "IDA", "IEG", "IPS", "IPP", "IPV", "IAN", "INDE",
        "Idade", "Fase", "Aluno_Elite", "Delta_INDE"
    ]

    prob_atual = pipeline.predict_proba(X_aluno)[0, 1]

    #Faixas de risco
    if prob_atual < 0.30:
        faixa = "Baixo risco"
        box_fn = st.success
    elif prob_atual < 0.60:
        faixa = "Risco moderado"
        box_fn = st.warning
    else:
        faixa = "Alto risco"
        box_fn = st.error

    box_fn(f"**{faixa}** de aumento da defasagem no próximo ciclo.")
    st.metric("Probabilidade estimada", f"{prob_atual * 100:.1f}%")

    st.divider()

    #6. INDICADORES ATUAIS
    st.subheader("3. Indicadores atuais do aluno")

    #Exibição amigável
    fase_display = aluno_real["Fase"] if pd.notna(aluno_real["Fase"]) else "Não informado"
    fase_ideal_display = aluno_real["Fase Ideal"] if pd.notna(aluno_real["Fase Ideal"]) else "Não informado"

    fase_atual_num = extrair_numero_fase(aluno_real["Fase"])
    fase_ideal_num = extrair_numero_fase(aluno_real["Fase Ideal"])

    #BLOCO 1: Acadêmico e engajamento
    with st.container(border=True):
        st.markdown("#### Desempenho e engajamento")

        c1, c2, c3 = st.columns(3)
        c1.metric("Engajamento (IEG)", f"{aluno_real['IEG']:.1f}")
        c2.metric("Acadêmico (IDA)", f"{aluno_real['IDA']:.1f}")
        c3.metric("INDE atual", f"{aluno_real['INDE']:.1f}")

        c4, c5, c6 = st.columns(3)
        c4.metric("Indicador de Adequação (IAN)", f"{aluno_real['IAN']:.1f}")
        c5.metric("Ponto de Virada (IPV)", f"{aluno_real['IPV']:.1f}")
        c6.metric("Psicossocial (IPS)", f"{aluno_real['IPS']:.1f}")

    st.write("")

    #BLOCO 2: Contexto e trajetória
    with st.container(border=True):
        st.markdown("#### Contexto e trajetória")

        c7, c8, c9 = st.columns(3)
        c7.metric("Idade", int(aluno_real["Idade"]))
        c8.metric("Fase atual", fase_display)
        c9.metric("Fase ideal", fase_ideal_display)

        c10, c11 = st.columns(2)
        c10.metric("Variação recente do INDE", f"{aluno_real['Delta_INDE']:.2f}")
        c11.metric("Perfil de excelência", "Sim" if aluno_real["Aluno_Elite"] == 1 else "Não")

    st.write("")

    #BLOCO 3: Leitura complementar
    with st.container(border=True):
        st.markdown("#### Leitura complementar")

        if fase_atual_num is not None and fase_ideal_num is not None:
            if fase_atual_num == fase_ideal_num:
                st.success("O aluno está na fase esperada para sua trajetória.")
            else:
                st.warning("A fase atual do aluno está diferente da fase ideal informada.")
        else:
            st.info("A comparação entre fase atual e fase ideal não está disponível para este aluno.")

    st.divider()

    #7. INTERPRETAÇÃO
    st.subheader("4. Interpretação dos padrões de risco")

    explicacoes = []

    #Ajuste de tom proporcional ao risco
    if prob_atual < 0.30:
        prefixo = "ponto de atenção"
        resumo_final = (
            "Embora o risco estimado esteja em nível baixo no cenário atual, alguns indicadores "
            "merecem monitoramento por poderem sinalizar vulnerabilidades futuras."
        )
    elif prob_atual < 0.60:
        prefixo = "sinal de vulnerabilidade"
        resumo_final = (
            "O conjunto de indicadores sugere atenção moderada, pois alguns fatores podem contribuir "
            "para aumento da defasagem se persistirem no próximo ciclo."
        )
    else:
        prefixo = "fator de risco relevante"
        resumo_final = (
            "O conjunto de indicadores reforça um cenário de maior risco e sugere necessidade de "
            "acompanhamento pedagógico mais próximo."
        )

    if aluno_real["Idade"] >= 16:
        explicacoes.append(
            f"A idade aparece como um {prefixo}, pois em fases mais avançadas o risco estrutural de defasagem tende a aumentar."
        )

    if aluno_real["IAN"] < 5:
        explicacoes.append(
            f"O indicador de adequação (IAN) está abaixo do ideal e representa um {prefixo} para a progressão do aluno."
        )

    if aluno_real["IPV"] < 5:
        explicacoes.append(
            f"O ponto de virada (IPV) está baixo e funciona como {prefixo}, indicando menor capacidade de recuperação e manutenção do desempenho."
        )

    if aluno_real["IDA"] < 5:
        explicacoes.append(
            f"O desempenho acadêmico (IDA) está abaixo do ideal e aparece como {prefixo} para o acompanhamento pedagógico."
        )

    if aluno_real["IPS"] < 5:
        explicacoes.append(
            f"O indicador psicossocial (IPS) está abaixo do ideal e sugere um {prefixo} na trajetória escolar."
        )

    if aluno_real["IEG"] < 5:
        explicacoes.append(
            f"O engajamento (IEG) está abaixo do esperado e representa um {prefixo}, reduzindo a consistência nas atividades."
        )

    if aluno_real["Delta_INDE"] < 0:
        explicacoes.append(
            f"A variação recente do INDE é negativa, o que funciona como {prefixo} ao indicar piora recente no desempenho."
        )

    #Interpretação da fase APENAS se houver desalinhamento real
    if fase_atual_num is not None and fase_ideal_num is not None:
        if fase_atual_num != fase_ideal_num:
            explicacoes.append(
                "A fase atual do aluno está diferente da fase ideal informada, o que pode indicar desalinhamento na trajetória escolar."
            )

    if not explicacoes:
        explicacoes.append(
            "Os indicadores do aluno estão relativamente equilibrados no cenário atual, o que ajuda a explicar a menor probabilidade de risco."
        )

    st.write(resumo_final)
    for item in explicacoes:
        st.write(f"- {item}")

    st.info(
        "Esta análise é baseada em padrões aprendidos pelo modelo a partir do histórico dos alunos. "
        "Ela deve ser usada como apoio à decisão pedagógica, e não como diagnóstico definitivo."
    )