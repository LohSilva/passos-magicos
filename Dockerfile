#Usa uma imagem oficial do Python
FROM python:3.11-slim

#Definição do diretório onde as coisas vão acontecer dentro do container
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

#Instala dependências de sistema para o XGBoost e outras libs funcionarem
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

#Copia o arquivo de requisitos e instala as bibliotecas

RUN pip install --upgrade pip


#Copia todas as suas pastas (data, models, src, etc) para dentro do /app
COPY . .

#Expõe a porta que o Streamlit usa
EXPOSE 8501

#Comando para rodar o app
CMD ["streamlit", "run", "src/app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]