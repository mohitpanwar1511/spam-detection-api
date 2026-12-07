FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --default-timeout=300 --retries 10 -r requirements.txt

RUN python -m nltk.downloader -d /usr/share/nltk_data stopwords
ENV NLTK_DATA=/usr/share/nltk_data

COPY app.py .
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]