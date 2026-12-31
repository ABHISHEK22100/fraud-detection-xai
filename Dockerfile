FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY artifacts ./artifacts
COPY .streamlit ./.streamlit

RUN pip install --no-cache-dir -e .

EXPOSE 8501 8000

CMD ["streamlit", "run", "src/fraud_xai/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
