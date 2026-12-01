# Data Cleaning Agent: Streamlit app in a container
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VERSION=1.8.4 \
    POETRY_VIRTUALENVS_CREATE=false \
    PORT=8501

WORKDIR /app

# Install dependencies first, so code changes don't reinstall them
RUN pip install --no-cache-dir "poetry==${POETRY_VERSION}"
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction --no-ansi

# App code and sample data
COPY data_cleaning_agent ./data_cleaning_agent
COPY app.py README.md ./
COPY data ./data

# Run as a normal user, not root
RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /app
USER appuser

EXPOSE 8501

# The OpenAI key is passed in at run time, never baked into the image.
# Render (and other hosts) set PORT; locally it defaults to 8501.
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
