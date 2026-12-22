FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -m pip check

COPY backend/main.py backend/config.py backend/chatbot.py backend/portfolio.py ./backend/
COPY data/about.txt data/experience.txt data/skills.txt data/projects.json ./data/
COPY frontend/index.html frontend/projects.html frontend/project-card.html \
     frontend/styles.css frontend/app.js frontend/favicon.svg ./frontend/

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=4s --start-period=10s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-server-header", "--limit-concurrency", "64"]
