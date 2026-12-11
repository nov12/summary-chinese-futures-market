ARG PYTHON_VER=3.12
FROM python:${PYTHON_VER}-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
COPY web ./web

WORKDIR /workdir
VOLUME /workdir
CMD ["python", "/app/main.py"]
