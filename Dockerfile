FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/ ./
RUN npm install && npm run build
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake zlib1g-dev git libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=frontend /build/dist /app/frontend/dist
EXPOSE 8001
CMD ["python","-m","uvicorn","app.main:app","--app-dir","backend","--host","0.0.0.0","--port","8001","--workers","1"]
