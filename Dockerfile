FROM node:22-bookworm-slim AS client
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 libgomp1 perl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt extras.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r extras.txt
COPY download.sh download-yolo.sh ./
RUN sh download.sh && sh download-yolo.sh
COPY *.py ./
COPY docs/a40-input.mp4 docs/a40-input.mp4
COPY --from=client /web/dist web/dist
RUN useradd -m studio && mkdir -p results && chown studio results
USER studio
EXPOSE 8010
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8010"]
