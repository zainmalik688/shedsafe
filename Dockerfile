# One image for the master and the workers; docker-compose.yml picks the command.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --root-user-action=ignore -r requirements.txt
COPY master/ master/
COPY worker/ worker/
COPY simulator/ simulator/
