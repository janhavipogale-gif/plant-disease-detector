FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY models models
ENV PORT=7860
EXPOSE 7860
CMD gunicorn --chdir app -w 1 --threads 4 -b 0.0.0.0:$PORT app:app
