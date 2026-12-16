FROM python:3.12-slim
RUN pip install --no-cache-dir pymodbus==3.8.6 questdb==6.1.0
WORKDIR /app
COPY tables.py adapter.py ./
CMD ["python", "-u", "adapter.py"]
