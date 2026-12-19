FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements.txt requirements-cnn.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Real CNN (CPU torch). Disable with: --build-arg INSTALL_CNN=false
ARG INSTALL_CNN=true
RUN if [ "$INSTALL_CNN" = "true" ]; then \
      pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu ; fi
COPY app ./app
RUN mkdir -p data
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
