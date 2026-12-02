
FROM python:3.14-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    flask \
    flask-cors \
    pandas \
    numpy \
    scikit-learn \
    xgboost \
    lightgbm \
    joblib

# Preserve the backend folder structure
COPY backend/ ./backend/

# Copy dataset and analysis outputs
COPY data/ ./data/
COPY outputs/ ./outputs/

EXPOSE 5000

CMD ["python", "backend/app.py"]
