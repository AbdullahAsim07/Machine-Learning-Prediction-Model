FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /project/app

# Create non-root user
RUN useradd --create-home --uid 10001 appuser

# Install required runtime dependencies
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url https://pypi.org/simple \
    --timeout 120 --retries 8 --only-binary=:all: \
    streamlit==1.69.0 \
    numpy==2.5.5 \
    pandas==3.1.2 \
    scikit-learn==1.9.1 \
    scipy==1.18.1 \
    joblib==1.6.0 \
    threadpoolctl==3.8.0 \
    && python -m pip check

# Copy frontend and backend
COPY --chown=appuser app/main.py app/prediction_helper.py ./

# Copy trained model
ARG MODEL_PATH=app/artifacts/model_data.joblib
COPY --chown=appuser ${MODEL_PATH} ./artifacts/model_data.joblib

USER appuser

# Test model prediction during build
RUN python -c "import streamlit; from prediction_helper import predict; \
    p, score, rating = predict(28, 1200000, 2560000, 36, 20, 30, 30, 2, 'Owned', 'Education', 'Unsecured'); \
    assert 0 <= p <= 1 and 300 <= score <= 900 and rating in ('Poor', 'Average', 'Good', 'Excellent')"

EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/_stcore/health', timeout=3).close()"

# Start Streamlit application
CMD ["sh", "-c", "exec python -m streamlit run main.py --server.address=0.0.0.0 --server.port=\"$PORT\" --server.headless=true --browser.gatherUsageStats=false"]