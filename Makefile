.PHONY: install data outliers features train reps pipeline predict test lint format api app docker clean

PY ?= python
SAMPLE = data/raw/MetaMotion/B-squat-medium1-rpe9_MetaWear_2019-01-11T17.09.32.694_C42732BE255C

install:            ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

data:               ## stage 1: raw CSVs -> 01_data_processed.pkl
	$(PY) -m src.pipeline.run_pipeline --stages data
outliers:           ## stage 2: Chauvenet outlier removal
	$(PY) -m src.pipeline.run_pipeline --stages outliers
features:           ## stage 3: feature engineering
	$(PY) -m src.pipeline.run_pipeline --stages features
train:              ## stage 4: model selection + training
	$(PY) -m src.pipeline.run_pipeline --stages train
reps:               ## stage 5: rep counting tuning + evaluation
	$(PY) -m src.pipeline.run_pipeline --stages reps
pipeline:           ## run every stage end to end
	$(PY) -m src.pipeline.run_pipeline

predict:            ## example prediction on a sample recording
	$(PY) -m src.models.predict_model --acc $(SAMPLE)_Accelerometer_12.500Hz_1.4.4.csv --gyr $(SAMPLE)_Gyroscope_25.000Hz_1.4.4.csv

test:
	$(PY) -m pytest
lint:
	ruff check . && ruff format --check .
format:
	ruff format . && ruff check --fix .

api:                ## REST API on http://localhost:8000/docs
	uvicorn api.main:app --reload --port 8000
app:                ## Streamlit demo on http://localhost:8501
	streamlit run app/streamlit_app.py

docker:             ## build image (trains the model during build) and start API + demo
	docker compose up --build

clean:
	rm -rf data/interim/*.pkl models/*.joblib reports/metrics .pytest_cache .ruff_cache
