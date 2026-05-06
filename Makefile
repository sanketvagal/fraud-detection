.PHONY: install lint test train save api dashboard docker clean

install:
	pip install numpy pandas scikit-learn xgboost torch scipy \
		fastapi uvicorn pydantic joblib mlflow optuna \
		streamlit plotly black ruff pytest httpx

lint:
	ruff check src/ tests/ --select E,W,F --ignore E501
	black --check src/ tests/ --line-length 100

format:
	black src/ tests/ --line-length 100

test:
	PYTHONPATH=. pytest tests/ -v

train:
	PYTHONPATH=. python src/train.py

save:
	PYTHONPATH=. python src/save_model.py

api:
	PYTHONPATH=. uvicorn src.api.app:app --reload --port 8000

dashboard:
	PYTHONPATH=. streamlit run src/dashboard/app.py

monitor:
	PYTHONPATH=. python src/monitor.py

docker:
	docker-compose up --build

clean:
	rm -rf mlruns/ __pycache__ .pytest_cache models/*.joblib