.PHONY: install test eval api ui db docker
install:
	pip install -r requirements.txt
test:
	python -m pytest
eval:
	python scripts/evaluate.py --split dev
	python scripts/evaluate.py --split test
api:
	uvicorn agent.api:app --app-dir src --reload
ui:
	streamlit run app/streamlit_app.py
db:
	python scripts/build_db.py
docker:
	docker compose up --build
