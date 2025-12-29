# Child Rights Mainstreaming – Streamlit Package

This folder contains a self-contained Streamlit application that ingests CPD, COAR,
and Policy Excel files and generates CSV outputs matching the schema used in the
Child Rights Mainstreaming analysis.

## Run
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Notes
- Analytical settings are locked in config.yaml
- Dimension keyword libraries are defined in dimensions_keywords.json
- Replace the keyword lists with the exact legacy lists to reproduce historical results
