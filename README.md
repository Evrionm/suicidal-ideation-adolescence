# Suicidal Ideation in Adolescence

This repository contains the public analysis code for a study of psychosocial and school-related factors associated with suicidal ideation among Korean adolescents.

## Data Access

The survey data are not redistributed in this repository. The original survey file can be requested through MDIS:

https://mdis.mods.go.kr/index.do

## Reproducible Workflow

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python run_all.py
```

The command regenerates processed data, result tables, and figures in this folder.

## Repository Contents

- `preprocess.py`: sample restriction, missing-code handling, composite variables, and English analysis dataset creation.
- `analysis.py`: ordinal logistic regression and gender comparisons.
- `figures.py`: manuscript figure generation.
- `run_all.py`: pipeline entry point.
