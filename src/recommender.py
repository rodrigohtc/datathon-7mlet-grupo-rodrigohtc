"""
Recomendador de oferta (canal x dia) — Etapa 5.

Carrega os modelos de propensão por braço (treinados na Etapa 4) e, dado o
contexto de um cliente, retorna a ação (braço) com maior probabilidade de
conversão estimada.
"""
from pathlib import Path
import pandas as pd
import joblib

# Caminho do artefato salvo na Etapa 4
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "recommender.joblib"

# Campos brutos esperados na entrada (antes do one-hot encoding)
NUMERIC_FIELDS = [
    "age", "campaign", "pdays", "previous",
    "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed",
]
# mapeia nome amigável (API) -> nome da coluna usada no treino
NUMERIC_MAP = {
    "emp_var_rate": "emp.var.rate", "cons_price_idx": "cons.price.idx",
    "cons_conf_idx": "cons.conf.idx", "nr_employed": "nr.employed",
}
CATEGORICAL_FIELDS = [
    "job", "marital", "education", "default", "housing", "loan", "month", "poutcome",
]


class Recommender:
    def __init__(self, model_path: Path = MODEL_PATH):
        artifact = joblib.load(model_path)
        self.arm_models = artifact["arm_models"]
        self.feature_cols = artifact["feature_cols"]
        self.arms = artifact["arms"]

    def _build_features(self, client: dict) -> pd.DataFrame:
        """Converte o dict do cliente em uma linha alinhada às colunas do treino."""
        row = {c: 0 for c in self.feature_cols}
        # numéricas
        for f in NUMERIC_FIELDS:
            col = NUMERIC_MAP.get(f, f)
            if col in row and client.get(f) is not None:
                row[col] = client[f]
        # categóricas -> one-hot (categoria base foi descartada no treino = fica tudo 0)
        for f in CATEGORICAL_FIELDS:
            val = client.get(f)
            if val is not None:
                col = f"{f}_{val}"
                if col in row:
                    row[col] = 1
        return pd.DataFrame([row], columns=self.feature_cols)

    def recommend(self, client: dict) -> dict:
        X = self._build_features(client)
        scores = {a: float(m.predict_proba(X)[0, 1]) for a, m in self.arm_models.items()}
        best = max(scores, key=scores.get)
        channel, day = [s.strip() for s in best.split("|")]
        ranking = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "oferta_recomendada": best,
            "canal": channel,
            "dia_semana": day,
            "prob_conversao": round(scores[best], 4),
            "ranking": [{"braco": a, "prob": round(p, 4)} for a, p in ranking],
        }


if __name__ == "__main__":
    rec = Recommender()
    exemplo = {
        "age": 30, "job": "student", "marital": "single", "education": "university.degree",
        "default": "no", "housing": "yes", "loan": "no", "month": "mar",
        "campaign": 1, "pdays": 999, "previous": 0, "poutcome": "success",
        "emp_var_rate": -1.8, "cons_price_idx": 92.9, "cons_conf_idx": -46.2,
        "euribor3m": 1.3, "nr_employed": 5099.0,
    }
    from pprint import pprint
    pprint(rec.recommend(exemplo))
