"""
API de recomendação de oferta — Etapa 5 (Datathon 7MLET).

Recebe os dados de um cliente e retorna a melhor ação (canal x dia da semana)
segundo o recomendador contextual treinado na Etapa 4.

Executar:
    uvicorn src.app:app --reload
Documentação interativa: http://127.0.0.1:8000/docs
"""
from typing import Literal, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .recommender import Recommender

app = FastAPI(
    title="Recomendador de Oferta — Datathon 7MLET",
    description="Multi-armed bandit contextual: retorna o melhor canal x dia para abordar o cliente.",
    version="1.0.0",
)

# Carrega o modelo uma vez no startup
recommender = Recommender()


class Cliente(BaseModel):
    age: int = Field(..., example=30, description="Idade")
    job: str = Field(..., example="student")
    marital: str = Field(..., example="single")
    education: str = Field(..., example="university.degree")
    default: Literal["no", "yes", "unknown"] = Field("no", example="no")
    housing: Literal["no", "yes", "unknown"] = Field("no", example="yes")
    loan: Literal["no", "yes", "unknown"] = Field("no", example="no")
    month: str = Field(..., example="mar")
    campaign: int = Field(1, example=1, description="Nº de contatos nesta campanha")
    pdays: int = Field(999, example=999, description="Dias desde o último contato (999 = nunca)")
    previous: int = Field(0, example=0, description="Contatos anteriores")
    poutcome: Literal["failure", "nonexistent", "success"] = Field("nonexistent", example="success")
    emp_var_rate: float = Field(-1.8, example=-1.8)
    cons_price_idx: float = Field(92.9, example=92.9)
    cons_conf_idx: float = Field(-46.2, example=-46.2)
    euribor3m: float = Field(1.3, example=1.3)
    nr_employed: float = Field(5099.0, example=5099.0)


@app.get("/")
def health():
    return {"status": "ok", "modelo": "recomendador contextual (10 braços)",
            "bracos": recommender.arms}


@app.post("/recommend")
def recommend(cliente: Cliente):
    """Retorna a oferta recomendada (canal x dia) e o ranking completo de ações."""
    return recommender.recommend(cliente.model_dump())
