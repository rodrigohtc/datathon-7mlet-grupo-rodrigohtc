# Datathon 7MLET — Grupo Rodrigo HT Cavalcanti

Plataforma de experimentação adaptativa para decisão de ofertas em canais digitais de uma instituição financeira, usando **multi-armed bandit** (Thompson Sampling) comparado a um baseline de regra fixa.

## Visão do problema

Uma instituição financeira digital precisa decidir, em cada contato, qual oferta/mensagem apresentar a cada cliente elegível. Regras fixas e testes A/B longos desperdiçam tráfego e demoram a reagir a mudanças de contexto. A abordagem adaptativa (bandit) equilibra **exploração** (testar ofertas) e **explotação** (usar a melhor conhecida), aprendendo com as respostas observadas sem congelar a decisão em regras estáticas.

**Objetivo técnico:** demonstrar um pipeline de ML Engineering end-to-end em que o algoritmo adaptativo supera o baseline em taxa de conversão, com avaliação, serviço (API) e rastreamento de experimentos (MLflow).

## Base de dados

- **Fonte (Kaggle):** [bank-marketing (henriqueyamahata)](https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing) — arquivo `bank-additional-full.csv` (41.188 registros, 20 features)
- **Target:** `y` (cliente converteu / assinou depósito — sim/não), convertido para `converted` (1/0)
- **Observação de governança:** a coluna `duration` é descartada por representar vazamento temporal (só é conhecida após o contato). Não são usados dados reais de clientes, identificadores ou atributos sensíveis (renda, gênero, raça).

## Estrutura do repositório

```
datathon-7mlet-grupo-XX/
├── README.md                     # Este arquivo (documentação consolidada)
├── requirements.txt              # Dependências
├── .gitignore
├── notebooks/
│   └── 01_eda_baseline_bandit.ipynb   # EDA, baseline e algoritmo adaptativo
├── src/
│   ├── app.py                    # API FastAPI que retorna a oferta recomendada
│   ├── recommender.py            # Carrega o modelo e gera a recomendação
│   └── track_experiments.py      # Etapa 7: registra params/métricas no MLflow
├── data/                         # Dados baixados do Kaggle (não versionados)
└── mlruns/                       # Experimentos MLflow (gerado automaticamente)
```

## Como executar localmente

1. Clone o repositório e crie um ambiente virtual:
   ```bash
   git clone https://github.com/<usuario>/datathon-7mlet-grupo-XX.git
   cd datathon-7mlet-grupo-XX
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

3. Baixe a base do Kaggle e coloque o CSV em `data/`.

4. Rode o notebook (EDA + baseline + bandit):
   ```bash
   jupyter notebook notebooks/01_eda_baseline_bandit.ipynb
   ```

5. Suba a API de recomendação:
   ```bash
   uvicorn src.app:app --reload
   ```
   Acesse a documentação interativa em `http://127.0.0.1:8000/docs`.

   Exemplo de chamada:
   ```bash
   curl -X POST http://127.0.0.1:8000/recommend \
     -H "Content-Type: application/json" \
     -d '{"age":30,"job":"student","marital":"single","education":"university.degree",
          "default":"no","housing":"yes","loan":"no","month":"mar","campaign":1,
          "pdays":999,"previous":0,"poutcome":"success","emp_var_rate":-1.8,
          "cons_price_idx":92.9,"cons_conf_idx":-46.2,"euribor3m":1.3,"nr_employed":5099.0}'
   ```
   Resposta: `oferta_recomendada` (canal × dia), `prob_conversao` e o `ranking` completo das 10 ações.

6. Registre os experimentos e visualize no MLflow (Etapa 7):
   ```bash
   python src/track_experiments.py   # registra params e métricas das políticas
   mlflow ui                          # abre em http://127.0.0.1:5000
   ```
   São criados 4 runs (baseline, A/B, Epsilon-Greedy, Thompson Sampling) no experimento `datathon-bandit`, com parâmetros (algoritmo, priors Beta, ε, rodadas, seed) e métricas (conversão, regret, uplift vs. baseline).

## Arquitetura-alvo em nuvem (AWS)

Para colocar a solução no ar na AWS, os dados de campanha ficariam em um **data lake no Amazon S3** (camadas raw/processed), com o **AWS Glue** cuidando do ETL e do versionamento das bases usadas no treino. O treino dos modelos de propensão e o registro de experimentos rodariam no **Amazon SageMaker**, que já integra rastreamento de parâmetros/métricas (equivalente ao MLflow usado localmente na Etapa 7) e um **Model Registry** para versionar e promover modelos entre ambientes. O modelo aprovado seria empacotado em contêiner e publicado como um **SageMaker Endpoint** (ou, para cargas intermitentes, um **AWS Lambda** com o artefato), exposto ao mundo por um **Amazon API Gateway** — o mesmo contrato da API FastAPI da Etapa 5.

Na operação, o **Amazon CloudWatch** concentraria logs, latência e métricas de negócio (conversão por braço), com alarmes para *drift* e queda de performance; o feedback de conversão observado retornaria ao S3, fechando o ciclo de reaprendizado do bandit. Decisões sensíveis permaneceriam com **humano no loop**, e o controle de acesso e a governança de dados seriam garantidos por **IAM**, criptografia em repouso/trânsito e políticas de retenção e minimização, em linha com o uso responsável descrito neste README. A criação de diagramas é opcional e pode ser adicionada em `docs/` posteriormente.

## Roadmap das etapas

- [x] **Etapa 0** — Organização do projeto (este esqueleto)
- [x] **Etapa 1** — Base Kaggle e EDA (`notebooks/01_eda_baseline_bandit.ipynb`)
- [x] **Etapa 2** — Preparação da base: 10 braços (canal × dia), contexto + recompensa (`bank_marketing_prepared.csv`)
- [x] **Etapa 3** — Baseline (5,3%) vs Thompson Sampling (15,4%, +191%) + Epsilon-Greedy, com regret
- [x] **Etapa 4** — Recomendador contextual (AUC ~0,70), Golden Set de 5 clientes, modelo salvo (`models/recommender.joblib`)
- [x] **Etapa 5** — API FastAPI (`src/app.py`) com endpoint `POST /recommend`
- [x] **Etapa 6** — Arquitetura-alvo em nuvem (AWS) descrita neste README
- [x] **Etapa 7** — Ciclo de vida MLOps: tracking no MLflow (`src/track_experiments.py`)
- [ ] **Etapa 8** — Vídeo pitch (até 5 min)

## Equipe

- _[Nome — RM]_
- _[Nome — RM]_
