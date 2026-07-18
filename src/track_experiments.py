"""
Etapa 7 — Ciclo de vida MLOps com MLflow.

Registra, no MLflow local, os parâmetros e as métricas do experimento da Etapa 3
(baseline vs. algoritmos adaptativos). Um run é criado por política.

Executar:
    python src/track_experiments.py
    mlflow ui        # depois, para visualizar em http://127.0.0.1:5000
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Habilita o backend de arquivos (mlruns/) também nas versões recentes do MLflow
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "bank_marketing_prepared.csv"

T = 20000        # rodadas
EPS = 0.10       # exploração do epsilon-greedy
SEED = 42
PRIOR_ALPHA = 1  # priors Beta(1,1) do Thompson Sampling
PRIOR_BETA = 1


def load_env():
    prep = pd.read_csv(DATA)
    stats = prep.groupby("arm")["converted"].mean().sort_index()
    return stats.index.tolist(), stats.values


def run_fixed(true_p, fixed_arms, seed):
    rng = np.random.default_rng(seed)
    ch = rng.choice(fixed_arms, size=T)
    return (rng.random(T) < true_p[ch]).astype(int), ch


def run_ab(true_p, K, seed):
    rng = np.random.default_rng(seed)
    ch = rng.integers(0, K, size=T)
    return (rng.random(T) < true_p[ch]).astype(int), ch


def run_epsilon(true_p, K, seed, eps=EPS):
    rng = np.random.default_rng(seed)
    counts, values = np.zeros(K), np.zeros(K)
    rw, ch = np.zeros(T, int), np.zeros(T, int)
    for t in range(T):
        a = rng.integers(0, K) if rng.random() < eps else int(np.argmax(values))
        r = int(rng.random() < true_p[a])
        counts[a] += 1
        values[a] += (r - values[a]) / counts[a]
        rw[t], ch[t] = r, a
    return rw, ch


def run_thompson(true_p, K, seed):
    rng = np.random.default_rng(seed)
    alpha = np.full(K, PRIOR_ALPHA, float)
    beta = np.full(K, PRIOR_BETA, float)
    rw, ch = np.zeros(T, int), np.zeros(T, int)
    for t in range(T):
        a = int(np.argmax(rng.beta(alpha, beta)))
        r = int(rng.random() < true_p[a])
        alpha[a] += r
        beta[a] += (1 - r)
        rw[t], ch[t] = r, a
    return rw, ch


def main():
    arms, true_p = load_env()
    K = len(arms)
    best_p = true_p.max()
    phone = [i for i, a in enumerate(arms) if a.startswith("telephone")]

    policies = {
        "baseline_regra_fixa": ("fixed", lambda: run_fixed(true_p, phone, SEED)),
        "ab_uniforme":         ("ab", lambda: run_ab(true_p, K, SEED)),
        "epsilon_greedy":      ("epsilon_greedy", lambda: run_epsilon(true_p, K, SEED)),
        "thompson_sampling":   ("thompson_sampling", lambda: run_thompson(true_p, K, SEED)),
    }

    baseline_conv = run_fixed(true_p, phone, SEED)[0].mean()

    mlflow.set_tracking_uri(f"file:{BASE / 'mlruns'}")
    mlflow.set_experiment("datathon-bandit")

    for name, (algo, fn) in policies.items():
        rw, ch = fn()
        conv = float(rw.mean())
        regret = float(np.sum(best_p - true_p[ch]))
        uplift = float(conv / baseline_conv - 1)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({
                "algoritmo": algo, "n_bracos": K, "rodadas": T, "seed": SEED,
                "epsilon": EPS if algo == "epsilon_greedy" else None,
                "prior_alpha": PRIOR_ALPHA if algo == "thompson_sampling" else None,
                "prior_beta": PRIOR_BETA if algo == "thompson_sampling" else None,
            })
            mlflow.log_metrics({
                "conversao": round(conv, 4),
                "conversao_pct": round(conv * 100, 2),
                "regret_acumulado": round(regret, 2),
                "uplift_vs_baseline_pct": round(uplift * 100, 1),
            })
        print(f"[MLflow] {name:22s} conv={conv*100:5.2f}%  regret={regret:8.1f}  uplift={uplift*100:+6.1f}%")

    print("\nRuns registrados em", BASE / "mlruns")
    print("Visualize com:  mlflow ui")


if __name__ == "__main__":
    main()
