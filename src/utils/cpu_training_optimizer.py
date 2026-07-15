"""
Otimizações de treino para CPU, sem GPU.

Os candidatos de sobrevivência (CoxPHSurvivalAnalysis, RandomSurvivalForest,
GradientBoostingSurvivalAnalysis, todos do scikit-survival) não têm suporte a
GPU. RandomSurvivalForest paraleliza naturalmente entre árvores (n_jobs), mas
GradientBoostingSurvivalAnalysis é sequencial por natureza - cada árvore
depende do gradiente residual da anterior - então paralelismo *dentro* do
boosting não é uma opção real. As alavancas de CPU que sobram são:

1. Não competir por threads: BLAS (numpy/scipy) e o paralelismo entre folds
   (joblib) podem oversubscrever os núcleos se rodarem ao mesmo tempo sem
   coordenação - configure_blas_threads() decide quantas threads de BLAS
   cada processo pode usar de acordo com quantos processos vão rodar em
   paralelo.
2. Paralelizar o que É paralelizável: os folds do walk-forward e os
   candidatos (CPH/RSF/GBS) são independentes entre si - run_parallel_jobs()
   roda essas combinações em processos separados (joblib/loky, contorna o
   GIL), não dentro de um único modelo sequencial.
3. Reduzir o custo por iteração do boosting: subsampling estocástico
   (fração dos dados por árvore) e profundidade/folhas mínimas mais
   conservadoras cortam o custo de cada árvore sem exigir mais hardware -
   ver cpu_friendly_gbs_params().
4. Qualidade dos dados importa mais que paralelismo: valores extremos não
   winsorizados (ver features/transformers.py) podem tornar a busca de
   splits e a verossimilhança parcial numericamente instáveis, o que é
   frequentemente a causa real de um treino "travado" - nenhuma
   configuração de threads resolve isso, só o preprocessamento correto.

IMPORTANTE: configure_blas_threads() só é eficaz se chamado ANTES de numpy,
scipy ou scikit-learn serem importados em qualquer módulo do processo - o
tamanho do thread-pool de BLAS/OpenMP costuma ser fixado na primeira
importação. Chame no topo do entrypoint (main.py), antes de qualquer outro
import do projeto.
"""

import os
import time
import logging
import multiprocessing
from contextlib import contextmanager
from typing import Callable, Iterable, List, Sequence

logger = logging.getLogger(__name__)

_BLAS_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_blas_threads(threads_per_process: int | None = None, n_parallel_processes: int = 1) -> int:
    """
    Fixa o número de threads que BLAS/OpenMP (numpy, scipy, scikit-learn)
    podem usar por processo. Se você vai rodar N processos em paralelo via
    run_parallel_jobs, cada um deve usar cpu_count() / N threads - caso
    contrário todos competem pelos mesmos núcleos (oversubscription), o que
    tende a ser mais lento que rodar tudo sequencialmente com todas as
    threads disponíveis.
    """
    cores = multiprocessing.cpu_count()
    if threads_per_process is None:
        threads_per_process = max(1, cores // max(n_parallel_processes, 1))

    for var in _BLAS_THREAD_ENV_VARS:
        os.environ[var] = str(threads_per_process)

    logger.info(
        f"CPU: {cores} núcleos detectados | {threads_per_process} threads de BLAS por "
        f"processo | {n_parallel_processes} processo(s) paralelo(s) planejado(s)."
    )
    return threads_per_process


def run_parallel_jobs(fn: Callable, job_args: Sequence[tuple], n_jobs: int = -1) -> List:
    """
    Executa fn(*args) para cada tupla em job_args em paralelo. Use para
    combinações independentes de (fold, candidato) - o paralelismo real de
    CPU aqui vem de rodar vários MODELOS ao mesmo tempo, não de paralelizar
    dentro de um único GradientBoostingSurvival (que é sequencial por
    construção).

    Backend "threading", não "loky" (processos): o backend baseado em
    processos do joblib depende do multiprocessing "spawn" no Windows, que
    precisa reimportar o módulo __main__ em cada worker - quando o
    entrypoint é executado via `python -m pacote.modulo`, essa reimportação
    pode travar (nunca completa nem levanta erro) em vez de paralelizar,
    problema observado na prática rodando este pipeline. Threading evita
    esse problema inteiramente; funciona bem aqui porque o custo real do
    treino está dentro de rotinas C/Cython do numpy/scikit-learn/
    scikit-survival, que liberam o GIL durante o cálculo - o Python em si
    fica pouco tempo segurando o lock.
    """
    from joblib import Parallel, delayed

    n_workers = multiprocessing.cpu_count() if n_jobs == -1 else n_jobs
    n_workers = min(n_workers, len(job_args)) if job_args else 1

    logger.info(f"Executando {len(job_args)} job(s) em até {n_workers} thread(s) paralela(s).")

    return Parallel(n_jobs=n_jobs, backend="threading")(delayed(fn)(*args) for args in job_args)


def cpu_friendly_gbs_params(n_estimators: int = 50, subsample: float = 0.6) -> dict:
    """
    Hiperparâmetros para GradientBoostingSurvivalAnalysis pensados para CPU
    sem GPU: subsample < 1.0 ativa boosting estocástico (cada árvore vê só
    uma fração das linhas, cortando o custo por iteração quase
    linearmente); profundidade rasa e min_samples_leaf maior reduzem o
    espaço de busca de splits. Ajuste n_estimators para cima só depois de
    confirmar que o tempo por iteração está razoável - dobrar estimators
    dobra o tempo total (boosting é sequencial, não há paralelismo aqui).

    n_estimators=50 (não o padrão de 100-200 usado em GPU/histogram
    boosting) é deliberado: medido nesta base, GradientBoostingSurvivalAnalysis
    do scikit-survival (implementação exact-split, não histogram-based) custa
    ~1.4s por árvore num snapshot de ~7.5k linhas - um fold acumulado maior
    custa proporcionalmente mais. 150 estimators por fold levava minutos e
    tornava a iteração impraticável em CPU. Uma vez que o pipeline estiver
    estável, subir esse valor é um tradeoff consciente entre tempo de treino
    e desempenho, não algo a fazer por padrão.
    """
    return {
        "n_estimators": n_estimators,
        "subsample": subsample,
        "max_depth": 3,
        "min_samples_leaf": 30,
        "learning_rate": 0.05,
    }


def cpu_friendly_rsf_params(n_estimators: int = 200) -> dict:
    """
    RandomSurvivalForest paraleliza entre árvores nativamente - a alavanca
    de CPU aqui é n_jobs=-1 (usa todos os núcleos) mais do que reduzir
    hiperparâmetros. min_samples_leaf maior ainda ajuda a cortar o custo de
    cada árvore individual.
    """
    return {
        "n_estimators": n_estimators,
        "max_depth": 8,
        "min_samples_leaf": 20,
        "n_jobs": -1,
    }


@contextmanager
def log_duration(label: str):
    """
    Cronometra um bloco e loga o tempo decorrido. Use para localizar qual
    etapa está realmente consumindo tempo antes de otimizar - CPH, RSF e GBS
    têm perfis de custo bem diferentes; sem medir, é fácil otimizar a parte
    errada.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[{label}] {elapsed:.1f}s")
