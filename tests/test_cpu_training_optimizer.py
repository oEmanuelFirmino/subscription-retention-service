# tests/test_cpu_training_optimizer.py
import os
from src.utils.cpu_training_optimizer import (
    configure_blas_threads,
    run_parallel_jobs,
    cpu_friendly_gbs_params,
    cpu_friendly_rsf_params,
)


def _square(x):
    return x * x


def test_configure_blas_threads_seta_variaveis_de_ambiente():
    threads = configure_blas_threads(threads_per_process=2)

    assert threads == 2
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"


def test_configure_blas_threads_divide_nucleos_entre_processos_paralelos():
    threads = configure_blas_threads(n_parallel_processes=1000)

    assert threads == 1, "Com processos demais, cada um deve ficar com pelo menos 1 thread"


def test_run_parallel_jobs_executa_todos_os_jobs():
    results = run_parallel_jobs(_square, [(1,), (2,), (3,), (4,)], n_jobs=2)

    assert sorted(results) == [1, 4, 9, 16]


def test_run_parallel_jobs_com_lista_vazia_nao_quebra():
    results = run_parallel_jobs(_square, [], n_jobs=2)

    assert results == []


def test_cpu_friendly_gbs_params_usa_subsample_menor_que_1():
    params = cpu_friendly_gbs_params()

    assert 0 < params["subsample"] < 1.0, "Subsample estocastico e a principal alavanca de custo do GBS"


def test_cpu_friendly_rsf_params_usa_todos_os_nucleos():
    params = cpu_friendly_rsf_params()

    assert params["n_jobs"] == -1
