import math
from pathlib import Path

from src.generate import gerar_texto
from src.model import GPTConfig, MiniGPT
from src.train import calcular_lr, configurar_otimizador, construir_parser, treinar


def test_grupos_otimizador_separam_weight_decay() -> None:
    model = MiniGPT(GPTConfig(vocab_size=20, block_size=16, n_embd=16, n_head=2, n_layer=1))
    opt = configurar_otimizador(model, lr=1e-3, weight_decay=0.05)

    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.05
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.dim() < 2 for p in opt.param_groups[1]["params"])


def test_agendador_lr_fixo_e_cosseno() -> None:
    assert calcular_lr(0, 100, 3e-3, warmup=10, agendador="fixo") == 3e-3
    assert calcular_lr(100, 100, 3e-3, warmup=10, agendador="fixo") == 3e-3

    # Warmup linear cresce até lr_max
    lr_inicio = calcular_lr(0, 100, 3e-3, warmup=10, agendador="cosseno")
    lr_pico = calcular_lr(9, 100, 3e-3, warmup=10, agendador="cosseno")
    lr_fim = calcular_lr(100, 100, 3e-3, warmup=10, agendador="cosseno")

    assert math.isclose(lr_inicio, 3e-4, rel_tol=1e-6)
    assert math.isclose(lr_pico, 3e-3, rel_tol=1e-6)
    assert math.isclose(lr_fim, 3e-4, rel_tol=1e-6)


def test_pipeline_treino_e_geracao_completo(tmp_path: Path) -> None:
    saida = tmp_path / "run_smoke"
    parser = construir_parser()
    args = parser.parse_args(
        [
            "--saida", str(saida),
            "--passos", "4",
            "--batch-size", "4",
            "--block-size", "16",
            "--n-embd", "16",
            "--n-head", "2",
            "--n-layer", "1",
            "--eval-intervalo", "2",
            "--eval-lotes", "2",
            "--warmup", "2",
            "--cpu",
        ]
    )

    resumo = treinar(args)

    assert resumo["melhor_val"] > 0
    for nome in ("vocab.json", "melhor_modelo.pt", "metricas.json", "curva_perda.png", "mapa_atencao.png"):
        assert (saida / nome).exists()

    texto = gerar_texto(
        pasta_run=saida,
        prompt="o banco ",
        max_tokens=15,
        temperature=0.0,
        usar_cpu=True,
    )
    assert texto.startswith("o banco ")
    assert len(texto) == len("o banco ") + 15