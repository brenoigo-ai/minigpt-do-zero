from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.model import GPTConfig, MiniGPT
from src.tokenizer import CharTokenizer

CORPUS_DIDATICO = (
    "o banco aprovou o credito para o projeto de inteligencia artificial.\n"
    "o aluno sentou no banco da praca para revisar calculo e algebra linear.\n"
    "redes neurais aprendem representacoes ajustando pesos pelo gradiente.\n"
    "a atencao causal impede que o modelo leia tokens futuros no treino.\n"
    "a multiplicacao de matrizes transforma consultas em pesos de contexto.\n"
    "modelos de linguagem preveem o proximo caractere a partir do historico.\n"
    "validar em dados repetidos mede memorizacao e nao generalizacao real.\n"
    "controlar hiperparametros evita conclusoes falsas em experimentos.\n"
) * 200


def definir_semente(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configurar_otimizador(
    model: MiniGPT,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Aplica weight decay apenas em matrizes 2D; exclui vieses e LayerNorm."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    grupos = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(grupos, lr=lr, betas=(0.9, 0.95))


def calcular_lr(
    passo: int,
    max_passos: int,
    lr_max: float,
    warmup: int,
    agendador: str,
) -> float:
    if agendador == "fixo":
        return lr_max
    if warmup > 0 and passo < warmup:
        return lr_max * (passo + 1) / warmup
    if passo >= max_passos:
        return lr_max * 0.1
    progresso = (passo - warmup) / max(1, max_passos - warmup)
    fator_cosseno = 0.5 * (1.0 + math.cos(math.pi * progresso))
    return lr_max * (0.1 + 0.9 * fator_cosseno)


def amostrar_lote(
    dados: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    limite = len(dados) - block_size - 1
    if limite <= 0:
        raise ValueError(
            f"Texto muito curto ({len(dados)} tokens) para block_size={block_size}."
        )
    indices = torch.randint(0, limite, (batch_size,))
    x = torch.stack([dados[i : i + block_size] for i in indices])
    y = torch.stack([dados[i + 1 : i + block_size + 1] for i in indices])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimar_perda(
    model: MiniGPT,
    dados_treino: torch.Tensor,
    dados_val: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_lotes: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    resultado: dict[str, float] = {}
    for nome, dados in (("treino", dados_treino), ("val", dados_val)):
        perdas = torch.zeros(eval_lotes)
        for k in range(eval_lotes):
            xb, yb = amostrar_lote(dados, block_size, batch_size, device)
            _, loss = model(xb, yb)
            assert loss is not None
            perdas[k] = loss.item()
        resultado[nome] = float(perdas.mean().item())
    model.train()
    return resultado


def salvar_grafico_perdas(historico: list[dict[str, float]], destino: Path) -> None:
    passos = [h["passo"] for h in historico]
    treino = [h["treino"] for h in historico]
    val = [h["val"] for h in historico]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(passos, treino, label="Treino", color="#0F766E", linewidth=2)
    ax.plot(passos, val, label="Validação", color="#B91C1C", linewidth=2, linestyle="--")
    ax.set_title("Curva de Perda — MiniGPT do Zero")
    ax.set_xlabel("Passo de Otimização")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destino, dpi=160)
    plt.close(fig)


@torch.no_grad()
def salvar_mapa_atencao(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    frase: str,
    device: torch.device,
    destino: Path,
) -> None:
    model.eval()
    tokens = [ch for ch in frase if ch in tokenizer.stoi][: min(24, model.config.block_size)]
    if len(tokens) < 2:
        return

    for block in model.blocks:
        block.attn.store_attn = True

    idx = torch.tensor([tokenizer.encode("".join(tokens))], dtype=torch.long, device=device)
    model(idx)

    for block in model.blocks:
        block.attn.store_attn = False

    n_layer = model.config.n_layer
    n_head = model.config.n_head
    fig, axes = plt.subplots(n_layer, n_head, figsize=(3.2 * n_head, 2.8 * n_layer))
    if n_layer == 1 and n_head == 1:
        axes = [[axes]]
    elif n_layer == 1:
        axes = [axes]
    elif n_head == 1:
        axes = [[ax] for ax in axes]

    for l_idx, block in enumerate(model.blocks):
        attn = block.attn.last_attn
        assert attn is not None
        for h_idx in range(n_head):
            ax = axes[l_idx][h_idx]
            ax.imshow(attn[0, h_idx].numpy(), cmap="viridis", vmin=0.0, vmax=1.0)
            ax.set_title(f"Camada {l_idx + 1} · Cabeça {h_idx + 1}", fontsize=9)
            ax.set_xticks(range(len(tokens)))
            ax.set_xticklabels(tokens, fontsize=7)
            ax.set_yticks(range(len(tokens)))
            ax.set_yticklabels(tokens, fontsize=7)

    fig.suptitle("Pesos de Atenção Causal (Softmax)", fontsize=12)
    fig.tight_layout()
    fig.savefig(destino, dpi=160)
    plt.close(fig)


def carregar_texto(caminho: Path | None) -> tuple[str, str]:
    if caminho is None:
        return CORPUS_DIDATICO, "corpus_didatico_padrao"
    texto = caminho.read_text(encoding="utf-8")
    return texto, caminho.name


def treinar(args: argparse.Namespace) -> dict[str, object]:
    definir_semente(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    texto, origem = carregar_texto(Path(args.arquivo) if args.arquivo else None)
    tokenizer = CharTokenizer.from_text(texto)
    dados = torch.tensor(tokenizer.encode(texto), dtype=torch.long)

    corte = int(0.9 * len(dados))
    dados_treino = dados[:corte]
    dados_val = dados[corte:]

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = MiniGPT(config).to(device)
    optimizer = configurar_otimizador(model, lr=args.lr, weight_decay=args.weight_decay)

    saida_dir = Path(args.saida)
    saida_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(saida_dir / "vocab.json")

    chute_uniforme = math.log(tokenizer.vocab_size)
    print(f"Dispositivo : {device}")
    print(f"Corpus      : {origem} ({len(dados):,} chars | vocab={tokenizer.vocab_size})")
    print(f"Parâmetros  : {model.count_parameters():,}")
    print(f"Baseline    : ln(|V|) = {chute_uniforme:.4f}")
    if args.arquivo is None:
        print(
            "[AVISO] Corpus didático é repetitivo: a perda de validação mede "
            "memorização, não generalização real."
        )

    historico: list[dict[str, float]] = []
    melhor_val = float("inf")
    inicio = time.perf_counter()

    for passo in range(args.passos + 1):
        lr_atual = calcular_lr(passo, args.passos, args.lr, args.warmup, args.agendador)
        for grupo in optimizer.param_groups:
            grupo["lr"] = lr_atual

        if passo % args.eval_intervalo == 0 or passo == args.passos:
            metricas = estimar_perda(
                model,
                dados_treino,
                dados_val,
                config.block_size,
                args.batch_size,
                args.eval_lotes,
                device,
            )
            registro = {
                "passo": passo,
                "lr": lr_atual,
                "treino": metricas["treino"],
                "val": metricas["val"],
            }
            historico.append(registro)
            print(
                f"Passo {passo:4d}/{args.passos} | "
                f"lr={lr_atual:.2e} | "
                f"treino={metricas['treino']:.4f} | "
                f"val={metricas['val']:.4f}"
            )
            if metricas["val"] < melhor_val:
                melhor_val = metricas["val"]
                torch.save(
                    {
                        "config": asdict(config),
                        "model_state": model.state_dict(),
                        "passo": passo,
                        "melhor_val": melhor_val,
                    },
                    saida_dir / "melhor_modelo.pt",
                )

        if passo == args.passos:
            break

        xb, yb = amostrar_lote(dados_treino, config.block_size, args.batch_size, device)
        _, loss = model(xb, yb)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    duracao_s = time.perf_counter() - inicio
    salvar_grafico_perdas(historico, saida_dir / "curva_perda.png")

    frase_mapa = args.prompt_mapa or texto[:20].replace("\n", " ")
    salvar_mapa_atencao(model, tokenizer, frase_mapa, device, saida_dir / "mapa_atencao.png")

    resumo = {
        "origem": origem,
        "device": str(device),
        "parametros": model.count_parameters(),
        "vocab_size": tokenizer.vocab_size,
        "baseline_uniforme": round(chute_uniforme, 4),
        "passos": args.passos,
        "lr": args.lr,
        "agendador": args.agendador,
        "treino_final": round(historico[-1]["treino"], 4),
        "val_final": round(historico[-1]["val"], 4),
        "melhor_val": round(melhor_val, 4),
        "gap_overfitting": round(historico[-1]["val"] - historico[-1]["treino"], 4),
        "tempo_segundos": round(duracao_s, 2),
        "historico": historico,
    }
    (saida_dir / "metricas.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Concluído em {duracao_s:.1f}s | Melhor val={melhor_val:.4f} | Artefatos em {saida_dir}/")
    return resumo


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Treinamento do MiniGPT do Zero.")
    parser.add_argument("--arquivo", type=str, default=None, help="Arquivo UTF-8 de treino.")
    parser.add_argument("--saida", type=str, default="outputs/run_padrao", help="Pasta de saída.")
    parser.add_argument("--passos", type=int, default=1500, help="Passos de otimização.")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do lote.")
    parser.add_argument("--block-size", type=int, default=64, help="Janela de contexto.")
    parser.add_argument("--n-embd", type=int, default=64, help="Dimensão dos embeddings.")
    parser.add_argument("--n-head", type=int, default=4, help="Número de cabeças.")
    parser.add_argument("--n-layer", type=int, default=2, help="Número de camadas.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Taxa de dropout.")
    parser.add_argument("--lr", type=float, default=3e-3, help="Taxa de aprendizado máxima.")
    parser.add_argument("--warmup", type=int, default=100, help="Passos de warmup linear.")
    parser.add_argument(
        "--agendador",
        choices=("cosseno", "fixo"),
        default="cosseno",
        help="Agendador da taxa de aprendizado.",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay do AdamW.")
    parser.add_argument("--eval-intervalo", type=int, default=150, help="Intervalo de avaliação.")
    parser.add_argument("--eval-lotes", type=int, default=30, help="Lotes por avaliação.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória.")
    parser.add_argument("--prompt-mapa", type=str, default=None, help="Texto curto p/ mapa de atenção.")
    parser.add_argument("--cpu", action="store_true", help="Força execução em CPU.")
    return parser


if __name__ == "__main__":
    treinar(construir_parser().parse_args())