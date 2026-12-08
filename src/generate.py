from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.model import GPTConfig, MiniGPT
from src.tokenizer import CharTokenizer


def carregar_modelo(
    pasta_run: Path,
    device: torch.device,
) -> tuple[MiniGPT, CharTokenizer]:
    vocab_path = pasta_run / "vocab.json"
    ckpt_path = pasta_run / "melhor_modelo.pt"

    if not vocab_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(
            f"Arquivos vocab.json e melhor_modelo.pt não encontrados em {pasta_run}."
        )

    tokenizer = CharTokenizer.load(vocab_path)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer


def gerar_texto(
    pasta_run: Path,
    prompt: str = "",
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 20,
    seed: int | None = None,
    usar_cpu: bool = False,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not usar_cpu else "cpu")
    model, tokenizer = carregar_modelo(pasta_run, device)

    if prompt:
        ids = tokenizer.encode(prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    saida = model.generate(
        idx,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    tokens_saida = saida[0].tolist() if prompt else saida[0, 1:].tolist()
    return tokenizer.decode(tokens_saida)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Geração de texto com MiniGPT treinado.")
    parser.add_argument(
        "--modelo",
        type=str,
        default="outputs/run_padrao",
        help="Pasta contendo vocab.json e melhor_modelo.pt.",
    )
    parser.add_argument("--prompt", type=str, default="o banco ", help="Texto inicial.")
    parser.add_argument("--tokens", type=int, default=200, help="Quantidade de caracteres novos.")
    parser.add_argument("--temperatura", type=float, default=0.8, help="0.0 = guloso; >0 = amostragem.")
    parser.add_argument("--top-k", type=int, default=20, help="Recorte top-k (0 desativa).")
    parser.add_argument("--seed", type=int, default=None, help="Semente opcional.")
    parser.add_argument("--cpu", action="store_true", help="Força execução em CPU.")
    return parser


if __name__ == "__main__":
    args = construir_parser().parse_args()
    top_k = args.top_k if args.top_k > 0 else None
    texto = gerar_texto(
        pasta_run=Path(args.modelo),
        prompt=args.prompt,
        max_tokens=args.tokens,
        temperature=args.temperatura,
        top_k=top_k,
        seed=args.seed,
        usar_cpu=args.cpu,
    )
    print(texto)