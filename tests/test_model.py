import math
import pytest
import torch

from src.model import GPTConfig, MiniGPT


def _modelo_teste() -> MiniGPT:
    torch.manual_seed(42)
    cfg = GPTConfig(
        vocab_size=20,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.1,
    )
    return MiniGPT(cfg)


def test_config_invalida_gera_erro() -> None:
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=20, n_embd=30, n_head=4)


def test_forward_shapes_e_loss() -> None:
    model = _modelo_teste()
    x = torch.randint(0, 20, (2, 12))
    y = torch.randint(0, 20, (2, 12))

    logits, loss = model(x, y)

    assert logits.shape == (2, 12, 20)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_mascara_causal_nao_vaza_futuro() -> None:
    model = _modelo_teste()
    model.eval()  # desliga dropout para comparação determinística

    x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
    x2 = torch.tensor([[1, 2, 3, 15, 16, 17]])  # altera apenas a partir do índice 3

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Posições 0, 1 e 2 não podem mudar quando o futuro (3, 4, 5) muda
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-6)
    # A partir da posição 3 os logits devem diferir
    assert not torch.allclose(logits1[:, 3, :], logits2[:, 3, :], atol=1e-6)


def test_weight_tying_ativo() -> None:
    model = _modelo_teste()
    assert model.token_emb.weight is model.lm_head.weight
    assert model.token_emb.weight.data_ptr() == model.lm_head.weight.data_ptr()


def test_captura_mapas_de_atencao_causal() -> None:
    model = _modelo_teste()
    model.eval()
    for block in model.blocks:
        block.attn.store_attn = True

    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        model(x)

    for block in model.blocks:
        attn = block.attn.last_attn
        assert attn is not None
        assert attn.shape == (1, 4, 5, 5)
        # Triângulo superior (futuro) deve ser estritamente zero
        upper = torch.triu(attn, diagonal=1)
        assert torch.all(upper == 0)
        # Cada linha de atenção (saída do softmax) deve somar 1
        assert torch.allclose(attn.sum(dim=-1), torch.ones(1, 4, 5), atol=1e-5)


def test_generate_guloso_e_top_k_alem_do_block_size() -> None:
    model = _modelo_teste()
    model.eval()
    prompt = torch.tensor([[1, 2, 3, 4]])

    # Temperatura 0 (guloso) precisa ser determinística e aceitar janela > block_size (16)
    out1 = model.generate(prompt, max_new_tokens=20, temperature=0.0)
    out2 = model.generate(prompt, max_new_tokens=20, temperature=0.0)
    assert out1.shape == (1, 24)
    assert torch.equal(out1, out2)

    # Amostragem com temperatura e top-k
    out_sample = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=5)
    assert out_sample.shape == (1, 14)

def test_gradient_check_diferencas_finitas() -> None:
    torch.manual_seed(7)
    cfg = GPTConfig(
        vocab_size=8,
        block_size=6,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0.0,
    )
    model = MiniGPT(cfg).double()
    model.eval()

    x = torch.tensor([[1, 2, 3, 4]])
    y = torch.tensor([[2, 3, 4, 5]])

    _, loss = model(x, y)
    assert loss is not None
    loss.backward()

    eps = 1e-6
    parametros_alvo = [
        model.token_emb.weight,
        model.blocks[0].attn.qkv.weight,
        model.blocks[0].mlp.fc1.weight,
    ]

    for param in parametros_alvo:
        assert param.grad is not None
        grad_analitico = param.grad.detach().clone().view(-1)
        flat = param.data.view(-1)
        indices = torch.linspace(0, flat.numel() - 1, steps=4).long()

        for idx in indices.tolist():
            valor_orig = flat[idx].item()

            flat[idx] = valor_orig + eps
            with torch.no_grad():
                _, loss_plus = model(x, y)

            flat[idx] = valor_orig - eps
            with torch.no_grad():
                _, loss_minus = model(x, y)

            flat[idx] = valor_orig
            assert loss_plus is not None and loss_minus is not None

            grad_num = (loss_plus.item() - loss_minus.item()) / (2.0 * eps)
            assert math.isclose(
                grad_analitico[idx].item(),
                grad_num,
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
