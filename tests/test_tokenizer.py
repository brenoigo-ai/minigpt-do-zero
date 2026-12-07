import pytest

from src.tokenizer import CharTokenizer


def test_encode_decode_roundtrip() -> None:
    texto = "inteligência artificial aplicada"
    tok = CharTokenizer.from_text(texto)
    ids = tok.encode(texto)
    assert tok.decode(ids) == texto
    assert tok.vocab_size == len(set(texto))


def test_caractere_desconhecido_gera_erro() -> None:
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError):
        tok.encode("abd")


def test_salvar_e_carregar_vocabulario(tmp_path) -> None:
    tok = CharTokenizer.from_text("banco de dados")
    arquivo = tmp_path / "vocab.json"
    tok.save(arquivo)
    carregado = CharTokenizer.load(arquivo)
    assert carregado.encode("banco") == tok.encode("banco")