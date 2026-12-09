# MiniGPT do Zero — Transformer Decoder-Only em PyTorch

Implementação modular, testada e auditada experimentalmente de um modelo de linguagem autorregressivo (Transformer *decoder-only* em nível de caractere), escrito do zero em PyTorch.

O projeto nasceu a partir do minicurso **"Construindo um MiniGPT do Zero"** (Prof. Dr. Hendrick Maia — 1ª Semana Tecnológica do PIT / PIT LAB, Piauí Instituto de Tecnologia, nov/2026) e foi totalmente reescrito em arquitetura modular com bateria de testes (`pytest`), experimentos comparativos de hiperparâmetros e validação em corpus real.

## Arquitetura e Decisões de Engenharia

- **Atenção multi-cabeça causal vetorizada (`src/model.py`):** projeção única `Linear(C, 3C)` para $Q, K, V$, produto escalar escalado por $1/\sqrt{d_k}$ e máscara triangular inferior com $-\infty$ antes do `softmax`.
- **Blocos Pre-LayerNorm + GELU:** normalização antes da atenção e do MLP (expansão $4\times$), preservando o fluxo de gradientes nas conexões residuais.
- **Weight Tying e inicialização estilo GPT-2:** compartilhamento de pesos entre `token_emb` e `lm_head` e escala $0{,}02 / \sqrt{2L}$ nas projeções residuais (`c_proj`).
- **Otimização controlada (`src/train.py`):** `AdamW` com grupos separados (sem *weight decay* em vieses e `LayerNorm`), *warmup* linear, agendador por cosseno (ou taxa fixa), *gradient clipping* (`1.0`) e avaliação média em múltiplos lotes.
- **Testes automatizados (`tests/`):** 13 testes em `pytest` verificando ida e volta do tokenizador, *shapes*, *weight tying*, ausência de vazamento causal do futuro, captura dos mapas de atenção, pipeline completo de treino + geração e verificação numérica de gradientes por diferenças finitas (*gradient check* em `float64` com tolerância `abs_tol=1e-6`, `rel_tol=1e-5`).

> **Fundamentação matemática:** veja [`docs/matematica_atencao.md`](docs/matematica_atencao.md) para a derivação passo a passo de $E_t + P_t$, $\text{Hom}(q,k)=q^T k$, preservação de variância em $1/\sqrt{d_k}$, máscara causal e *gradient check*.

## Estrutura do Projeto

```text
minigpt-do-zero/
├── docs/
│   ├── matematica_atencao.md  # Derivação matricial da atenção, exemplo do "banco" e gradient check
│   └── assets/                # Gráficos de perda e mapas de atenção gerados nos experimentos
├── src/
│   ├── tokenizer.py           # Tokenizador por caractere determinístico com persistência JSON
│   ├── model.py               # GPTConfig, CausalSelfAttention, TransformerBlock e MiniGPT
│   ├── train.py               # Treino via CLI, controle de LR, checkpointing e gráficos
│   └── generate.py            # Geração autorregressiva via CLI (guloso, temperatura e top-k)
└── tests/                     # 13 testes unitários e de integração (pytest)
```

## Resultados Experimentais (e Leitura Crítica)

Todos os experimentos foram executados localmente em CPU (Windows, Python 3.12, PyTorch, semente `42`).

### 1. Comparação de Hiperparâmetros no Corpus Didático (111.800 chars, $\vert{}V\vert{}=27$, $\ln\vert{}V\vert{}=3{,}2958$, 105.920 parâmetros, 1.000 passos)

| Experimento | Taxa de aprendizado (`lr`) | Agendador | Perda Treino | Perda Validação | Gap | Tempo (CPU) |
|---|---|---|---:|---:|---:|---:|
| Exp 1 (Baseline) | `3e-4` | Fixo (sem warmup) | 0,4192 | 0,4157 | -0,0035 | 73,6 s |
| Exp 2 (Cosseno) | `3e-4` | Warmup 100 + Cosseno | 1,1013 | 1,0983 | -0,0031 | 75,4 s |
| Exp 3 (Alta LR) | `3e-3` | Warmup 100 + Cosseno | **0,0697** | **0,0709** | 0,0012 | 73,0 s |

**O que os números realmente mostram:**
- **O peso decisivo veio da taxa de aprendizado:** mantendo exatamente o mesmo agendador (*warmup* 100 + cosseno), subir a `lr` em $10\times$ (Exp 2 → Exp 3) reduziu a perda de validação em **15,5×** (`1,0983` → `0,0709`). Já mantendo `lr = 3e-4`, adicionar *warmup* + cosseno (Exp 1 → Exp 2) reduziu a `lr` efetiva cedo demais nesse horizonte curto, deixando a validação **2,64× pior** (`1,0983` vs. `0,4157`). Frente ao baseline fixo (Exp 1 → Exp 3), a queda foi de **5,86×**.
- **Validação baixa em corpus repetitivo não é generalização:** como o texto didático repete blocos fixos, treino e validação compartilham as mesmas frases (*gap* $\approx 0$). O modelo memorizou perfeitamente o texto:

```text
o banco aprovou o credito para o projeto de inteligencia artificial.
o aluno sentou no banco da praca para revisar calculo e algebra linear.
```

### 2. Generalização Real — Tiny Shakespeare (1.115.394 chars, $\vert{}V\vert{}=65$, $\ln\vert{}V\vert{}=4{,}1744$)

Configuração: $d=64$, $L=3$ camadas, $h=4$ cabeças, `dropout = 0.1`, **158.336 parâmetros**, `lr = 3e-3` (*warmup* 150 + cosseno), 2.000 passos (~3 min 29 s em CPU):

- **Baseline uniforme:** `4,1744` (perplexidade `65,0`)
- **Perda de treino final:** `1,8004`
- **Perda de validação final:** `1,9243` (**perplexidade $\approx 6{,}85$**)
- **Gap de overfitting:** `0,1239`

Amostra gerada (`--prompt "ROMEO:\n" --temperatura 0.8 --top-k 20 --seed 42`):

```text
ROMEO:
My here they ater word the she that begoods, as more
The bear by the sty for this rithe to the stome age a suich.
When, liord, then ead shall him his the no sheee dot
Martiting have seeep'd lord, o' will's the speentr chee;
O, to a I guke and med mou
```

Em ~158 mil parâmetros e janela curta ($T=64$), o modelo aprende estrutura de diálogo, quebras de linha, pontuação e palavras frequentes em dados nunca vistos, mas ainda é pequeno demais (e opera em nível de caractere) para coerência semântica longa.

![Curva de Perda no Tiny Shakespeare](docs/assets/curva_perda_shakespeare.png)

![Mapas de Atenção Causal](docs/assets/mapa_atencao_didatico.png)

## Como Executar e Reproduzir Exatamente os Experimentos

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install torch numpy matplotlib pytest

# Rodar a suíte de 13 testes
python -m pytest -v

# Reproduzir Exp 1, Exp 2 e Exp 3 (corpus didático)
python -m src.train --saida outputs/exp1_didatico_lr3e4_fixo --passos 1000 --lr 3e-4 --agendador fixo --warmup 0 --eval-intervalo 100 --eval-lotes 20 --prompt-mapa "o banco aprovou o cr"
python -m src.train --saida outputs/exp2_didatico_lr3e4_cos --passos 1000 --lr 3e-4 --agendador cosseno --warmup 100 --eval-intervalo 100 --eval-lotes 20 --prompt-mapa "o banco aprovou o cr"
python -m src.train --saida outputs/exp3_didatico_lr3e3_cos --passos 1000 --lr 3e-3 --agendador cosseno --warmup 100 --eval-intervalo 100 --eval-lotes 20 --prompt-mapa "o banco aprovou o cr"

# Baixar Tiny Shakespeare e reproduzir Exp 4
curl -L [https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) -o data/tinyshakespeare.txt
python -m src.train --arquivo data/tinyshakespeare.txt --saida outputs/exp4_shakespeare --passos 2000 --n-embd 64 --n-head 4 --n-layer 3 --dropout 0.1 --lr 3e-3 --warmup 150 --eval-intervalo 200 --eval-lotes 25 --prompt-mapa "First Citizen: Be"

# Gerar texto a partir do melhor checkpoint
python -m src.generate --modelo outputs/exp4_shakespeare --prompt "ROMEO:" --tokens 250 --temperatura 0.8 --top-k 20 --seed 42
```

## Limitações Conhecidas e Próximos Passos

- Tokenização em nível de caractere (próxima iteração: **BPE**).
- Janela de contexto curta ($T=64$) e inferência sem **KV-cache**.
- Próxima fronteira em estudo: combinar modelos generativos com **verificação simbólica e métodos formais** para reduzir alucinação em domínios críticos.
