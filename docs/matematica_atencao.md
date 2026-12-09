# Matemática da Atenção Causal — Do Caderno ao PyTorch

Este documento conecta a formulação matricial da atenção vista nas anotações do minicurso **"Construindo um MiniGPT do Zero"** (Prof. Dr. Hendrick Maia — 1ª Semana Tecnológica do PIT / PIT LAB) diretamente à implementação vetorizada em [`src/model.py`](../src/model.py) e à verificação numérica de gradientes em [`tests/test_model.py`](../tests/test_model.py).

---

## 1. Do texto ao tensor: $E_t + P_t$

Em um modelo autorregressivo, cada token $t$ entra como um vetor estático somado à sua codificação posicional:

$$x_t = E_t + P_t \in \mathbb{R}^{d}$$

O problema central de representações puramente estáticas aparece em palavras polissêmicas como **"banco"**:

- **Frase A (contexto financeiro):** `"o credito saiu no banco"`
- **Frase B (espaço físico):** `"na praca ha um banco"`

Antes da atenção, `"banco"` entra com o **mesmo vetor estático** nas duas frases. O papel da camada de atenção causal é construir uma representação contextual olhando apenas para os tokens anteriores ($j \le t$).

---

## 2. Produto interno $\text{Hom}(q, k) = q^T k$ e projeções $Q, K, V$

A afinidade entre a consulta (*query*) de um token $i$ e a chave (*key*) de um token anterior $j$ é medida pelo produto interno escalado:

$$\text{score}(i, j) = \frac{\text{Hom}(q_i, k_j)}{\sqrt{d_k}} = \frac{q_i^T k_j}{\sqrt{d_k}}, \qquad Q = X W_Q,\quad K = X W_K,\quad V = X W_V$$

Em [`src/model.py`](../src/model.py), as três projeções acontecem em uma única multiplicação linear (`Linear(C, 3C)`) seguida do produto escalar vetorizado por cabeça:

```python
q, k, v = self.qkv(x).split(self.n_embd, dim=2)
scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
weights = F.softmax(scores, dim=-1)
y = weights @ v
```

### Exemplo numérico: atenção uniforme ($W_Q = W_K = W_V = I$) vs. cabeça especializada

Considere um espaço semântico didático em $\mathbb{R}^2$ ($d_k = 2$, $\sqrt{2} \approx 1{,}4142$) onde o eixo 1 representa **finanças** e o eixo 2 representa **espaço físico** (usando `;` para separar coordenadas):

- `"credito"` $= [1{,}0;\ 0{,}0]^T$
- `"praca"` $= [0{,}0;\ 1{,}0]^T$
- `"banco"` (estático, ambíguo) e tokens neutros (`"o"`, `"saiu"`, `"no"`, `"na"`, `"ha"`, `"um"`) $= [0{,}5;\ 0{,}5]^T$

Avaliando a última posição ($t = 4$, token `"banco"`) na **Frase A** (`["o", "credito", "saiu", "no", "banco"]`):

1. **Sem especialização ($W_Q = W_K = W_V = I$):**
   Todos os produtos internos valem $q_{\text{banco}}^T k_j = 0{,}5$, gerando escores idênticos $0{,}5 / \sqrt{2} \approx 0{,}3536$. Após o `softmax`:

   $$\alpha_{\text{uniforme}} = [0{,}2000;\ 0{,}2000;\ 0{,}2000;\ 0{,}2000;\ 0{,}2000]$$

   A representação resultante de `"banco"` é $[0{,}6000;\ 0{,}4000]^T$ — atenção diluída igualmente nos 5 tokens.

2. **Com cabeça especializada no eixo financeiro ($W_Q = \begin{pmatrix} 6 & 0 \\ 0 & 0 \end{pmatrix}$, $W_K = W_V = I$):**
   Agora $q_{\text{banco}} = W_Q x_{\text{banco}} = [3{,}0;\ 0{,}0]^T$. Os escores escalados sobem para $[1{,}0607;\ 2{,}1213;\ 1{,}0607;\ 1{,}0607;\ 1{,}0607]$ e o `softmax` concentra peso em `"credito"`:

   $$\alpha_{\text{fin}} = [0{,}1452;\ \mathbf{0{,}4193};\ 0{,}1452;\ 0{,}1452;\ 0{,}1452]$$

   O vetor contextual de `"banco"` migra para **$[0{,}7097;\ 0{,}2903]^T$** (puxado para o eixo financeiro).

3. **Mesmo mecanismo na Frase B (`["na", "praca", "ha", "um", "banco"]`):**
   Com uma cabeça voltada ao eixo físico ($W_Q = \begin{pmatrix} 0 & 0 \\ 0 & 6 \end{pmatrix}$), o peso salta para **`41,93%`** em `"praca"` e o vetor de `"banco"` migra para **$[0{,}2903;\ 0{,}7097]^T$**.

Em modelos reais com múltiplas cabeças (`n_head = 4`), cada cabeça aprende matrizes $(W_Q^{(h)}, W_K^{(h)}, W_V^{(h)})$ distintas para capturar relações complementares — comportamento visível em [`docs/assets/mapa_atencao_didatico.png`](assets/mapa_atencao_didatico.png).

---

## 3. Por que escalar por $1/\sqrt{d_k}$ e mascarar com $-\infty$

### Preservação de variância
Se as componentes de $q$ e $k$ têm média $0$ e variância $1$ independentes, o produto interno $q^T k = \sum_{m=1}^{d_k} q_m k_m$ tem média $0$ e variância $d_k$. Sem dividir por $\sqrt{d_k}$, valores grandes de $d_k$ empurram os escores para regiões extremas do `softmax`, onde o gradiente tende a zero (saturação). Dividir por $\sqrt{d_k}$ restaura:

$$\text{Var}\!\left(\frac{q^T k}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1$$

### Máscara causal antes do `softmax`
Para impedir vazamento de tokens futuros ($j > i$), os escores acima da diagonal principal recebem $-\infty$ **antes** da exponenciação:

$$e^{-\infty} = 0 \implies \alpha_{i,j} = 0 \quad \forall\, j > i$$

Assim, cada linha continua somando $1$ estritamente sobre o passado ($0 \le j \le i$). Essa invariante é verificada automaticamente em `test_mascara_causal_nao_vaza_futuro` e `test_captura_mapas_de_atencao_causal`.

---

## 4. Verificação numérica de gradientes (*Gradient Check*)

Além de testar *shapes* e causalidade, [`tests/test_model.py`](../tests/test_model.py) inclui `test_gradient_check_diferencas_finitas`, que audita o gradiente analítico calculado por `loss.backward()` comparando-o com diferenças finitas centrais em precisão dupla (`float64`, $\varepsilon = 10^{-6}$):

$$\frac{\partial \mathcal{L}}{\partial \theta_i} \approx \frac{\mathcal{L}(\theta + \varepsilon e_i) - \mathcal{L}(\theta - \varepsilon e_i)}{2\varepsilon}$$

A verificação cobre coordenadas em três blocos críticos do grafo computacional:
- `token_emb.weight` (incluindo o *weight tying* com `lm_head.weight`);
- `blocks[0].attn.qkv.weight` (projeção QKV, escala $1/\sqrt{d_k}$, máscara causal e `softmax`);
- `blocks[0].mlp.fc1.weight` (Pre-LayerNorm, GELU e conexão residual).

O teste valida a concordância entre o gradiente analítico e o numérico dentro das tolerâncias `abs_tol=1e-6` e `rel_tol=1e-5`, confirmando a integridade da retropropagação ponta a ponta.
