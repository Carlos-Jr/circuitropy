# Plano — Síntese direta multiobjetivo com fanout-garbage nativo (benchmarks IWLS2026)

**Status: planejamento (nada implementado). Versão 2 — 2026-07-01.**

Documento de projeto para um sistema de **síntese direta** de circuitos combinacionais
a partir das truth tables do IWLS 2026 Logic Synthesis Contest, produzindo, por
benchmark, um **conjunto de Pareto** para três objetivos simultâneos:

1. **Tamanho** `N` — número de nós;
2. **Profundidade lógica** `D` — número de níveis topológicos;
3. **Entropia de Landauer** `S` — `Σ_nós [H(joint fanin) − H(joint fanout)]` sob PIs
   uniformes, como o `iron_circuit_sim` computa.

### Mudanças em relação à versão 1 deste plano

- **Sem trilha de concurso.** Não há restrição a AIG/AND2 nem exportação AIGER nem
  scorer do concurso. A biblioteca de portas é a do esquema overview completo:
  `&`, `|`, `^`, `M`, `-`, aridade livre (até `MAX_GATE_ARITY=28`), inversores por
  aresta de entrada e **nós multi-saída**. Os benchmarks do IWLS são usados apenas
  como conjunto de funções de referência.
- **Apenas síntese direta.** Cada circuito é produzido por **uma passada
  construtiva** a partir da truth table. Não há laço de rewriting iterativo, não há
  pós-processamento (EO/DO aplicado depois está **fora**): o Pareto vem de um
  portfólio de execuções da síntese com estratégias e pesos diferentes.
- **Fanout-garbage nativo.** O mecanismo do método `eo_do` (repassar sinais por
  saídas wire de nós intermediários, preservando informação) deixa de ser
  transformação a posteriori e vira **decisão interna da síntese**, tomada a cada
  vez que um sinal é requisitado por um consumidor, com custo exato nos três
  objetivos avaliado no momento da decisão.

O documento está escrito para guiar implementação: contém contratos de dados,
esboços de tipos Rust, pseudocódigo dos algoritmos centrais e invariantes de
verificação por fase.

---

## 1. Objetivo e escopo

- **Entrada**: os 100 benchmarks `ex200.truth` … `ex299.truth` de
  <https://github.com/alanminko/iwls2026-ls-contest/tree/main/benchmarks/truth>.
- **Saída por benchmark**: arquivo de Pareto 3D `(N, D, S)` de circuitos
  funcionalmente corretos no formato **overview JSON** (nativo
  `circuitropy`/`iron_circuit_sim`) + exportação Verilog estrutural
  (`write_verilog` já existente). Cada ponto carrega proveniência completa
  (motor, pesos, sementes, parâmetros).
- **Método**: síntese direta guiada por custo escalarizado `λ·(ΔN, ΔD, ΔS)` com
  contabilidade **exata e incremental** de entropia durante a construção
  (possível porque n ≤ 16 → truth tables globais de qualquer sinal são pequenas).
- **Papel dos componentes existentes**:
  - `iron_circuit_sim` — **verificador independente**: o `S` contabilizado
    incrementalmente pelo sintetizador deve coincidir com `total_entropy` da
    simulação full do circuito emitido (invariante central de corretude).
  - `circuitropy` — modelo de objeto/overview, exportação Verilog, visualização;
    `eo_do.py`/`eo_do_rs` servem de **referência de semântica** para as cadeias
    (não são chamados pelo sintetizador).

Fora de escopo: síntese sequencial, mapeamento tecnológico, pontuação do concurso
(o formato de saída não é AIGER; se um dia for necessário comparar com o concurso,
uma restrição de configuração `ops = ["&"]`, aridade 2, sem multi-saída, reproduz o
espaço AIG — registrado como possibilidade, não como requisito).

---

## 2. Entrada: os benchmarks IWLS2026

### 2.1 Formato `.truth` (verificado em 2026-07-01)

- 100 arquivos, `ex200.truth` a `ex299.truth`; texto com **uma linha por saída**;
  cada linha é a truth table da saída como string de `0`/`1` de comprimento `2^n`.
  `n` deriva do comprimento da linha; nº de saídas = nº de linhas.
- Tamanhos observados (bytes = linhas × (2^n + 1), com `\n`):

  | Arquivo | Bytes | Derivação | Entradas | Saídas |
  |---|---|---|---|---|
  | ex200–ex239 | 1.048.592 | 16 × (2^16 + 1) | 16 | 16 |
  | ex265, ex275 | 1.028 | 4 × (2^8 + 1) | 8 | 4 |
  | ex274 | 2.097.184 | 32 × (2^16 + 1) | 16 | 32 |

  Faixa geral: **8–16 entradas, 4–32 saídas**. Consequências:
  - a TT global de **qualquer sinal interno** ocupa `2^n` bits ≤ 8 KiB
    (1024 words u64) — barato manter TTs de todos os sinais vivos durante a
    síntese;
  - a verificação final com `iron_circuit_sim` roda sempre em **modo full**
    (suporte ≤ 16 ≪ 25) em milissegundos; chunk/merge não são necessários aqui.

- **Convenção de ordem de bits — fixar na F0 com teste golden.** A referência
  semântica é o leitor do ABC (`read_truth -xf`), usado pelo concurso. Gerar
  truths de funções conhecidas (AND2, XOR2, MUX), verificar contra o ABC qual
  caractere corresponde ao minterm 0 e qual bit do índice corresponde a qual
  variável, e congelar a convenção no módulo `truthio` com teste de regressão.
  ABC é **dependência apenas de desenvolvimento/teste** (esse golden test e a
  checagem cruzada opcional), não do sistema.
- Casos degenerados a cobrir: saídas constantes (linhas todas-0/todas-1 —
  aparentes no ex200), saídas duplicadas e saídas complementares entre si.

### 2.2 Estatísticas por benchmark (ferramenta `truth_stats`, F0)

Computáveis direto do arquivo, sem sintetizar nada:

- `H(f(X))` — entropia do vetor conjunto de saídas sob entrada uniforme
  (histograma dos `2^n` vetores de saída);
- **piso de dissipação** `S_min = n − H(f(X))` (bits/avaliação) — referência
  absoluta por benchmark; métrica derivada de qualidade: `gap = S − S_min`;
- `S_min` por **subfunção**: para qualquer TT intermediária `t` com suporte `k`,
  `s_min(t) = k − H(t)`; usado como *bound* de guiamento durante a decomposição
  (§5.6);
- perfil de saídas: constantes, duplicadas, pares complementares, suportes.

---

## 3. Modelo de custo

### 3.1 Definições (sobre o overview)

- `N` = número de nós. Como nós multi-saída absorvem wires de repasse sem criar
  nós, reportar também `N_out` = total de entradas de fanout (nº de "saídas
  físicas") e `A` = soma das aridades — impedem esconder custo em nós "gordos".
- `D` = `max(level)`, com `level(nó) = 1 + max(level(fontes dos fanins))` e PIs
  no nível 0 — a mesma regra de `_recompute_levels_and_support` da `circuitropy`
  e do `circuit.rs`.
- `S` = `Σ_nós [H(input_joint) − H(output_joint)]` em bits/avaliação, PIs
  uniformes. Energia física: `E ≥ k·T·ln2 × S`.

### 3.2 Duas contabilidades de garbage — decisão de modelagem

Com cadeias de repasse nativas, sinais "garbage" (saídas wire não consumidas na
ponta das cadeias) são estruturais, então a escolha da contabilidade é central:

- **`S_lazy`** (o que o simulador soma hoje): garbage não consumido não conta como
  apagamento — o descarte fica "fora do circuito".
- **`S_strict`** = `S_lazy + H(G | POs)`, onde `G` é o vetor conjunto dos sinais
  vivos não-PO ao final (pontas de cadeia e demais saídas não consumidas):
  apagamento diferido na fronteira. Computável sem tocar no simulador: emitir uma
  variante do overview com um **nó coletor** cujos fanins são os garbage + POs
  (ou computar `H(G|POs) = H(G,POs) − H(POs)` direto das TTs no oráculo do
  sintetizador, que é o caminho preferido — §7).
- **Default do sistema: `S_strict`** (fisicamente honesta; sem ela, a cadeia
  infinita de wires zeraria o custo artificialmente). `S_lazy` é sempre reportada
  junto. A confirmação do default com o orientador segue pendente, mas o projeto
  não bloqueia: os dois números saem da mesma contabilidade.

Nota teórica (tarefa da pesquisa, não bloqueante): provar/checar empiricamente que
`S_strict ≥ S_min` para toda implementação — em `S_strict` o argumento padrão de
Landauer se aplica (tudo que não é PO é apagado em algum lugar).

### 3.3 Custos por porta (intuição; o sistema sempre usa valores exatos)

Sob entradas uniformes e independentes (apenas para calibrar intuição — dentro do
circuito as distribuições são correlacionadas e o cálculo é exato via TTs):

| Porta | H(in) | H(out) | Apagamento |
|---|---|---|---|
| AND2 / OR2 | 2 | 0,811 | 1,189 bits |
| XOR2 | 2 | 1,000 | 1,000 bit |
| MAJ3 | 3 | 1,000 | 2,000 bits |
| ANDk | k | ≈ (k+1,44)/2^k | ≈ k − ε (cresce com k) |
| Wire/NOT | 1 | 1 | 0 |
| Wire de repasse adicionado a um nó | — | — | **reduz** o apagamento do nó em `H(sinal | demais saídas do nó)` |

Observações de projeto: (i) XOR preserva mais informação que AND/OR — motores
Davio/Reed–Müller são candidatos a dominar o eixo `S`; (ii) portas de aridade alta
minimizam `N` e `D` mas tendem a apagar mais por nó — a aridade é uma **variável de
decisão**, não uma constante; (iii) o repasse por wire é o único mecanismo com
ΔS < 0 a custo ΔN = 0 — por isso ele entra no núcleo da técnica (§4).

### 3.4 Contabilidade incremental exata durante a construção

Com as TTs globais de todos os sinais em mãos, cada quantidade abaixo é exata:

- `H(t1, …, tk)`: entropia conjunta de k TTs = entropia do histograma de `2^k`
  posições obtido contando, sobre os `2^n` vetores, o padrão conjunto — computado
  com o **mesmo kernel de árvore de máscaras + popcount** do
  `compute_joint_counts` do simulador (reimplementado sobre TTs globais no crate
  novo; custo `O(2^k · 2^n/64)` words — para k ≤ 12 e n = 16, ≤ 4M ops).
- **Commit de um nó** `g` com fanins `X = (x1…xk)` e fanouts `Y = (y1…ym)`:
  `S ← S + H(X) − H(Y)`.
- **Adição retroativa de um wire de repasse** do sinal `s` no nó `h` já commitado,
  com saídas atuais `Y_h`:
  `S ← S − [H(Y_h ∪ {s}) − H(Y_h)] = S − H(s | Y_h)` (sempre ≥ 0 de redução;
  zero quando `s` já é função das saídas atuais de `h` — ex.: repassar um sinal
  que `h` já expõe, ou o complemento de uma saída existente, não reduz nada).
- **Fechamento `S_strict`** no fim da síntese: `S_strict = S_lazy + H(G, POs) − H(POs)`
  — duas entropias conjuntas sobre TTs. Para `|G| + |POs|` grande, calcular por
  histograma esparso (dicionário de vetores de saída), não por `2^k` denso.

O invariante de corretude da contabilidade (verificado em toda a F1): o `S_lazy`
acumulado incrementalmente **é idêntico** ao `total_entropy` que o
`iron_circuit_sim --mode full` reporta para o overview emitido (tolerância só de
arredondamento de ponto flutuante na soma, < 1e-9; os histogramas subjacentes têm
de ser idênticos inteiro a inteiro).

---

## 4. Técnica central: síntese com repasse de fanout nativo

### 4.1 Visão geral

A síntese mantém dois estados acoplados:

1. o **circuito parcial** (nós commitados, com níveis e fanouts);
2. o **ledger de sinais**: para cada função booleana já disponível no circuito,
   onde ela pode ser lida e a que custo.

Os motores de decomposição (§5) **não escolhem fiação**: eles pedem sinais ao
ledger (`request_signal`) e commitam nós novos (`commit_gate`). Toda a política de
fanout — ler direto do produtor, estender uma cadeia de repasse, ramificar a
cadeia — vive no ledger e é decidida por custo escalarizado exato no momento do
pedido. É assim que o mecanismo EO/DO deixa de ser pós-processamento: **a cadeia
nasce junto com o consumidor**.

### 4.2 Ledger de sinais (hash-consing por TT canônica)

- Chave: TT canônica `min(t, ~t)` + bit de polaridade. Inversão é grátis nas
  arestas de entrada (`invert`), então `t` e `~t` são o mesmo recurso; a
  polaridade é resolvida na aresta do consumidor.
- Valor (`SignalEntry`):
  - `producers`: lista de **carriers** — pares `(nó, out_idx)` cujas saídas expõem
    o sinal: o produtor original e todos os hosts de wires de repasse já criados;
    cada carrier com seu `level`;
  - `pending_hosts`: nós commitados que têm `s` no fanin mas ainda não o repassam
    (candidatos a ganhar um wire retroativo);
  - metadados: `s_min(t)`, contagem de consumidores servidos.
- **Reuso estrutural**: antes de commitar um nó para a TT `t`, o motor consulta o
  ledger; se `t` (ou `~t`) já existe, não cria nó — recebe um tap. Isso é o
  compartilhamento clássico de subexpressões e é o principal aliado do objetivo
  `N`. (Consequência: os motores devem *sempre* construir via
  `materialize(tt) → SignalRef`, nunca instanciar porta diretamente.)

### 4.3 `request_signal`: opções de tap e custos exatos

Quando um consumidor futuro `c` (que será commitado no nível
`L_c = 1 + max(levels dos taps escolhidos)`) pede o sinal `s`:

| Opção | Descrição | ΔN | Efeito em D | ΔS |
|---|---|---|---|---|
| **T1 — tap direto** | ler de um carrier existente (produtor ou wire já criado) | 0 | `L_c ≥ level(carrier)+1`; escolher o carrier de menor nível minimiza D | 0 |
| **T2 — wire retroativo** | escolher um host `h` em `pending_hosts`, adicionar `fanout` wire `{op:"-", input:[idx de s no fanin de h], invert:[0]}` e ler dele | 0 | `L_c ≥ level(h)+1` (pode ser pior que T1) | `−H(s \| Y_h)` (redução exata, calculada na hora) |
| **T3 — duplicação** | rematerializar `s` com lógica nova (o motor decide a estrutura) | ≥ +1 | pode reduzir `L_c` se os carriers estão fundos | apagamento da lógica duplicada (≥ 0) |

Notas:

- T2 é o mecanismo EO: transforma um nó que *consumiria e apagaria* `s` em um nó
  que o *carrega adiante*. O novo wire vira carrier e entra no ledger — o próximo
  consumidor pode ler dele (cadeia serial) ou de outro host (ramificação).
- A redução de T2 é nula quando `s` é dedutível das saídas atuais de `h` — o custo
  exato evita wires inúteis que só inflariam `N_out` e o histograma do nó.
- Limites de segurança: `max_outputs_per_node` (config, default 12 ≪
  `MAX_GATE_ARITY=28`) — o histograma de saída de um nó tem `2^m` posições e o
  custo do cálculo conjunto cresce com `2^m`; e wires nunca podem criar ciclo
  (host precisa já estar commitado — garantido por construção topológica).
- T3 raramente vence com estas três métricas (não modelamos carga elétrica), mas
  fica no catálogo: é a única saída quando todos os carriers estão em níveis
  altos e `λ_D` domina.

### 4.4 Regra de decisão escalarizada

Cada execução da síntese recebe um vetor de pesos `λ = (λ_N, λ_D, λ_S)` do
simplex. A escolha do tap (e as escolhas internas dos motores, §5) minimiza:

```text
custo(opção) = λ_N · ΔN/N̂  +  λ_D · ΔD_eff/D̂  +  λ_S · ΔS/Ŝ
```

- `N̂, D̂, Ŝ`: normalizadores por benchmark (estimativas do baseline: nós/níveis da
  primeira síntese não-otimizada e `S_min`), para os três termos serem
  comparáveis.
- `ΔD_eff`: aumento do nível do consumidor em relação ao melhor tap disponível
  (T2 vs T1), **mais** uma penalidade de folga quando o consumidor está no caminho
  crítico estimado. Estimador de caminho crítico durante a construção: a
  decomposição conhece a profundidade restante prevista da subárvore que está
  construindo (profundidade da recursão) — usar `slack = D_orçado − (L_c +
  restante_previsto)` e penalizar `ΔD` só quando consome slack. Um modo
  alternativo mais simples (v1): tratar `ΔD_eff = L_c(T2) − L_c(T1)` sem slack.
- **Modo ε-constraint** além da escalarização: fixar teto para um objetivo (ex.:
  `D ≤ D_budget`) e otimizar os outros dois — necessário para varrer regiões
  côncavas da fronteira que escalarização linear não alcança. Implementar ambos;
  a campanha (§6) mistura os dois modos.

### 4.5 Formas de encadeamento — EO/DO como casos extremos

A política de qual host escolher em T2 generaliza o par EO/DO existente:

- **cadeia serial** (sempre estender a partir do último carrier): máxima
  preservação por host, profundidade da cadeia cresce linearmente — é o
  `energy_oriented` do `eo_do.py`;
- **fanout direto puro** (sempre T1 no produtor): profundidade mínima, nenhuma
  preservação — é o circuito clássico;
- **árvore de repasse com fator `b`**: carriers formam árvore de grau `b`;
  profundidade da cadeia `O(log_b(consumidores))`, preservação intermediária —
  `depth_oriented` é aproximadamente `b` adaptativo com teto de profundidade.

`b ∈ {1, 2, 4, adaptativo}` é parâmetro de configuração; no modo adaptativo a
escolha do host é inteiramente entregue à regra de custo do §4.4 (cada host
candidato é uma opção com seu `(ΔD, ΔS)` próprio). **Hipótese científica a
verificar na campanha: EO e DO emergem como pontos extremos da fronteira quando
λ_S → 1 e λ_D → 1 respectivamente** — bom teste de sanidade do sistema.

### 4.6 Pseudocódigo dos dois pontos de entrada

```text
request_signal(s: SignalKey, ctx: ConsumerCtx) -> Tap:
    entry = ledger[s]                          # existe: s foi materializado antes
    best = None
    for carrier in entry.producers:                     # T1
        cand = Tap::Existing(carrier)
        best = min_por_custo(best, cand, λ, ctx)
    for host in entry.pending_hosts:                    # T2
        if host.n_outputs + 1 > max_outputs_per_node: continue
        ΔS = -cond_entropy(s.tt, joint_outputs_tts(host))   # H(s | Y_h), exata
        cand = Tap::NewWire { host, ΔS }
        best = min_por_custo(best, cand, λ, ctx)
    # T3 é decidido pelo motor (rematerializar), não pelo ledger
    aplicar(best)                              # se NewWire: muta host, S += ΔS,
                                               # move host p/ producers
    return best

materialize(tt: Tt, builder: GateBuilder) -> SignalRef:
    if let Some(sig) = ledger.lookup_canonical(tt):     # hash-cons (t ou ~t)
        return sig.with_polarity(tt)
    taps = [request_signal(dep, ctx) for dep in builder.deps]
    node = commit_gate(taps, builder.op_spec)           # cria nó, level, ledger
    S += H_joint(fanin_tts) - H_joint(fanout_tts)       # contabilidade exata
    return node.output(0)
```

Invariantes (asserts de debug em toda a implementação):

1. nenhum `commit_gate` para TT já presente no ledger (hash-cons obrigatório);
2. `level(consumidor) > level(todos os taps)` (aciclicidade por construção);
3. após cada mutação, `S` recomputado do zero == `S` incremental (modo de
   auto-checagem `--paranoid`, O(circuito) por passo, só em testes);
4. TT de cada saída wire == TT do fanin repassado (repasse é identidade).

### 4.7 Ordem de atendimento dos consumidores

As decisões T2 dependem da ordem em que os consumidores pedem o sinal (quem pede
primeiro vira host de quem pede depois). Três políticas, em ordem de implementação:

- **v1 — online, ordem do motor**: os pedidos chegam na ordem natural da recursão
  da decomposição. Simples, determinística, suficiente para validar a mecânica.
- **v2 — agendamento por lote dentro da síntese**: motores anunciam os
  consumidores de `s` conhecidos de antemão (em decomposições top-down o conjunto
  de usos de um cofator é conhecido ao fechar o nível); o ledger ordena os
  consumidores por nível previsto e monta a cadeia/árvore ótima para o `λ` dado
  (programação dinâmica 1D sobre a sequência ordenada: estado = último host por
  ramo, custo = λ·(ΔD, ΔS) acumulado). Continua sendo síntese direta — o
  agendamento acontece **antes de commitar os consumidores**, não sobre circuito
  pronto.
- **v3 — lookahead com S_min**: usar `s_min` das subfunções pendentes para prever
  se vale reservar slack de profundidade para cadeias futuras.

---

## 5. Motores de decomposição direta

Todos os motores compartilham o contrato: recebem `(Tt alvo, Ctx)` e devolvem
`SignalRef` chamando somente `materialize`/`request_signal`. Cada ponto de escolha
interna é resolvido pela mesma regra escalarizada do §4.4 (com os mesmos `λ`),
avaliando **ΔS exato** dos candidatos via TTs. Motores são registrados num
`EngineRegistry` para a campanha combinar.

### 5.1 Shannon / BDD-MUX

- Expansão `f = x·f₁ + x̄·f₀` recursiva com hash-cons (o ledger é a tabela de
  únicos do BDD — a síntese *é* um BDD estrutural com compartilhamento).
- **Escolha da variável de split** por custo: candidatos = variáveis do suporte;
  score = λ-combinação de (nós previstos: |cofatores únicos novos|; profundidade:
  balanceamento |suporte(f₀)| vs |suporte(f₁)|; entropia: `s_min(f₀)+s_min(f₁)`
  + apagamento do MUX sob a distribuição real). Heurística inicial: ordem fixa
  por sifting offline + desempate por λ; refinamento em F3.
- **Duas realizações do MUX**, escolhidas por custo exato caso a caso:
  - `OR(AND(x,f₁), AND(x̄,f₀))` — 3 nós AND/OR (ou 1 nó multi-saída com 2 ANDs +
    1 OR? não: cada nó overview tem um só conjunto de fanins mas várias saídas —
    o par de ANDs compartilha fanins {x,f₁,f₀}? f₁ e f₀ são sinais distintos;
    um nó com fanin {x, f₁, f₀} pode emitir `fanout[0]=AND(x,f₁)`,
    `fanout[1]=AND(~x,f₀)` e um segundo nó faz o OR — **2 nós** por MUX);
  - forma XOR: `f₀ ⊕ x·(f₀⊕f₁)` — 1 AND + 2 XOR ou nó composto análogo; menos
    apagamento quando `f₀⊕f₁` é denso.
- Terminais: constantes (§5.7), literais (tap direto de PI).

### 5.2 KFDD (Kronecker: Shannon / Davio-positivo / Davio-negativo por variável)

- Em cada nível, escolher entre `f = x̄f₀ ⊕ xf₁` (Shannon-XOR), `f = f₀ ⊕ x·d`
  (pDavio, `d = f₀⊕f₁`), `f = f₁ ⊕ x̄·d` (nDavio) — três decomposições, três
  perfis de custo; XOR nativo da biblioteca torna Davio barato (2 nós/nível).
- A escolha por variável×nível é guiada pelo λ e pelos `s_min` dos operandos
  resultantes. Esta é a aposta principal para dominar o eixo `S` (Reed–Müller é
  historicamente bom para funções aritméticas/paridade, e XOR apaga menos).

### 5.3 DSD (disjoint-support decomposition)

- Detectar decomposição de suporte disjunto da TT (algoritmo clássico por
  particionamento de cofatores); quando existe `f = g(h₁(A), h₂(B), …)` com
  suportes disjuntos, sintetizar blocos independentes e o topo `g` pela
  biblioteca de células (§5.5).
- DSD reduz o problema sem perda; onde não há DSD, cai para §5.1/§5.2.

### 5.4 ISOP / fatoração com portas multi-entrada

- ISOP (Minato–Morreale) sobre a TT → SOP irredundante → fatoração algébrica →
  árvore AND/OR com **aridade livre**: um cubo de k literais é 1 nó ANDk (invert
  nas arestas), a soma de m cubos é 1 nó ORm.
- Ponto de decisão exposto ao λ: **aridade máxima efetiva** — colapsar árvores em
  portas largas reduz `N` e `D` mas concentra apagamento (§3.3); o motor testa
  cortes de aridade {2, 4, 8, max} e fica com o melhor custo.

### 5.5 Biblioteca exata de células (funções de ≤ 4 entradas)

- Pré-computar offline, por classe NPN de 4 entradas (222 classes): o **conjunto
  de Pareto estrutural** de implementações na biblioteca `{&,|,^,M,-}` com
  aridade ≤ 4 e multi-saída, anotado com `(nós, profundidade)` e com uma **função
  paramétrica de apagamento** (o apagamento exato depende da distribuição
  conjunta real das 4 entradas — avaliado na hora do uso com as TTs correntes,
  não armazenado como número fixo).
- Geração da biblioteca: enumeração exaustiva limitada (até ~5 nós) + poda por
  dominância; armazenar como dados versionados (`npn4_cells.bin`).
- Uso: folhas da recursão de qualquer motor com suporte ≤ 4 são resolvidas pela
  célula de menor custo λ; DSD usa para os blocos `g`.

### 5.6 Guiamento por limite inferior

`s_min(t) = k − H(t)` de cada subfunção pendente é: (i) desempate na escolha de
variável/decomposição (preferir ramos com menor dissipação inevitável); (ii)
estimativa admissível para relatório de progresso (`S_parcial + Σ s_min(pendentes)`
é um piso do `S` final da execução — se já estourou o melhor ponto do arquivo na
região do λ corrente, abortar a execução cedo: *bound-and-prune* entre execuções).

### 5.7 Constantes e polaridade de PO

- **Constantes**: manter fora do circuito durante a síntese (propagação de
  constantes nas decomposições); PO constante é registrada como metadado do
  benchmark. Na exportação para overview/iron, materializar no padrão já usado
  pelo parser Verilog (`x&~x` / `x|~x` ancorado em PI), contabilizada à parte
  (não entra em `N` reportado; documentar no relatório).
- **Polaridade de PO**: `pos` no esquema atual referencia `(id, saída 0)` sem
  inversão. Solução sem custo: se o sinal natural é `~f`, **dualizar o nó de
  topo** (De Morgan: trocar `&↔|` e inverter as arestas; XOR: inverter uma
  aresta; MAJ: inverter todas — autodual; wire: inverter a aresta). Quando o
  mesmo nó precisa servir POs de polaridades opostas, adicionar uma segunda
  entrada de fanout com o op dualizado (ΔS = 0 — o complemento não acrescenta
  entropia ao joint) — e então é necessário `pos` apontar para saída ≠ 0:
  **extensão de esquema E1** (§7.4).

---

## 6. Produção do conjunto de Pareto (sem pós-otimização)

O Pareto por benchmark é a união dos resultados de um **portfólio de execuções
independentes** da síntese direta:

```text
por benchmark:
  for engine in {shannon, kfdd, dsd, isop, híbrido}:        # §5
    for λ in grade_simplex(k=15..45 pontos) ∪ ε-constraints:
      for seed in sementes(ordem de variáveis, desempates):  # 4–8
        for b in {1, 2, 4, adaptativo}:                      # §4.5
          circuito = sintetiza(truth, engine, λ, seed, b)
          verifica(circuito)                                  # §8
          arquivo.insere((N, D, S_strict, S_lazy), proveniência)
```

- **Arquivo de Pareto 3D** com ε-dominância (grade ΔN=1, ΔD=1, ΔS = fração
  configurável de `S_min`, ex. 1%) para conter o eixo contínuo; persistência
  JSONL append-only por benchmark, retomável; deduplicação por hash canônico do
  overview (serialização `sort_keys` + renumeração topológica de ids).
- **Poda entre execuções**: o bound do §5.6 aborta execuções que já não podem
  entrar no arquivo — essencial para grades λ densas.
- **Paralelismo**: execuções são independentes → pool de processos
  (benchmark × configuração); cada worker single-thread com `RAYON_NUM_THREADS=1`
  (lição da correção de oversubscription já aplicada em `update_entropy.py`);
  os 100 benchmarks particionam trivialmente entre máquinas.
- Custo estimado por execução: dominado pelo nº de nós × custo do joint (`2^k ×
  1024` words); circuitos esperados de 10²–10⁴ nós → **10–500 ms por síntese**.
  Uma grade de ~500 configurações × 100 benchmarks ≈ 1–7 h por máquina de
  12–16 cores — folgado para iterar.

---

## 7. Arquitetura para implementação

### 7.1 Layout

```text
circuitropy/
├── iron_circuit_sim/            # existente; extensões mínimas E1–E2 (§7.4)
├── iron_synth/                  # NOVO crate Rust (workspace com iron_circuit_sim)
│   ├── src/truthio.rs           # .truth ⇄ Tt (words u64); hex opcional
│   ├── src/tt.rs                # Tt, canonização (t vs ~t), hash, cofatores,
│   │                            #   H(t), H conjunta (kernel árvore de máscaras),
│   │                            #   H condicional, histograma esparso p/ S_strict
│   ├── src/truth_stats.rs       # S_min, perfis por benchmark (CLI `stats`)
│   ├── src/ledger.rs            # SignalLedger, Tap, request_signal (§4)
│   ├── src/builder.rs           # CircuitBuilder: commit_gate, níveis, overview out
│   ├── src/cost.rs              # Lambda, normalizadores, ε-constraint, bounds
│   ├── src/engines/{shannon,kfdd,dsd,isop,cells}.rs   # §5, trait Engine
│   ├── src/npn4/                # geração + runtime da biblioteca de células
│   ├── src/verify.rs            # oracle de POs + ponte p/ iron (full) + S check
│   └── src/main.rs              # CLI: synth | stats | verify | cells-gen
└── circuitropy/synthesis/       # NOVO pacote Python fino (campanha)
    ├── campaign.py              # varre benchmarks × configs, retoma, agenda
    ├── pareto.py                # arquivo ε-dominância, JSONL, hipervolume
    └── report.py                # tabelas/figuras: fronteiras, gap vs S_min
```

Racional: **toda a síntese e avaliação em Rust** (o laço quente inclui milhões de
avaliações de entropia conjunta — mesma classe de kernel já otimizada no
simulador); Python só orquestra campanha e relatórios, no mesmo padrão das pontes
existentes (`eo_do_rs_bridge`: JSON em arquivos/linhas, subprocess).

### 7.2 Esboço dos tipos centrais (Rust)

```rust
/// TT global de um sinal: 2^n bits, n = PIs do benchmark (n <= 16 -> <= 1024 words).
pub struct Tt { pub words: Box<[u64]>, pub n_vars: u8 }

pub struct SignalKey(u128);           // hash da TT canônica (min(t, !t)) + n_vars
pub struct SignalRef { pub node: u32, pub out_idx: u32, pub inverted: bool }

pub struct Carrier { pub node: u32, pub out_idx: u32, pub level: u32 }

pub struct SignalEntry {
    pub tt: Tt,                        // polaridade canônica
    pub producers: Vec<Carrier>,       // produtor + hosts de wires já criados
    pub pending_hosts: Vec<u32>,       // consumidores que podem virar host (T2)
    pub s_min: f64,
}

pub enum Tap {
    Existing { carrier: Carrier, invert: bool },
    NewWire  { host: u32, host_fanin_idx: u32, invert: bool, ds: f64 },
}

pub struct Lambda { pub n: f64, pub d: f64, pub s: f64 }   // simplex
pub struct Budget { pub max_depth: Option<u32>, pub max_nodes: Option<u64> }

pub struct SynthConfig {
    pub lambda: Lambda,
    pub budget: Budget,                 // modo ε-constraint
    pub chain_branching: Branching,     // Serial | Tree(u8) | Adaptive
    pub max_outputs_per_node: u8,       // default 12
    pub max_arity: u8,                  // default 8
    pub seed: u64,
    pub entropy_metric: Metric,         // Strict | Lazy (eixo do arquivo)
}

pub trait Engine {
    fn synthesize(&self, target: &TruthBench, cx: &mut SynthCx) -> OverviewOut;
}
/// SynthCx encapsula: ledger, builder, contabilidade S, custo λ, bounds, RNG.
```

### 7.3 Fluxo de uma execução (`iron_synth synth`)

```text
1. truthio: lê .truth -> TruthBench { n, POs: Vec<Tt> } (convenção fixada na F0)
2. pré-análise: constantes, POs duplicadas/complementares, S_min por PO e total
3. engine.synthesize: recursão sobre TTs alvo
     materialize -> hash-cons -> request_signal (T1/T2/T3) -> commit_gate
     contabilidade incremental: N, N_out, D, S_lazy   (§3.4, §4.6)
4. fechamento: liga POs (dualização de topo/fanout dual se preciso — §5.7),
   calcula S_strict = S_lazy + H(G|POs) via histograma esparso das TTs
5. verificação interna: TT(PO_i) == linha i do .truth (oracle, exato)
6. emissão: overview JSON (+ nível/suporte recomputados) e métricas
7. verificação externa (amostral na campanha, total nos testes):
   iron_circuit_sim --mode full -> total_entropy == S_lazy (< 1e-9)
   e (variante com coletor de garbage) == S_strict
```

### 7.4 Extensões mínimas em componentes existentes

| Id | Componente | Mudança | Motivo |
|---|---|---|---|
| E1 | `iron_circuit_sim::circuit` + `circuitropy` (overview/verilog/eo_do) | `pos` aceitar `[id, out_idx]` além de `id` (retrocompatível) | POs servidas por saídas ≠ 0 (fanout dual de polaridade, POs compartilhando nó) |
| E2 | `iron_circuit_sim::circuit` | `circuit_from_json_str` (separar parse de I/O) e/ou construtor público a partir de structs | verificação in-process no `iron_synth` sem arquivos temporários |
| E3 | `circuitropy.update_entropy` | expor caminho do relatório counts-v2 no retorno detalhado | inspeção/depuração de hotspots nos notebooks de análise |

Nada disso altera semântica existente; E1 exige teste novo no parser + nos
escritores. `eo_do.py`/`eo_do_rs` permanecem como estão (referência e uso avulso).

---

## 8. Verificação e reprodutibilidade

1. **Oracle interno (sempre, por execução)**: TT de cada PO comparada bit a bit
   com a linha do `.truth`. Exato e barato (n ≤ 16).
2. **Consistência de contabilidade (testes + amostral na campanha)**:
   `S_lazy` incremental == `total_entropy` do `iron_circuit_sim` full sobre o
   overview emitido; histogramas por nó do counts-v2 == histogramas recomputados
   das TTs. Este teste amarra o sintetizador ao simulador — os dois códigos são
   independentes, o que dá confiança científica ao número final.
3. **`S_strict`**: variante do overview com nó coletor de garbage simulada no
   iron == valor do fechamento por TTs.
4. **Golden test de convenção `.truth`** (F0): contra ABC (`read_truth`),
   dependência só de teste. Se o ABC não estiver disponível no ambiente, o teste
   é `skipped` e a convenção fica documentada/fixada pelos vetores gravados.
5. **Determinismo**: toda aleatoriedade com semente registrada; overview canônico
   com hash na proveniência; simulação full é determinística (somas inteiras).
6. **Regressão**: suíte atual (21 testes Rust do iron + 11 Python) permanece
   verde; cada fase adiciona os seus (unidade por módulo + end-to-end por
   benchmark pequeno, ex.: ex265/ex275 com 8 entradas).

---

## 9. Roadmap por fases

| Fase | Conteúdo | Critério de aceite (bloqueante) |
|---|---|---|
| **F0 — Fundações** | `truthio` + golden de convenção; `tt.rs` (canonização, H, H conjunta pelo kernel de máscaras, H condicional, histograma esparso); `truth_stats` (S_min dos 100 benchmarks); E1+E2 no iron/circuitropy | H conjunta sobre TTs bate com histogramas do iron em circuitos aleatórios pequenos; tabela S_min publicada; parsers com `pos` estendido passam regressão |
| **F1 — Núcleo da técnica** | `ledger` + `builder` + contabilidade incremental + motor Shannon completo (com T1/T2, b serial e direto) + fechamento S_strict + verificação §8.1–8.3 | 100/100 benchmarks sintetizados corretos; `S_lazy` incremental == iron em todos (diferença < 1e-9); com λ_S=1 e b=1 o comportamento reproduz cadeias EO; com λ_D=1 reproduz fanout direto |
| **F2 — Motores e células** | KFDD, ISOP multi-entrada, DSD; biblioteca NPN-4 (geração offline + runtime); T3; ε-constraint | cada motor corretosobre os 100; fronteiras por motor mostram perfis distintos (KFDD domina S em ≥ 30% dos benchmarks — hipótese a medir); células usadas nas folhas reduzem N médio |
| **F3 — Campanha e Pareto** | grade λ + sementes + b; arquivo ε-dominância JSONL retomável; poda por bound (§5.6); paralelismo por processo; relatórios (fronteiras 3D, gap vs S_min, hipervolume) | campanha completa < 8 h numa máquina 12–16 cores; arquivo estável a re-execução (determinismo); relatório com EO/DO como extremos verificados (§4.5) |
| **F4 — Refinamentos** | agendamento de cadeias v2/v3 (§4.7); escolha de variável guiada por λ com lookahead; análise científica p/ tese (correlação estrutura×gap, custo de aridade, S_lazy×S_strict) | ganho medido do v2 sobre v1 no hipervolume; dataset final + figuras para o texto |

Dependências: F0 → F1 → F2 → F3 → F4. Cada fase mantém as suítes anteriores verdes.

---

## 10. Riscos e questões em aberto

1. **Convenção de bits do `.truth`** — risco de sintetizar a função "errada"
   (permutada/complementada). Mitigação: golden F0 bloqueante; nunca assumir de
   memória.
2. **Semântica de garbage** — `S_strict` default proposto; validar com o
   orientador antes da F3 (afeta o eixo do arquivo, não a infraestrutura — os
   dois números são sempre computados).
3. **`S_min` como piso sob `S_strict`** — prova pendente (tarefa teórica); o
   sistema usa `s_min` só como guia/poda, então um contraexemplo não invalida a
   engenharia, só o relatório de `gap`.
4. **Ordem de pedidos (§4.7) enviesar as cadeias** — v1 pode ficar longe do ótimo
   de agendamento; mitigação: v2 na F4, e o portfólio de sementes/b já explora
   variações.
5. **Custo do joint em nós com muitas saídas** — cresce `2^m`; mitigação: teto
   `max_outputs_per_node`, contabilidade por histograma esparso quando `m` alto.
6. **Explosão do arquivo** (eixo S contínuo) — ε-dominância com Δ atrelado a
   `S_min`; calibrar por benchmark.
7. **Fronteiras côncavas invisíveis à escalarização linear** — mitigado pelo modo
   ε-constraint na grade da campanha.
8. **Qualidade absoluta de N/D sem rewriting iterativo** — síntese direta pode
   ficar atrás de fluxos maduros (ABC) nos eixos clássicos; aceito por decisão de
   escopo (o objeto de pesquisa é a fronteira 3D e o eixo S). Registrar no
   relatório uma comparação informativa com um baseline ABC *apenas como
   referência externa*, sem incorporá-lo ao sistema.

---

## Apêndice A — contratos de dados

**`.truth` (entrada)**: texto; linha k = TT da saída k; `len = 2^n`; alfabeto
`{0,1}`; convenção de ordem fixada na F0 (documentada em `truthio.rs` com vetores
golden). Suporte opcional a hex (4 bits/char) para arquivos próprios.

**Overview JSON (saída)**: formato do README do `iron_circuit_sim`, com extensão
E1: `pos` aceita `id` (equivale a `[id, 0]`) ou `[id, out_idx]`.

**Arquivo de Pareto (JSONL, um por benchmark)**:

```json
{"bench":"ex207","n":412,"n_out":530,"d":14,"s_strict":96.31,"s_lazy":88.02,
 "s_min":54.6,"gap":41.7,"engine":"kfdd","lambda":[0.2,0.3,0.5],
 "branching":"adaptive","seed":20260701,"budget":{"max_depth":16},
 "hash":"3f9c…","overview_path":"out/ex207/3f9c.json","schema":2}
```

**CLI do `iron_synth`** (esboço):

```bash
iron_synth stats  bench/ex207.truth                      # S_min, perfis
iron_synth synth  bench/ex207.truth --engine kfdd \
    --lambda 0.2,0.3,0.5 --branching adaptive --seed 42 \
    --max-depth 16 -o out/ex207/                         # 1 execução -> 1 ponto
iron_synth verify out/ex207/3f9c.json bench/ex207.truth  # oracle + iron full + S
iron_synth cells-gen -o npn4_cells.bin                   # offline, uma vez
```

**Campanha (Python)**: `python -m circuitropy.synthesis.campaign --benches all
--grid simplex:21 --engines shannon,kfdd,dsd,isop --seeds 4 --resume` — despacha
`iron_synth synth` em pool de processos, alimenta `pareto.py`, emite relatórios.
