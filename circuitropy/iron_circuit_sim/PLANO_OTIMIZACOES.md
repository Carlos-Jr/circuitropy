# Plano de otimizações — iron_circuit_sim

Plano derivado da revisão de performance/paralelismo/escala de 2026-06-09, com
foco em circuitos de até 45 bits de entrada. As referências de linha apontam
para o estado do código na data da revisão.

## Baseline medido (referência para validar ganhos)

Máquina de teste: 12 cores. Circuito sintético de 40 PIs, 1440 gates, 12
níveis com ~120 gates/nível (gerador no histórico da revisão; recriável com
qualquer circuito sintético em camadas).

| Métrica | Valor |
|---|---|
| Chunk de 2^24 vetores | 6,5 s |
| Pico de RSS | 1,27 GB (estimativa interna: 994 MiB / 497 vetores vivos) |
| Utilização de CPU | 982% de 1200% (~82% de eficiência paralela) |
| Banda de memória efetiva | ~4,4 GB/s (bem abaixo do limite ⇒ limitado por computação/alocação) |
| Extrapolação para 2^45 | ~160 dias nesta máquina (escala linear no `count`) |
| Modo full vs chunk (24 PIs, mesma cobertura) | full 6,1 s vs chunk 3,3 s — full 2× mais lento por causa do `expand_tt` |

No circuito real `sin` (5416 nodes, 225 níveis): largura mediana de nível é
12 e **112 de 225 níveis têm menos gates que cores**, ou seja, o paralelismo
por nível fica quase serial em metade do circuito.

Validação de corretude usada na revisão: full e chunk produzem distribuições
idênticas após normalizar pela escala (full conta sobre 2^suporte_local;
chunk sobre `count`; razão = `count / 2^suporte`). Qualquer refatoração deve
repetir essa comparação.

## Já implementado

- **(2026-06-09) Validação de faixa + estimativa de memória no chunk**:
  `start + count <= 2^n_pis` é validado em `app.rs` (`chunk_range_error`) e
  com assert em `simulate_chunk`; antes, faixas fora da tabela contavam
  padrões repetidos silenciosamente. O chunk estima o pico de memória e
  recusa rodar quando excede o `MemAvailable` do sistema
  (`CIRCUIT_SIM_FORCE_MEM=1` ignora a checagem).

- **(2026-06-09) Item 1 — Paralelismo por blocos verticais no chunk**:
  `simulate_chunk` agora divide `[start, start+count)` em blocos
  (`--block-size`, default 2^20 vetores com auto-shrink para runs pequenos)
  e paraleliza **sobre os blocos** com `fold/reduce` do rayon;
  `simulate_block` roda o circuito inteiro sequencialmente por bloco, gera
  PIs on-the-fly por bloco e acumula histogramas por thread. A soma é
  inteira, então o resultado é determinístico e idêntico para qualquer
  tamanho de bloco. A estimativa de memória passou a ser
  `threads × (vetores_vivos × words_do_bloco × 8 + histogramas)` —
  independente do `count` total — e a sugestão de erro mudou de `--count`
  para `--block-size`. **Resultados medidos (12 cores, saídas
  byte-idênticas ao código antigo em todos os casos):**
  - bench24 (1000 gates) 2^24: 3,28 s → 1,70 s (1,9×); RSS 657 → 75 MB (8,8×)
  - bench40 (1440 gates) 2^24: 6,54 s → 4,28 s (1,5×); RSS 1,27 GB → 159 MB (8×)
  - circuito profundo (300 níveis × 4 gates, pior caso do paralelismo por
    nível) 2^24: 7,10 s a 297% de CPU → 2,47 s a 1023% (2,9×); RSS 160 → 27 MB
  - 45 PIs com `--count 2^32`: 297 ms / 11 MB de RSS (antes: ~1,5 GiB e
    bloqueado pela checagem de memória); memória agora constante no `count`
  - fluxo distribuído validado: 2 parciais `--binary` + `merge` ==
    run único; faixas desalinhadas/ímpares idênticas entre blocos

- **(2026-06-25) Itens 2–10 + correção de geração de PI** — todos os itens
  pendentes implementados e validados. Resumo das medições (12 cores,
  `cargo build --release`, comparação contra o binário em `HEAD`):
  - **Itens 2–4 (kernel)**: `compute_joint_counts` em árvore de máscaras,
    `eval_output_words` sem cópias (inversão inline via XOR) e
    `compute_majority_words` sem alocações (somador em registradores). Saídas
    byte-idênticas ao código antigo. bench40 (fanin 2–4) 2^23: 1003 ms →
    635 ms (1,6×); bench de fanin 5–8 2^20: 9236 ms → 1870 ms (**4,9×**),
    confirmando o ganho ~n/2× do laço quente.
  - **Item 5 (modo full, `expand_tt` em nível de word)**: inserção de uma
    variável por vez (duplicação de blocos para `p ≥ 6`, butterfly Morton em
    u128 para `p < 6`). Circuito de 24 PIs/suporte-máx 24: full 227 ms →
    38 ms (**5,9×**), byte-idêntico.
  - **Item 6**: `gen_pi_word`/`STANDARD_PI_WORDS` movidos para `shared.rs` e
    compartilhados entre full e chunk; `resolve_fanin_tt` retorna `Cow` (borrow
    quando o suporte casa). Full byte-idêntico.
  - **Itens 7–8 (merge/energy streaming)**: `merge_partials` valida só os
    cabeçalhos numa primeira passada e acumula um arquivo por vez (no máximo um
    `PartialData` vivo); `energy` pula records cujo `gate_id` não é o alvo sem
    descomprimir LZ4. Merge de faixas desalinhadas == run único; energia pelo
    caminho de skip == valor do merge.
  - **Item 9 (`run_parallel_chunks.py`)**: `ThreadPoolExecutor` com
    `--max-workers` (default = nº de CPUs) e `RAYON_NUM_THREADS = cores //
    max_workers` exportado aos filhos, evitando oversubscription.
  - **Item 10 (guard-rails)**: teto `MAX_GATE_ARITY = 28` no parser
    (`circuit.rs`) e em `checked_histogram_len`; estimativa de memória do modo
    full em `app.rs` (com bypass `CIRCUIT_SIM_FORCE_MEM`); erro amigável quando
    o JSON está no esquema legado (node com `op`, sem `fanout`) — testado em
    `sin.json`.
  - **Correção de bug pré-existente em `gen_pi_word`** (descoberta ao validar o
    fluxo distribuído): para PI em posição de bit `j ≥ 6`, a versão antiga
    devolvia uma palavra constante, assumindo `base` alinhado a 64. Com
    `--start` desalinhado ou `--block-size` não múltiplo de 64 (ambos gerados
    pelo `run_parallel_chunks.py`), a palavra cruza um flip do bit `j` e as
    contagens ficavam silenciosamente erradas para circuitos com ≥ 7 PIs. A
    nova versão calcula a palavra correta (duas corridas contíguas separadas no
    flip); teste de regressão bit-a-bit em `shared.rs`. Após a correção, o merge
    desalinhado passou a ser idêntico ao run único.

---

## Itens pendentes

> **Status (2026-06-25): todos concluídos.** As descrições abaixo são mantidas
> como registro do problema/solução; o resumo das medições está na seção
> "Já implementado".

### Item 2 — Kernel: árvore de máscaras em `compute_joint_counts` ✅

**Prioridade: alta. Esforço: baixo. Ganho: ~n/2× no laço mais quente (3-5×
para fanin típico de 3-5).**

**Problema.** `compute_joint_counts` (src/sim/shared.rs:174-209) é chamada
duas vezes por gate (joint de entrada e de saída) sobre todos os words e
custa O(n · 2^n) operações por word: para cada um dos 2^n padrões refaz n
ANDs e recomputa `!signals[i][w]`. Há ainda bounds-check de
`signals[i][w]` no laço interno.

**Solução.** Expansão em árvore das máscaras por word:

```text
masks = [palavra_mask]              # nível 0
para cada sinal s (do MSB para o LSB do padrão):
    novas_masks[2j]   = masks[j] & !s[w]
    novas_masks[2j+1] = masks[j] &  s[w]
no final: counts[p] += popcount(masks[p])
```

Total de ANDs por word: 2 + 4 + … + 2^(n+1) ≈ 2^(n+1), contra n·2^n da
versão atual. Implementar com dois buffers `Vec<u64>` de tamanho 2^n
reutilizados entre words (alocados uma vez fora do laço de words), e ler
`signals[i][w]` uma vez por word para variável local (elimina bounds check).

**Cuidados.**
- Manter a convenção de indexação big-endian (signal[0] → MSB), documentada em `NodeResult` (shared.rs:16-21).
- Caso n = 0 e o mascaramento do último word permanecem como estão.
- Para n grande (≥ ~12, raro), o buffer de 2^n words estoura cache; se aparecer no perfil, usar a alternativa por elemento (montar índice bit a bit por posição, O(64·n) por word). Provavelmente desnecessário: fanins típicos são ≤ 8.

**Validação.** Testes de unidade comparando com a implementação atual em
sinais aleatórios para n = 1..10, incluindo último word parcial.

---

### Item 3 — Kernel: eliminar cópias em `eval_output_words` ✅

**Prioridade: alta. Esforço: baixo. Ganho: elimina alocações + memcpy de
todos os operandos em toda avaliação de fanout.**

**Problema.** `eval_output_words` (src/sim/shared.rs:64-76) constrói
`prepared`: uma cópia completa (alocada) de cada sinal de entrada, só para
aplicar inversão e máscara. Para gates com vários fanouts, as mesmas
entradas são re-copiadas para cada fanout.

**Solução.** Aplicar a inversão inline no laço da operação com uma máscara
XOR (`inv = if inverted { !0u64 } else { 0 }`):

- AND/OR/XOR: `r[w] op= (input[w] ^ inv)`;
- a máscara do último word só precisa ser aplicada ao resultado final (uma
  vez), não a cada operando — AND/OR/XOR preservam zeros fora da faixa desde
  que o acumulador inicial seja mascarado;
- Wire: `out[w] = input[w] ^ inv`, mascarar no final;
- Majority: passar `(slice, inv_mask)` para `compute_majority_words` e
  aplicar o XOR na leitura de cada word (ver Item 4).

**Validação.** Mesmos testes do Item 2 (comparação direta com a versão
atual); atenção a entradas invertidas + último word parcial, onde os bits
fora da faixa viram 1 após inversão — por isso o mascaramento final é
obrigatório.

---

### Item 4 — Kernel: `compute_majority_words` sem alocações intermediárias ✅

**Prioridade: média. Esforço: baixo.**

**Problema.** `compute_majority_words` (src/sim/shared.rs:118-168) aloca
dois vetores novos por entrada por bit de soma (o `unzip` em shared.rs:127)
e percorre vetores inteiros várias vezes.

**Solução.** Processar word a word: para cada índice `w`, manter os bits de
soma (`sum_bits[k]`) e o carry em variáveis locais `u64` (no máximo
`log2(n)+1` registradores) e fazer o circuito somador + comparação com o
threshold inteiramente em registradores. Zero alocação, uma única passada
pelos dados, e combina naturalmente com a leitura `input[w] ^ inv` do
Item 3.

**Validação.** Comparar com a versão atual para n = 1, 3, 5, 7, 9 entradas
com padrões aleatórios.

---

### Item 5 — Modo full: `expand_tt` em nível de word ✅

**Prioridade: média (alta se o modo full for usado com frequência).
Esforço: médio. Ganho: full deixou de ser 2× mais lento que chunk no
benchmark; deve ficar mais rápido que chunk.**

**Problema.** `expand_tt` (src/sim/full.rs:100-111) expande a tabela do
suporte antigo para o novo bit a bit: O(2^old_k) iterações, com remontagem
do índice em O(old_k) por bit setado. Com suporte 25 são ~33M iterações por
fanin expandido. É o motivo de o full ter medido 6,1 s contra 3,3 s do chunk
na mesma cobertura.

**Solução.** Expandir inserindo uma variável por vez, em nível de word
(a tabela dobra a cada variável inserida):

- posição inserida `p >= 6`: a inserção duplica blocos de 2^(p-6) words —
  copiar blocos com `copy_from_slice` (o código de broadcast em
  full.rs:113-133 já faz a duplicação; falta substituir o scatter inicial);
- posição inserida `p < 6`: "esticar" cada word em dois com sequências
  shift/mask clássicas de bit-interleave, ou `_pdep_u64` (BMI2) com máscara
  `0b…0101`/equivalente para a posição — cada word antigo gera dois words
  novos com 2 pdeps;
- iterar as inserções da posição mais baixa para a mais alta (ou vice-versa,
  desde que consistente com a ordem do suporte — manter os testes de
  consistência full vs chunk como rede de segurança).

Complexidade final: O(2^new_k/64 · número_de_inserções) em words, contra
O(2^old_k · old_k) bit a bit.

**Validação.** Teste de unidade: para suportes aleatórios aninhados
(old ⊂ new, k até ~20), comparar com a implementação atual. Repetir a
comparação full vs chunk normalizada do baseline.

---

### Item 6 — Modo full: não materializar TTs de PI; evitar clones ✅

**Prioridade: média. Esforço: baixo.**

**Problemas** (src/sim/full.rs):

1. `gen_pi_tt` (full.rs:34-70) aloca e preenche a tabela completa
   (4 MB com suporte 25) para **cada fanin de PI de cada gate**, e o laço
   `pos < 6` monta o padrão bit a bit (64 iterações) em vez de usar a
   constante `STANDARD_PI_WORDS` já existente em sim/chunk.rs.
2. `resolve_fanin_tt` (full.rs:153) faz `tt.clone()` mesmo quando os
   suportes são idênticos — cópia de megabytes sem necessidade.

**Soluções.**

1. Compartilhar o gerador de words de PI entre full e chunk (mover
   `STANDARD_PI_WORDS`/`gen_pi_word` para `shared.rs`); o padrão de PI numa
   tabela local é uma fórmula por word (posição no suporte), então o ideal é
   gerar word a word dentro do kernel sem materializar o vetor. Solução
   intermediária barata: preencher com a constante para `pos < 6` e runs de
   `!0`/`0` para `pos >= 6` (já é assim), mas cachear por (pi, suporte) no
   nível, ou ao menos por gate.
2. Trocar o retorno de `resolve_fanin_tt` para `Cow<'_, [u64]>` (borrow
   quando suporte igual, owned quando expande/gera).

**Validação.** Resultados idênticos no full em circuitos de teste; medir
tempo e RSS do full no benchmark de 24 PIs.

---

### Item 7 — Merge streaming de parciais ✅

**Prioridade: alta para o fluxo de 45 bits. Esforço: baixo.**

**Problema.** `read_validated_partials` (src/io/partial_bin.rs:381-425)
carrega **todos** os parciais decodificados em memória
(`Vec<PartialData>`) antes de acumular. Num fluxo de 45 bits com milhares
de parciais (e histogramas de 2^fanin por gate), o merge estoura memória.

**Solução.** Acumular um arquivo por vez:

1. Primeira passada leve: ler só os cabeçalhos (hash, n_pis, start, count)
   para validar compatibilidade e sobreposição de faixas (ordenar por
   `start` exige só os cabeçalhos).
2. Segunda passada: para cada arquivo, decodificar, somar em `acc`
   (`HashMap<u32, NodeResult>`), validar o schema do arquivo contra o do
   primeiro **enquanto soma**, e descartar.

O custo extra é reabrir cada arquivo (ou guardar os bytes brutos de um
arquivo por vez). A validação de schema por arquivo já existe
(`record_schema`); basta movê-la para dentro do laço de acumulação.

**Validação.** Testes existentes de merge continuam passando; teste novo com
3+ parciais; medir RSS do merge com centenas de parciais sintéticos.

---

### Item 8 — `energy`: pular records sem decodificar ✅

**Prioridade: média. Esforço: trivial.**

**Problema.** `local_energy_from_partials` usa `read_partial_bin`, que
descomprime LZ4 e decodifica o histograma de **todos** os records de todos
os parciais (partial_bin.rs:243-259), mesmo quando `gate_id` não é o
procurado. Para consultar 1 gate em milhares de parciais grandes, quase todo
o trabalho é jogado fora.

**Solução.** Variante de leitura que, após ler os metadados do record
(`codec`, `gate_id`, …, `stored_payload_len`), compara o `gate_id`: se não
for o alvo, avança `stored_len` bytes (`ByteReader::take`) sem
descomprimir/decodificar. A validação completa de schema pode ser relaxada
nesse caminho (cabeçalho + metadados de record bastam); documentar isso.

**Validação.** Mesmo resultado do caminho atual nos testes existentes
(`merge_preserves_entropy_semantics` cobre a semântica); benchmark com
parciais grandes.

---

### Item 9 — `run_parallel_chunks.py`: pool de workers e controle de threads ✅

**Prioridade: baixa — com o Item 1 implementado, um único processo já usa
todos os cores e tem memória limitada pelo bloco; o script só faz sentido
como orquestrador entre máquinas. Esforço: baixo.**

**Problema.** O script (scripts/run_parallel_chunks.py:128-154) lança
**todos** os chunks como processos simultâneos via `Popen`, e cada processo
usa rayon com todos os cores. Para 45 bits, onde a memória força milhares de
chunks, isso significa milhares de processos concorrentes: OOM e
oversubscription massiva (N processos × 12 threads).

**Solução.**

1. Pool de workers (`concurrent.futures.ThreadPoolExecutor` despachando
   `subprocess.run`, `max_workers` padrão = `os.cpu_count()`), com flag
   `--max-workers`.
2. Exportar `RAYON_NUM_THREADS` coerente para os filhos (ex.:
   `cores // max_workers`, mínimo 1).
3. Opcional: ler a estimativa de memória que o binário agora imprime (ou
   calcular `peak_vectors × count/8` via um modo `--dry-run`) e limitar
   `max_workers` também pela memória.

**Validação.** Rodar com `num_chunks` ≫ cores num circuito médio e conferir
que o número de processos simultâneos respeita o limite e o resultado do
merge é idêntico ao de uma execução única.

---

### Item 10 — Guard-rails adicionais ✅

**Prioridade: baixa. Esforço: trivial cada um.**

1. **Teto para `n_inputs`/`n_outputs`**: um gate com 30 fanins aloca um
   histograma de 2^30 × 8 B = 8 GB sem aviso. Impor um teto prático (~25-28,
   constante nomeada) com erro claro, tanto no parser do circuito
   (circuit.rs) quanto na leitura de parciais (`checked_histogram_len` em
   partial_bin.rs:165 hoje só barra em 2^63).
2. **`--mode full` forçado**: `ensure_full_mode_supported` (app.rs) aceita
   suporte até 63 e morre por OOM ao alocar 2^suporte bits por sinal.
   Adicionar estimativa de memória análoga à do chunk
   (`pico_de_TTs_vivas × 2^max_support / 8`) com a mesma mensagem amigável.
3. **`sin.json` desatualizado**: o único exemplo do repositório está no
   esquema antigo (`op` no node, sem `fanout`) e o parser atual o rejeita
   com panic. Regenerar no formato novo ou remover, e considerar mensagem de
   erro amigável quando o JSON tiver o esquema antigo (detectar campo `op`
   no node).

---

## Ordem recomendada de execução

1. **Itens 2 + 3** (kernel, baixo risco, ganho imediato estimado de 2-4×
   combinado) — o laço quente agora roda dentro de `simulate_block`, então
   os ganhos do kernel multiplicam o ganho já obtido pelos blocos verticais.
   Usar os testes de equivalência por blocos (`split_blocks_match_single_block_run`)
   e a comparação full vs chunk normalizada como rede de segurança.
2. **Itens 7 + 8** (merge/energy) — necessários para o fluxo distribuído de
   45 bits entre máquinas.
3. **Itens 4, 5, 6** (majority, modo full) — conforme o uso do modo full.
4. **Itens 9 + 10** (script e guard-rails).

---

# Revisão 2026-07-02 — foco em síntese (IWLS2026)

Revisão orientada ao uso do simulador dentro do fluxo de síntese direta do
`PLANO_SINTESE_IWLS2026.md` (n ≤ 16 PIs, nós multi-saída com fanout-garbage
nativo, entropia recalculada repetidamente por porta). Baseline medido antes
das mudanças: modo full com 16 PIs / 2000 gates = ~12 ms de compute por
invocação (adequado como verificador final); **1 nó com 22 saídas = 10 s e
86 MB sozinho** (explosão 2^n_outputs, inviabiliza fanout-garbage).

## Já implementado (2026-07-02)

- **Item S1 — `output_joint` por pushforward (chunk e full)**: cada saída é
  função determinística do padrão conjunto de fanin, então o histograma de
  saída é derivado do de entrada mapeando cada padrão uma única vez
  (`pushforward_output_joint` em `sim/shared.rs`), em vez de contado sobre os
  words dos sinais de saída (que custava O(2^n_outputs) por 64 vetores).
  Custo: O(2^n_inputs × Σ|inputs dos fanouts|) por gate, **uma vez por run**,
  independente do `count` e de 2^n_outputs (exceto a alocação densa final).
  No chunk, os blocos passaram a acumular **apenas** histogramas de entrada;
  os de saída são materializados uma vez após o reduce (removendo o fator
  `threads ×` da memória de saída — estimativas em `app.rs` atualizadas).
  Índices repetidos em `input` (ex.: XOR(x,x)) são tratados posicionalmente,
  idêntico ao kernel de words. **Medições (12 cores):**
  - nó de 16 fanins com 22 saídas: **10,0 s → 91 ms** (110×); RSS 86 → 29 MB;
    o custo restante é o lado de entrada (fanin 16), não as saídas
  - 16 PIs / 2000 gates, modo full: saída **byte-idêntica** ao binário antigo
  - fluxo distribuído: 2 partials + `merge` == run único (records idênticos)
  - teste diferencial novo em `shared.rs` (pushforward vs contagem por words
    para todos os ops, inversões, multi-saída e índices duplicados) e teste
    de nó multi-saída com valores calculados à mão em `chunk.rs`

- **Item S2 — validação de `suport`/`level`/referências no parser + asserts
  reais em `expand_tt`**: o parser (`circuit.rs`, agora com `parse_circuit`
  testável a partir de string) valida ids únicos e sem colisão com PIs,
  referências de fanin existentes (com índice de saída válido; PIs só saída
  0), níveis estritos (fanin sempre de nível menor — dependência intra-nível
  era inconsistente: funcionava ou não conforme a ordem no chunk e panicava
  no full), `suport` como conjunto de PIs sem duplicatas cobrindo cada PI
  lido e o `suport` de cada fanin, POs conhecidos e fanouts com ≥ 1 entrada.
  Em `full.rs`, `expand_tt` deixou de aceitar suportes de mesmo tamanho como
  no-op (retornava a tabela **reinterpretada sobre variáveis erradas, sem
  erro, inclusive em debug**) — agora exige igualdade real e o check de
  subconjunto virou `assert!` também em release. 13 testes novos de parser +
  2 de `expand_tt`. Motivação: JSON gerado por síntese com `suport` errado
  produzia entropia silenciosamente errada no modo full (demonstrado na
  revisão); agora é erro de carga.

**Nota residual do S1**: a materialização final do `output_joint` continua
densa (2^n_outputs × 8 B, uma vez por gate) porque o relatório de texto e o
formato binário v5 indexam por padrão denso. Com `MAX_GATE_ARITY = 28` um nó
extremo ainda aloca 2 GiB no fim do run (e o relatório JSON correspondente é
gigante). Se a síntese produzir nós com > ~24 saídas, será preciso
representação esparsa nos formatos de saída — decisão de formato, não de
kernel; o tempo de simulação já não depende mais de 2^n_outputs.

- **Item S3 (2026-07-02) — API de biblioteca + modo servidor ✅**
  Implementado em quatro camadas:
  1. **Erros tipados**: `parse_circuit(&str)`/`load_circuit` retornam
     `Result<_, String>` (todas as validações do parser viraram `Err` em vez
     de `panic!`); novo `src/api.rs` com `simulate(&Circuit, &SimOptions) ->
     Result<Vec<NodeResult>, String>` concentrando resolução de modo, checks
     de faixa e os guards de memória (movidos de `app.rs`, agora `Result` e
     com `enforce_memory` desligável por chamada). A CLI converte `Err` em
     exit com mensagem limpa.
  2. **API pública**: re-exports no `lib.rs` (`parse_circuit`, `simulate`,
     `SimMode`/`SimOptions`, `process_circuit`, `simulate_chunk`,
     `pushforward_output_joint`, `entropy`/`local_entropy`/`total_entropy`,
     `NodeResult`).
  3. **Simulação sem relatório**: flag `--no-report` na CLI; o servidor nunca
     escreve em disco.
  4. **Modo servidor** (`circuit_sim serve`, novo `src/server.rs`): JSONL em
     stdin/stdout — `ping`, `sim` (circuito embutido no request, modos
     auto/full/chunk, `per_gate` devolve energia/entropias por gate) e
     `exit`. Erros de validação/memória e panics internos (via
     `catch_unwind`) viram `{"ok":false,"error":...}` sem derrubar o
     servidor. Protocolo documentado no README.

  **Python**: novo `circuitropy/iron_server.py` (`IronSimServer`, thread-safe,
  start lazy, restart automático, singleton `shared_server()`).
  `update_entropy()` usa o servidor automaticamente quando
  `save_entropy=False` (sem processo novo, sem arquivo temporário, sem
  relatório; `CIRCUITROPY_NO_SERVER=1` força o caminho legado, que continua
  intacto e é usado com `save_entropy=True` para gerar partials). Novo método
  `Circuitropy.gate_energies(detailed=False)`: uma simulação → energia de
  todas as portas de uma vez, sem partials. **Medições:** c11_3 (31 nodes,
  7 PIs) 3,22 → 0,62 ms/avaliação (5,2×); c11_8 (81 nodes, 17 PIs) 5,1 →
  1,4 ms (3,5×); entropia idêntica ao caminho legado (o servidor devolve o
  f64 completo; o legado parseava stdout com 6 casas); `gate_energies` ==
  `energy_in` para todos os gates. 45 testes Rust (7 novos de api/server).

## Itens pendentes (revisão 2026-07-02)

### Item S4 — Oráculo incremental: cache de TTs globais + re-simulação por TFO

**Prioridade: média (alta se o sintetizador não mantiver contabilidade
própria). Esforço: alto. Dependia do S3 (concluído em 2026-07-02): a base
natural é estender o modo servidor com comandos `load`/`edit`/`energy`
mantendo estado entre requests, ou usar a API Rust diretamente.**

**Problema.** Recomputar entropia após uma edição local re-simula o circuito
inteiro. Mas a contribuição `H(joint fanin) − H(joint fanout)` de um gate
depende só das TTs dos seus fanins; uma edição local só altera as
contribuições dos gates no **TFO** (transitive fanout) da edição. Com n ≤ 16,
a TT global de qualquer sinal ocupa ≤ 8 KiB — cabe manter todas vivas.

**Solução.**
1. Estrutura persistente entre consultas: TT global (2^n bits) por saída de
   nó, mais `input_joint`/entropia por gate.
2. Em `add_gate`/`remove_gate`/`replace_gate`: recomputar TTs apenas no TFO
   do nó editado (BFS pelos consumidores), refazer `input_joint` (via
   `compute_joint_counts` sobre as TTs) e `output_joint` (via pushforward) só
   dos gates cujas TTs de fanin mudaram; atualizar o S total pela diferença.
3. Custo por edição: O(|TFO| × 2^n/64 × fanin médio) — microssegundos para
   n ≤ 16 em circuitos de milhares de gates; adicionar gate novo na fronteira
   custa só o próprio gate (TFO vazio).
4. Hash estrutural por gate (op, fanins canônicos, inversões) em vez do FNV
   do texto do JSON, para memoizar sinais idênticos entre candidatos e
   invalidar partials de forma semântica em vez de textual.

**Validação.** Equivalência exata (contagens inteiras) entre o caminho
incremental e `process_circuit` do zero após sequências aleatórias de
edições; benchmark de edições/s num circuito de 2000 gates.

## Estimativa de impacto para 2^45 (atualizada após o Item 1)

Com o Item 1 medido: bench40 2^24 caiu de 6,54 s para 4,28 s. Extrapolando
linearmente, 2^45 num circuito de ~1500 gates fica em **~104 dias** numa
máquina de 12 cores (antes ~160), com memória constante (~160 MB) em vez de
proporcional ao `count`. Com o kernel otimizado (Itens 2-4, ~3× esperado no
laço quente): **~30-40 dias por máquina**, linearmente divisível entre
máquinas via chunks + `merge`. Em circuitos profundos de níveis estreitos
(caso `sin`/aritméticos) o ganho do Item 1 já medido é ~3× — a extrapolação
acima é conservadora para esses casos.
