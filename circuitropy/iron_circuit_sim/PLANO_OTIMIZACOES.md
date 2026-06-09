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

---

## Itens pendentes

### Item 2 — Kernel: árvore de máscaras em `compute_joint_counts`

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

### Item 3 — Kernel: eliminar cópias em `eval_output_words`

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

### Item 4 — Kernel: `compute_majority_words` sem alocações intermediárias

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

### Item 5 — Modo full: `expand_tt` em nível de word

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

### Item 6 — Modo full: não materializar TTs de PI; evitar clones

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

### Item 7 — Merge streaming de parciais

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

### Item 8 — `energy`: pular records sem decodificar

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

### Item 9 — `run_parallel_chunks.py`: pool de workers e controle de threads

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

### Item 10 — Guard-rails adicionais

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

## Estimativa de impacto para 2^45 (atualizada após o Item 1)

Com o Item 1 medido: bench40 2^24 caiu de 6,54 s para 4,28 s. Extrapolando
linearmente, 2^45 num circuito de ~1500 gates fica em **~104 dias** numa
máquina de 12 cores (antes ~160), com memória constante (~160 MB) em vez de
proporcional ao `count`. Com o kernel otimizado (Itens 2-4, ~3× esperado no
laço quente): **~30-40 dias por máquina**, linearmente divisível entre
máquinas via chunks + `merge`. Em circuitos profundos de níveis estreitos
(caso `sin`/aritméticos) o ganho do Item 1 já medido é ~3× — a extrapolação
acima é conservadora para esses casos.
