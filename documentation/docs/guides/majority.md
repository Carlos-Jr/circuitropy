# Majority Recognition

Synthesis tools work on graphs of 2-input ANDs and inverters. A majority or an
XOR that goes through them comes back as a handful of AND/OR gates that compute
the same thing and erase several times more information. The `MAJORITY` method
finds those gates and puts the majority back:

```python
from circuitropy import MAJORITY, Circuitropy

circuit = Circuitropy("circuit.v")
recognised = circuit.copy().apply(MAJORITY)
```

It never changes what the circuit computes, and never increases its energy, its
number of gates or its depth.

## Why it matters

A gate erases `H(inputs) - H(output)` bits (see [Shannon Entropy](entropy.md)).
With independent, equally likely inputs, a majority of three is one gate that
erases 3 − 1 = 2 bits. Written with 2-input gates it erases about twice as much,
because every intermediate signal is one more place where information is lost.
The gap widens with the number of inputs:

| Majority of | As one `M` gate | ABC `strash` | ABC `resyn2` |
|---|---:|---:|---:|
| 3 inputs | 1 gate, 2.0 bits | 5 gates, 4.9 bits | 4 gates, 4.0 bits |
| 5 inputs | 1 gate, 4.0 bits | 25 gates, 23.6 bits | 10 gates, 9.9 bits |
| 7 inputs | 1 gate, 6.0 bits | 99 gates, 88.2 bits | 36 gates, 33.1 bits |

An AND or an OR that is not part of a majority stays as it is. It already is a
majority with a constant input, `a & b = M(a, b, 0)` and `a | b = M(a, b, 1)`,
and writing it that way erases exactly the same amount.

## The method

There are five steps. The first three find every place where a majority could go;
the last two decide which of them are worth it.

### 1. Cuts: which signals a gate can be written over

A *cut* of a gate is a set of signals, its *leaves*, that every path from the
primary inputs to the gate goes through. The gate is a function of the leaves of
any of its cuts, whatever lies between them.

Cuts are built from the inputs up. The cuts of a gate are the unions of one cut
of each signal it reads, plus the gate by itself. Two rules keep them few:

- a cut with more than `max_inputs` leaves is dropped;
- a cut that contains another cut of the same gate is dropped, since the smaller
  one already describes the gate.

No other limit applies, so every remaining cut is examined.

### 2. Truth tables: what the gate computes over those signals

For each cut, the method computes the gate's truth table as if the leaves were
independent variables. The table for a majority of three has 8 bits, one per
combination of the leaves.

If two leaves are related, some of those combinations never happen in the
circuit. Requiring the table to match on all of them anyway is what makes the
replacement valid without knowing anything else about the circuit.

### 3. Candidates: which tables are a majority

A table is a candidate when it is:

- the majority of its 3 leaves (or 5, or 7, depending on `max_inputs`), with any
  of them inverted;
- the XOR or XNOR of 2 leaves.

An inverted output needs no case of its own, because majority is self-dual:
`~M(a, b, c) = M(~a, ~b, ~c)`. The 2ⁿ ways of inverting the inputs therefore
cover every variant, and recognising one is a single table lookup.

The XORs are there because majorities need them. In an adder, the carry and the
sum share their gates, and a carry cannot give them up while the sum still
reads them. The [example below](#example-a-full-adder) shows it in numbers.

### 4. Energies: what each choice costs, measured once

Replacing a gate by a candidate keeps the function of its output signal. So
**every signal that remains in the circuit computes what it always did**, no
matter which replacements are made. The energy of a gate depends only on the
signals it reads and on its output, which means that the energy of each original
gate and of each candidate is a fixed number.

The method adds all the candidates to the circuit as extra gates and simulates it
once, on the video card when that is faster. That single run gives the exact
energy of every possible choice, correlations between signals included, with no
estimate and no assumption of independence.

### 5. Choice: which replacements to keep

The energy of a circuit is the sum over the gates it needs. Choosing a candidate
adds its energy and releases the gates that nobody else reads, so what a
replacement is worth depends on the others.

The search visits each gate in topological order, takes its current
implementation out along with everything only it was using, tries every
alternative, and keeps the cheapest. It repeats until a whole pass changes
nothing. This is the *exact area* technique of FPGA technology mapping, with
measured energy in place of area. Between choices of equal energy, the one with
fewer gates wins.

A search that takes one step at a time can miss replacements that only pay off
together, so it runs from two starting points and the better result is kept:

- **the circuit as it came.** No step raises the energy, so the result can never
  be worse than the original;
- **the circuit with everything replaced.** The same search first reduces its
  number of gates and then its energy, undoing the replacements that do not pay
  off.

Choosing the best combination is a covering problem with no known fast exact
solution, so the search does not guarantee the optimum. It comes very close: on
163,000 random circuits small enough to try every combination, it found the best
one in all but 8. In rare cases, applying the method a second time finds a little
more.

## Example: a full adder

This is a full adder as ABC writes it. No line in it is an XOR or a majority:

```verilog
module full_adder(a, b, c, s, co);
  input a, b, c;
  output s, co;
  wire n1, n2, n3, n4, x;
  assign n1 = a & b;
  assign n2 = ~a & ~b;
  assign x  = ~n1 & ~n2;
  assign n3 = x & c;
  assign n4 = ~x & ~c;
  assign s  = ~n3 & ~n4;
  assign co = n1 | n3;
endmodule
```

![Full adder made of ANDs and ORs](../assets/images/full_adder_and_or.png)

In the drawing, gates 0 to 6 are `n1`, `n2`, `x`, `n3`, `n4`, `s` and `co`, and
dashed edges are inverted.

Three candidates turn up:

| Gate | Cut | It is | Its energy now | As one gate |
|---|---|---|---:|---:|
| `x` | `{a, b}` | `a ^ b` | 0.5 bits | 1.0 bit |
| `s` | `{x, c}` | `x ^ c` | 0.5 bits | 1.0 bit |
| `co` | `{a, b, c}` | `M(a, b, c)` | 0.5 bits | 2.0 bits |

Each one is more expensive than the gate it replaces. What pays for it are the
gates it releases, `n1` to `n4`, which erase 1.19 bits each:

| Replaced | Gates | Energy |
|---|---:|---:|
| nothing | 7 | 6.25 bits |
| only `co` | 7 | **7.75 bits** |
| only `x` | 6 | 5.57 bits |
| only `s` | 6 | 5.57 bits |
| `x`, `s` and `co` | 3 | **4.00 bits** |

Recognising the majority alone makes the circuit *worse*. It releases nothing:
`n1` is still read by `x`, and `n3` by `s`. Once the two XORs are recognised as
well, all four gates go away and the energy drops by 36%.

![The same full adder with two XORs and a majority](../assets/images/full_adder_majority.png)

This is why the method measures energy instead of replacing every majority it
sees, and why it looks for XORs too. With `xor=False` this adder is left as it
is.

## What is guaranteed

**The function.** Each candidate matches its gate on every combination of the
leaves, so every signal that stays keeps its value for every input.

**Gates and depth.** Every gate of the result takes the place of a gate of the
original, one for one, so there are never more of them. The leaves of a cut are
always at lower levels than the gate, so no gate moves to a higher level.

**Energy.** The first starting point is the original circuit, no step raises its
energy, and the second one is only used when it ends up better.

There is also a case where the gain is certain before any measurement: **when the
gates between the leaves and the output are read by nobody else, one gate never
erases more than they do together.** To see why, follow the information in the
signals still to be used as the gates are evaluated one by one. It starts as
`H(leaves)` and ends as `H(output)`. Each gate discards some of its inputs and
adds its own output, so it can lower that amount by at most `H(its inputs) - H(its
output)`, which is its energy. Adding up all the gates:

```text
sum of their energies  >=  H(leaves) - H(output)  =  energy of the single gate
```

When some of those gates are shared, the argument no longer holds, as the adder
shows, and only the measurement can tell.

## Options

```python
circuit.apply(MAJORITY, max_inputs=5, xor=True, objective="energy", gpu=None)
```

| Option | Default | Description |
|---|---|---|
| `max_inputs` | `3` | Largest majority to look for: `3`, `5` or `7`. |
| `xor` | `True` | Also recognise 2-input XOR and XNOR gates. |
| `objective` | `"energy"` | What to minimise: `"energy"`, or `"gates"` for the number of gates. |
| `gpu` | `None` | Where to simulate, as in `update_entropy()`. |

**`max_inputs`.** The number of cuts grows quickly with it. On `sin.v` (5416
gates) the method takes about half a second with 3, two seconds with 5 and over a
minute and a half with 7, and finds the same gates. Use 5 or 7 when the circuit
is likely to have had wider majorities before synthesis.

**`objective="gates"`** does not simulate anything, so it also works for circuits
with too many inputs to have their entropy computed. In exchange, it does not
guarantee the energy: a replacement can save a gate and still erase more. The
function, gates and depth guarantees hold as before.

## In pipelines and on the command line

The pass is called `majority` (alias `maj`), and takes the same options except
`gpu`, which comes from the pipeline:

```python
from circuitropy import OptimizationContext, Pipeline

pipeline = Pipeline(["abc", "majority", "energy_oriented"])
report = pipeline.run(circuit, OptimizationContext(compute_entropy=True))
print(report.format_table())
```

```yaml
passes:
  - abc:
      script: "resyn2"
  - majority:
      max_inputs: 5
  - energy_oriented
compute_entropy: true
```

```bash
circuitropy optimize circuit.v --method majority --entropy -o out.json
circuitropy optimize circuit.v --pipeline pipeline.yaml -o out.json
```

**Run it after ABC and before EO/DO.** ABC would break the majorities again. EO
and DO create nodes with several outputs, which this method leaves as they are,
and they do better when they start from fewer gates.

## Results

Four adders, written with one 3-input XOR and one majority per bit, and `sin.v`,
which has only ANDs and ORs. Each one went through ABC's `resyn2` and then
through `MAJORITY`:

| Circuit | As written | After ABC | After `MAJORITY` |
|---|---:|---:|---:|
| 2-bit adder | 4 gates, 8.0 bits | 18 gates, 17.1 bits | 6 gates, 8.0 bits |
| 4-bit adder | 8 gates, 16.0 bits | 34 gates, 31.8 bits | 12 gates, 16.0 bits |
| 8-bit adder | 16 gates, 32.0 bits | 66 gates, 61.3 bits | 24 gates, 32.0 bits |
| 11-bit adder | 22 gates, 44.0 bits | 90 gates, 83.4 bits | 33 gates, 44.0 bits |
| `sin.v` | 5416 gates, 3409.5 bits | 5039 gates, 3275.4 bits | 3846 gates, 2531.4 bits |

The adders get back exactly the energy they had before ABC, with two gates in
place of each 3-input XOR. Their depth comes back too: 23 levels to 8 in the
8-bit one. In `sin.v` the method uncovers 213 majorities and 596 XORs.

The gain adds to that of `ENERGY_ORIENTED`:

| Circuit, after ABC | `ENERGY_ORIENTED` | `MAJORITY`, then `ENERGY_ORIENTED` |
|---|---:|---:|
| 8-bit adder | 32.3 bits | 16.2 bits |
| 11-bit adder | 44.4 bits | 22.2 bits |
| `sin.v` | 1131.3 bits | 839.3 bits |

## Limits

- **Only signals that exist in the circuit can be inputs of a majority.** If
  synthesis removed one of them, or if the logic would have to be restructured to
  expose the majority, it is not found.
- **Combinations of the leaves that never occur are not exploited.** A gate that
  behaves as a majority only because some of its inputs are related is not
  recognised.
- **XORs are recognised two inputs at a time.** A 3-input XOR comes back as two
  gates. When its inputs are independent, the total energy is the same.
- **Nodes with several outputs are kept**, and no majority is searched for across
  them.

## References

- L. Amarù, P.-E. Gaillardon and G. De Micheli, "Majority-Inverter Graph: A New
  Paradigm for Logic Optimization", *IEEE Transactions on Computer-Aided Design
  of Integrated Circuits and Systems*, vol. 35, no. 5, pp. 806–819, 2016.
  Majority as the basic element of logic synthesis.
- J. Cong, C. Wu and Y. Ding, "Cut Ranking and Pruning: Enabling a General and
  Efficient FPGA Mapping Solution", *FPGA*, pp. 29–35, 1999. Enumeration of cuts.
- A. Mishchenko, S. Chatterjee and R. K. Brayton, "Improvements to Technology
  Mapping for LUT-Based FPGAs", *IEEE Transactions on Computer-Aided Design of
  Integrated Circuits and Systems*, vol. 26, no. 2, pp. 240–253, 2007. The search
  with reference counts used in step 5.
