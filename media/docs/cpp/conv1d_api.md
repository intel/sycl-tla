# Depthwise causal conv1d on Xe: `cute::conv1d_dw`

The register-level depthwise causal conv1d atom `cute::conv1d_dw`, driven by block2D
loads and stores. One call serves both a prefill-style tile of positions and a
one-position decode step.

| Layer | Where |
|---|---|
| Arch atom `Xe_Conv1D_Dw<ElementIn, float, Width, PosPerTile, ChanPerLane>` | [`include/cute/arch/conv_xe.hpp`](../../../include/cute/arch/conv_xe.hpp) |
| Capability traits, `choose_xe_conv1d_impl` | [`include/cute/atom/conv_atom_xe.hpp`](../../../include/cute/atom/conv_atom_xe.hpp) |
| Verb `cute::conv1d_dw(src, wgt, dst)` | [`include/cute/convolution/conv1d.hpp`](../../../include/cute/convolution/conv1d.hpp) |

## The atom

```cpp
cute::conv1d_dw(src, wgt, dst);   // SubgroupTensors, fp32 accumulation
```

| Operand | Shape (rows, channels) | Meaning |
|---|---|---|
| `src` | `(PosPerTile + Width - 1, C)` | the halo'd input window, oldest row first |
| `wgt` | `(Width, C)` | per-channel taps, **tap-major** |
| `dst` | `(PosPerTile, C)` | outputs; converted to `dst`'s element type once |

`dst[t][c] = sum_{i < Width} src[t + i][c] * wgt[i][c]`. Row `t + Width - 1` is the
current position and pairs with tap `Width - 1`, the PyTorch/vLLM causal
convention.

- **`PosPerTile`** is the number of output positions one call produces. It is a
  generic tile size: a prefill tile uses up to 8 (the block2D store height
  limit), a decode step uses 1. (It was named `TokPerTile` before.)
- **`ChanPerLane`** is how many channels one work-item holds; with d32 block2D
  messages over bf16 it is 2.
- All shapes are deduced from the fragments' TV layouts, and the verb
  `static_assert`s that `src`, `wgt` and `dst` agree on which channel each
  lane slot holds. A depthwise conv never mixes channels, so it needs slot
  agreement, not absolute channel indices.
- Accumulation is always fp32: tap 0 is a `mul`, taps `1..W-1` are `mad`. The
  schedule is the same for every caller, which is what makes prefill and decode
  agree to the bit.
- Global memory access is deliberately not part of the verb. Filling `src` —
  including the halo from a conv state — is the caller's job.

Coverage: [`test/unit/cute/intel_xe/conv1d_dw.cpp`](../../../test/unit/cute/intel_xe/conv1d_dw.cpp)
(`Width` 2/4/8, `PosPerTile` 1/4/8 including the decode shape, both fragment
orderings, bf16 and fp32 destinations).

## Weights must be tap-major

The model stores `conv_weight` channel-major, `[conv_dim, conv_width]`. The atom
needs all `W` taps of a channel in one lane's fragment, and a block2D load reads a
`(rows × channels)` tile with channels stride-1, so a channel-major surface can
only deliver one tap per message. A caller therefore reads a **tap-major** copy,
`[conv_width, conv_dim]`, read every launch and written never; build it once at model
load.

Benchmark: [`benchmarks/atoms/conv1d`](../../../benchmarks/atoms/conv1d/README.md).
