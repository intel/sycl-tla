# CuTe / CUTLASS API naming — SYCL*TLA guidelines

For engineers and AI coding agents. Applies to every new or renamed function, type, template
parameter, macro, file, test and test helper under `include/cute`, `include/cutlass`, `applications/`
and `test/`.

The authority is the in-repo [Programming Guidelines](programming_guidelines.md); this page does
not replace it. It collects the naming rules from that guide in one place, with a link to each
section, and adds the rules SYCL*TLA follows on top of it, marked *SYCL\*TLA*. Where the two ever
disagree, the Programming Guidelines win; fix this page.

## Rules from the Programming Guidelines

1. **Don't call functions "fast" or "optimized".** The name stops being true when the code, the
   compiler or the hardware changes. Name the algorithm or feature that matters instead
   (`compute_on_host`, not `compute_slowly`).
   [Avoid calling functions "fast" or "optimized"](programming_guidelines.md#avoid-calling-functions-fast-or-optimized)
2. **No highly visible unconstrained templates with common names** in `cute::` or `cutlass::`
   (ADL picks them up in users' code).
   [Avoid creating unconstrained templated functions with common names](programming_guidelines.md#avoid-creating-unconstrained-templated-functions-with-common-names)
3. **Casing.**
   | Kind | Style | Example | Section |
   |---|---|---|---|
   | types, template type parameters | `CamelCase` | `TiledMMA`, `class ElementA` | [Classes and structs](programming_guidelines.md#classes-and-structs) |
   | functions, methods, members, variables | `snake_case` | `make_block_2d_copy` | [Class members](programming_guidelines.md#class-members) |
   | private data and function members | suffix `_` | `stride_` | [Class members](programming_guidelines.md#class-members) |
   | enumerations | `enum class`, `CamelCase` type, `k` prefix on enumerators | `ComplexTransform::kNone` | [Use scoped enums](programming_guidelines.md#use-scoped-enums) |
   | namespaces | all lower case, `cutlass::<category>::<level>` | `cutlass::gemm::kernel` | [Namespaces](programming_guidelines.md#namespaces) |
   | files | `snake_case`, `.hpp` headers, `.cpp` host-only sources (`.h` is 2.x legacy) | `copy_xe_2d.hpp` | [File Names](programming_guidelines.md#file-names) |
   | macros, and only macros | `ALL_CAPS`, prefixed with the module (`CUTLASS_`, `CUTE_`) | `CUTE_HOST_DEVICE` | [Macros](programming_guidelines.md#macros) |
4. **Use a macro only when the preprocessor is the only way.** Never for a literal constant: use
   `constexpr` in a function body and `inline constexpr` at namespace scope.
   [Macros](programming_guidelines.md#macros)
5. **Use CUTLASS's and CuTe's fundamental types** rather than adding a parallel type for the same
   thing. [Use CUTLASS's and CuTe's fundamental types and operations](programming_guidelines.md#use-cutlasss-and-cutes-fundamental-types-and-operations)

## SYCL\*TLA additions

6. **Name what the caller gets, not how it is done.** Implementation choices (inline asm vs C++,
   bit tricks, shift amounts, register tricks) and perf notes go in a comment, not in the name
   (C++ Core Guidelines F.1, NL.1, NL.2).
   - Bad: `add_bias_then_shift_right(x)` · Good: `round_to_bfloat16(x)`
7. **Reuse the existing vocabulary.** Before naming, grep `include/cute` and `include/cutlass` for
   the concept. The same concept gets the same word. Extend an existing API (a new specialization,
   enum value or overload) before you add a new name.
   - Rounding modes already have names: `cutlass::FloatRoundStyle::round_to_nearest`,
     `round_toward_zero`, `round_half_ulp_truncate` (`include/cutlass/numeric_conversion.h`).
   - Conversions use `NumericConverter<Dst, Src, Round>`. Factories use `make_*`. Partitioned
     tensors use `tXsY` (`tAsA`, `tCrC`).
8. **Make template parameters meaningful to the caller.** Pass the type, not a number derived from
   it (C++ Core Guidelines I.4).
   - Bad: `convert<16>(x)` · Good: `convert<bfloat16_t>(x)`
9. **No "new", "v2", "opt" or "improved" in names either**, for the same reason as rule 1.
10. **Keep names short.** Length matches scope: short for locals, more descriptive for public API
    (C++ Core Guidelines NL.7, ES.7). Don't encode types in names (NL.5).
11. **Xe atoms** are named `XE_<OP>[_<VARIANT>]`: `XE_LOAD_2D`, `XE_LOAD_2D_VNNI`, `XE_DPAS_TT`
    (see [xe_rearchitecture.md](xe_rearchitecture.md)).
12. **Tests follow the same rules.** Test and test-helper names describe the behavior being
    checked, not the mechanism it is compared against.
    - Bad: `TEST(Xe_Foo, result_matches_old_asm_path)` · Good: `TEST(Xe_Foo, float_to_bfloat16_rounds_to_nearest)`

## Reviewer check (before approving)

- Can a user who has never seen the implementation guess what each new name does?
- Does an existing CuTe/CUTLASS name or enum already cover it? If yes, reuse it.
- Is any implementation detail, perf claim or version marker in a name? If yes, move it to a comment.
- Does every new name match the casing table above?

## Sources

- [Programming Guidelines](programming_guidelines.md) (in repo, the authority for this page)
- C++ Core Guidelines: https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines
  (F.1, I.4, ES.7, NL.1, NL.2, NL.5, NL.7)
- Existing vocabulary: `include/cutlass/numeric_conversion.h` (`FloatRoundStyle`, `NumericConverter`),
  [cute/0t_mma_atom.md](cute/0t_mma_atom.md) (atom naming), [xe_rearchitecture.md](xe_rearchitecture.md)
  (Xe atoms), [cute/0x_gemm_tutorial.md](cute/0x_gemm_tutorial.md) (`tAsA` convention)
