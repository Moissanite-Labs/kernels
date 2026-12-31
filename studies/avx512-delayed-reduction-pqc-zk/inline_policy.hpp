#pragma once
// Keep elementary subproducts in registers in the primary build. The control
// build leaves the inlining decision up to the compiler at the same -O3.
#if defined(KERNELS_CONTROL) || !defined(__GNUC__)
#define LEAF_INLINE
#else
#define LEAF_INLINE [[gnu::always_inline]]
#endif
