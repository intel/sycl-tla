/***************************************************************************************************
 * Copyright (c) 2024 - 2024 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits.hpp>

#include <cute/arch/copy_xe.hpp>

namespace cute {

template<class S, class D>
struct Copy_Traits<XE_ATOMIC<S, D>> {
  // Logical thread id to thread idx (one-thread)
  using ThrID = Layout<_1>;

  // Map from (src-thr,src-val) to bit
  using SrcLayout = Layout<Shape<_1,Int<sizeof_bits<S>::value>>>;
  // Map from (dst-thr,dst-val) to bit
  using DstLayout = Layout<Shape<_1,Int<sizeof_bits<D>::value>>>;

  // Reference map from (thr,val) to bit
  using RefLayout = SrcLayout;
};

template<class S, class D>
struct Copy_Traits<XE_1D_LDSM<S, D>> {
    // Logical thread id to thread idx (one-thread)
    using ThrID = Layout<_1>;
    // Map from (src-thr,src-val) to bit
    using SrcLayout = Layout<Shape<_1,Int<sizeof_bits<D>::value>>>;
    // Map from (dst-thr,dst-val) to bit
    using DstLayout = Layout<Shape<_1,Int<sizeof_bits<D>::value>>>;
    // Reference map from (thr,val) to bit
    using RefLayout = SrcLayout;
};

template<class S, class D>
struct Copy_Traits<XE_1D_LOAD_GLOBAL<S, D>> {
    // Logical thread id to thread idx
    using ThrID = Layout<_16>;
    // Map from (src-thr,src-val) to bit
    using SrcLayout = Layout<Shape<_16, Int<sizeof_bits<S>::value>>, Stride<_0, _1>>;
    // Map from (dst-thr,dst-val) to bit: blocked, work-item t holds the D at element t * N
    using DstLayout = Layout<Shape<_16, Int<sizeof_bits<D>::value>>, Stride<Int<sizeof_bits<D>::value>, _1>>;
    // Reference map from (thr,val) to bit
    using RefLayout = DstLayout;
};

template<class S, class D>
struct Copy_Traits<XE_1D_STSM<S, D>> {
    // Logical thread id to thread idx (one-thread)
    using ThrID = Layout<_1>;
    // Map from (src-thr,src-val) to bit
    using SrcLayout = Layout<Shape<_1,Int<sizeof_bits<S>::value>>>;
    // Map from (dst-thr,dst-val) to bit
    using DstLayout = Layout<Shape<_1,Int<sizeof_bits<S>::value>>>;
    // Reference map from (thr,val) to bit
    using RefLayout = SrcLayout;
};

template<class S, class D>
struct Copy_Traits<XE_1D_STORE_GLOBAL<S, D>> {
    // Logical thread id to thread idx
    using ThrID = Layout<_16>;
    // Map from (src-thr,src-val) to bit: blocked, work-item t holds the S at element t * N
    using SrcLayout = Layout<Shape<_16, Int<sizeof_bits<S>::value>>, Stride<Int<sizeof_bits<S>::value>, _1>>;
    // Map from (dst-thr,dst-val) to bit
    using DstLayout = Layout<Shape<_16, Int<sizeof_bits<D>::value>>, Stride<_0, _1>>;
    // Reference map from (thr,val) to bit
    using RefLayout = SrcLayout;
};

template<class S, class D>
struct Copy_Traits<XE_1D_LDSM_BLOCK<S, D>> {
    static constexpr int SBits = sizeof_bits_v<S>;
    using ThrID = Layout<intel::_SGSize>;
    // (src-thr, src-val) -> bit: every work-item reads from the block base
    using SrcLayout = Layout<Shape<intel::_SGSize, Int<SBits>>, Stride<_0, _1>>;
    // (dst-thr, dst-val) -> bit: element v of work-item t is element v * sg_size + t
    using DstLayout = Layout<Shape<intel::_SGSize, Shape<Int<sizeof_bits_v<D> / SBits>, Int<SBits>>>,
                             Stride<Int<SBits>, Stride<Int<SBits * intel::sg_size>, _1>>>;
    using RefLayout = DstLayout;
};

template<class S, class D>
struct Copy_Traits<XE_1D_STSM_BLOCK<S, D>> {
    static constexpr int DBits = sizeof_bits_v<D>;
    using ThrID = Layout<intel::_SGSize>;
    // (src-thr, src-val) -> bit: element v of work-item t is element v * sg_size + t
    using SrcLayout = Layout<Shape<intel::_SGSize, Shape<Int<sizeof_bits_v<S> / DBits>, Int<DBits>>>,
                             Stride<Int<DBits>, Stride<Int<DBits * intel::sg_size>, _1>>>;
    // (dst-thr, dst-val) -> bit: every work-item writes from the block base
    using DstLayout = Layout<Shape<intel::_SGSize, Int<DBits>>, Stride<_0, _1>>;
    using RefLayout = SrcLayout;
};

// Same layouts as XE_1D_LDSM_BLOCK / XE_1D_STSM_BLOCK, on global memory.
template<class S, class D, XeLoadCachePolicy CachePolicy>
struct Copy_Traits<XE_1D_LOAD_GLOBAL_BLOCK<S, D, CachePolicy>> {
    static constexpr int SBits = sizeof_bits_v<S>;
    using ThrID = Layout<intel::_SGSize>;
    using SrcLayout = Layout<Shape<intel::_SGSize, Int<SBits>>, Stride<_0, _1>>;
    using DstLayout = Layout<Shape<intel::_SGSize, Shape<Int<sizeof_bits_v<D> / SBits>, Int<SBits>>>,
                             Stride<Int<SBits>, Stride<Int<SBits * intel::sg_size>, _1>>>;
    using RefLayout = DstLayout;
};

template<class S, class D, XeStoreCachePolicy CachePolicy>
struct Copy_Traits<XE_1D_STORE_GLOBAL_BLOCK<S, D, CachePolicy>> {
    static constexpr int DBits = sizeof_bits_v<D>;
    using ThrID = Layout<intel::_SGSize>;
    using SrcLayout = Layout<Shape<intel::_SGSize, Shape<Int<sizeof_bits_v<S> / DBits>, Int<DBits>>>,
                             Stride<Int<DBits>, Stride<Int<DBits * intel::sg_size>, _1>>>;
    using DstLayout = Layout<Shape<intel::_SGSize, Int<DBits>>, Stride<_0, _1>>;
    using RefLayout = SrcLayout;
};
} // end namespace cute
