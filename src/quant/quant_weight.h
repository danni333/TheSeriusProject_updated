#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#include "conversions.h"

namespace serius {
namespace quant {

/// STL allocator returning `Align`-byte aligned storage. std::vector's
/// default allocator only guarantees __STDCPP_DEFAULT_NEW_ALIGNMENT__
/// (16B on MSVC x64); GEMV kernels stream packed rows and keep every row
/// on a cache-line boundary when the base is 64B-aligned and row_bytes
/// is a multiple of 64 (e.g. Q8_0/Q4_K with K=2048). See
/// todo/fase73g_kernel_port.md (ipotesi 3).
template <typename T, size_t Align>
struct AlignedAllocator
{
    using value_type = T;

    AlignedAllocator() = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Align> &) noexcept
    {
    }

    T *allocate(size_t n)
    {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        return static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t(Align)));
    }
    void deallocate(T *p, size_t) { ::operator delete(p, std::align_val_t(Align)); }

    template <typename U>
    struct rebind
    {
        using other = AlignedAllocator<U, Align>;
    };

    bool operator==(const AlignedAllocator &) const { return true; }
    bool operator!=(const AlignedAllocator &) const { return false; }
};

/// Byte storage for packed weights, 64B-aligned.
using QuantBytes = std::vector<uint8_t, AlignedAllocator<uint8_t, 64>>;

/// Quantization formats supported by the on-the-fly GEMV decode kernels.
/// Values mirror ggml/GGUF type ids where applicable.
enum class QuantType : uint8_t {
    UNSUPPORTED = 0,
    F32 = 1,
    F16 = 2,
    Q4_0 = 3,  // ggml type 2: fp16 scale + 32 x 4-bit, w = (q-8)*d
    Q4_1 = 4,  // ggml type 3: fp16 d,m + 32 x 4-bit, w = q*d + m
    Q8_0 = 5,  // ggml type 8: fp16 scale + 32 x int8, w = q*d
    Q4_K = 6,  // ggml type 12: 256 weights / 144B superblock, w = d*sc*nib - dmin*m
    Q5_K = 7,  // ggml type 13: 256 weights / 176B superblock, w = d*sc*q5 - dmin*m
};

/// A weight matrix kept in packed quantized form for fast M==1 inference.
///
/// Layout: rows = output features (neurons), each row holds `in` weights
/// stored as contiguous blocks of 32 along the inner dimension — identical
/// to the ggml/GGUF row order, which is exactly what the GEMV kernels need.
struct QuantWeight
{
    QuantType type = QuantType::UNSUPPORTED;
    size_t in = 0;               ///< inner dim K (features per output row)
    size_t out = 0;              ///< outer dim N (number of output rows)
    QuantBytes bytes;  ///< packed rows, row-major [out][row_bytes], 64B-aligned

    /// Optional device copy of `bytes` for CUDA decode kernels. Owned by the
    /// process; populated by the chat CLI when GPU inference is enabled.
    void *gpu_data = nullptr;

    /// GPU-friendly repacked layout produced at upload time. Each output row
    /// is padded to a multiple of 16 bytes: first all 32-weight blocks' quant
    /// payloads (block-major, so warp lanes read coalesced 16B chunks), then
    /// the fp16 d scales, then fp16 m scales (Q4_1 only). `dev_bytes` replaces
    /// `bytes` on the device; the fields below describe it.
    std::vector<uint8_t> dev_bytes;
    size_t dev_stride = 0;  ///< bytes per output row in dev_bytes
    size_t dev_qs = 0;      ///< quant payload bytes per 32-weight block (16 or 32)
    size_t dev_d = 0;       ///< row offset of the fp16 d scale array
    size_t dev_m = 0;       ///< row offset of the fp16 m scale array (0 = none)
    int dev_kind = 0;       ///< 3=Q4_0, 4=Q4_1, 5=Q8_0

    bool valid() const { return type != QuantType::UNSUPPORTED && in > 0 && out > 0 && !bytes.empty(); }

    /// Bytes per 32-weight block for the given type.
    static constexpr size_t block_bytes(QuantType t)
    {
        switch (t) {
            case QuantType::Q4_0:
                return 18;
            case QuantType::Q4_1:
                return 20;
            case QuantType::Q8_0:
                return 34;
            default:
                return 0;
        }
    }

    /// Number of 32-weight blocks per output row (ceil).
    size_t blocks_per_row() const { return (in + 31) / 32; }

    /// Bytes per output row.
    size_t row_bytes() const
    {
        if (type == QuantType::Q4_K) {
            return (in / 256) * 144;
        }
        if (type == QuantType::Q5_K) {
            return (in / 256) * 176;
        }
        return blocks_per_row() * block_bytes(type);
    }
};

/// Repack packed GGUF rows into the aligned `dev_bytes` layout described in
/// QuantWeight. Layout per output row (row stride = dev_stride, multiple of 16):
///   [bpr * qs  quant payload bytes, block-major][bpr * 2B fp16 d scales]
///   [bpr * 2B fp16 m scales, Q4_1 only][pad to 16]
/// Quant chunks are contiguous so a warp reading block `lane` gets fully
/// coalesced 16B loads; scales are likewise contiguous fp16 arrays.
/// No-op for unsupported types or non-32-multiple `in`.
inline void repack_quant_for_gpu(QuantWeight &w)
{
    if (!w.valid() || (w.in % 32) != 0 || w.dev_stride != 0) {
        return;
    }
    // The repack below assumes bytes holds exactly out*row_bytes(); a
    // malformed tensor with a short buffer would read out of bounds.
    if (w.bytes.size() < w.out * w.row_bytes()) {
        return;
    }

    // Q4_K native: keep the 6-bit packed scales instead of expanding each
    // 32-weight sub-block to a Q4_1 block (20B -> effective ~18B/32w).
    // Row layout: [bpr*16B nibble payloads, block-major][nsb*16B headers]
    // where each header is the raw 16B {d f16, dmin f16, scales[12]} of one
    // 256-weight superblock. Kernel: kind 6.
    if (w.type == QuantType::Q4_K) {
        if (w.in % 256 != 0) {
            return;
        }
        const size_t bpr = w.in / 32;   // 32-weight sub-blocks per row
        const size_t nsb = w.in / 256;  // superblocks per row
        const size_t pay = bpr * 16;
        const size_t stride = pay + nsb * 16;
        w.dev_bytes.assign(w.out * stride, 0);
        for (size_t r = 0; r < w.out; ++r) {
            const uint8_t *src = w.bytes.data() + r * nsb * 144;
            uint8_t *dst = w.dev_bytes.data() + r * stride;
            uint8_t *payd = dst;
            uint8_t *hd = dst + pay;
            for (size_t s = 0; s < nsb; ++s) {
                const uint8_t *blk = src + s * 144;
                std::memcpy(hd + s * 16, blk, 16);  // d, dmin, scales[12]
                const uint8_t *qs = blk + 16;
                for (int ls = 0; ls < 8; ++ls) {
                    const int p = ls >> 1;
                    const bool hi = (ls & 1) != 0;
                    uint8_t *ob = payd + (s * 8 + ls) * 16;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t lo = hi ? (qs[p * 32 + j] >> 4) : (qs[p * 32 + j] & 0xF);
                        const uint8_t hn = hi ? (qs[p * 32 + j + 16] >> 4) : (qs[p * 32 + j + 16] & 0xF);
                        ob[j] = static_cast<uint8_t>(lo | (hn << 4));
                    }
                }
            }
        }
        w.dev_stride = stride;
        w.dev_qs = 16;
        w.dev_d = pay;  // header section offset (reuses d_off kernel arg)
        w.dev_m = 0;
        w.dev_kind = 6;
        return;
    }

    // Q5_K: no packed 5-bit payload kernel exists, so expand each q5 value
    // (0..31) to one byte per weight — same [payload | d | m] row layout as
    // Q8_0-with-min, consumed by the generic GEMV path as kind 7
    // (w = q*d + m, no nibble split, no block sums needed).
    if (w.type == quant::QuantType::Q5_K) {
        if (w.in % 256 != 0) {
            return;
        }
        const size_t bpr = w.in / 32;   // 32-weight sub-blocks per row
        const size_t nsb = w.in / 256;  // superblocks per row
        const size_t qs = 32;
        const size_t d_off = bpr * qs;
        const size_t m_off = d_off + bpr * 2;
        const size_t stride = (m_off + bpr * 2 + 15) & ~size_t(15);
        w.dev_bytes.assign(w.out * stride, 0);
        const uint8_t *src = w.bytes.data();
        for (size_t r = 0; r < w.out; ++r) {
            uint8_t *dst = w.dev_bytes.data() + r * stride;
            uint8_t *dd = dst + d_off;
            uint8_t *mm = dst + m_off;
            for (size_t sb = 0; sb < bpr; ++sb) {
                const size_t s = sb >> 3;
                const int j = static_cast<int>(sb & 7);
                const uint8_t *blk = src + (r * nsb + s) * 176;
                const float d = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                const float dmin = half_to_float(static_cast<uint16_t>(blk[2] | (blk[3] << 8)));
                const uint8_t *sc = blk + 4;
                const uint8_t *qh = blk + 16;
                const uint8_t *ql = blk + 48 + (j >> 1) * 32;
                // 6-bit scale/min, same packing as Q4_K.
                uint8_t sc8, m8;
                if (j < 4) {
                    sc8 = sc[j] & 63;
                    m8 = sc[j + 4] & 63;
                } else {
                    sc8 = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                    m8 = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                }
                const int bit = static_cast<int>(2 * (j >> 1) + ((j & 1) ? 1 : 0));
                const bool hi = (j & 1) != 0;
                uint8_t *pay = dst + sb * qs;
                for (int l = 0; l < 32; ++l) {
                    const int q4 = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
                    const int hb = (qh[l] >> bit) & 1;
                    pay[l] = static_cast<uint8_t>(q4 + 16 * hb);
                }
                const uint16_t Dh = float_to_half(d * static_cast<float>(sc8));
                const uint16_t Mh = float_to_half(-dmin * static_cast<float>(m8));
                std::memcpy(dd + sb * 2, &Dh, 2);
                std::memcpy(mm + sb * 2, &Mh, 2);
            }
        }
        w.dev_stride = stride;
        w.dev_qs = qs;
        w.dev_d = d_off;
        w.dev_m = m_off;
        w.dev_kind = 7;
        return;
    }

    const size_t bpr = w.blocks_per_row();
    const size_t src_bb = QuantWeight::block_bytes(w.type);
    size_t qs, d_sz = 2, m_sz = 0;
    switch (w.type) {
        case QuantType::Q4_0:
            qs = 16;
            break;
        case QuantType::Q4_1:
            qs = 16;
            m_sz = 2;
            break;
        case QuantType::Q8_0:
            qs = 32;
            break;
        default:
            return;
    }
    const size_t d_off = bpr * qs;
    const size_t m_off = (m_sz != 0) ? d_off + bpr * d_sz : 0;
    size_t raw = d_off + bpr * d_sz + (m_sz != 0 ? bpr * m_sz : 0);
    const size_t stride = (raw + 15) & ~size_t(15);
    const size_t out_rows = w.out;
    w.dev_bytes.assign(out_rows * stride, 0);
    for (size_t r = 0; r < out_rows; ++r) {
        const uint8_t *src = w.bytes.data() + r * bpr * src_bb;
        uint8_t *dst = w.dev_bytes.data() + r * stride;
        uint8_t *qd = dst;
        uint8_t *dd = dst + d_off;
        uint8_t *mm = dst + m_off;
        for (size_t b = 0; b < bpr; ++b) {
            const uint8_t *s = src + b * src_bb;
            const size_t qs_src = (w.type == QuantType::Q4_1) ? 4 : 2;
            std::memcpy(qd + b * qs, s + qs_src, qs);  // quant payload, block-major
            std::memcpy(dd + b * 2, s, 2);             // fp16 d
            if (m_sz != 0) {
                std::memcpy(mm + b * 2, s + 2, 2);
            }  // fp16 m
        }
    }
    w.dev_stride = stride;
    w.dev_qs = qs;
    w.dev_d = d_off;
    w.dev_m = m_off;
    w.dev_kind = static_cast<int>(w.type);
}

}  // namespace quant
}  // namespace serius
