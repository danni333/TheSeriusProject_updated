#include "conversions.h"

#include <cstring>

namespace serius {
namespace quant {

// FP32 to FP16 (IEEE 754, round-to-nearest-even)
uint16_t float_to_half(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);

    const uint32_t sign = (x >> 16) & 0x8000;
    const uint32_t exp = (x >> 23) & 0xFF;
    const uint32_t man = x & 0x7FFFFF;

    if (exp == 255) {
        // Infinity or NaN
        return static_cast<uint16_t>(sign | 0x7C00 | (man ? 0x0200 : 0));
    }
    if (exp == 0) {
        // FP32 zero/subnormal: far below the smallest FP16 subnormal
        return static_cast<uint16_t>(sign);
    }

    int half_exp = static_cast<int>(exp) - 127 + 15;

    if (half_exp >= 31) {
        // Overflow to infinity
        return static_cast<uint16_t>(sign | 0x7C00);
    }

    if (half_exp <= 0) {
        // FP16 subnormal or underflow: round the 24-bit significand into
        // the subnormal field instead of flushing (flushes only below
        // ~2^-25, where the result is below half of the min subnormal).
        const int s = 126 - static_cast<int>(exp);  // >= 14 here
        if (s >= 25) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t sig = 0x800000u | man;
        uint32_t q = sig >> s;
        const uint32_t rem = sig & ((1u << s) - 1u);
        const uint32_t halfway = 1u << (s - 1);
        if (rem > halfway || (rem == halfway && (q & 1u))) {
            ++q;  // q == 0x400 is the min-normal encoding, still valid
        }
        return static_cast<uint16_t>(sign | q);
    }

    // Normalized: round mantissa 23 -> 10 bits, ties-to-even.
    uint32_t hman = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u))) {
        ++hman;
        if (hman == 0x400u) {  // mantissa carried into the exponent
            hman = 0;
            if (++half_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp) << 10) | hman);
}

// FP16 to FP32
float half_to_float(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) & 0x7C00) >> 10;
    uint32_t mantissa = (static_cast<uint32_t>(h) & 0x03FF);

    uint32_t f_bits;
    if (exp == 0) {
        if (mantissa == 0) {
            // Zero
            f_bits = sign;
        } else {
            // Subnormal in FP16 becomes normalized in FP32
            while (!(mantissa & 0x0400)) {
                mantissa <<= 1;
                exp--;
            }
            exp++;
            mantissa &= ~0x0400;
            f_bits = sign | ((exp + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exp == 31) {
        // Infinity or NaN
        f_bits = sign | 0x7F800000 | (mantissa << 13);
    } else {
        // Normalized
        f_bits = sign | ((exp + 127 - 15) << 23) | (mantissa << 13);
    }

    float f;
    std::memcpy(&f, &f_bits, 4);
    return f;
}

// FP32 to BF16 (Simple truncation)
uint16_t float_to_bf16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    // Round to nearest even
    uint32_t lsb = (x >> 16) & 1;
    uint32_t rounding_bias = 0x7FFF + lsb;
    x += rounding_bias;
    return static_cast<uint16_t>(x >> 16);
}

// BF16 to FP32
float bf16_to_float(uint16_t b)
{
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

void convert_float_to_half(const float *src, uint16_t *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        dst[i] = float_to_half(src[i]);
    }
}

void convert_half_to_float(const uint16_t *src, float *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        dst[i] = half_to_float(src[i]);
    }
}

void convert_float_to_bf16(const float *src, uint16_t *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        dst[i] = float_to_bf16(src[i]);
    }
}

void convert_bf16_to_float(const uint16_t *src, float *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        dst[i] = bf16_to_float(src[i]);
    }
}

}  // namespace quant
}  // namespace serius
