#pragma once

#if defined(__AVX2__) || defined(__AVX__)
    #include <immintrin.h>
#endif



namespace puffinn {
    #ifdef __AVX2__
        static int16_t dot_product_i16_avx2(const int16_t* lhs, const int16_t* rhs, unsigned int dimensions) {
            if (dimensions == 0) {
                return 0;
            }
            // Number of i16 values that fit into a 256 bit vector.
            const static unsigned int VALUES_PER_VEC = 16;

            unsigned int i = 0;
            __m256i res;

            if (dimensions >= 4 * VALUES_PER_VEC) {
                __m256i acc0 = _mm256_mulhrs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[0])),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[0])));
                __m256i acc1 = _mm256_mulhrs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[16])),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[16])));
                __m256i acc2 = _mm256_mulhrs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[32])),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[32])));
                __m256i acc3 = _mm256_mulhrs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[48])),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[48])));
                for (i = 4 * VALUES_PER_VEC; i + 4 * VALUES_PER_VEC <= dimensions; i += 4 * VALUES_PER_VEC) {
                    acc0 = _mm256_add_epi16(acc0, _mm256_mulhrs_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[i])),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[i]))));
                    acc1 = _mm256_add_epi16(acc1, _mm256_mulhrs_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[i + 16])),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[i + 16]))));
                    acc2 = _mm256_add_epi16(acc2, _mm256_mulhrs_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[i + 32])),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[i + 32]))));
                    acc3 = _mm256_add_epi16(acc3, _mm256_mulhrs_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[i + 48])),
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[i + 48]))));
                }
                res = _mm256_add_epi16(
                    _mm256_add_epi16(acc0, acc1),
                    _mm256_add_epi16(acc2, acc3));
            } else {
                res = _mm256_mulhrs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[0])),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[0])));
                i = VALUES_PER_VEC;
            }

            for (; i < dimensions; i += VALUES_PER_VEC) {
                __m256i tmp = _mm256_mulhrs_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&lhs[i])),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(&rhs[i])));
                res = _mm256_add_epi16(res, tmp);
            }

            __m128i sum = _mm_add_epi16(
                _mm256_castsi256_si128(res),
                _mm256_extracti128_si256(res, 1));
            sum = _mm_add_epi16(sum, _mm_srli_si128(sum, 8));
            sum = _mm_add_epi16(sum, _mm_srli_si128(sum, 4));
            sum = _mm_add_epi16(sum, _mm_srli_si128(sum, 2));
            return static_cast<int16_t>(_mm_extract_epi16(sum, 0));
        }
    #endif

    static int16_t dot_product_i16_simple(const int16_t* lhs, const int16_t* rhs, unsigned int dimensions) {
        int16_t res = 0;
        for (unsigned int i=0; i < dimensions; i++) {
            int32_t precise = static_cast<int32_t>(lhs[i])*static_cast<int32_t>(rhs[i]);
            res += static_cast<int16_t>(((precise >> 14)+1) >> 1);
        }
        return res;
    }

    static int16_t dot_product_i16(const int16_t* lhs, const int16_t* rhs, unsigned int dimensions) {
        #ifdef __AVX2__
            return dot_product_i16_avx2(lhs, rhs, dimensions);
        #else
            return dot_product_i16_simple(lhs, rhs, dimensions);
        #endif
    }

    #ifdef __AVX__
        // Compute the l2 distance between two floating point vectors without taking the
        // final root.
        static float l2_distance_float_avx(const float* lhs, const float* rhs, unsigned int dimensions) {
            if (dimensions == 0) {
                return 0.0f;
            }
            // Number of float values that fit into a 256 bit vector.
            const static unsigned int VALUES_PER_VEC = 8;

            unsigned int i = 0;
            __m256 res;

            if (dimensions >= 4 * VALUES_PER_VEC) {
                __m256 d0 = _mm256_sub_ps(_mm256_load_ps(&lhs[0]),  _mm256_load_ps(&rhs[0]));
                __m256 d1 = _mm256_sub_ps(_mm256_load_ps(&lhs[8]),  _mm256_load_ps(&rhs[8]));
                __m256 d2 = _mm256_sub_ps(_mm256_load_ps(&lhs[16]), _mm256_load_ps(&rhs[16]));
                __m256 d3 = _mm256_sub_ps(_mm256_load_ps(&lhs[24]), _mm256_load_ps(&rhs[24]));
                __m256 acc0 = _mm256_mul_ps(d0, d0);
                __m256 acc1 = _mm256_mul_ps(d1, d1);
                __m256 acc2 = _mm256_mul_ps(d2, d2);
                __m256 acc3 = _mm256_mul_ps(d3, d3);

                for (i = 4 * VALUES_PER_VEC; i + 4 * VALUES_PER_VEC <= dimensions; i += 4 * VALUES_PER_VEC) {
                    d0 = _mm256_sub_ps(_mm256_load_ps(&lhs[i]),      _mm256_load_ps(&rhs[i]));
                    d1 = _mm256_sub_ps(_mm256_load_ps(&lhs[i + 8]),  _mm256_load_ps(&rhs[i + 8]));
                    d2 = _mm256_sub_ps(_mm256_load_ps(&lhs[i + 16]), _mm256_load_ps(&rhs[i + 16]));
                    d3 = _mm256_sub_ps(_mm256_load_ps(&lhs[i + 24]), _mm256_load_ps(&rhs[i + 24]));
                    #ifdef __FMA__
                        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
                        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
                        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
                        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
                    #else
                        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
                        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
                        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
                        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
                    #endif
                }
                res = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            } else {
                __m256 diff = _mm256_sub_ps(_mm256_load_ps(&lhs[0]), _mm256_load_ps(&rhs[0]));
                res = _mm256_mul_ps(diff, diff);
                i = VALUES_PER_VEC;
            }

            for (; i < dimensions; i += VALUES_PER_VEC) {
                __m256 diff = _mm256_sub_ps(_mm256_load_ps(&lhs[i]), _mm256_load_ps(&rhs[i]));
                #ifdef __FMA__
                    res = _mm256_fmadd_ps(diff, diff, res);
                #else
                    res = _mm256_add_ps(res, _mm256_mul_ps(diff, diff));
                #endif
            }

            __m128 sum = _mm_add_ps(
                _mm256_castps256_ps128(res),
                _mm256_extractf128_ps(res, 1));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
            return _mm_cvtss_f32(sum);
        }
    #endif

    static float l2_distance_float_simple(const float* lhs, const float* rhs, unsigned int dimensions) {
        float res = 0.0;
        for (unsigned int i=0; i < dimensions; i++) {
            float diff = lhs[i]-rhs[i];
            res += diff*diff;
        }
        return res;
    }

    static float l2_distance_float(const float* lhs, const float* rhs, unsigned int dimensions) {
        #ifdef __AVX__
            return l2_distance_float_avx(lhs, rhs, dimensions);
        #else
            return l2_distance_float_simple(lhs, rhs, dimensions);
        #endif
    }

    // Round up to nearest power of two.
    constexpr static unsigned int ceil_log(unsigned int value) {
        unsigned int log = 0;
        unsigned int power_of_two = 1;
        while (power_of_two < value) {
            log++;
            power_of_two *= 2;
        }
        return log;
    }
}
