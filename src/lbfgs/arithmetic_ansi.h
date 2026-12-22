/*
 *      ANSI C implementation of vector operations.
 *
 * Copyright (c) 2007-2010 Naoaki Okazaki
 * All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

/* $Id$ */

#include <stdlib.h>
#include <memory.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>

static int lbfgs_ansi_opt_enabled(void)
{
    static int cached = -1;
#if defined(__GNUC__) || defined(__clang__)
    int val = __atomic_load_n(&cached, __ATOMIC_RELAXED);
#else
    int val = cached;
#endif
    if (val < 0) {
        const char* sp = getenv("RELION_STOCK_PARITY");
        if (sp && sp[0] != '\0' && atoi(sp) != 0) {
            val = 0;
        } else {
            const char* env = getenv("RELION_TOMO_ALIGN_GPU_OPT");
            val = (env && env[0] != '\0' && atoi(env) == 0) ? 0 : 1;
        }
#if defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(&cached, val, __ATOMIC_RELAXED);
#else
        cached = val;
#endif
    }
    return val;
}
#endif

#if     LBFGS_FLOAT == 32 && LBFGS_IEEE_FLOAT
#define fsigndiff(x, y) (((*(uint32_t*)(x)) ^ (*(uint32_t*)(y))) & 0x80000000U)
#else
#define fsigndiff(x, y) (*(x) * (*(y) / fabs(*(y))) < 0.)
#endif/*LBFGS_IEEE_FLOAT*/

inline static void* vecalloc(size_t size)
{
    void *memblock = malloc(size);
    if (memblock) {
        memset(memblock, 0, size);
    }
    return memblock;
}

inline static void vecfree(void *memblock)
{
    free(memblock);
}

inline static void vecset(lbfgsfloatval_t *x, const lbfgsfloatval_t c, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            x[i] = c;
        }
        return;
    }
#endif
    for (i = 0; i < n; ++i) {
        x[i] = c;
    }
}

inline static void veccpy(lbfgsfloatval_t * __restrict__ y, const lbfgsfloatval_t * __restrict__ x, const int n)
{
    if (n <= 0) return;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        int i;
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            y[i] = x[i];
        }
        return;
    }
#endif
    memcpy(y, x, (size_t)n * sizeof(lbfgsfloatval_t));
}

inline static void vecncpy(lbfgsfloatval_t * __restrict__ y, const lbfgsfloatval_t * __restrict__ x, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            y[i] = -x[i];
        }
        return;
    }
#endif
    for (i = 0; i < n; ++i) {
        y[i] = -x[i];
    }
}

inline static void vecadd(lbfgsfloatval_t * __restrict__ y, const lbfgsfloatval_t * __restrict__ x, const lbfgsfloatval_t c, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            y[i] += c * x[i];
        }
        return;
    }
#endif
    for (i = 0; i < n; ++i) {
        y[i] += c * x[i];
    }
}

inline static void vecdiff(lbfgsfloatval_t * __restrict__ z, const lbfgsfloatval_t * __restrict__ x, const lbfgsfloatval_t * __restrict__ y, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            z[i] = x[i] - y[i];
        }
        return;
    }
#endif
    for (i = 0; i < n; ++i) {
        z[i] = x[i] - y[i];
    }
}

inline static void vecscale(lbfgsfloatval_t * __restrict__ y, const lbfgsfloatval_t c, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            y[i] *= c;
        }
        return;
    }
#endif
    for (i = 0; i < n; ++i) {
        y[i] *= c;
    }
}

inline static void vecmul(lbfgsfloatval_t * __restrict__ y, const lbfgsfloatval_t * __restrict__ x, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) {
            y[i] *= x[i];
        }
        return;
    }
#endif
    for (i = 0; i < n; ++i) {
        y[i] *= x[i];
    }
}

inline static void vecdot(lbfgsfloatval_t* s, const lbfgsfloatval_t *x, const lbfgsfloatval_t *y, const int n)
{
    int i;
#ifdef _OPENMP
    if (n >= 32768 && !omp_in_parallel() && lbfgs_ansi_opt_enabled()) {
        enum { NBLOCKS = 16 };
        double partials[NBLOCKS];
        double total = 0.0;
        int b;
        #pragma omp parallel for schedule(static)
        for (b = 0; b < NBLOCKS; ++b) {
            const int i0 = (int)(((long long)b * (long long)n) / NBLOCKS);
            const int i1 = (int)(((long long)(b + 1) * (long long)n) / NBLOCKS);
            double acc = 0.0;
            int k;
            for (k = i0; k < i1; ++k) {
                acc += (double)x[k] * (double)y[k];
            }
            partials[b] = acc;
        }
        for (b = 0; b < NBLOCKS; ++b) {
            total += partials[b];
        }
        *s = (lbfgsfloatval_t)total;
        return;
    }
#endif
    {
        lbfgsfloatval_t acc = 0.;
        for (i = 0; i < n; ++i) {
            acc += x[i] * y[i];
        }
        *s = acc;
    }
}

inline static void vec2norm(lbfgsfloatval_t* s, const lbfgsfloatval_t *x, const int n)
{
    vecdot(s, x, x, n);
    *s = (lbfgsfloatval_t)sqrt(*s);
}

inline static void vec2norminv(lbfgsfloatval_t* s, const lbfgsfloatval_t *x, const int n)
{
    vec2norm(s, x, n);
    *s = (lbfgsfloatval_t)(1.0 / *s);
}
