// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full-system RV64 F/D floating point with RISC-V semantics (NaN-boxing, canonical NaN, fflags, FS).
#include "rv64_fpu.h"

#define FFLAG_NX (1u << 0) // inexact
#define FFLAG_UF (1u << 1) // underflow
#define FFLAG_OF (1u << 2) // overflow
#define FFLAG_DZ (1u << 3) // divide by zero
#define FFLAG_NV (1u << 4) // invalid

static inline void fp_mark_dirty(Rv64SysHartState *h) {
    h->mstatus |= MSTATUS_FS | MSTATUS_SD;
}

// The scalar instructions' helpers that V's element functions share stay inlined into the scalar instructions
#define FP_INLINE inline __attribute__((always_inline))

static inline uint32_t hostfp_result_s(float f) {
    uint32_t b = std::bit_cast<uint32_t>(f);
    return ((b & 0x7FFFFFFF) > 0x7F800000) ? 0x7FC00000 : b;
}

static inline uint64_t hostfp_result_d(double d) {
    uint64_t b = std::bit_cast<uint64_t>(d);
    return ((b & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) ? 0x7FF8000000000000ull : b;
}

#if defined(__x86_64__)
#include <immintrin.h>

static uint32_t s_saved_mxcsr;

static inline uint32_t hostfp_status_read() {
    uint32_t v;
    asm volatile("stmxcsr %0" : "=m"(v) :: "memory");
    return v;
}

static inline void hostfp_status_write(uint32_t v) {
    asm volatile("ldmxcsr %0" :: "m"(v) : "memory");
}

static inline uint32_t hostfp_round_bits(uint32_t rm) {
    switch (rm) {
        case 0: return 0u << 13; // RNE
        case 1: return 3u << 13; // RTZ
        case 2: return 1u << 13; // RDN
        case 3: return 2u << 13; // RUP
        case 4: return 0u << 13; // RMM: RNE, then rmm() rounds ties away
        default: TTSIM_UNREACHABLE("fp-rm=%u", rm);
    }
}

static __attribute__((noinline)) void fp_begin(uint32_t rm) {
    s_saved_mxcsr = hostfp_status_read();
    uint32_t mxcsr = s_saved_mxcsr;
    mxcsr &= ~0x603Fu; // clear exception flags + rounding-control
    mxcsr |= 0x1F80u; // mask host FP exceptions while we collect guest flags
    mxcsr |= hostfp_round_bits(rm);
    hostfp_status_write(mxcsr);
}

static __attribute__((noinline)) uint32_t fp_end_flags() {
    uint32_t e = hostfp_status_read();
    hostfp_status_write(s_saved_mxcsr);
    uint32_t f = 0;
    f |= (e & (1u << 0)) ? FFLAG_NV : 0; // IE
    f |= (e & (1u << 2)) ? FFLAG_DZ : 0; // ZE
    f |= (e & (1u << 3)) ? FFLAG_OF : 0; // OE
    f |= (e & (1u << 4)) ? FFLAG_UF : 0; // UE
    f |= (e & (1u << 5)) ? FFLAG_NX : 0; // PE
    return f;
}

static inline float fp_fma_s(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

static inline double fp_fma_d(double a, double b, double c) {
    return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)));
}

static inline float fp_sqrt_s(float a) {
    return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(a)));
}

static inline double fp_sqrt_d(double a) {
    return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(a)));
}

#elif defined(__aarch64__)

static uint64_t s_saved_fpcr, s_saved_fpsr;

static inline uint64_t hostfp_fpcr_read() {
    uint64_t v;
    asm volatile("mrs %0, fpcr" : "=r"(v) :: "memory");
    return v;
}

static inline void hostfp_fpcr_write(uint64_t v) {
    asm volatile("msr fpcr, %0" :: "r"(v) : "memory");
}

static inline uint64_t hostfp_fpsr_read() {
    uint64_t v;
    asm volatile("mrs %0, fpsr" : "=r"(v) :: "memory");
    return v;
}

static inline void hostfp_fpsr_write(uint64_t v) {
    asm volatile("msr fpsr, %0" :: "r"(v) : "memory");
}

static inline uint64_t hostfp_round_bits(uint32_t rm) {
    switch (rm) {
        case 0: return 0ull << 22; // RNE
        case 1: return 3ull << 22; // RTZ
        case 2: return 2ull << 22; // RDN
        case 3: return 1ull << 22; // RUP
        case 4: return 0ull << 22; // RMM: RNE, then rmm() rounds ties away
        default: TTSIM_UNREACHABLE("fp-rm=%u", rm);
    }
}

static __attribute__((noinline)) void fp_begin(uint32_t rm) {
    s_saved_fpcr = hostfp_fpcr_read();
    s_saved_fpsr = hostfp_fpsr_read();
    uint64_t fpcr = s_saved_fpcr;
    fpcr &= ~(3ull << 22);
    fpcr |= hostfp_round_bits(rm);
    hostfp_fpsr_write(0);
    hostfp_fpcr_write(fpcr);
}

static __attribute__((noinline)) uint32_t fp_end_flags() {
    uint64_t e = hostfp_fpsr_read();
    hostfp_fpcr_write(s_saved_fpcr);
    hostfp_fpsr_write(s_saved_fpsr);
    uint32_t f = 0;
    f |= (e & (1u << 0)) ? FFLAG_NV : 0; // IOC
    f |= (e & (1u << 1)) ? FFLAG_DZ : 0; // DZC
    f |= (e & (1u << 2)) ? FFLAG_OF : 0; // OFC
    f |= (e & (1u << 3)) ? FFLAG_UF : 0; // UFC
    f |= (e & (1u << 4)) ? FFLAG_NX : 0; // IXC
    return f;
}

static inline float fp_fma_s(float a, float b, float c) {
    float r;
    asm volatile("fmadd %s0, %s1, %s2, %s3" : "=w"(r) : "w"(a), "w"(b), "w"(c));
    return r;
}

static inline double fp_fma_d(double a, double b, double c) {
    double r;
    asm volatile("fmadd %d0, %d1, %d2, %d3" : "=w"(r) : "w"(a), "w"(b), "w"(c));
    return r;
}

static inline float fp_sqrt_s(float a) {
    float r;
    asm volatile("fsqrt %s0, %s1" : "=w"(r) : "w"(a));
    return r;
}

static inline double fp_sqrt_d(double a) {
    double r;
    asm volatile("fsqrt %d0, %d1" : "=w"(r) : "w"(a));
    return r;
}

#else

#include <cfenv>

static fenv_t s_saved_fenv;

static inline int hostfp_round_mode(uint32_t rm) {
    switch (rm) {
        case 0: return FE_TONEAREST;
        case 1: return FE_TOWARDZERO;
        case 2: return FE_DOWNWARD;
        case 3: return FE_UPWARD;
        case 4: return FE_TONEAREST; // RMM: RNE, then rmm() rounds ties away
        default: TTSIM_UNREACHABLE("fp-rm=%u", rm);
    }
}

static __attribute__((noinline)) void fp_begin(uint32_t rm) {
    fegetenv(&s_saved_fenv);
    feclearexcept(FE_ALL_EXCEPT);
    fesetround(hostfp_round_mode(rm));
}

static __attribute__((noinline)) uint32_t fp_end_flags() {
    int e = fetestexcept(FE_ALL_EXCEPT);
    fesetenv(&s_saved_fenv);
    uint32_t f = 0;
    f |= (e & FE_INVALID) ? FFLAG_NV : 0;
    f |= (e & FE_DIVBYZERO) ? FFLAG_DZ : 0;
    f |= (e & FE_OVERFLOW) ? FFLAG_OF : 0;
    f |= (e & FE_UNDERFLOW) ? FFLAG_UF : 0;
    f |= (e & FE_INEXACT) ? FFLAG_NX : 0;
    return f;
}

static inline float fp_fma_s(float a, float b, float c) {
    return __builtin_fmaf(a, b, c);
}
static inline double fp_fma_d(double a, double b, double c) {
    return __builtin_fma(a, b, c);
}
static inline float fp_sqrt_s(float a) {
    return __builtin_sqrtf(a);
}
static inline double fp_sqrt_d(double a) {
    return __builtin_sqrt(a);
}
#endif

// fp_begin() sets the host rounding mode and fp_end_flags() reads the host flags, but nothing else ties a host FP
// operation between them: compilers move register-only arithmetic across the calls (-frounding-math doesn't stop
// them) and compute both arms of a select. So each operation takes pinned operands and its result is pinned (an empty
// asm the compiler can't move or speculate), and exactly one runs per window: a - b is computed as a + -b, which IEEE
// 754 defines it to be, and a conversion picked by a select pins its input inside its arm.
template<class T> static inline T fp_pin(T v) {
    if constexpr (std::is_integral_v<T>) {
        asm volatile("" : "+r"(v));
    } else {
#if defined(__x86_64__)
        asm volatile("" : "+x"(v));
#elif defined(__aarch64__)
        asm volatile("" : "+w"(v));
#elif defined(__riscv) && defined(__riscv_d)
        asm volatile("" : "+f"(v));
#else
        asm volatile("" : "+m"(v));
#endif
    }
    return v;
}

// RISC-V rounding modes (frm / inst rm field).
enum {
    RV_RNE = 0, // round to nearest, ties to even
    RV_RTZ = 1, // toward zero
    RV_RDN = 2, // down (toward -inf)
    RV_RUP = 3, // up (toward +inf)
    RV_RMM = 4, // to nearest, ties to max magnitude
};

template<class U, int TOT, int MB>
struct SoftFloat {
    static constexpr int EB = TOT - 1 - MB;
    static constexpr U EMAXFIELD = (U(1) << EB) - 1;
    static constexpr U MMASK = (U(1) << MB) - 1;
    static constexpr U SIGN = U(1) << (TOT - 1);
    static constexpr U QNAN = (EMAXFIELD << MB) | (U(1) << (MB - 1));
    static constexpr U INF = EMAXFIELD << MB;

    static bool is_nan(U a) { return ((a & (EMAXFIELD << MB)) == (EMAXFIELD << MB)) && (a & MMASK); }
    static bool is_snan(U a) { return is_nan(a) && !(a & (U(1) << (MB - 1))); }
    static bool is_inf(U a) { return ((a & (EMAXFIELD << MB)) == (EMAXFIELD << MB)) && !(a & MMASK); }
    static bool is_zero(U a) { return !(a & ~SIGN); }
};

using SF32 = SoftFloat<uint32_t, 32, 23>;
using SF64 = SoftFloat<uint64_t, 64, 52>;

static const uint32_t F32_CANON_NAN = 0x7FC00000u;

static uint64_t box32(uint32_t v) {
    return 0xFFFFFFFF00000000ull | v;
}

static uint32_t unbox32(uint64_t r) {
    return ((r >> 32) == 0xFFFFFFFFu) ? uint32_t(r) : F32_CANON_NAN;
}

static uint64_t box16(uint16_t v) {
    return 0xFFFFFFFFFFFF0000ull | v;
}

static uint16_t unbox16(uint64_t r, uint16_t canonical_nan = 0x7E00) { // BF16's is 0x7FC0
    return ((r >> 16) == 0xFFFFFFFFFFFFull) ? uint16_t(r) : canonical_nan;
}

static inline bool fp_off(Rv64SysHartState *h) {
    return (h->mstatus & MSTATUS_FS) == 0;
}

static bool rv64_fpu_op_encoding_ok(uint32_t funct7, uint32_t funct3, uint32_t r2) {
    switch (funct7) {
        case 0x00: case 0x01: case 0x04: case 0x05: // FADD/FSUB (rm in funct3, checked at use)
        case 0x08: case 0x09: case 0x0C: case 0x0D: return true; // FMUL/FDIV
        case 0x2C: case 0x2D: return r2 == 0;                    // FSQRT.S/.D (rs2 reserved)
        case 0x10: case 0x11: return funct3 <= 2;                // FSGNJ[N/X].S/.D
        case 0x14: case 0x15: return funct3 <= 1;                // FMIN/FMAX.S/.D
        case 0x50: case 0x51: return funct3 <= 2;                // FLE/FLT/FEQ.S/.D
        case 0x20: return r2 == 1;                               // FCVT.S.D (source = D)
        case 0x21: return r2 == 0;                               // FCVT.D.S (source = S)
        case 0x60: case 0x61: case 0x68: case 0x69: return r2 <= 3; // FCVT int<->fp (rs2 selects width/sign)
        case 0x70: case 0x71: return (funct3 <= 1) && (r2 == 0); // FMV.X.W/D, FCLASS.S/.D
        case 0x78: case 0x79: return (funct3 == 0) && (r2 == 0); // FMV.W.X / FMV.D.X
        default: return false;                                   // reserved funct7
    }
}

void rv64_fpu_load(Rv64SysHartState *h, uint32_t inst, uint32_t size) {
    if (fp_off(h)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint32_t r_base = bits<19,15>(inst);
    uint32_t r_dst = bits<11,7>(inst);
    int64_t imm = int32_t(inst) >> 20; // I-immediate
    uint64_t addr = h->x_regs[r_base] + imm;
    if (size == 4) {
        uint32_t v;
        if (!rv64_sys_load(h, addr, &v, 4)) {
            return;
        }
        h->f_regs[r_dst] = box32(v); // NaN-box FLW
    } else { // size == 8
        uint64_t v;
        if (!rv64_sys_load(h, addr, &v, 8)) {
            return;
        }
        h->f_regs[r_dst] = v;
    }
    fp_mark_dirty(h);
}

void rv64_fpu_store(Rv64SysHartState *h, uint32_t inst, uint32_t size) {
    if (fp_off(h)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint32_t r_base = bits<19,15>(inst);
    uint32_t r_src = bits<24,20>(inst);
    int64_t imm = int32_t((inst & 0xFE000000u) | ((inst & 0xF80u) << 13)) >> 20; // S-immediate
    uint64_t addr = h->x_regs[r_base] + imm;
    if (size == 4) {
        uint32_t v = uint32_t(h->f_regs[r_src]);
        if (!rv64_sys_store(h, addr, &v, 4)) {
            return;
        }
    } else {
        uint64_t v = h->f_regs[r_src];
        if (!rv64_sys_store(h, addr, &v, 8)) {
            return;
        }
    }
}

// Zfhmin's FLH and FSH
void rv64_fpu_load_h(Rv64SysHartState *h, uint32_t inst) {
    if (fp_off(h)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint64_t addr = h->x_regs[bits<19,15>(inst)] + (int32_t(inst) >> 20);
    uint16_t v;
    if (!rv64_sys_load(h, addr, &v, 2)) {
        return;
    }
    h->f_regs[bits<11,7>(inst)] = box16(v);
    fp_mark_dirty(h);
}

void rv64_fpu_store_h(Rv64SysHartState *h, uint32_t inst) {
    if (fp_off(h)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint64_t addr = h->x_regs[bits<19,15>(inst)] + (int32_t((inst & 0xFE000000u) | ((inst & 0xF80u) << 13)) >> 20);
    uint16_t v = uint16_t(h->f_regs[bits<24,20>(inst)]);
    rv64_sys_store(h, addr, &v, 2);
}

template<class U>
static U fsgnj(U a, U b, uint32_t mode, U sign_mask) {
    U s = (mode == 0) ? (b & sign_mask) : (mode == 1) ? ((~b) & sign_mask) : ((a ^ b) & sign_mask);
    return (a & ~sign_mask) | s;
}

// |v| = m * 2^e, m odd or 0
struct Dyadic {
    bool neg;
    unsigned __int128 m;
    int e;
};

// f, or with half = 1 the midpoint between f and the next value away from zero
template<class F> static Dyadic dyadic(F f, uint32_t half = 0) {
    using U = std::conditional_t<sizeof(F) == 4, uint32_t, uint64_t>;
    constexpr int MB = (sizeof(F) == 4) ? 23 : 52, BIAS = (sizeof(F) == 4) ? 127 : 1023;
    U b = std::bit_cast<U>(f), ef = (b << 1) >> (MB + 1);
    uint64_t m = 2 * ((b & ((U(1) << MB) - 1)) | (U(ef != 0) << MB)) + half;
    int z = m ? std::countr_zero(m) : 0;
    return {bool(b >> (8 * sizeof(F) - 1)), m >> z, (ef ? int(ef) : 1) - BIAS - MB - 1 + z};
}

static Dyadic dmul(Dyadic a, Dyadic b) {
    return {a.neg != b.neg, a.m * b.m, a.e + b.e};
}

// The host rounded x = x0 + x1, or x0 / y, to nearest even as r; for RMM, round a tie (x0 + x1 == y * the midpoint)
// away from zero instead, with the same flags. Terms that sum to 0 lie within 108 bits: two share the lowest set bit,
// and the highest is at most one above theirs.
template<class F> static F rmm(F r, uint32_t fl, Dyadic x0, Dyadic x1 = {}, Dyadic y = {false, 1, 0}) {
    using U = std::conditional_t<sizeof(F) == 4, uint32_t, uint64_t>;
    U b = std::bit_cast<U>(r);
    if (!(fl & FFLAG_NX) || ((b << 1) >= (~U(0) << ((sizeof(F) == 4) ? 24 : 53)))) { // exact, Inf or NaN
        return r;
    }
    Dyadic m = dmul(dyadic(r, 1), y), t[3] = {x0, x1, {!m.neg, m.m, m.e}};
    int lo = 1 << 30, hi = -lo;
    for (const Dyadic &d : t) {
        uint64_t top = uint64_t(d.m >> 64);
        int h = d.e + (top ? 128 - std::countl_zero(top) : 64 - std::countl_zero(uint64_t(d.m)));
        lo = (d.m && d.e < lo) ? d.e : lo;
        hi = (d.m && h > hi) ? h : hi;
    }
    if (hi - lo > 108) {
        return r;
    }
    __int128 sum = 0;
    for (const Dyadic &d : t) {
        sum += d.m ? (d.neg ? -1 : 1) * __int128(d.m << (d.e - lo)) : 0;
    }
    return sum ? r : std::bit_cast<F>(U(b + 1));
}

static uint32_t hostfp_add_s(uint32_t a, uint32_t b, uint32_t rm, uint32_t *fl, bool sub) {
    float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b);
    float nb = sub ? -fb : fb;
    fp_begin(rm);
    float r = fp_pin(fp_pin(fa) + fp_pin(nb));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dyadic(fa), dyadic(nb)) : r;
    return hostfp_result_s(r);
}

static uint64_t hostfp_add_d(uint64_t a, uint64_t b, uint32_t rm, uint32_t *fl, bool sub) {
    double fa = std::bit_cast<double>(a), fb = std::bit_cast<double>(b);
    double nb = sub ? -fb : fb;
    fp_begin(rm);
    double r = fp_pin(fp_pin(fa) + fp_pin(nb));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dyadic(fa), dyadic(nb)) : r;
    return hostfp_result_d(r);
}

static FP_INLINE uint32_t hostfp_mul_s(uint32_t a, uint32_t b, uint32_t rm, uint32_t *fl) {
    float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b);
    fp_begin(rm);
    float r = fp_pin(fp_pin(fa) * fp_pin(fb));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dmul(dyadic(fa), dyadic(fb))) : r;
    return hostfp_result_s(r);
}

static FP_INLINE uint64_t hostfp_mul_d(uint64_t a, uint64_t b, uint32_t rm, uint32_t *fl) {
    double fa = std::bit_cast<double>(a), fb = std::bit_cast<double>(b);
    fp_begin(rm);
    double r = fp_pin(fp_pin(fa) * fp_pin(fb));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dmul(dyadic(fa), dyadic(fb))) : r;
    return hostfp_result_d(r);
}

static FP_INLINE uint32_t hostfp_div_s(uint32_t a, uint32_t b, uint32_t rm, uint32_t *fl) {
    float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b);
    fp_begin(rm);
    float r = fp_pin(fp_pin(fa) / fp_pin(fb));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dyadic(fa), {}, dyadic(fb)) : r;
    return hostfp_result_s(r);
}

static FP_INLINE uint64_t hostfp_div_d(uint64_t a, uint64_t b, uint32_t rm, uint32_t *fl) {
    double fa = std::bit_cast<double>(a), fb = std::bit_cast<double>(b);
    fp_begin(rm);
    double r = fp_pin(fp_pin(fa) / fp_pin(fb));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dyadic(fa), {}, dyadic(fb)) : r;
    return hostfp_result_d(r);
}

static uint32_t hostfp_sqrt_s(uint32_t a, uint32_t rm, uint32_t *fl) {
    float fa = std::bit_cast<float>(a);
    fp_begin(rm);
    float r = fp_pin(fp_sqrt_s(fp_pin(fa)));
    *fl |= fp_end_flags();
    return hostfp_result_s(r);
}

static uint64_t hostfp_sqrt_d(uint64_t a, uint32_t rm, uint32_t *fl) {
    double fa = std::bit_cast<double>(a);
    fp_begin(rm);
    double r = fp_pin(fp_sqrt_d(fp_pin(fa)));
    *fl |= fp_end_flags();
    return hostfp_result_d(r);
}

static FP_INLINE uint32_t hostfp_fma_s(uint32_t a, uint32_t b, uint32_t c, uint32_t rm, uint32_t *fl) {
    float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b), fc = std::bit_cast<float>(c);
    fp_begin(rm);
    float r = fp_pin(fp_fma_s(fp_pin(fa), fp_pin(fb), fp_pin(fc)));
    *fl |= fp_end_flags();
    // Inf * 0 is invalid even with a quiet NaN addend, which x86 doesn't flag
    *fl |= ((SF32::is_inf(a) && SF32::is_zero(b)) || (SF32::is_zero(a) && SF32::is_inf(b))) ? FFLAG_NV : 0;
    r = (rm == RV_RMM) ? rmm(r, *fl, dmul(dyadic(fa), dyadic(fb)), dyadic(fc)) : r;
    return hostfp_result_s(r);
}

static FP_INLINE uint64_t hostfp_fma_d(uint64_t a, uint64_t b, uint64_t c, uint32_t rm, uint32_t *fl) {
    double fa = std::bit_cast<double>(a), fb = std::bit_cast<double>(b), fc = std::bit_cast<double>(c);
    fp_begin(rm);
    double r = fp_pin(fp_fma_d(fp_pin(fa), fp_pin(fb), fp_pin(fc)));
    *fl |= fp_end_flags();
    // Inf * 0 is invalid even with a quiet NaN addend, which x86 doesn't flag
    *fl |= ((SF64::is_inf(a) && SF64::is_zero(b)) || (SF64::is_zero(a) && SF64::is_inf(b))) ? FFLAG_NV : 0;
    r = (rm == RV_RMM) ? rmm(r, *fl, dmul(dyadic(fa), dyadic(fb)), dyadic(fc)) : r;
    return hostfp_result_d(r);
}

static FP_INLINE uint32_t hostfp_cvt_s_d(uint64_t d, uint32_t rm, uint32_t *fl) { // FCVT.S.D : double -> single
    double x = std::bit_cast<double>(d);
    fp_begin(rm);
    float r = fp_pin(float(fp_pin(x)));
    *fl |= fp_end_flags();
    r = (rm == RV_RMM) ? rmm(r, *fl, dyadic(x)) : r;
    return hostfp_result_s(r);
}

static uint64_t hostfp_cvt_d_s(uint32_t f, uint32_t rm, uint32_t *fl) { // FCVT.D.S : single -> double
    float x = std::bit_cast<float>(f);
    fp_begin(rm);
    double r = fp_pin(double(fp_pin(x)));
    *fl |= fp_end_flags();
    return hostfp_result_d(r);
}

// FCVT.{W,WU,L,LU}.{S,D} (and V's conversions to 16 bits): a result in range raises NX when inexact, and one out of
// range (or a NaN) is clipped and raises NV alone. Below 2^52 the value splits exactly into its truncation and a
// fraction that picks the rounding; from 2^52 up it is an integer already. Each host operation is exact or truncates,
// so none depends on the rounding mode.
template<class F> static FP_INLINE uint64_t hostfp_to_int(F x, uint32_t rm, uint32_t *fl, int bits, bool is_signed) {
    double r = x;
    double frac = 0;
    if ((r > -0x1p52) && (r < 0x1p52)) {
        frac = r - double(int64_t(r));
        r -= frac;
        double mag = (frac < 0) ? -frac : frac;
        bool away = (rm == RV_RNE) ? ((mag > 0.5) || ((mag == 0.5) && (int64_t(r) & 1)))
                  : (rm == RV_RDN) ? (frac < 0) : (rm == RV_RUP) ? (frac > 0) : ((rm == RV_RMM) && (mag >= 0.5));
        if (away) {
            r += (frac < 0) ? -1.0 : 1.0;
        }
    }
    double limit = double(1ull << (bits - 1)) * (is_signed ? 1 : 2);
    if (!((r < limit) && (is_signed ? (r >= -limit) : (r > -1.0)))) { // a NaN fails both
        *fl |= FFLAG_NV;
        uint64_t sat = is_signed ? (~0ull >> (65 - bits)) : ~0ull;
        return (r < 0) ? ~sat : sat; // W and WU results are sign-extended
    }
    *fl |= (frac != 0) ? FFLAG_NX : 0;
    uint64_t v = is_signed ? uint64_t(int64_t(r)) : uint64_t(r);
    return (bits == 32) ? uint64_t(int64_t(int32_t(uint32_t(v)))) : v;
}

// The host can't round to nearest with ties away (RMM), so round |x| to P bits here; the conversion is then exact
template<class F, int P> static F from_int_rmm(uint64_t xr, uint32_t r2, uint32_t *fl) {
    int64_t sx = (r2 == 0) ? int32_t(xr) : (r2 == 2) ? int64_t(xr) : 0;
    uint64_t m = (r2 == 1) ? uint32_t(xr) : (r2 == 3) ? xr : (sx < 0) ? -uint64_t(sx) : uint64_t(sx);
    int drop = 64 - std::countl_zero(m) - P;
    F r = F(m);
    if (drop > 0) {
        uint64_t ulp = 1ull << drop, sum = m + ulp / 2;
        r = (sum < m) ? F(18446744073709551616.0) : F(sum & -ulp); // a sum that wraps is 2^64
        *fl |= (m & (ulp - 1)) ? FFLAG_NX : 0;
    }
    return (sx < 0) ? -r : r;
}

static FP_INLINE uint32_t hostfp_from_int_s(uint64_t xr, uint32_t r2, uint32_t rm, uint32_t *fl) {
    if (rm == 4) {
        return std::bit_cast<uint32_t>(from_int_rmm<float, 24>(xr, r2, fl));
    }
    fp_begin(rm);
    float r = fp_pin((r2 == 0) ? float(int32_t(fp_pin(xr))) : (r2 == 1) ? float(uint32_t(fp_pin(xr)))
            : (r2 == 2) ? float(int64_t(fp_pin(xr))) : float(fp_pin(xr)));
    *fl |= fp_end_flags();
    return std::bit_cast<uint32_t>(r);
}

static FP_INLINE uint64_t hostfp_from_int_d(uint64_t xr, uint32_t r2, uint32_t rm, uint32_t *fl) {
    if (rm == 4) {
        return std::bit_cast<uint64_t>(from_int_rmm<double, 53>(xr, r2, fl));
    }
    fp_begin(rm);
    double r = fp_pin((r2 == 0) ? double(int32_t(fp_pin(xr))) : (r2 == 1) ? double(uint32_t(fp_pin(xr)))
             : (r2 == 2) ? double(int64_t(fp_pin(xr))) : double(fp_pin(xr)));
    *fl |= fp_end_flags();
    return std::bit_cast<uint64_t>(r);
}

template<class F> using FloatBits = std::conditional_t<sizeof(F) == 4, uint32_t, uint64_t>;
template<class F> using FloatFormat = std::conditional_t<sizeof(F) == 4, SF32, SF64>;

// FMIN/FMAX: a NaN operand gives the other (two NaNs give the canonical NaN), and -0 is below +0
template<class F> static FP_INLINE FloatBits<F> fmin_max(FloatBits<F> a, FloatBits<F> b, bool is_max, uint32_t *fl) {
    using SF = FloatFormat<F>;
    *fl |= (SF::is_snan(a) || SF::is_snan(b)) ? FFLAG_NV : 0;
    if (SF::is_nan(a)) {
        return SF::is_nan(b) ? SF::QNAN : b;
    }
    if (SF::is_nan(b)) {
        return a;
    }
    F fa = std::bit_cast<F>(a), fb = std::bit_cast<F>(b);
    if (fa == fb) {
        return is_max ? (a & b) : (a | b); // only +0 and -0 differ here: OR the signs for min, AND them for max
    }
    return ((fa < fb) != is_max) ? a : b;
}

// FLE (funct3 0), FLT (1), FEQ (2): false with a NaN operand, which is invalid for FLE and FLT, and for FEQ if
// signaling
template<class F> static FP_INLINE uint32_t fcmp(FloatBits<F> a, FloatBits<F> b, uint32_t funct3, uint32_t *fl) {
    using SF = FloatFormat<F>;
    bool invalid = (funct3 == 2) ? (SF::is_snan(a) || SF::is_snan(b)) : (SF::is_nan(a) || SF::is_nan(b));
    *fl |= invalid ? FFLAG_NV : 0;
    F fa = std::bit_cast<F>(a), fb = std::bit_cast<F>(b);
    return (funct3 == 0) ? (fa <= fb) : (funct3 == 1) ? (fa < fb) : (fa == fb);
}

// FCLASS: one bit, from 0 (-Inf) through 7 (+Inf) to 8 (signaling NaN) and 9 (quiet NaN)
template<class F> static FP_INLINE uint32_t fclass(FloatBits<F> a) {
    using SF = FloatFormat<F>;
    bool neg = a & SF::SIGN;
    if (SF::is_nan(a)) {
        return SF::is_snan(a) ? (1u << 8) : (1u << 9);
    } else if (SF::is_inf(a)) {
        return neg ? (1u << 0) : (1u << 7);
    } else if (SF::is_zero(a)) {
        return neg ? (1u << 3) : (1u << 4);
    } else if (!(a & SF::INF)) { // subnormal
        return neg ? (1u << 2) : (1u << 5);
    } else {
        return neg ? (1u << 1) : (1u << 6);
    }
}

// m rounded by rm to a multiple of 2^drop, in units of 2^drop (neg: the value's sign); *inexact if it wasn't one.
// m is below 2^54, so from drop 55 on the rest is nonzero and below half.
static uint64_t round_bits(uint64_t m, int drop, uint32_t rm, bool neg, bool *inexact) {
    if (drop <= 0) {
        return m << -drop;
    }
    drop = std::min(drop, 60);
    uint64_t q = m >> drop, rest = m & ((1ull << drop) - 1), half = 1ull << (drop - 1);
    *inexact = rest != 0;
    bool up = (rm == RV_RNE) ? ((rest > half) || ((rest == half) && (q & 1))) : (rm == RV_RDN) ? (neg && rest)
            : (rm == RV_RUP) ? (!neg && rest) : ((rm == RV_RMM) && (rest >= half));
    return q + up;
}

// Half precision (Zfhmin) and BFloat16 (Zfbfmin; E 8, M 7) have no portable host type, so their conversions are
// integer code. A 16-bit format with E exponent and M fraction bits converts to F exactly: only a NaN changes
// (canonical, and invalid if signaling).
template<class F, int E, int M> static FloatBits<F> from_16(uint16_t a, uint32_t *fl) {
    using SF = FloatFormat<F>;
    constexpr int MB = (sizeof(F) == 4) ? 23 : 52, BIAS = (sizeof(F) == 4) ? 127 : 1023, EMAX = (1 << E) - 1;
    FloatBits<F> sign = (a & 0x8000) ? SF::SIGN : 0;
    int e = (a >> M) & EMAX;
    uint32_t m = a & ((1u << M) - 1);
    if (e == EMAX) {
        *fl |= (m && !(m >> (M - 1))) ? FFLAG_NV : 0;
        return m ? SF::QNAN : (sign | SF::INF);
    }
    if (!e) { // zero, or subnormal: normalize (unless F has the same exponent range, as single has BF16's)
        if (!m || ((EMAX >> 1) == BIAS)) {
            return sign | (FloatBits<F>(m) << (MB - M));
        }
        int z = std::countl_zero(m) - (31 - M); // the shift that brings the leading one to bit M
        m = (m << z) & ((1u << M) - 1);
        e = 1 - z;
    }
    return sign | (FloatBits<F>(e - (EMAX >> 1) + BIAS) << MB) | (FloatBits<F>(m) << (MB - M));
}

// (-1)^neg * m * 2^e (0 < m < 2^54; bit 0 may stand for any nonzero value below it) rounded to the 16-bit format: to
// M + 1 bits, or below the minimum normal 2^EMIN to a multiple of 2^(EMIN - M); underflow is tininess after rounding
// (to M + 1 bits, exponent unbounded) with an inexact result
template<int E, int M> static uint16_t round_16(bool neg, uint64_t m, int e, uint32_t rm, uint32_t *fl) {
    constexpr int EMIN = 2 - (1 << (E - 1));
    constexpr uint16_t INF = ((1 << E) - 1) << M;
    uint16_t sign = neg ? 0x8000 : 0;
    int p = 64 - std::countl_zero(m), top = e + p - 1; // 2^top <= |v| < 2^(top + 1)
    bool inexact = false, unused;
    uint64_t r = (uint64_t(std::max(top, EMIN) - EMIN) << M) +
                 round_bits(m, std::max(p - M - 1, EMIN - M - e), rm, neg, &inexact);
    bool tiny = (top < EMIN - 1) || ((top == EMIN - 1) && (round_bits(m, p - M - 1, rm, neg, &unused) < (2u << M)));
    if (r >= INF) {
        *fl |= FFLAG_OF | FFLAG_NX;
        bool to_max = (rm == RV_RTZ) || ((rm == RV_RDN) && !neg) || ((rm == RV_RUP) && neg);
        return sign | (to_max ? INF - 1 : INF);
    }
    *fl |= inexact ? (FFLAG_NX | (tiny ? FFLAG_UF : 0)) : 0;
    return sign | uint16_t(r);
}

// F to the 16-bit format (round_16())
template<class F, int E, int M> static uint16_t to_16(FloatBits<F> a, uint32_t rm, uint32_t *fl) {
    using SF = FloatFormat<F>;
    constexpr uint16_t INF = ((1 << E) - 1) << M;
    uint16_t sign = (a & SF::SIGN) ? 0x8000 : 0;
    if (SF::is_nan(a)) {
        *fl |= SF::is_snan(a) ? FFLAG_NV : 0;
        return INF | (1 << (M - 1));
    }
    if (SF::is_inf(a) || SF::is_zero(a)) {
        return sign | (SF::is_inf(a) ? INF : 0);
    }
    Dyadic d = dyadic(std::bit_cast<F>(a));
    return round_16<E, M>(d.neg, uint64_t(d.m), d.e, rm, fl);
}

// Zfa's FLI.S constants (rs1 0-31); FLI.D loads the same values but for entry 1, the double minimum normal
static const uint32_t FLI_S[32] = {
    0xBF800000, 0x00800000, 0x37800000, 0x38000000, 0x3B800000, 0x3C000000, 0x3D800000, 0x3E000000,
    0x3E800000, 0x3EA00000, 0x3EC00000, 0x3EE00000, 0x3F000000, 0x3F200000, 0x3F400000, 0x3F600000,
    0x3F800000, 0x3FA00000, 0x3FC00000, 0x3FE00000, 0x40000000, 0x40200000, 0x40400000, 0x40800000,
    0x41000000, 0x41800000, 0x43000000, 0x43800000, 0x47000000, 0x47800000, 0x7F800000, 0x7FC00000,
};

static uint64_t fli_d(uint32_t i) {
    uint64_t s = FLI_S[i];
    uint64_t widened = ((s >> 31) << 63) | ((((s >> 23) & 0xFF) + 1023 - 127) << 52) | ((s & 0x7FFFFF) << 29);
    return (i == 1) ? 0x0010000000000000ull : (i == 30) ? SF64::INF : (i == 31) ? SF64::QNAN : widened;
}

// FROUND, FROUNDNX (nx: inexact is flagged): a rounded to an integer by rm, in its own format; zeros, infinities and
// integers are copied, and a result that rounds to zero keeps a's sign
template<class F> static FloatBits<F> fround(FloatBits<F> a, uint32_t rm, bool nx, uint32_t *fl) {
    using SF = FloatFormat<F>;
    if (SF::is_nan(a)) {
        *fl |= SF::is_snan(a) ? FFLAG_NV : 0;
        return SF::QNAN;
    }
    Dyadic d = dyadic(std::bit_cast<F>(a));
    if (SF::is_inf(a) || (d.e >= 0)) {
        return a;
    }
    bool inexact = false;
    uint64_t q = round_bits(uint64_t(d.m), -d.e, rm, d.neg, &inexact); // below 2^MB: exact in F
    *fl |= (nx && inexact) ? FFLAG_NX : 0;
    return std::bit_cast<FloatBits<F>>(F(q)) | (a & SF::SIGN);
}

// FCVTMOD.W.D: bits 31:0 of the truncated value, sign-extended (Inf and NaN give 0); flags as FCVT.W.D's: invalid
// when the truncation is outside the 32-bit range (or a is Inf or NaN), else inexact if it changed a
static uint64_t fcvtmod_w(uint64_t a, uint32_t *fl) {
    double x = std::bit_cast<double>(a);
    bool in_range = (x > -2147483649.0) && (x < 2147483648.0); // a NaN fails both
    *fl |= !in_range ? FFLAG_NV : (double(int64_t(x)) != x) ? FFLAG_NX : 0;
    if (((a >> 52) & 0x7FF) == 0x7FF) {
        return 0;
    }
    Dyadic d = dyadic(std::bit_cast<double>(a));
    uint64_t m = uint64_t(d.m); // below 2^53
    uint32_t mag = (d.e >= 32) ? 0 : (d.e >= 0) ? uint32_t(m << d.e) : (d.e > -64) ? uint32_t(m >> -d.e) : 0;
    return uint64_t(int64_t(int32_t(d.neg ? -mag : mag)));
}

// FMINM and FMAXM (cmp false; lt: max), the minimum and maximum with any NaN operand giving the canonical NaN, and
// FLEQ and FLTQ (cmp; lt: FLTQ), FLE and FLT with only a signaling NaN invalid
template<class F> static uint64_t zfa_min_max_cmp(FloatBits<F> a, FloatBits<F> b, bool cmp, bool lt, uint32_t *fl) {
    using SF = FloatFormat<F>;
    *fl |= (SF::is_snan(a) || SF::is_snan(b)) ? FFLAG_NV : 0;
    F fa = std::bit_cast<F>(a), fb = std::bit_cast<F>(b);
    if (cmp) {
        return lt ? (fa < fb) : (fa <= fb);
    }
    if (SF::is_nan(a) || SF::is_nan(b)) {
        return SF::QNAN;
    }
    if (fa == fb) {
        return lt ? (a & b) : (a | b); // only +0 and -0 differ here: OR the signs for min, AND them for max
    }
    return ((fa < fb) != lt) ? a : b;
}

// Zfh's arithmetic, in integers: each result is computed exactly as a Dyadic, then rounded once (round_16()).

static Dyadic dyadic16(uint16_t a) { // a finite half
    uint32_t unused = 0;
    return dyadic(std::bit_cast<float>(from_16<float, 5, 10>(a, &unused)));
}

// a + b, exactly (the exponents of half sums and products are close enough for 128 bits)
static Dyadic dadd(Dyadic a, Dyadic b) {
    if (!a.m || !b.m) {
        return a.m ? a : b;
    }
    int e = std::min(a.e, b.e);
    unsigned __int128 x = a.m << (a.e - e), y = b.m << (b.e - e);
    if (a.neg == b.neg) {
        return {a.neg, x + y, e};
    }
    return (x >= y) ? Dyadic{a.neg, x - y, e} : Dyadic{b.neg, y - x, e};
}

// A nonzero Dyadic rounded to a half, its low bits folded into a sticky bit 0 first
static uint16_t round_half(Dyadic d, uint32_t rm, uint32_t *fl) {
    uint64_t hi = uint64_t(d.m >> 64);
    int n = hi ? (128 - std::countl_zero(hi)) : (64 - std::countl_zero(uint64_t(d.m)));
    if (n > 54) {
        int sh = n - 54;
        bool sticky = (d.m & (((unsigned __int128)(1) << sh) - 1)) != 0;
        d.m = (d.m >> sh) | sticky;
        d.e += sh;
    }
    return round_16<5, 10>(d.neg, uint64_t(d.m), d.e, rm, fl);
}

static bool is_nan16(uint16_t a) {
    return (a & 0x7FFF) > 0x7C00;
}

static bool is_snan16(uint16_t a) {
    return is_nan16(a) && !(a & 0x200);
}

// a * b + c with one rounding (FMADD.H and the rest; FADD.H is a * 1 + c, FMUL.H a * b + 0 of the product's sign). An
// exact zero sum of nonzero or opposite-signed terms is +0, -0 when rounding down.
static __attribute__((noinline)) uint16_t fma16(uint16_t a, uint16_t b, uint16_t c, uint32_t rm, uint32_t *fl) {
    bool inf_a = (a & 0x7FFF) == 0x7C00, inf_b = (b & 0x7FFF) == 0x7C00, inf_c = (c & 0x7FFF) == 0x7C00;
    bool zero_a = !(a & 0x7FFF), zero_b = !(b & 0x7FFF);
    uint16_t ps = (a ^ b) & 0x8000;
    bool invalid = (inf_a && zero_b) || (zero_a && inf_b) ||
                   ((inf_a || inf_b) && inf_c && (ps != (c & 0x8000)) && !is_nan16(a) && !is_nan16(b));
    if (is_snan16(a) || is_snan16(b) || is_snan16(c) || invalid) {
        *fl |= FFLAG_NV;
    }
    if (is_nan16(a) || is_nan16(b) || is_nan16(c) || invalid) {
        return 0x7E00;
    }
    if (inf_a || inf_b) {
        return ps | 0x7C00;
    }
    if (inf_c) {
        return c;
    }
    Dyadic p = dmul(dyadic16(a), dyadic16(b)), s = dadd(p, dyadic16(c));
    if (!s.m) { // two zeros of one sign keep it
        bool same_zeros = !p.m && !(c & 0x7FFF) && (ps == (c & 0x8000));
        return (same_zeros ? ps : (rm == RV_RDN)) ? 0x8000 : 0;
    }
    return round_half(s, rm, fl);
}

static __attribute__((noinline)) uint16_t div16(uint16_t a, uint16_t b, uint32_t rm, uint32_t *fl) {
    bool inf_a = (a & 0x7FFF) == 0x7C00, inf_b = (b & 0x7FFF) == 0x7C00;
    bool zero_a = !(a & 0x7FFF), zero_b = !(b & 0x7FFF);
    uint16_t sign = (a ^ b) & 0x8000;
    if (is_nan16(a) || is_nan16(b) || (inf_a && inf_b) || (zero_a && zero_b)) {
        *fl |= (is_snan16(a) || is_snan16(b) || (inf_a && inf_b) || (zero_a && zero_b)) ? FFLAG_NV : 0;
        return 0x7E00;
    }
    if (inf_a || zero_b) {
        *fl |= zero_b && !inf_a ? FFLAG_DZ : 0;
        return sign | 0x7C00;
    }
    if (zero_a || inf_b) {
        return sign;
    }
    Dyadic x = dyadic16(a), y = dyadic16(b); // the quotient to 29 bits and more, the remainder as a sticky bit
    uint64_t q = (uint64_t(x.m) << 40) / uint64_t(y.m), rest = (uint64_t(x.m) << 40) % uint64_t(y.m);
    return round_half({bool(sign), (q << 1) | (rest != 0), x.e - y.e - 41}, rm, fl);
}

static __attribute__((noinline)) uint16_t sqrt16(uint16_t a, uint32_t rm, uint32_t *fl) {
    if (is_nan16(a) || ((a & 0x8000) && (a & 0x7FFF))) {
        *fl |= (is_snan16(a) || !is_nan16(a)) ? FFLAG_NV : 0;
        return 0x7E00;
    }
    if (!(a & 0x7FFF) || (a == 0x7C00)) {
        return a;
    }
    Dyadic x = dyadic16(a);
    uint64_t m = uint64_t(x.m) << (40 + (x.e & 1)); // an even exponent; the root to 20 bits and more
    int e = x.e - (x.e & 1) - 40;
    uint64_t s = 0; // the floor of the root of m (below 2^53), bit by bit
    for (int i = 26; i >= 0; i--) {
        uint64_t t = s | (1ull << i);
        s = (t * t <= m) ? t : s;
    }
    return round_half({false, (s << 1) | (s * s != m), e / 2 - 1}, rm, fl);
}

// A half as a single, exactly, NaNs keeping their kind and payload: Zfh's compares and FMIN/FMAX order it as single
static uint32_t widen16(uint16_t a) {
    if ((((a >> 10) & 31) == 31) && (a & 0x3FF)) {
        return (uint32_t(a & 0x8000) << 16) | 0x7F800000 | (uint32_t(a & 0x3FF) << 13);
    }
    uint32_t unused = 0;
    return from_16<float, 5, 10>(a, &unused);
}

// FMIN.H, FMAX.H (mode 0, 1) and Zfa's FMINM.H, FMAXM.H (2, 3): as single, then the operand chosen (or the
// canonical NaN)
static uint16_t fmin_max16(uint16_t a, uint16_t b, uint32_t mode, uint32_t *fl) {
    uint32_t r = (mode < 2) ? fmin_max<float>(widen16(a), widen16(b), mode, fl)
                            : uint32_t(zfa_min_max_cmp<float>(widen16(a), widen16(b), false, mode & 1, fl));
    return (r == widen16(a)) ? a : (r == widen16(b)) ? b : 0x7E00;
}

// FCLASS.H: as single's but for subnormals, which are normal as singles
static uint32_t fclass16(uint16_t a) {
    if (!((a >> 10) & 31) && (a & 0x3FF)) {
        return (a & 0x8000) ? (1u << 2) : (1u << 5);
    }
    return fclass<float>(widen16(a));
}

// The OP-FP encodings rv64_fpu_op() doesn't decode: Zfh's, Zfbfmin's and Zfa's instructions, or reserved. Apart
// from it, so that the F and D instructions dispatch as they do without them.
static void rv64_fpu_op_ext(Rv64SysHartState *h, uint32_t inst) {
    uint32_t funct7 = bits<31,25>(inst);
    uint32_t funct3 = bits<14,12>(inst);
    uint32_t r_dst = bits<11,7>(inst);
    uint32_t r1 = bits<19,15>(inst);
    uint32_t r2 = bits<24,20>(inst);
    uint32_t rm = (funct3 == 7) ? ((h->fcsr >> 5) & 7) : funct3;
    uint64_t a = h->f_regs[r1], b = h->f_regs[r2];
    bool is_double = funct7 & 1;
    uint32_t fl = 0;
    switch (funct7) {
        case 0x14: case 0x15: // FMINM, FMAXM; FLEQ, FLTQ
        case 0x50: case 0x51: {
            bool cmp = funct7 & 0x40;
            if ((funct3 & 6) != (cmp ? 4 : 2)) {
                break;
            }
            fp_mark_dirty(h);
            uint64_t r = is_double ? zfa_min_max_cmp<double>(a, b, cmp, funct3 & 1, &fl)
                                   : zfa_min_max_cmp<float>(unbox32(a), unbox32(b), cmp, funct3 & 1, &fl);
            h->fcsr |= fl;
            if (!cmp) {
                h->f_regs[r_dst] = is_double ? r : box32(uint32_t(r));
            } else if (r_dst) {
                h->x_regs[r_dst] = r;
            }
            return;
        }
        case 0x20: case 0x21: // FCVT.S.H, FCVT.D.H; FCVT.S.BF16 (rs2 6); FROUND.S/D (rs2 4), FROUNDNX.S/D (5)
            if (((r2 != 2) && (r2 != 4) && (r2 != 5) && ((r2 != 6) || is_double)) || (rm > 4)) {
                break;
            }
            fp_mark_dirty(h);
            if (r2 == 2) {
                h->f_regs[r_dst] = is_double ? from_16<double, 5, 10>(unbox16(a), &fl)
                                             : box32(from_16<float, 5, 10>(unbox16(a), &fl));
            } else if (r2 == 6) {
                h->f_regs[r_dst] = box32(from_16<float, 8, 7>(unbox16(a, 0x7FC0), &fl));
            } else {
                h->f_regs[r_dst] = is_double ? fround<double>(a, rm, r2 == 5, &fl) : box32(fround<float>(unbox32(a), rm, r2 == 5, &fl));
            }
            h->fcsr |= fl;
            return;
        case 0x22: // FCVT.H.S, FCVT.H.D; FCVT.BF16.S (rs2 8); FROUND.H (4), FROUNDNX.H (5): as single, exact back
            if (((r2 > 1) && (r2 != 4) && (r2 != 5) && (r2 != 8)) || (rm > 4)) {
                break;
            }
            fp_mark_dirty(h);
            if ((r2 == 4) || (r2 == 5)) {
                uint32_t r = fround<float>(widen16(unbox16(a)), rm, r2 == 5, &fl), unused = 0;
                h->f_regs[r_dst] = box16(SF32::is_nan(r) ? 0x7E00 : to_16<float, 5, 10>(r, rm, &unused));
                h->fcsr |= fl;
                return;
            }
            h->f_regs[r_dst] = box16((r2 == 8) ? to_16<float, 8, 7>(unbox32(a), rm, &fl) :
                                     r2 ? to_16<double, 5, 10>(a, rm, &fl) : to_16<float, 5, 10>(unbox32(a), rm, &fl));
            h->fcsr |= fl;
            return;
        case 0x61: { // FCVTMOD.W.D (rm RTZ only); its flags are FCVT.W.D's
            if ((r2 != 8) || (funct3 != RV_RTZ)) {
                break;
            }
            fp_mark_dirty(h);
            uint64_t v = fcvtmod_w(a, &fl);
            h->fcsr |= fl;
            if (r_dst) {
                h->x_regs[r_dst] = v;
            }
            return;
        }
        case 0x78: case 0x79: // FLI.S, FLI.D: rs1 selects the constant
            if (funct3 || (r2 != 1)) {
                break;
            }
            fp_mark_dirty(h);
            h->f_regs[r_dst] = is_double ? fli_d(r1) : box32(FLI_S[r1]);
            return;
        case 0x02: case 0x06: case 0x0A: case 0x0E: { // FADD.H, FSUB.H, FMUL.H, FDIV.H
            if (rm > 4) {
                break;
            }
            fp_mark_dirty(h);
            uint16_t x = unbox16(a), y = unbox16(b);
            uint16_t v = (funct7 == 0x0E) ? div16(x, y, rm, &fl) :
                         (funct7 == 0x0A) ? fma16(x, y, (x ^ y) & 0x8000, rm, &fl) :
                                            fma16(x, 0x3C00, y ^ ((funct7 == 0x06) ? 0x8000 : 0), rm, &fl);
            h->f_regs[r_dst] = box16(v);
            h->fcsr |= fl;
            return;
        }
        case 0x2E: // FSQRT.H
            if (r2 || (rm > 4)) {
                break;
            }
            fp_mark_dirty(h);
            h->f_regs[r_dst] = box16(sqrt16(unbox16(a), rm, &fl));
            h->fcsr |= fl;
            return;
        case 0x62: { // FCVT.W.H, FCVT.WU.H, FCVT.L.H, FCVT.LU.H: through the exact double
            if ((r2 > 3) || (rm > 4)) {
                break;
            }
            fp_mark_dirty(h);
            double x = std::bit_cast<double>(from_16<double, 5, 10>(unbox16(a), &fl));
            uint64_t v = hostfp_to_int(x, rm, &fl, (r2 & 2) ? 64 : 32, !(r2 & 1));
            h->fcsr |= fl;
            if (r_dst) {
                h->x_regs[r_dst] = v;
            }
            return;
        }
        case 0x6A: { // FCVT.H.W, FCVT.H.WU, FCVT.H.L, FCVT.H.LU
            if ((r2 > 3) || (rm > 4)) {
                break;
            }
            fp_mark_dirty(h);
            uint64_t x = h->x_regs[r1];
            int64_t v = (r2 == 0) ? int32_t(x) : (r2 == 1) ? int64_t(uint32_t(x)) : int64_t(x);
            bool neg = (r2 != 1) && (r2 != 3) && (v < 0);
            uint64_t mag = (r2 == 3) ? x : neg ? -uint64_t(v) : uint64_t(v);
            h->f_regs[r_dst] = box16(mag ? round_half({neg, mag, 0}, rm, &fl) : 0);
            h->fcsr |= fl;
            return;
        }
        case 0x12: // FSGNJ.H, FSGNJN.H, FSGNJX.H
            if (funct3 > 2) {
                break;
            }
            fp_mark_dirty(h);
            h->f_regs[r_dst] = box16(fsgnj<uint16_t>(unbox16(a), unbox16(b), funct3, 0x8000));
            return;
        case 0x16: // FMIN.H, FMAX.H; FMINM.H, FMAXM.H (funct3 2, 3)
            if (funct3 > 3) {
                break;
            }
            fp_mark_dirty(h);
            h->f_regs[r_dst] = box16(fmin_max16(unbox16(a), unbox16(b), funct3, &fl));
            h->fcsr |= fl;
            return;
        case 0x52: { // FLE.H, FLT.H, FEQ.H; FLEQ.H, FLTQ.H (funct3 4, 5)
            if ((funct3 == 3) || (funct3 > 5)) {
                break;
            }
            fp_mark_dirty(h);
            uint32_t x = widen16(unbox16(a)), y = widen16(unbox16(b));
            uint64_t v = (funct3 > 3) ? zfa_min_max_cmp<float>(x, y, true, funct3 & 1, &fl)
                                      : fcmp<float>(x, y, funct3, &fl);
            h->fcsr |= fl;
            if (r_dst) {
                h->x_regs[r_dst] = v;
            }
            return;
        }
        case 0x72: // FMV.X.H (sign-extended), FCLASS.H
            if ((funct3 > 1) || r2) {
                break;
            }
            if (r_dst) {
                h->x_regs[r_dst] = funct3 ? fclass16(unbox16(a)) : int64_t(int16_t(uint16_t(a)));
            }
            return;
        case 0x7A: { // FMV.H.X; FLI.H (rs2 1): FLI.S's constants as halves, entry 1 the half minimum normal
            if (funct3 || (r2 > 1)) {
                break;
            }
            fp_mark_dirty(h);
            uint32_t unused = 0;
            h->f_regs[r_dst] = box16(!r2 ? uint16_t(h->x_regs[r1]) : (r1 == 1) ? 0x0400 : (r1 == 31) ? 0x7E00
                                                             : to_16<float, 5, 10>(FLI_S[r1], RV_RNE, &unused));
            return;
        }
        default: break;
    }
    rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
}

void rv64_fpu_op(Rv64SysHartState *h, uint32_t inst) {
    if (fp_off(h)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint32_t funct7 = bits<31,25>(inst);
    uint32_t funct3 = bits<14,12>(inst);
    uint32_t r_dst = bits<11,7>(inst);
    uint32_t r1 = bits<19,15>(inst);
    uint32_t r2 = bits<24,20>(inst);
    bool is_double = funct7 & 1; // fmt: 00=S, 01=D
    // Hand the other encodings (other extensions', or reserved) on before mutating any FP state.
    if (!rv64_fpu_op_encoding_ok(funct7, funct3, r2)) [[unlikely]] {
        return rv64_fpu_op_ext(h, inst);
    }
    // Arithmetic/convert ops use funct3 as the rounding mode; an illegal mode (reserved static 5/6, or
    // dynamic rm=7 resolving to a reserved frm>4) must trap WITHOUT mutating architectural state, so
    // validate it BEFORE fp_mark_dirty below. The move/sign/compare/classify/move-X ops
    // (funct7 0x10/0x11/0x14/0x15/0x50/0x51/0x70/0x71/0x78/0x79) use funct3 as a sub-op, not a mode.
    bool rm_op = !((funct7 == 0x10) || (funct7 == 0x11) || (funct7 == 0x14) || (funct7 == 0x15) ||
                   (funct7 == 0x50) || (funct7 == 0x51) || (funct7 == 0x70) || (funct7 == 0x71) ||
                   (funct7 == 0x78) || (funct7 == 0x79));
    if (rm_op && ((funct3 == 7 ? ((h->fcsr >> 5) & 7) : funct3) > 4)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    // All FP ALU/convert/move/compare ops write an f-register or fcsr (-> FS Dirty) EXCEPT the
    // fp->x moves FMV.X.*/FCLASS (funct7 0x70/0x71), which read only. FP ops do not fault, so
    // marking here (before execution) is equivalent to marking at retirement.
    if ((funct7 != 0x70) && (funct7 != 0x71)) {
        fp_mark_dirty(h);
    }

    uint32_t fl = 0;
    switch (funct7) {
        case 0x10: case 0x11: { // FSGNJ[N/X].S / .D
            if (is_double) {
                h->f_regs[r_dst] = fsgnj<uint64_t>(h->f_regs[r1], h->f_regs[r2], funct3, 0x8000000000000000ull);
            } else {
                h->f_regs[r_dst] = box32(fsgnj<uint32_t>(unbox32(h->f_regs[r1]), unbox32(h->f_regs[r2]), funct3, 0x80000000u));
            }
            return;
        }
        case 0x14: case 0x15: // FMIN/FMAX .S/.D (funct3 0=min, 1=max)
            if (is_double) {
                h->f_regs[r_dst] = fmin_max<double>(h->f_regs[r1], h->f_regs[r2], funct3 == 1, &fl);
            } else {
                h->f_regs[r_dst] = box32(fmin_max<float>(unbox32(h->f_regs[r1]), unbox32(h->f_regs[r2]), funct3 == 1, &fl));
            }
            h->fcsr |= fl;
            return;
        case 0x50: case 0x51: { // FCMP .S/.D : funct3 0=FLE, 1=FLT, 2=FEQ
            uint32_t result = is_double ? fcmp<double>(h->f_regs[r1], h->f_regs[r2], funct3, &fl)
                                        : fcmp<float>(unbox32(h->f_regs[r1]), unbox32(h->f_regs[r2]), funct3, &fl);
            h->fcsr |= fl;
            if (r_dst) {
                h->x_regs[r_dst] = result;
            }
            return;
        }
        case 0x70: case 0x71: { // funct3 0 = FMV.X.W/D, funct3 1 = FCLASS
            if (funct3 == 0) { // FMV.X.W / FMV.X.D
                if (r_dst) {
                    if (is_double) {
                        h->x_regs[r_dst] = h->f_regs[r1];
                    } else { // sign-extend
                        h->x_regs[r_dst] = int64_t(int32_t(uint32_t(h->f_regs[r1])));
                    }
                }
            } else { // FCLASS
                uint32_t cls = is_double ? fclass<double>(h->f_regs[r1]) : fclass<float>(unbox32(h->f_regs[r1]));
                if (r_dst) {
                    h->x_regs[r_dst] = cls;
                }
            }
            return;
        }
        case 0x78: // FMV.W.X
            h->f_regs[r_dst] = box32(uint32_t(h->x_regs[r1]));
            return;
        case 0x79: // FMV.D.X
            h->f_regs[r_dst] = h->x_regs[r1];
            return;
        default: break; // arithmetic + conversions handled below
    }

    // Arithmetic and conversions: funct3 is the rounding mode (7 = dynamic -> fcsr.frm). Its legality
    // was already validated above (before fp_mark_dirty), so rm is guaranteed in 0..4 here.
    uint32_t rm = (funct3 == 7) ? ((h->fcsr >> 5) & 7) : funct3;
    uint32_t s32a = unbox32(h->f_regs[r1]), s32b = unbox32(h->f_regs[r2]);
    uint64_t d64a = h->f_regs[r1], d64b = h->f_regs[r2];
    switch (funct7) {
        case 0x00: h->f_regs[r_dst] = box32(hostfp_add_s(s32a, s32b, rm, &fl, false)); break; // FADD.S
        case 0x01: h->f_regs[r_dst] = hostfp_add_d(d64a, d64b, rm, &fl, false); break;        // FADD.D
        case 0x04: h->f_regs[r_dst] = box32(hostfp_add_s(s32a, s32b, rm, &fl, true)); break;  // FSUB.S
        case 0x05: h->f_regs[r_dst] = hostfp_add_d(d64a, d64b, rm, &fl, true); break;         // FSUB.D
        case 0x08: h->f_regs[r_dst] = box32(hostfp_mul_s(s32a, s32b, rm, &fl)); break;        // FMUL.S
        case 0x09: h->f_regs[r_dst] = hostfp_mul_d(d64a, d64b, rm, &fl); break;               // FMUL.D
        case 0x0C: h->f_regs[r_dst] = box32(hostfp_div_s(s32a, s32b, rm, &fl)); break;        // FDIV.S
        case 0x0D: h->f_regs[r_dst] = hostfp_div_d(d64a, d64b, rm, &fl); break;               // FDIV.D
        case 0x2C: h->f_regs[r_dst] = box32(hostfp_sqrt_s(s32a, rm, &fl)); break;             // FSQRT.S
        case 0x2D: h->f_regs[r_dst] = hostfp_sqrt_d(d64a, rm, &fl); break;                    // FSQRT.D
        case 0x20: h->f_regs[r_dst] = box32(hostfp_cvt_s_d(d64a, rm, &fl)); break;            // FCVT.S.D
        case 0x21: h->f_regs[r_dst] = hostfp_cvt_d_s(s32a, rm, &fl); break;                   // FCVT.D.S
        case 0x60: case 0x61: { // FCVT.{W,WU,L,LU}.{S,D}
            int bits = (r2 & 2) ? 64 : 32;
            bool sgn = !(r2 & 1);
            // Always run the conversion: rd=x0 suppresses only the integer writeback, NOT the fflags
            // side effects (NV/NX on invalid/overflow/inexact still update fcsr).
            uint64_t iv = is_double ? hostfp_to_int(std::bit_cast<double>(d64a), rm, &fl, bits, sgn)
                                    : hostfp_to_int(std::bit_cast<float>(s32a), rm, &fl, bits, sgn);
            if (r_dst) {
                h->x_regs[r_dst] = iv;
            }
            break;
        }
        case 0x68: h->f_regs[r_dst] = box32(hostfp_from_int_s(h->x_regs[r1], r2, rm, &fl)); break; // FCVT.S.int
        case 0x69: h->f_regs[r_dst] = hostfp_from_int_d(h->x_regs[r1], r2, rm, &fl); break;        // FCVT.D.int
        default:
            return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    h->fcsr |= (fl & 0x1F);
}

// FMADD.H and the rest (fmt 2), apart from the single and double forms' code
static void rv64_fpu_fma_h(Rv64SysHartState *h, uint32_t inst, bool neg_product, bool neg_addend) {
    uint32_t funct3 = bits<14,12>(inst);
    uint32_t rm = (funct3 == 7) ? ((h->fcsr >> 5) & 7) : funct3;
    if ((bits<26,25>(inst) != 2) || (rm > 4)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    fp_mark_dirty(h);
    uint32_t fl = 0;
    uint16_t a = unbox16(h->f_regs[bits<19,15>(inst)]) ^ (neg_product ? 0x8000 : 0);
    uint16_t c = unbox16(h->f_regs[bits<31,27>(inst)]) ^ (neg_addend ? 0x8000 : 0);
    h->f_regs[bits<11,7>(inst)] = box16(fma16(a, unbox16(h->f_regs[bits<24,20>(inst)]), c, rm, &fl));
    h->fcsr |= fl;
}

void rv64_fpu_fma(Rv64SysHartState *h, uint32_t inst, bool neg_product, bool neg_addend) {
    if (fp_off(h)) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint32_t fmt = bits<26,25>(inst);
    uint32_t funct3 = bits<14,12>(inst);
    uint32_t rm = (funct3 == 7) ? ((h->fcsr >> 5) & 7) : funct3;
    if (fmt > 1) [[unlikely]] {
        return rv64_fpu_fma_h(h, inst, neg_product, neg_addend);
    }
    if (rm > 4) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    uint32_t r_dst = bits<11,7>(inst);
    uint32_t r1 = bits<19,15>(inst);
    uint32_t r2 = bits<24,20>(inst);
    uint32_t r3 = bits<31,27>(inst);
    fp_mark_dirty(h); // FMA always writes an f-register + fcsr
    uint32_t fl = 0;
    if (fmt == 0) { // single
        uint32_t a = unbox32(h->f_regs[r1]) ^ (neg_product ? 0x80000000u : 0);
        uint32_t b = unbox32(h->f_regs[r2]);
        uint32_t c = unbox32(h->f_regs[r3]) ^ (neg_addend ? 0x80000000u : 0);
        h->f_regs[r_dst] = box32(hostfp_fma_s(a, b, c, rm, &fl));
    } else { // double (fmt == 1)
        uint64_t a = h->f_regs[r1] ^ (neg_product ? 0x8000000000000000ull : 0);
        uint64_t b = h->f_regs[r2];
        uint64_t c = h->f_regs[r3] ^ (neg_addend ? 0x8000000000000000ull : 0);
        h->f_regs[r_dst] = hostfp_fma_d(a, b, c, rm, &fl);
    }
    h->fcsr |= (fl & 0x1F);
}

// V's 7-bit estimates (VFREC7, VFRSQRT7): the spec's tables, indexed by the leading fraction bits (and for the square
// root the exponent's parity)
static const uint8_t REC7[128] = {
    127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94, 93, 91, 90, 88,
    87, 85, 84, 83, 81, 80, 79, 77, 76, 75, 74, 72, 71, 70, 69, 68, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55,
    54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 40, 39, 38, 37, 36, 35, 35, 34, 33, 32, 31, 31, 30,
    29, 28, 28, 27, 26, 25, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19, 18, 17, 17, 16, 15, 15, 14, 14, 13, 12, 12, 11,
    11, 10, 9, 9, 8, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0,
};
static const uint8_t RSQRT7[128] = {
    52, 51, 50, 48, 47, 46, 44, 43, 42, 41, 40, 39, 38, 36, 35, 34, 33, 32, 31, 30, 30, 29, 28, 27, 26, 25, 24, 23,
    23, 22, 21, 20, 19, 19, 18, 17, 16, 16, 15, 14, 14, 13, 12, 12, 11, 10, 10, 9, 9, 8, 7, 7, 6, 6, 5, 4, 4, 3, 3,
    2, 2, 1, 1, 0, 127, 125, 123, 121, 119, 118, 116, 114, 113, 111, 109, 108, 106, 105, 103, 102, 100, 99, 97, 96,
    95, 93, 92, 91, 90, 88, 87, 86, 85, 84, 83, 82, 80, 79, 78, 77, 76, 75, 74, 73, 72, 71, 70, 70, 69, 68, 67, 66,
    65, 64, 63, 63, 62, 61, 60, 59, 59, 58, 57, 56, 56, 55, 54, 53,
};

// VFREC7 (sqrt false) or VFRSQRT7 of a: exact but for a reciprocal that overflows (a subnormal below 2^-(bias + 1)),
// which gives the largest finite value or Inf by rm. A subnormal input is normalized (its exponent then 0 or below),
// and a reciprocal below the normal range is the subnormal of the shifted estimate
template<class F> static FloatBits<F> estimate7(FloatBits<F> a, bool sqrt, uint32_t rm, uint32_t *fl) {
    using SF = FloatFormat<F>;
    using U = FloatBits<F>;
    constexpr int MB = (sizeof(F) == 4) ? 23 : 52, BIAS = (sizeof(F) == 4) ? 127 : 1023;
    U sign = a & SF::SIGN;
    uint32_t cls = fclass<F>(a);
    if (cls & (sqrt ? 0x307 : 0x300)) { // a NaN, or below zero for the square root
        *fl |= (cls & 0x200) ? 0 : FFLAG_NV;
        return SF::QNAN;
    } else if (cls & 0x18) { // a zero
        *fl |= FFLAG_DZ;
        return sign | SF::INF;
    } else if (cls & 0x81) { // an infinity
        return sign;
    }
    int e = int(a >> MB) & int(SF::EMAXFIELD);
    U frac = a & SF::MMASK;
    if (!e) {
        int z = std::countl_zero(frac) - (8 * int(sizeof(U)) - MB);
        e = -z;
        frac = (frac << (z + 1)) & SF::MMASK;
    }
    if (sqrt) {
        return (U((3 * BIAS - 1 - e) / 2) << MB) | (U(RSQRT7[((e & 1) << 6) | int(frac >> (MB - 6))]) << (MB - 7));
    }
    if (e < -1) {
        *fl |= FFLAG_OF | FFLAG_NX;
        bool to_max = (rm == RV_RTZ) || ((rm == RV_RDN) && !sign) || ((rm == RV_RUP) && sign);
        return sign | (to_max ? SF::INF - 1 : SF::INF);
    }
    U sig = U(REC7[frac >> (MB - 7)]) << (MB - 7);
    int out_e = 2 * BIAS - 1 - e;
    if (out_e <= 0) {
        sig = ((sig >> 1) | (U(1) << (MB - 1))) >> -out_e;
        out_e = 0;
    }
    return sign | (U(out_e) << MB) | sig;
}

uint64_t rv64_fpu_elem(uint32_t op, bool dbl, uint64_t a, uint64_t b, uint64_t c, uint32_t rm, uint32_t *fl) {
    uint32_t sa = uint32_t(a), sb = uint32_t(b);
    switch (op) {
        case RV64_FP_ADD: case RV64_FP_SUB: {
            bool sub = op == RV64_FP_SUB;
            return dbl ? hostfp_add_d(a, b, rm, fl, sub) : hostfp_add_s(sa, sb, rm, fl, sub);
        }
        case RV64_FP_MUL: return dbl ? hostfp_mul_d(a, b, rm, fl) : hostfp_mul_s(sa, sb, rm, fl);
        case RV64_FP_DIV: return dbl ? hostfp_div_d(a, b, rm, fl) : hostfp_div_s(sa, sb, rm, fl);
        case RV64_FP_SQRT: return dbl ? hostfp_sqrt_d(a, rm, fl) : hostfp_sqrt_s(sa, rm, fl);
        case RV64_FP_FMA: return dbl ? hostfp_fma_d(a, b, c, rm, fl) : hostfp_fma_s(sa, sb, uint32_t(c), rm, fl);
        case RV64_FP_MIN: case RV64_FP_MAX:
            return dbl ? fmin_max<double>(a, b, op == RV64_FP_MAX, fl) : fmin_max<float>(sa, sb, op == RV64_FP_MAX, fl);
        case RV64_FP_LE: case RV64_FP_LT: case RV64_FP_EQ:
            return dbl ? fcmp<double>(a, b, op - RV64_FP_LE, fl) : fcmp<float>(sa, sb, op - RV64_FP_LE, fl);
        case RV64_FP_CLASS: return dbl ? fclass<double>(a) : fclass<float>(sa);
        case RV64_FP_REC7: case RV64_FP_RSQRT7:
            return dbl ? estimate7<double>(a, op == RV64_FP_RSQRT7, rm, fl)
                       : estimate7<float>(sa, op == RV64_FP_RSQRT7, rm, fl);
        default: TTSIM_UNREACHABLE("fp op %u", op);
    }
}

uint64_t rv64_fpu_convert(uint32_t from, uint32_t to, uint64_t a, uint32_t rm, uint32_t *fl) {
    if (from <= RV64_FP_U64) { // r2 as FCVT.{S,D}.{W,WU,L,LU}'s, a 16-bit integer extended to 32
        uint32_t r2 = ((from >= RV64_FP_I64) ? 2 : 0) | (from & 1);
        uint64_t x = (from == RV64_FP_I16) ? uint64_t(int64_t(int16_t(a))) : (from == RV64_FP_U16) ? uint16_t(a) : a;
        return (to == RV64_FP_D) ? hostfp_from_int_d(x, r2, rm, fl) : hostfp_from_int_s(x, r2, rm, fl);
    }
    if (to <= RV64_FP_U64) {
        int bits = 16 << (to >> 1);
        return (from == RV64_FP_D) ? hostfp_to_int(std::bit_cast<double>(a), rm, fl, bits, !(to & 1))
                                   : hostfp_to_int(std::bit_cast<float>(uint32_t(a)), rm, fl, bits, !(to & 1));
    }
    if (from == RV64_FP_H) {
        return from_16<float, 5, 10>(uint16_t(a), fl);
    } else if (to == RV64_FP_H) {
        return to_16<float, 5, 10>(uint32_t(a), rm, fl);
    } else if (to == RV64_FP_D) {
        return hostfp_cvt_d_s(uint32_t(a), rm, fl);
    }
    // to single: round to odd is toward zero with the last bit set where inexact (an overflow's largest finite value
    // is odd already)
    uint32_t f = 0, r = hostfp_cvt_s_d(a, (rm == RV64_FP_ROD) ? uint32_t(RV_RTZ) : rm, &f);
    *fl |= f;
    return r | ((rm == RV64_FP_ROD) && (f & FFLAG_NX));
}
