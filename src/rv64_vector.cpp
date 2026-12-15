// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full-system RV64 V extension (VLEN 256, ELEN 64), shaped like Ascalon's: every choice the spec leaves open is
// Ascalon's. Executes only while mstatus.VS isn't Off; every executed instruction with a vector destination, and
// every vset{i}vl{i}, makes it Dirty.
#include "rv64_vector.h"
#include "rv64_fpu.h"

static inline void illegal(Rv64SysHartState *h, uint32_t inst) {
    rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
}

static inline void mark_dirty(Rv64SysHartState *h) {
    h->mstatus |= MSTATUS_VS | MSTATUS_SD;
}

// VLMAX of vtype, or 0 if this hart can't support it (vill): LMUL 1/8 to 8, SEW 8 to 64, SEW at most LMUL x ELEN,
// bits 62:8 zero
static uint64_t vlmax_of(uint64_t vtype) {
    int32_t lmul_log2 = signed_bits<2,0>(uint32_t(vtype));
    uint32_t sew_log2 = 3 + bits<5,3>(uint32_t(vtype));
    if ((vtype >> 8) || (lmul_log2 == -4) || (sew_log2 > 6) || (int32_t(sew_log2) > 6 + std::min(lmul_log2, 0))) {
        return 0;
    }
    return (uint64_t(VLENB * 8) << (lmul_log2 + 3)) >> (sew_log2 + 3);
}

// vsetvli, vsetivli, vsetvl: vl = min(AVL, VLMAX). rs1 = x0 with rd != x0 asks for VLMAX; rs1 = rd = x0 keeps vl,
// and where the new vtype's VLMAX differs (reserved) takes min(vl, VLMAX), as Ascalon does
static void vsetvl(Rv64SysHartState *h, uint32_t inst) {
    uint32_t rd = bits<11,7>(inst), rs1 = bits<19,15>(inst);
    uint64_t avl = h->x_regs[rs1], vtype;
    bool keep_vl = (rs1 == 0);
    if (!(inst >> 31)) { // vsetvli
        vtype = bits<30,20>(inst);
    } else if ((inst >> 30) == 3) { // vsetivli
        vtype = bits<29,20>(inst);
        avl = rs1;
        keep_vl = false;
    } else if (bits<31,25>(inst) == 0x40) { // vsetvl
        vtype = h->x_regs[bits<24,20>(inst)];
    } else {
        return illegal(h, inst);
    }
    uint64_t vlmax = vlmax_of(vtype);
    h->vtype = vlmax ? vtype : (1ull << 63);
    h->vl = std::min(!keep_vl ? avl : rd ? vlmax : h->vl, vlmax);
    h->vstart = 0;
    mark_dirty(h);
    if (rd) {
        h->x_regs[rd] = h->vl;
    }
}

static inline bool mask_bit(const Rv64SysHartState *h, uint64_t i) {
    return (h->vreg[0][i >> 3] >> (i & 7)) & 1;
}

// The agnostic fill, Ascalon's all ones: the masked-off body elements from vstart (with vma) and the tail elements
// (with vta, or always for a mask) up to the end of the destination's registers, elements of esize bytes from p
static void agnostic_fill(Rv64SysHartState *h, uint8_t *p, uint32_t esize, uint64_t evl, uint64_t end, bool masked,
    bool tail_always) {
    if (masked && ((h->vtype >> 7) & 1)) {
        for (uint64_t i = h->vstart; i < evl; i++) {
            if (!mask_bit(h, i)) {
                memset(p + i * esize, 0xFF, esize);
            }
        }
    }
    if (tail_always || ((h->vtype >> 6) & 1)) {
        memset(p + evl * esize, 0xFF, (end - evl) * esize);
    }
}

// Registers in a group of EMUL 2^l (a fraction is one), and whether two groups share one
static inline uint32_t regs(int32_t l) {
    return (l > 0) ? (1u << l) : 1;
}

static inline bool aligned(uint32_t r, int32_t l) {
    return (l <= 0) || !(r & ((1u << l) - 1));
}

static inline bool overlap(uint32_t a, int32_t al, uint32_t b, int32_t bl) {
    return (a < b + regs(bl)) && (b < a + regs(al));
}

// An indexed access's register rules beyond alignment, as Ascalon's (spike's): a store's data group can't share a
// register with an index group of another EEW; a load's data group (each segment field's) only where the spec lets a
// destination overlap a source (the same register for a narrower data EEW, the data group's top for a wider one), and
// with segments not at all
static bool indexed_overlap(uint32_t vd, int32_t lmul, uint32_t vs2, int32_t iemul, int32_t eb_log2,
    int32_t sew_log2, uint32_t nf, bool store) {
    for (uint32_t f = 0; f < nf; f++) {
        uint32_t sv = vd + f * regs(lmul);
        bool o = overlap(sv, lmul, vs2, iemul);
        if (store) {
            if ((eb_log2 != sew_log2) && o) {
                return true;
            }
        } else if (((eb_log2 > sew_log2) && (sv != vs2) && o) || ((nf > 1) && o)) {
            return true;
        } else if ((eb_log2 < sew_log2) && o) { // allowed only where the data group's top is the index group
            if ((iemul < 0) || !((sv < vs2) && !overlap(sv, lmul, vs2 + regs(iemul), iemul))) {
                return true;
            }
        }
    }
    return false;
}

// Whole-register loads and stores (vl<n>re<eew>.v, vs<n>r.v): any vtype (vill too), no mask, a store only with EEW 8
static void whole(Rv64SysHartState *h, uint32_t inst, bool store, uint32_t eb_log2) {
    uint32_t nf = bits<31,29>(inst), vd = bits<11,7>(inst);
    if (!bits<25,25>(inst) || (nf & (nf + 1)) || (store && eb_log2) || (vd & nf)) {
        return illegal(h, inst);
    }
    uint32_t eb = 1u << eb_log2;
    uint64_t count = uint64_t(nf + 1) * VLENB >> eb_log2, addr = h->x_regs[bits<19,15>(inst)];
    uint8_t *p = h->vreg[vd];
    for (uint64_t i = h->vstart; i < count; i++) {
        uint64_t v = 0; // a page-crossing element that faults on its second page leaves nothing of itself
        if (!(store ? rv64_sys_store(h, addr + i * eb, p + i * eb, eb) : rv64_sys_load(h, addr + i * eb, &v, eb))) {
            h->vstart = i;
            return mark_dirty(h);
        }
        if (!store) {
            memcpy(p + i * eb, &v, eb);
        }
    }
    if (!store || h->vstart) {
        mark_dirty(h);
    }
    h->vstart = 0;
}

// Every other load and store: unit-stride (with vlm.v and vsm.v and fault-only-first), strided and indexed, each with
// segments, element by element from vstart through rv64_sys_load/store. As Ascalon: a segment's fields are written
// together (a load's once all are in, a store's once all pass their checks), so a fault leaves none of its
// segment's; vstart is left at the faulting element, the earlier ones done (with vma, the masked-off ones before it
// filled with ones). A fault-only-first load faulting past element 0 sets vl there instead, and fills the new tail
static void vmem(Rv64SysHartState *h, uint32_t inst, bool store) {
    uint32_t width = bits<14,12>(inst), vd = bits<11,7>(inst), vs2 = bits<24,20>(inst), mop = bits<27,26>(inst);
    uint32_t nf = bits<31,29>(inst) + 1;
    bool masked = !bits<25,25>(inst);
    if (!(h->mstatus & MSTATUS_VS) || bits<28,28>(inst) || ((width != 0) && (width < 5))) { // mew: EEW > 64
        return illegal(h, inst);
    }
    int32_t eb_log2 = width ? int32_t(width) - 4 : 0;
    if ((mop == 0) && (vs2 == 8)) {
        return whole(h, inst, store, uint32_t(eb_log2));
    }
    bool indexed = mop & 1, mask_ls = (mop == 0) && (vs2 == 11), fof = (mop == 0) && (vs2 == 16);
    if ((h->vtype >> 63) || ((mop == 0) && vs2 && !mask_ls && !fof) || (fof && store) ||
        (mask_ls && (eb_log2 || (nf > 1) || masked))) {
        return illegal(h, inst);
    }
    // EMUL = EEW / SEW x LMUL, of the index (indexed: the data's is LMUL) or the data, at most 8 (SEW <= LMUL x ELEN
    // keeps it from going below 1/8); masked, neither the data nor the index is v0 (Ascalon refuses either read with
    // two EEWs); the fields' groups, aligned, end by v31 and hold 8 registers at most
    int32_t sew_log2 = bits<5,3>(uint32_t(h->vtype)), lmul = signed_bits<2,0>(uint32_t(h->vtype));
    int32_t emul = eb_log2 - sew_log2 + lmul;
    int32_t deb_log2 = indexed ? sew_log2 : eb_log2, demul = mask_ls ? 0 : indexed ? lmul : emul;
    uint32_t fregs = regs(demul);
    if ((emul > 3) || !aligned(vd, demul) || (indexed && !aligned(vs2, emul)) || (nf * fregs > 8) ||
        (vd + nf * fregs > 32) || (masked && ((vd == 0) || (indexed && (vs2 == 0)))) ||
        (indexed && indexed_overlap(vd, lmul, vs2, emul, eb_log2, sew_log2, nf, store))) {
        return illegal(h, inst);
    }
    uint32_t n = 1u << deb_log2, eb = 1u << eb_log2;
    uint64_t evl = mask_ls ? ((h->vl + 7) >> 3) : h->vl, base = h->x_regs[bits<19,15>(inst)];
    uint64_t stride = h->x_regs[vs2], vstart = h->vstart;
    auto field = [&](uint32_t f) { return h->vreg[vd] + uint64_t(f) * fregs * VLENB; };
    bool trimmed = false;
    for (uint64_t i = vstart; i < evl; i++) {
        if (masked && !mask_bit(h, i)) {
            continue;
        }
        uint64_t a = base + i * stride, v[8] = {}, idx = 0;
        if (mop == 0) {
            a = base + i * nf * n;
        } else if (indexed) {
            memcpy(&idx, h->vreg[vs2] + i * eb, eb);
            a = base + idx;
        }
        bool ok = true;
        h->faults_quiet = fof && (i > 0);
        for (uint32_t f = 0; ok && (f < nf); f++) {
            ok = store ? ((nf == 1) || rv64_sys_store_check(h, a + f * n, n)) : rv64_sys_load(h, a + f * n, &v[f], n);
        }
        for (uint32_t f = 0; ok && (f < nf); f++) {
            ok = !store || rv64_sys_store(h, a + f * n, field(f) + i * n, n);
            if (ok && !store) {
                memcpy(field(f) + i * n, &v[f], n);
            }
        }
        h->faults_quiet = false;
        if (!ok && h->faulted) { // fault-only-first: vl ends at this element
            h->faulted = false;
            h->vl = evl = i;
            trimmed = true;
            break;
        }
        if (!ok) {
            for (uint32_t f = 0; !store && masked && ((h->vtype >> 7) & 1) && (f < nf); f++) {
                for (uint64_t j = vstart; j < i; j++) {
                    if (!mask_bit(h, j)) {
                        memset(field(f) + j * n, 0xFF, n);
                    }
                }
            }
            h->vstart = i;
            return mark_dirty(h);
        }
    }
    if (!store && ((vstart < evl) || trimmed)) {
        uint64_t end = uint64_t(VLENB << std::max(demul, 0)) >> deb_log2;
        for (uint32_t f = 0; f < nf; f++) {
            agnostic_fill(h, field(f), n, evl, mask_ls ? VLENB : end, masked, mask_ls);
        }
    }
    if (!store || vstart) {
        mark_dirty(h);
    }
    h->vstart = 0;
}

// OP-V's funct3: the operand forms
enum : uint32_t { OPIVV = 0, OPFVV = 1, OPMVV = 2, OPIVI = 3, OPIVX = 4, OPFVF = 5, OPMVX = 6 };

// An arithmetic instruction's fields, with vtype's SEW (log2 of its bytes) and LMUL (log2)
struct VArith {
    uint32_t op; // funct6, plus 64 for OPMVV and OPMVX; Zvbb's VXUNARY0 128 + vs1
    uint32_t vd, vs1, vs2;
    bool masked, vv;
    uint32_t sew;
    int32_t lmul;
    uint64_t scalar; // .vx: x[rs1]; .vi: the immediate
};

template<class T> static inline T velem(const Rv64SysHartState *h, uint32_t r, uint64_t i) {
    return mem_rd<T>(h->vreg[r] + i * sizeof(T));
}

template<class T> static inline void set_velem(Rv64SysHartState *h, uint32_t r, uint64_t i, T v) {
    mem_wr<T>(h->vreg[r] + i * sizeof(T), v);
}

static inline void set_mask_bit(Rv64SysHartState *h, uint32_t r, uint64_t i, bool b) {
    h->vreg[r][i >> 3] = uint8_t((h->vreg[r][i >> 3] & ~(1u << (i & 7))) | (uint32_t(b) << (i & 7)));
}

// The agnostic fill of an arithmetic instruction's destination of EMUL 2^emul (vstart is 0; with vl 0, nothing)
static void arith_fill(Rv64SysHartState *h, uint32_t vd, uint32_t esize, int32_t emul, bool masked) {
    if (h->vl) {
        agnostic_fill(h, h->vreg[vd], esize, h->vl, (VLENB << std::max(emul, 0)) / esize, masked, false);
    }
}

// The tail of a mask destination, always filled with ones as Ascalon's (with vl 0, nothing)
static void mask_tail_fill(Rv64SysHartState *h, uint32_t vd) {
    for (uint64_t i = h->vl; h->vl && (i < VLENB * 8); i++) {
        set_mask_bit(h, vd, i, true);
    }
}

// overlap() for a destination a wider than its source b: allowed in a's highest-numbered part, unless b is a fraction
static inline bool overlap_wide(uint32_t a, int32_t al, uint32_t b, int32_t bl) {
    return overlap(a, al, b, bl) && ((bl < 0) || (a >= b) || overlap(a, al, b + regs(bl), bl));
}

// The operand forms (bit 0 .vv, 1 .vx, 2 .vi) of each integer instruction, by VArith::op
static uint32_t int_forms(uint32_t op) {
    switch (op) {
        case 0x00: case 0x09 ... 0x0B: case 0x10: case 0x11: case 0x17 ... 0x19: case 0x1C: case 0x1D: case 0x25:
        case 0x20: case 0x21: case 0x28 ... 0x2B: case 0x2C ... 0x2F: case 0x14: case 0x35:
            return 7;
        case 0x01: case 0x15: case 0x02: case 0x04 ... 0x07: case 0x12: case 0x13: case 0x1A: case 0x1B: case 0x22: case 0x23: case 0x27:
        case 64 + 0x08 ... 64 + 0x0B:
        case 64 + 0x20 ... 64 + 0x27: case 64 + 0x29: case 64 + 0x2B: case 64 + 0x2D: case 64 + 0x2F:
        case 64 + 0x30 ... 64 + 0x38: case 64 + 0x3A ... 64 + 0x3D: case 64 + 0x3F:
            return 3;
        case 0x03: case 0x1E: case 0x1F:
            return 6;
        case 64 + 0x12: case 128 + 8 ... 128 + 10: case 128 + 12 ... 128 + 14: // vzext, vsext; Zvbb's VXUNARY0
            return 1;
        case 64 + 0x3E: // vwmaccus
            return 2;
        default:
            return 0;
    }
}

// The register rules of an integer instruction, as Ascalon's: groups aligned; masked, no destination of SEW or wider
// is v0, nor any source read as elements (v0 read with two EEWs); a destination meets a source of another EEW only
// where the spec allows (a mask in the source's lowest register, a wider one in its own highest-numbered part, a
// narrower one in the source's lowest part), and two sources of different EEWs, a widening multiply-add's vd among
// them, never meet
static bool int_legal(const VArith &x) {
    int32_t l = x.lmul, w = x.lmul + 1;
    bool m = x.masked, vs1_ok = !x.vv || (aligned(x.vs1, l) && !(m && (x.vs1 == 0)));
    bool wide_ok = (l <= 2) && (x.sew < 3) && aligned(x.vs2, ((x.op >= 64 + 0x34) && (x.op <= 64 + 0x37)) ? w : l);
    switch (x.op) {
        case 0x11: case 0x13: case 0x18 ... 0x1F: // mask results
            return aligned(x.vs2, l) && ((x.vd == x.vs2) || !overlap(x.vd, 0, x.vs2, l)) && !(m && (x.vs2 == 0)) &&
                vs1_ok && (!x.vv || (x.vd == x.vs1) || !overlap(x.vd, 0, x.vs1, l));
        case 0x2C ... 0x2F: // vnsrl, vnsra, vnclipu, vnclip
            return (l <= 2) && (x.sew < 3) && aligned(x.vs2, w) && aligned(x.vd, l) &&
                !(m && ((x.vd == 0) || (x.vs2 == 0))) && ((x.vd == x.vs2) || !overlap(x.vd, l, x.vs2, w)) && vs1_ok &&
                (!x.vv || !overlap(x.vs2, w, x.vs1, l));
        case 64 + 0x12: { // vzext, vsext: vs2's EEW is SEW / 2^k
            int32_t k = 4 - int32_t(x.vs1 >> 1), el = l - k;
            return (x.vs1 >= 2) && (x.vs1 <= 7) && (int32_t(x.sew) >= k) && (el >= -3) && (x.vd != x.vs2) &&
                aligned(x.vd, l) && aligned(x.vs2, el) && !(m && ((x.vd == 0) || (x.vs2 == 0))) &&
                !overlap_wide(x.vd, l, x.vs2, el);
        }
        case 64 + 0x34 ... 64 + 0x37: // vwaddu.w, vwadd.w, vwsubu.w, vwsub.w
            return wide_ok && aligned(x.vd, w) && !(m && ((x.vd == 0) || (x.vs2 == 0))) && vs1_ok &&
                (!x.vv || (!overlap(x.vs2, w, x.vs1, l) && !overlap_wide(x.vd, w, x.vs1, l)));
        case 64 + 0x30 ... 64 + 0x33: case 64 + 0x38 ... 64 + 0x3F: case 0x35: { // widening from SEW, and vwsll
            bool macc = x.op >= 64 + 0x3C;
            return wide_ok && aligned(x.vd, w) && !(m && ((x.vd == 0) || (x.vs2 == 0))) &&
                !(macc ? overlap(x.vd, w, x.vs2, l) : overlap_wide(x.vd, w, x.vs2, l)) && vs1_ok &&
                (!x.vv || !(macc ? overlap(x.vd, w, x.vs1, l) : overlap_wide(x.vd, w, x.vs1, l)));
        }
        default: // single-width: vadc and vsbc only masked, vmv.v (vmerge unmasked) only with vs2 0
            return aligned(x.vd, l) && aligned(x.vs2, l) && !(m && ((x.vd == 0) || (x.vs2 == 0))) && vs1_ok &&
                (m || ((x.op != 0x10) && (x.op != 0x12) && ((x.op != 0x17) || (x.vs2 == 0))));
    }
}

// v shifted right by sh (arithmetically if sign), rounded as vxrm says: to nearest up, to nearest even, down, odd
static unsigned __int128 round_shift(unsigned __int128 v, uint32_t sh, uint32_t vxrm, bool sign) {
    unsigned __int128 q = sign ? (unsigned __int128)(__int128(v) >> sh) : (v >> sh);
    if (sh == 0) {
        return q;
    }
    bool half = (v >> (sh - 1)) & 1, odd = q & 1, below = v & (((unsigned __int128)(1) << (sh - 1)) - 1);
    switch (vxrm) {
        case 0: return q + half;
        case 1: return q + (half && (below || odd));
        case 2: return q;
        default: return q + (!odd && (half || below));
    }
}

// v clipped to a signed T, setting *sat where it doesn't fit
template<class T> static T clip_signed(__int128 v, bool *sat) {
    constexpr __int128 MAX = T(~T(0)) >> 1;
    if ((v > MAX) || (v < -MAX - 1)) {
        *sat = true;
        return T((v < 0) ? (MAX + 1) : MAX);
    }
    return T(v);
}

// a's bytes in reverse order, and its bits reversed within each byte
template<class T> static T rev8(T a) {
    T r = 0;
    for (uint32_t i = 0; i < sizeof(T); i++) {
        r = T((uint64_t(r) << 8) | ((a >> (8 * i)) & 0xFF));
    }
    return r;
}

template<class T> static T brev8(T a) {
    T r = 0;
    for (uint32_t i = 0; i < 8 * sizeof(T); i++) {
        r = T(r | (uint64_t((a >> i) & 1) << ((i & ~7u) + 7 - (i & 7))));
    }
    return r;
}

// A single-width instruction's result from vs2's element a, the other operand b and vd's element d; the fixed-point
// ones round as vxrm says and set *sat where they saturate
template<class T> static T int_op(uint32_t op, T a, T b, T d, uint32_t vxrm, bool *sat) {
    using S = std::make_signed_t<T>;
    using U128 = unsigned __int128;
    constexpr uint32_t BITS = 8 * sizeof(T);
    uint32_t sh = b & (BITS - 1);
    switch (op) {
        case 0x00: return T(a + b); // vadd
        case 0x02: return T(a - b); // vsub
        case 0x03: return T(b - a); // vrsub
        case 0x04: return std::min(a, b); // vminu
        case 0x05: return T(std::min(S(a), S(b))); // vmin
        case 0x06: return std::max(a, b); // vmaxu
        case 0x07: return T(std::max(S(a), S(b))); // vmax
        case 0x09: return T(a & b); // vand
        case 0x0A: return T(a | b); // vor
        case 0x0B: return T(a ^ b); // vxor
        case 0x25: return T(a << sh); // vsll
        case 0x01: return T(a & ~b); // vandn
        case 0x14: return std::rotr(a, int(sh)); // vror
        case 0x15: return std::rotl(a, int(sh)); // vrol
        case 128 + 8: return brev8(a); // vbrev8
        case 128 + 9: return rev8(a); // vrev8
        case 128 + 10: return brev8(rev8(a)); // vbrev
        case 128 + 12: return T(std::countl_zero(a)); // vclz
        case 128 + 13: return T(std::countr_zero(a)); // vctz
        case 128 + 14: return T(std::popcount(a)); // vcpop.v
        case 0x28: return T(a >> sh); // vsrl
        case 0x29: return T(S(a) >> sh); // vsra
        case 0x20: // vsaddu
            *sat |= T(a + b) < a;
            return (T(a + b) < a) ? T(~T(0)) : T(a + b);
        case 0x21: return clip_signed<T>(__int128(S(a)) + S(b), sat); // vsadd
        case 0x22: // vssubu
            *sat |= b > a;
            return (b > a) ? T(0) : T(a - b);
        case 0x23: return clip_signed<T>(__int128(S(a)) - S(b), sat); // vssub
        case 0x27: // vsmul: only min x min overflows
            if ((a == b) && (a == T(T(1) << (BITS - 1)))) {
                *sat = true;
                return T(a - 1);
            }
            return T(round_shift(U128(__int128(S(a)) * S(b)), BITS - 1, vxrm, true));
        case 0x2A: return T(round_shift(a, sh, vxrm, false)); // vssrl
        case 0x2B: return T(round_shift(U128(__int128(S(a))), sh, vxrm, true)); // vssra
        case 64 + 0x08: return T(round_shift(U128(a) + b, 1, vxrm, false)); // vaaddu
        case 64 + 0x09: return T(round_shift(U128(__int128(S(a)) + S(b)), 1, vxrm, true)); // vaadd
        case 64 + 0x0A: return T(round_shift(U128(a) - b, 1, vxrm, false)); // vasubu
        case 64 + 0x0B: return T(round_shift(U128(__int128(S(a)) - S(b)), 1, vxrm, true)); // vasub
        case 64 + 0x20: return b ? T(a / b) : T(~T(0)); // vdivu
        case 64 + 0x21: return !b ? T(~T(0)) : (S(b) == -1) ? T(0 - a) : T(S(a) / S(b)); // vdiv
        case 64 + 0x22: return b ? T(a % b) : a; // vremu
        case 64 + 0x23: return !b ? a : (S(b) == -1) ? T(0) : T(S(a) % S(b)); // vrem
        case 64 + 0x24: return T((unsigned __int128)(a) * b >> BITS); // vmulhu
        case 64 + 0x25: return T(uint64_t(a) * b); // vmul
        case 64 + 0x26: return T(__int128(S(a)) * b >> BITS); // vmulhsu
        case 64 + 0x27: return T(__int128(S(a)) * S(b) >> BITS); // vmulh
        case 64 + 0x29: return T(uint64_t(b) * d + a); // vmadd
        case 64 + 0x2B: return T(a - uint64_t(b) * d); // vnmsub
        case 64 + 0x2D: return T(uint64_t(b) * a + d); // vmacc
        case 64 + 0x2F: return T(d - uint64_t(b) * a); // vnmsac
        default: TTSIM_UNREACHABLE("vector integer op %u", op);
    }
}

// A widening instruction's result from vs2's element zero- and sign-extended (ua, sa), b of SEW and vd's element d
template<class T> static uint64_t widen_op(uint32_t op, uint64_t ua, uint64_t sa, T b, uint64_t d) {
    uint64_t ub = b, sb = uint64_t(int64_t(std::make_signed_t<T>(b)));
    switch (op) {
        case 64 + 0x30: case 64 + 0x34: return ua + ub; // vwaddu
        case 64 + 0x31: case 64 + 0x35: return sa + sb; // vwadd
        case 64 + 0x32: case 64 + 0x36: return ua - ub; // vwsubu
        case 64 + 0x33: case 64 + 0x37: return sa - sb; // vwsub
        case 64 + 0x38: return ua * ub; // vwmulu
        case 64 + 0x3A: return sa * ub; // vwmulsu
        case 64 + 0x3B: return sa * sb; // vwmul
        case 64 + 0x3C: return d + ua * ub; // vwmaccu
        case 64 + 0x3D: return d + sa * sb; // vwmacc
        case 64 + 0x3E: return d + sa * ub; // vwmaccus
        case 64 + 0x3F: return d + ua * sb; // vwmaccsu
        case 0x35: return ua << (ub & (16 * sizeof(T) - 1)); // vwsll
        default: TTSIM_UNREACHABLE("vector widening op %u", op);
    }
}

template<class T> static void int_single(Rv64SysHartState *h, const VArith &x) {
    bool sat = false;
    for (uint64_t i = 0; i < h->vl; i++) {
        if (x.masked && !mask_bit(h, i)) {
            continue;
        }
        T b = x.vv ? velem<T>(h, x.vs1, i) : T(x.scalar);
        set_velem<T>(h, x.vd, i, int_op<T>(x.op, velem<T>(h, x.vs2, i), b, velem<T>(h, x.vd, i), h->vxrm, &sat));
    }
    h->vxsat |= sat;
    arith_fill(h, x.vd, sizeof(T), x.lmul, x.masked);
}

// vadc, vsbc and vmerge: every element, v0's bit an operand
template<class T> static void int_with_v0(Rv64SysHartState *h, const VArith &x) {
    for (uint64_t i = 0; i < h->vl; i++) {
        T a = velem<T>(h, x.vs2, i), b = x.vv ? velem<T>(h, x.vs1, i) : T(x.scalar), c = mask_bit(h, i);
        T r = (x.op == 0x10) ? T(a + b + c) : (x.op == 0x12) ? T(a - b - c) : (x.masked && !c) ? a : b;
        set_velem<T>(h, x.vd, i, r);
    }
    arith_fill(h, x.vd, sizeof(T), x.lmul, false);
}

// Compares, and vmadc and vmsbc (every element, with v0's bit as carry-in when masked)
template<class T> static void int_compare(Rv64SysHartState *h, const VArith &x) {
    using S = std::make_signed_t<T>;
    using U128 = unsigned __int128;
    bool carry_op = (x.op == 0x11) || (x.op == 0x13), vma = (h->vtype >> 7) & 1;
    for (uint64_t i = 0; i < h->vl; i++) {
        bool c = x.masked && mask_bit(h, i);
        if (x.masked && !c && !carry_op) { // filled here: vd may be v0, whose later bits are still to be read
            if (vma) {
                set_mask_bit(h, x.vd, i, true);
            }
            continue;
        }
        T a = velem<T>(h, x.vs2, i), b = x.vv ? velem<T>(h, x.vs1, i) : T(x.scalar);
        bool r;
        switch (x.op) {
            case 0x11: r = (U128(a) + b + c) >> (8 * sizeof(T)); break; // vmadc
            case 0x13: r = U128(a) < U128(b) + c; break; // vmsbc
            case 0x18: r = a == b; break; // vmseq
            case 0x19: r = a != b; break; // vmsne
            case 0x1A: r = a < b; break; // vmsltu
            case 0x1B: r = S(a) < S(b); break; // vmslt
            case 0x1C: r = a <= b; break; // vmsleu
            case 0x1D: r = S(a) <= S(b); break; // vmsle
            case 0x1E: r = a > b; break; // vmsgtu
            default: r = S(a) > S(b); break; // vmsgt
        }
        set_mask_bit(h, x.vd, i, r);
    }
    mask_tail_fill(h, x.vd);
}

// Widening (W twice T): vs2's element of T, or of W for the .w forms
template<class T, class W> static void int_widen(Rv64SysHartState *h, const VArith &x) {
    bool wide_a = (x.op >= 64 + 0x34) && (x.op <= 64 + 0x37);
    for (uint64_t i = 0; i < h->vl; i++) {
        if (x.masked && !mask_bit(h, i)) {
            continue;
        }
        uint64_t ua = wide_a ? velem<W>(h, x.vs2, i) : velem<T>(h, x.vs2, i);
        int64_t sa = wide_a ? int64_t(std::make_signed_t<W>(ua)) : int64_t(std::make_signed_t<T>(ua));
        T b = x.vv ? velem<T>(h, x.vs1, i) : T(x.scalar);
        set_velem<W>(h, x.vd, i, W(widen_op<T>(x.op, ua, uint64_t(sa), b, velem<W>(h, x.vd, i))));
    }
    arith_fill(h, x.vd, sizeof(W), x.lmul + 1, x.masked);
}

// vnsrl, vnsra, vnclipu and vnclip (W twice T)
template<class T, class W> static void int_narrow(Rv64SysHartState *h, const VArith &x) {
    using SW = std::make_signed_t<W>;
    bool sat = false;
    for (uint64_t i = 0; i < h->vl; i++) {
        if (x.masked && !mask_bit(h, i)) {
            continue;
        }
        W a = velem<W>(h, x.vs2, i);
        uint32_t sh = (x.vv ? velem<T>(h, x.vs1, i) : T(x.scalar)) & (16 * sizeof(T) - 1);
        T r;
        if (x.op == 0x2C) {
            r = T(a >> sh);
        } else if (x.op == 0x2D) {
            r = T(SW(a) >> sh);
        } else if (x.op == 0x2E) {
            W u = W(round_shift(a, sh, h->vxrm, false));
            sat |= u > T(~T(0));
            r = (u > T(~T(0))) ? T(~T(0)) : T(u);
        } else {
            r = clip_signed<T>(SW(round_shift((unsigned __int128)(__int128(SW(a))), sh, h->vxrm, true)), &sat);
        }
        set_velem<T>(h, x.vd, i, r);
    }
    h->vxsat |= sat;
    arith_fill(h, x.vd, sizeof(T), x.lmul, x.masked);
}

// vzext and vsext: vs1 2, 4, 6 zero-extend from SEW / 8, / 4, / 2, and 3, 5, 7 sign-extend
static void int_extend(Rv64SysHartState *h, const VArith &x) {
    uint32_t esize = 1u << x.sew, from = esize >> (4 - (x.vs1 >> 1)), sh = 64 - 8 * from;
    for (uint64_t i = 0; i < h->vl; i++) {
        if (x.masked && !mask_bit(h, i)) {
            continue;
        }
        uint64_t v = 0;
        memcpy(&v, h->vreg[x.vs2] + i * from, from);
        if (x.vs1 & 1) {
            v = uint64_t(int64_t(v << sh) >> sh);
        }
        memcpy(h->vreg[x.vd] + i * esize, &v, esize);
    }
    arith_fill(h, x.vd, esize, x.lmul, x.masked);
}

// An integer instruction at SEW T (W twice T; nothing widens or narrows at SEW 64)
template<class T, class W> static void int_exec(Rv64SysHartState *h, const VArith &x) {
    switch (x.op) {
        case 0x10: case 0x12: case 0x17:
            return int_with_v0<T>(h, x);
        case 0x11: case 0x13: case 0x18 ... 0x1F:
            return int_compare<T>(h, x);
        case 0x2C ... 0x2F:
            return int_narrow<T, W>(h, x);
        case 64 + 0x12:
            return int_extend(h, x);
        case 64 + 0x30 ... 64 + 0x3F: case 0x35:
            return int_widen<T, W>(h, x);
        default:
            return int_single<T>(h, x);
    }
}

static inline bool reg_bit(const Rv64SysHartState *h, uint32_t r, uint64_t i) {
    return (h->vreg[r][i >> 3] >> (i & 7)) & 1;
}

static inline uint64_t vget(const Rv64SysHartState *h, uint32_t r, uint64_t i, uint32_t esize) {
    uint64_t v = 0;
    memcpy(&v, h->vreg[r] + i * esize, esize);
    return v;
}

static inline void vput(Rv64SysHartState *h, uint32_t r, uint64_t i, uint32_t esize, uint64_t v) {
    memcpy(h->vreg[r] + i * esize, &v, esize);
}

// Whether an instruction is one of perm()'s
static bool is_perm(const VArith &x, uint32_t f3) {
    switch (x.op) {
        case 0x0C: case 0x0E: case 0x0F: // vrgather, vrgatherei16, vslideup, vslidedown
            return true;
        case 0x27: // vmv<nr>r.v
            return f3 == OPIVI;
        case 0x30: case 0x31: // vwredsumu, vwredsum
            return x.vv;
        case 64 + 0x00 ... 64 + 0x07: case 64 + 0x0E: case 64 + 0x0F: case 64 + 0x10: case 64 + 0x14: case 64 + 0x17:
        case 64 + 0x18 ... 64 + 0x1F:
            return true;
        default:
            return false;
    }
}

// An integer reduction of vs2's active elements into vd[0], from vs1[0] (both of dsize bytes); nothing with vl 0
static void reduce(Rv64SysHartState *h, const VArith &x, uint32_t dsize) {
    uint32_t esize = 1u << x.sew, sh = 64 - 8 * esize;
    uint64_t acc = vget(h, x.vs1, 0, dsize);
    for (uint64_t i = 0; i < h->vl; i++) {
        if (x.masked && !mask_bit(h, i)) {
            continue;
        }
        uint64_t v = vget(h, x.vs2, i, esize), sv = uint64_t(int64_t(v << sh) >> sh);
        uint64_t sa = uint64_t(int64_t(acc << (64 - 8 * dsize)) >> (64 - 8 * dsize));
        switch (x.op) {
            case 0x30: acc += v; break; // vwredsumu
            case 0x31: acc += sv; break; // vwredsum
            case 64 + 0x00: acc += v; break; // vredsum
            case 64 + 0x01: acc &= v; break; // vredand
            case 64 + 0x02: acc |= v; break; // vredor
            case 64 + 0x03: acc ^= v; break; // vredxor
            case 64 + 0x04: acc = std::min(acc, v); break; // vredminu
            case 64 + 0x05: acc = (int64_t(sv) < int64_t(sa)) ? v : acc; break; // vredmin
            case 64 + 0x06: acc = std::max(acc, v); break; // vredmaxu
            default: acc = (int64_t(sv) > int64_t(sa)) ? v : acc; break; // vredmax
        }
    }
    if (h->vl) {
        vput(h, x.vd, 0, dsize, acc);
        if ((h->vtype >> 6) & 1) {
            memset(h->vreg[x.vd] + dsize, 0xFF, VLENB - dsize);
        }
    }
}

// The permutations, the integer reductions, the moves to and from x, and the mask instructions; legality as
// Ascalon's. Of these, the slides up and the gathers can't write their source (vd != vs2), and the mask results of
// vmsbf, vmsif, vmsof and the mask logical instructions are computed through the whole register, as Ascalon
static void perm(Rv64SysHartState *h, uint32_t inst, const VArith &x, uint32_t f3) {
    uint32_t esize = 1u << x.sew, rd = x.vd;
    int32_t l = x.lmul;
    uint64_t vl = h->vl, vlmax = vlmax_of(h->vtype), ones = ~0ull >> (64 - 8 * esize);
    bool m = x.masked, vma = (h->vtype >> 7) & 1;
    bool groups_ok = aligned(x.vd, l) && aligned(x.vs2, l) && !(m && ((x.vd == 0) || (x.vs2 == 0)));
    switch (x.op) {
        case 0x0C: // vrgather
            if (!groups_ok || (x.vd == x.vs2) ||
                (x.vv && (!aligned(x.vs1, l) || (x.vd == x.vs1) || (m && (x.vs1 == 0))))) {
                return illegal(h, inst);
            }
            for (uint64_t i = 0; i < vl; i++) {
                if (m && !mask_bit(h, i)) {
                    continue;
                }
                uint64_t k = x.vv ? vget(h, x.vs1, i, esize) : x.scalar;
                vput(h, x.vd, i, esize, (k < vlmax) ? vget(h, x.vs2, k, esize) : 0);
            }
            arith_fill(h, x.vd, esize, l, m);
            break;
        case 0x0E: case 0x0F: case 64 + 0x0E: case 64 + 0x0F: { // vrgatherei16, the slides
            int32_t il = 1 - int32_t(x.sew) + l;
            bool up = (x.op & 63) == 0x0E;
            if ((x.op == 0x0E) && x.vv) {
                if (!groups_ok || (il < -3) || (il > 3) || !aligned(x.vs1, il) || overlap(x.vd, l, x.vs1, il) ||
                    (x.vd == x.vs2) || (m && (x.vs1 == 0)) || ((x.sew != 1) && overlap(x.vs2, l, x.vs1, il))) {
                    return illegal(h, inst);
                }
            } else if (x.vv) {
                return illegal(h, inst);
            } else if (!groups_ok || (up && (x.vd == x.vs2))) {
                return illegal(h, inst);
            }
            uint64_t off = (x.op >= 64) ? 1 : x.scalar;
            for (uint64_t i = 0; i < vl; i++) {
                if ((x.op == 0x0E) && up && !x.vv && (i < off)) { // vslideup: elements below the offset untouched
                    continue;
                }
                if (m && !mask_bit(h, i)) {
                    if (vma) {
                        vput(h, x.vd, i, esize, ones);
                    }
                    continue;
                }
                uint64_t v;
                if (x.vv) {
                    uint64_t k = vget(h, x.vs1, i, 2);
                    v = (k < vlmax) ? vget(h, x.vs2, k, esize) : 0;
                } else if (up) {
                    v = (i < off) ? x.scalar : vget(h, x.vs2, i - off, esize);
                } else if (x.op >= 64) {
                    v = (i == vl - 1) ? x.scalar : vget(h, x.vs2, i + 1, esize);
                } else {
                    v = (off < vlmax - i) ? vget(h, x.vs2, i + off, esize) : 0;
                }
                vput(h, x.vd, i, esize, v);
            }
            arith_fill(h, x.vd, esize, l, false);
            break;
        }
        case 0x27: { // vmv<nr>r.v: nr - 1 in vs1
            uint32_t n = x.vs1 + 1;
            if (m || (n & x.vs1) || (n > 8) || ((x.vd | x.vs2) & x.vs1)) {
                return illegal(h, inst);
            }
            memmove(h->vreg[x.vd], h->vreg[x.vs2], n * VLENB);
            break;
        }
        case 0x30: case 0x31: case 64 + 0x00 ... 64 + 0x07: { // reductions, single-width at vl 0 not making VS dirty
            bool wide = x.op < 64;
            if (!aligned(x.vs2, l) || (m && ((x.vs2 == 0) || (x.vs1 == 0))) || !x.vv ||
                (wide && ((x.sew > 2) || overlap(x.vs2, l, x.vs1, 0)))) {
                return illegal(h, inst);
            }
            reduce(h, x, wide ? (2 * esize) : esize);
            if (!wide && !vl) {
                return;
            }
            break;
        }
        case 64 + 0x10: { // vmv.x.s, vcpop.m, vfirst.m; vmv.s.x
            if (!x.vv) {
                if (m || x.vs2) {
                    return illegal(h, inst);
                }
                if (vl) {
                    vput(h, x.vd, 0, esize, x.scalar);
                    if ((h->vtype >> 6) & 1) {
                        memset(h->vreg[x.vd] + esize, 0xFF, VLENB - esize);
                    }
                }
                break;
            }
            uint64_t r;
            if (x.vs1 == 0) {
                if (m) {
                    return illegal(h, inst);
                }
                uint32_t sh = 64 - 8 * esize;
                r = uint64_t(int64_t(vget(h, x.vs2, 0, esize) << sh) >> sh);
            } else if ((x.vs1 == 16) || (x.vs1 == 17)) {
                r = (x.vs1 == 16) ? 0 : ~0ull;
                for (uint64_t i = 0; i < vl; i++) {
                    if ((m && !mask_bit(h, i)) || !reg_bit(h, x.vs2, i)) {
                        continue;
                    }
                    if (x.vs1 == 17) {
                        r = i;
                        break;
                    }
                    r++;
                }
            } else {
                return illegal(h, inst);
            }
            if (rd) {
                h->x_regs[rd] = r;
            }
            return;
        }
        case 64 + 0x14: // vmsbf, vmsof, vmsif; viota, vid
            if (!x.vv) {
                return illegal(h, inst);
            }
            if ((x.vs1 >= 1) && (x.vs1 <= 3)) {
                if ((m && (x.vd == 0)) || (x.vd == x.vs2)) {
                    return illegal(h, inst);
                }
                bool seen = false;
                for (uint64_t i = 0; vl && (i < VLENB * 8); i++) {
                    if (m && !mask_bit(h, i)) {
                        if (vma) {
                            set_mask_bit(h, x.vd, i, true);
                        }
                        continue;
                    }
                    bool b = reg_bit(h, x.vs2, i);
                    set_mask_bit(h, x.vd, i, !seen && ((x.vs1 == 3) || (b == (x.vs1 == 2))));
                    seen |= b;
                }
            } else if ((x.vs1 == 16) || ((x.vs1 == 17) && !x.vs2)) {
                if (!aligned(x.vd, l) || (m && (x.vd == 0)) || ((x.vs1 == 16) && overlap(x.vd, l, x.vs2, 0))) {
                    return illegal(h, inst);
                }
                uint64_t n = 0;
                for (uint64_t i = 0; i < vl; i++) {
                    if (m && !mask_bit(h, i)) {
                        continue;
                    }
                    vput(h, x.vd, i, esize, (x.vs1 == 16) ? n : i);
                    n += reg_bit(h, x.vs2, i);
                }
                arith_fill(h, x.vd, esize, l, m);
            } else {
                return illegal(h, inst);
            }
            break;
        case 64 + 0x17: { // vcompress
            if (m || !x.vv || !aligned(x.vd, l) || !aligned(x.vs2, l) || (x.vd == x.vs2) ||
                overlap(x.vd, l, x.vs1, 0)) {
                return illegal(h, inst);
            }
            if (overlap(x.vs2, l, x.vs1, 0)) {
                TTSIM_ERROR(UnsupportedFunctionality, "vcompress.vm with its mask in vs2's register group");
            }
            uint64_t pos = 0;
            for (uint64_t i = 0; i < vl; i++) {
                if (reg_bit(h, x.vs1, i)) {
                    vput(h, x.vd, pos++, esize, vget(h, x.vs2, i, esize));
                }
            }
            if (vl && ((h->vtype >> 6) & 1)) {
                agnostic_fill(h, h->vreg[x.vd], esize, pos, (VLENB << std::max(l, 0)) / esize, false, true);
            }
            break;
        }
        default: // the mask logical instructions
            if (m || !x.vv) {
                return illegal(h, inst);
            }
            for (uint64_t i = 0; vl && (i < VLENB * 8); i++) {
                bool a = reg_bit(h, x.vs2, i), b = reg_bit(h, x.vs1, i), r;
                switch (x.op) {
                    case 64 + 0x18: r = a && !b; break; // vmandn
                    case 64 + 0x19: r = a && b; break; // vmand
                    case 64 + 0x1A: r = a || b; break; // vmor
                    case 64 + 0x1B: r = a != b; break; // vmxor
                    case 64 + 0x1C: r = a || !b; break; // vmorn
                    case 64 + 0x1D: r = !(a && b); break; // vmnand
                    case 64 + 0x1E: r = !(a || b); break; // vmnor
                    default: r = a == b; break; // vmxnor
                }
                set_mask_bit(h, x.vd, i, r);
            }
            break;
    }
    mark_dirty(h);
}

// The integer instruction whose register rules (int_legal()) an FP instruction shares, or -1 where its form or SEW
// is illegal: SEW 32 and 64, but for the conversions that take binary32 (to or from binary16, or an integer of 16
// bits) at SEW 16. A VFUNARY's vs1 is its function
static int32_t fp_shape(const VArith &x) {
    bool sew_ok = x.sew >= 2, e16 = x.sew == 1, e32 = x.sew == 2;
    uint32_t sub = x.vs1 & 7;
    switch (x.op) {
        case 0x00: case 0x02: case 0x04: case 0x06: case 0x08 ... 0x0A: case 0x20: case 0x24: case 0x28 ... 0x2F:
            return sew_ok ? 0x00 : -1;
        case 0x21: case 0x27: // vfrdiv, vfrsub
            return (sew_ok && !x.vv) ? 0x00 : -1;
        case 0x17: // vfmerge, vfmv.v.f
            return (sew_ok && !x.vv) ? 0x17 : -1;
        case 0x18: case 0x19: case 0x1B: case 0x1C: case 0x1D: case 0x1F: // vmfeq, vmfle, vmflt, vmfne; vmfgt, vmfge
            return (sew_ok && (!x.vv || (x.op < 0x1D))) ? 0x18 : -1;
        case 0x13: // VFUNARY1: vfsqrt, vfrsqrt7, vfrec7, vfclass
            return (sew_ok && x.vv && ((x.vs1 == 0) || (x.vs1 == 4) || (x.vs1 == 5) || (x.vs1 == 16))) ? 0x00 : -1;
        case 0x12: { // VFUNARY0: the conversions, single-width, widening (vs1 8-15) and narrowing (16-23); at SEW 16
                     // those whose wide side is binary32, but for round to odd
            bool widening = x.vs1 < 16, wide_float = widening ? ((sub >= 2) && (sub <= 4)) : ((sub < 2) || (sub > 3));
            if (!x.vv || (x.vs1 >= 24) || (widening && (sub == 5)) || ((x.vs1 < 8) && (sub == 4))) {
                return -1;
            } else if (x.vs1 < 8) {
                return sew_ok ? 0x00 : -1;
            }
            return (e32 || (e16 && wide_float && (sub != 5))) ? (widening ? 64 + 0x30 : 0x2C) : -1;
        }
        case 0x30: case 0x32: case 0x38: // vfwadd, vfwsub, vfwmul
            return e32 ? 64 + 0x30 : -1;
        case 0x34: case 0x36: // vfwadd.w, vfwsub.w
            return e32 ? 64 + 0x34 : -1;
        case 0x3C ... 0x3F: // vfwmacc, vfwnmacc, vfwmsac, vfwnmsac
            return e32 ? 64 + 0x3C : -1;
        default:
            return -1;
    }
}

// The binary format of an element of esize bytes, and the integer format of esize bytes
static inline uint32_t ffmt(uint32_t esize) {
    return RV64_FP_H + std::countr_zero(esize) - 1;
}

static inline uint32_t ifmt(uint32_t esize, bool sgn) {
    return 2 * (std::countr_zero(esize) - 1) + !sgn;
}

// vd's active elements (dsize bytes, EMUL 2^demul) = f(vs2's (asize bytes), the other operand (SEW), vd's)
template<class Fn> static void fp_elems(Rv64SysHartState *h, const VArith &x, uint32_t asize, uint32_t dsize,
    int32_t demul, Fn f) {
    uint32_t esize = 1u << x.sew;
    for (uint64_t i = 0; i < h->vl; i++) {
        if (x.masked && !mask_bit(h, i)) {
            continue;
        }
        uint64_t b = x.vv ? vget(h, x.vs1, i, esize) : x.scalar;
        vput(h, x.vd, i, dsize, f(vget(h, x.vs2, i, asize), b, vget(h, x.vd, i, dsize)));
    }
    arith_fill(h, x.vd, dsize, demul, x.masked);
}

// The FP reductions of vs2's active elements into vd[0] (dsize bytes, as vs1[0]; the widening ones from binary32 to
// binary64, each element widened exactly), from vs1[0]; nothing with vl 0. The ordered sum, min and max go in element
// order; the unordered sum, as Ascalon, by its tree over every element position of the group (max(VLMAX, VLEN / SEW)
// of them, the inactive and tail ones the additive identity, -0, or +0 rounding down): a widening one first adds
// adjacent pairs once; then the group's upper half of registers is added element by element into its lower half
// until one register is left, then adjacent elements in pairs until two are left, the first of which is added to
// vs1[0], then the second to that. With no active element the unordered sum gives vs1[0], a NaN made canonical
// (invalid if signaling). The flags raised
static uint32_t fp_reduce(Rv64SysHartState *h, const VArith &x, uint32_t rm, bool wide) {
    uint32_t esize = 1u << x.sew, dsize = wide ? 2 * esize : esize, op = x.op & 0x0F, fl = 0;
    bool dbl = dsize == 8, any = false;
    uint64_t vl = h->vl, acc = vget(h, x.vs1, 0, dsize), t[64];
    auto widen = [&](uint64_t v) { return wide ? rv64_fpu_convert(RV64_FP_S, RV64_FP_D, v, rm, &fl) : v; };
    auto add = [&](uint64_t a, uint64_t b) { return rv64_fpu_elem(RV64_FP_ADD, dbl, a, b, 0, rm, &fl); };
    if (!vl) {
        return 0;
    } else if (op != 0x01) { // vfredosum, vfredmin, vfredmax and the widening ordered sum
        uint32_t fop = (op == 0x03) ? RV64_FP_ADD : (op == 0x05) ? RV64_FP_MIN : RV64_FP_MAX;
        for (uint64_t i = 0; i < vl; i++) {
            if (!x.masked || mask_bit(h, i)) {
                acc = rv64_fpu_elem(fop, dbl, acc, widen(vget(h, x.vs2, i, esize)), 0, rm, &fl);
            }
        }
    } else {
        uint64_t n = std::max<uint64_t>(vlmax_of(h->vtype), VLENB / esize), per = VLENB / dsize;
        for (uint64_t i = 0; i < n; i++) {
            bool active = (i < vl) && (!x.masked || mask_bit(h, i));
            t[i] = active ? widen(vget(h, x.vs2, i, esize)) : (rm == 2) ? 0 : (1ull << (8 * dsize - 1)); // 2: RDN
            any |= active;
        }
        if (!any) {
            acc = rv64_fpu_elem(RV64_FP_MAX, dbl, acc, acc, 0, rm, &fl); // a, or for a NaN the canonical NaN
        } else {
            for (uint64_t k = 0; wide && (k < n / 2); k++) {
                t[k] = add(t[2 * k], t[2 * k + 1]);
            }
            n >>= wide;
            for (uint64_t regs = n / per; regs > 1;) {
                regs /= 2;
                for (uint64_t j = 0; j < regs * per; j++) {
                    t[j] = add(t[j], t[j + regs * per]);
                }
            }
            for (uint64_t m = per; m > 2;) {
                m /= 2;
                for (uint64_t k = 0; k < m; k++) {
                    t[k] = add(t[2 * k], t[2 * k + 1]);
                }
            }
            acc = add(t[1], add(t[0], acc));
        }
    }
    vput(h, x.vd, 0, dsize, acc);
    if ((h->vtype >> 6) & 1) {
        memset(h->vreg[x.vd] + dsize, 0xFF, VLENB - dsize);
    }
    return fl;
}

// The FP reductions, vfslide1up and vfslide1down (as the integer slides), vfmv.f.s and vfmv.s.f, at SEW 32 and 64;
// x.scalar is f[rs1]. Legality as the integer ones'. vfmv.f.s, with no vector destination, makes FS Dirty and leaves
// VS; a single-width reduction at vl 0 leaves VS, as Ascalon
static void fp_perm(Rv64SysHartState *h, uint32_t inst, VArith x, uint32_t rm) {
    uint32_t f6 = x.op, esize = 1u << x.sew;
    bool m = x.masked, wide = f6 > 0x30;
    if (x.sew < 2) {
        return illegal(h, inst);
    } else if ((f6 == 0x0E) || (f6 == 0x0F)) {
        if (x.vv) {
            return illegal(h, inst);
        }
        x.op = 64 + f6;
        return perm(h, inst, x, OPMVX);
    } else if (f6 == 0x10) {
        if (m || (x.vv ? (x.vs1 != 0) : (x.vs2 != 0))) {
            return illegal(h, inst);
        } else if (x.vv) {
            uint64_t v = vget(h, x.vs2, 0, esize);
            h->f_regs[x.vd] = (esize == 4) ? (0xFFFFFFFF00000000ull | v) : v;
            return rv64_fpu_mark_dirty(h);
        } else if (h->vl) {
            vput(h, x.vd, 0, esize, x.scalar);
            if ((h->vtype >> 6) & 1) {
                memset(h->vreg[x.vd] + esize, 0xFF, VLENB - esize);
            }
        }
        return mark_dirty(h);
    }
    if (!x.vv || !aligned(x.vs2, x.lmul) || (m && ((x.vs2 == 0) || (x.vs1 == 0))) ||
        (wide && ((x.sew != 2) || overlap(x.vs2, x.lmul, x.vs1, 0)))) {
        return illegal(h, inst);
    }
    bool writer = false;
    for (uint64_t i = 0; i < h->vl; i++) {
        writer |= !m || mask_bit(h, i);
    }
    h->fcsr |= fp_reduce(h, x, rm, wide);
    if (writer) {
        rv64_fpu_mark_dirty(h);
    }
    if (wide || h->vl) {
        mark_dirty(h);
    }
}

// OPFVV and OPFVF: FP arithmetic, compares and conversions (fp_shape()) and fp_perm()'s, rounded by frm, which as
// Ascalon must be valid for every one; the flags the active elements raise accumulate into fflags. As Ascalon, FS goes Dirty where an
// element is active, but for vfmerge and vfmv.v.f, which raise nothing
static void fp_arith(Rv64SysHartState *h, uint32_t inst, VArith x) {
    uint32_t rm = (h->fcsr >> 5) & 7, esize = 1u << x.sew, f6 = x.op, w = 2 * esize;
    int32_t shape = fp_shape(x);
    VArith y = x;
    y.op = uint32_t(shape);
    y.vv = x.vv && (f6 != 0x12) && (f6 != 0x13);
    if (!(h->mstatus & MSTATUS_FS) || (rm > 4)) {
        return illegal(h, inst);
    }
    uint64_t f = h->f_regs[x.vs1];
    x.scalar = (esize == 4) ? (((f >> 32) == 0xFFFFFFFFu) ? uint32_t(f) : 0x7FC00000u) : f;
    switch (f6) {
        case 0x01: case 0x03: case 0x05: case 0x07: case 0x0E: case 0x0F: case 0x10: case 0x31: case 0x33:
            return fp_perm(h, inst, x, rm);
    }
    if ((shape < 0) || !int_legal(y)) {
        return illegal(h, inst);
    }
    bool dbl = esize == 8, writer = false;
    for (uint64_t i = 0; (f6 != 0x17) && (i < h->vl); i++) {
        writer |= !x.masked || mask_bit(h, i);
    }
    uint32_t fl = 0, sign = 8 * esize - 1;
    auto elem = [&](uint32_t op, bool d) {
        return [&fl, op, d, rm](uint64_t a, uint64_t b, uint64_t) { return rv64_fpu_elem(op, d, a, b, 0, rm, &fl); };
    };
    switch (f6) {
        case 0x00: fp_elems(h, x, esize, esize, x.lmul, elem(RV64_FP_ADD, dbl)); break; // vfadd
        case 0x02: fp_elems(h, x, esize, esize, x.lmul, elem(RV64_FP_SUB, dbl)); break; // vfsub
        case 0x04: fp_elems(h, x, esize, esize, x.lmul, elem(RV64_FP_MIN, dbl)); break; // vfmin
        case 0x06: fp_elems(h, x, esize, esize, x.lmul, elem(RV64_FP_MAX, dbl)); break; // vfmax
        case 0x20: fp_elems(h, x, esize, esize, x.lmul, elem(RV64_FP_DIV, dbl)); break; // vfdiv
        case 0x24: fp_elems(h, x, esize, esize, x.lmul, elem(RV64_FP_MUL, dbl)); break; // vfmul
        case 0x21: case 0x27: // vfrdiv, vfrsub: b op a
            fp_elems(h, x, esize, esize, x.lmul, [&](uint64_t a, uint64_t b, uint64_t) {
                return rv64_fpu_elem((f6 == 0x21) ? RV64_FP_DIV : RV64_FP_SUB, dbl, b, a, 0, rm, &fl);
            });
            break;
        case 0x08 ... 0x0A: // vfsgnj, vfsgnjn, vfsgnjx
            fp_elems(h, x, esize, esize, x.lmul, [&](uint64_t a, uint64_t b, uint64_t) {
                uint64_t s = (f6 == 0x08) ? b : (f6 == 0x09) ? ~b : (a ^ b);
                return (a & ~(1ull << sign)) | (s & (1ull << sign));
            });
            break;
        case 0x28 ... 0x2F: case 0x3C ... 0x3F: { // the multiply-adds: vs1 x (vd or vs2) +- (vs2 or vd), the widening
            bool wide = f6 >= 0x3C, vd_prod = f6 < 0x2C;    // ones of binary32 widened exactly to binary64
            uint32_t top = wide ? 63 : sign;
            uint64_t np = uint64_t(f6 & 1) << top, na = uint64_t((f6 ^ (f6 >> 1)) & 1) << top; // negate product, addend
            fp_elems(h, x, esize, wide ? w : esize, x.lmul + wide, [&](uint64_t a, uint64_t b, uint64_t d) {
                if (wide) {
                    a = rv64_fpu_convert(RV64_FP_S, RV64_FP_D, a, rm, &fl);
                    b = rv64_fpu_convert(RV64_FP_S, RV64_FP_D, b, rm, &fl);
                }
                uint64_t p = vd_prod ? d : a, c = (vd_prod ? a : d) ^ na;
                return rv64_fpu_elem(RV64_FP_FMA, dbl || wide, b ^ np, p, c, rm, &fl);
            });
            break;
        }
        case 0x30: case 0x32: case 0x34: case 0x36: case 0x38: { // vfwadd, vfwsub (.vv/.vf and .wv/.wf), vfwmul
            bool wide_a = (f6 == 0x34) || (f6 == 0x36);
            uint32_t op = (f6 == 0x38) ? RV64_FP_MUL : (f6 & 2) ? RV64_FP_SUB : RV64_FP_ADD;
            fp_elems(h, x, wide_a ? w : esize, w, x.lmul + 1, [&](uint64_t a, uint64_t b, uint64_t) {
                a = wide_a ? a : rv64_fpu_convert(RV64_FP_S, RV64_FP_D, a, rm, &fl);
                return rv64_fpu_elem(op, true, a, rv64_fpu_convert(RV64_FP_S, RV64_FP_D, b, rm, &fl), 0, rm, &fl);
            });
            break;
        }
        case 0x13: // VFUNARY1
            fp_elems(h, x, esize, esize, x.lmul, elem((x.vs1 == 0) ? RV64_FP_SQRT : (x.vs1 == 4) ? RV64_FP_RSQRT7
                : (x.vs1 == 5) ? RV64_FP_REC7 : RV64_FP_CLASS, dbl));
            break;
        case 0x12: { // VFUNARY0: from vs2's elements of asize bytes to vd's of dsize; integers signed for odd sub
            uint32_t sub = x.vs1 & 7, k = x.vs1 >> 3, asize = (k == 2) ? w : esize, dsize = (k == 1) ? w : esize;
            uint32_t from = ((sub == 2) || (sub == 3)) ? ifmt(asize, sub & 1) : ffmt(asize);
            uint32_t to = ((sub >= 2) && (sub <= 5)) ? ffmt(dsize) : ifmt(dsize, sub & 1);
            uint32_t crm = (sub >= 6) ? 1 : (sub == 5) ? RV64_FP_ROD : rm; // the rtz forms toward zero (rm 1)
            fp_elems(h, x, asize, dsize, x.lmul + (k == 1), [&](uint64_t a, uint64_t, uint64_t) {
                return rv64_fpu_convert(from, to, a, crm, &fl);
            });
            break;
        }
        case 0x17: // vfmerge, vfmv.v.f: every body element
            for (uint64_t i = 0; i < h->vl; i++) {
                vput(h, x.vd, i, esize, (x.masked && !mask_bit(h, i)) ? vget(h, x.vs2, i, esize) : x.scalar);
            }
            arith_fill(h, x.vd, esize, x.lmul, false);
            break;
        default: { // the compares: vd may be v0, so masked-off elements are filled as they come
            uint32_t op = ((f6 == 0x18) || (f6 == 0x1C)) ? RV64_FP_EQ : ((f6 == 0x19) || (f6 == 0x1F)) ? RV64_FP_LE
                        : RV64_FP_LT;
            for (uint64_t i = 0; i < h->vl; i++) {
                if (x.masked && !mask_bit(h, i)) {
                    if ((h->vtype >> 7) & 1) {
                        set_mask_bit(h, x.vd, i, true);
                    }
                    continue;
                }
                uint64_t a = vget(h, x.vs2, i, esize), b = x.vv ? vget(h, x.vs1, i, esize) : x.scalar;
                bool swap = f6 >= 0x1D; // vmfgt, vmfge: vs2 > (>=) b as b < (<=) vs2
                bool r = rv64_fpu_elem(op, dbl, swap ? b : a, swap ? a : b, 0, rm, &fl);
                set_mask_bit(h, x.vd, i, r != (f6 == 0x1C));
            }
            mask_tail_fill(h, x.vd);
            break;
        }
    }
    h->fcsr |= fl;
    if (writer) {
        rv64_fpu_mark_dirty(h);
    }
    mark_dirty(h);
}

// OPIVV, OPIVX, OPIVI, OPMVV, OPMVX, OPFVV and OPFVF. As Ascalon, a vstart other than 0 is an illegal instruction
static void arith(Rv64SysHartState *h, uint32_t inst) {
    uint32_t f3 = bits<14,12>(inst);
    VArith x;
    x.op = bits<31,26>(inst) + (((f3 == OPMVV) || (f3 == OPMVX)) ? 64 : 0);
    x.vd = bits<11,7>(inst);
    x.vs1 = bits<19,15>(inst);
    x.vs2 = bits<24,20>(inst);
    x.masked = !bits<25,25>(inst);
    x.vv = (f3 == OPIVV) || (f3 == OPMVV) || (f3 == OPFVV);
    x.sew = bits<5,3>(uint32_t(h->vtype));
    x.lmul = signed_bits<2,0>(uint32_t(h->vtype));
    if (f3 != OPIVI) {
        x.scalar = h->x_regs[x.vs1];
    } else if ((x.op == 0x0C) || (x.op == 0x0E) || (x.op == 0x0F) || (x.op == 0x14) || (x.op == 0x15) ||
               (x.op == 0x25) || (x.op >= 0x28)) { // unsigned
        x.scalar = x.vs1;
    } else {
        x.scalar = uint64_t(int64_t(signed_bits<19,15>(inst)));
    }
    uint32_t form = x.vv ? 1 : (f3 == OPIVI) ? 4 : 2;
    if ((f3 == OPIVI) && (x.op == 0x15)) { // vror.vi: funct6's low bit is the immediate's bit 5
        x.op = 0x14;
        x.scalar += 32;
    } else if ((x.op == 64 + 0x12) && (x.vs1 >= 8)) { // Zvbb's VXUNARY0 (vbrev8, vrev8, vbrev, vclz, vctz, vcpop.v)
        x.op = 128 + x.vs1;
        x.vv = false;
    }
    if ((h->vtype >> 63) || h->vstart) {
        return illegal(h, inst);
    }
    if ((f3 == OPFVV) || (f3 == OPFVF)) {
        return fp_arith(h, inst, x);
    }
    if (is_perm(x, f3)) {
        return perm(h, inst, x, f3);
    }
    if (!(int_forms(x.op) & form) || !int_legal(x)) {
        return illegal(h, inst);
    }
    switch (x.sew) {
        case 0: int_exec<uint8_t, uint16_t>(h, x); break;
        case 1: int_exec<uint16_t, uint32_t>(h, x); break;
        case 2: int_exec<uint32_t, uint64_t>(h, x); break;
        default: int_exec<uint64_t, uint64_t>(h, x); break;
    }
    mark_dirty(h);
}

void rv64_vec_op(Rv64SysHartState *h, uint32_t inst) {
    uint32_t f3 = bits<14,12>(inst);
    if (!(h->mstatus & MSTATUS_VS)) {
        return illegal(h, inst);
    }
    if (f3 == 7) {
        return vsetvl(h, inst);
    }
    arith(h, inst);
}

void rv64_vec_load(Rv64SysHartState *h, uint32_t inst) {
    vmem(h, inst, false);
}

void rv64_vec_store(Rv64SysHartState *h, uint32_t inst) {
    vmem(h, inst, true);
}
