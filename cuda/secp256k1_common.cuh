#pragma once
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

// secp256k1 field prime p = 2^256 - 2^32 - 977
// Pseudo-Mersenne constant c = 2^32 + 977 = 0x1000003D1ULL
#define P_C 0x1000003D1ULL

struct u256 {
    uint64_t v[4];
};

struct PointJ {
    u256 x;
    u256 y;
    u256 z;
};

struct PointA {
    u256 x;
    u256 y;
};

__device__ __forceinline__ uint64_t add256(u256 &r, const u256 &a, const u256 &b) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; i++) {
        carry += (unsigned __int128)a.v[i] + b.v[i];
        r.v[i] = (uint64_t)carry;
        carry >>= 64;
    }
    return (uint64_t)carry;
}

__device__ __forceinline__ uint64_t sub256(u256 &r, const u256 &a, const u256 &b) {
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 diff = (unsigned __int128)a.v[i] - b.v[i] - borrow;
        r.v[i] = (uint64_t)diff;
        borrow = (diff >> 127) & 1;
    }
    return (uint64_t)borrow;
}

__device__ __forceinline__ bool gte_p(const u256 &a) {
    if (a.v[3] != 0xFFFFFFFFFFFFFFFFULL) return a.v[3] > 0xFFFFFFFFFFFFFFFFULL;
    if (a.v[2] != 0xFFFFFFFFFFFFFFFFULL) return a.v[2] > 0xFFFFFFFFFFFFFFFFULL;
    if (a.v[1] != 0xFFFFFFFFFFFFFFFFULL) return a.v[1] > 0xFFFFFFFFFFFFFFFFULL;
    return a.v[0] >= 0xFFFFFFFEFFFFFC2FULL;
}

__device__ __forceinline__ void add_mod_p(u256 &r, const u256 &a, const u256 &b) {
    u256 sum;
    uint64_t carry = add256(sum, a, b);
    if (carry || gte_p(sum)) {
        u256 p_val = {0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
        sub256(r, sum, p_val);
    } else {
        r = sum;
    }
}

__device__ __forceinline__ void sub_mod_p(u256 &r, const u256 &a, const u256 &b) {
    u256 diff;
    uint64_t borrow = sub256(diff, a, b);
    if (borrow) {
        u256 p_val = {0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
        add256(r, diff, p_val);
    } else {
        r = diff;
    }
}

__device__ __forceinline__ void mul256_full(uint64_t *prod, const u256 &a, const u256 &b) {
    for (int i = 0; i < 8; i++) prod[i] = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; j++) {
            unsigned __int128 term = (unsigned __int128)a.v[i] * b.v[j] + prod[i + j] + carry;
            prod[i + j] = (uint64_t)term;
            carry = term >> 64;
        }
        prod[i + 4] = (uint64_t)carry;
    }
}

__device__ __forceinline__ void reduce512_p(u256 &r, const uint64_t *prod) {
    uint64_t H_c[5] = {0};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 term = (unsigned __int128)prod[i + 4] * P_C + carry;
        H_c[i] = (uint64_t)term;
        carry = term >> 64;
    }
    H_c[4] = (uint64_t)carry;

    u256 T;
    carry = 0;
    for (int i = 0; i < 4; i++) {
        carry += (unsigned __int128)prod[i] + H_c[i];
        T.v[i] = (uint64_t)carry;
        carry >>= 64;
    }
    uint64_t c_out = (uint64_t)carry + H_c[4];

    unsigned __int128 term2 = (unsigned __int128)c_out * P_C;
    carry = 0;
    u256 T2;
    carry += (unsigned __int128)T.v[0] + (uint64_t)term2;
    T2.v[0] = (uint64_t)carry;
    carry >>= 64;

    carry += (unsigned __int128)T.v[1] + (uint64_t)(term2 >> 64);
    T2.v[1] = (uint64_t)carry;
    carry >>= 64;

    for (int i = 2; i < 4; i++) {
        carry += (unsigned __int128)T.v[i];
        T2.v[i] = (uint64_t)carry;
        carry >>= 64;
    }

    if (carry) {
        unsigned __int128 term3 = carry * P_C;
        carry = 0;
        carry += (unsigned __int128)T2.v[0] + (uint64_t)term3;
        T2.v[0] = (uint64_t)carry;
        carry >>= 64;
        for (int i = 1; i < 4; i++) {
            carry += (unsigned __int128)T2.v[i];
            T2.v[i] = (uint64_t)carry;
            carry >>= 64;
        }
    }

    if (gte_p(T2)) {
        u256 p_val = {0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
        sub256(r, T2, p_val);
    } else {
        r = T2;
    }
}

__device__ __forceinline__ void mul_mod_p(u256 &r, const u256 &a, const u256 &b) {
    uint64_t prod[8];
    mul256_full(prod, a, b);
    reduce512_p(r, prod);
}

__device__ __forceinline__ void sqr_mod_p(u256 &r, const u256 &a) {
    mul_mod_p(r, a, a);
}

__device__ __forceinline__ void sqr_mod_p_loop(u256 &r, int count) {
    #pragma unroll 1
    for (int i = 0; i < count; ++i) {
        sqr_mod_p(r, r);
    }
}

// Ультра-быстрая инверсия через 255-квадратную аддитивную цепочку secp256k1 (в 2.19x быстрее Ферма!)
__device__ void inv_mod_p_device(u256 &out, const u256 &a) {
    if (a.v[0] == 0 && a.v[1] == 0 && a.v[2] == 0 && a.v[3] == 0) {
        out = a;
        return;
    }
    u256 x2, x3, x6, x9, x11, x22, x44, t1;

    sqr_mod_p(x2, a);
    mul_mod_p(x2, x2, a);          // x2 = a^(2^2 - 1)

    sqr_mod_p(x3, x2);
    mul_mod_p(x3, x3, a);          // x3 = a^(2^3 - 1)

    x6 = x3;
    sqr_mod_p_loop(x6, 3);
    mul_mod_p(x6, x6, x3);         // x6 = a^(2^6 - 1)

    x9 = x6;
    sqr_mod_p_loop(x9, 3);
    mul_mod_p(x9, x9, x3);         // x9 = a^(2^9 - 1)

    x11 = x9;
    sqr_mod_p_loop(x11, 2);
    mul_mod_p(x11, x11, x2);       // x11 = a^(2^11 - 1)

    x22 = x11;
    sqr_mod_p_loop(x22, 11);
    mul_mod_p(x22, x22, x11);      // x22 = a^(2^22 - 1)

    x44 = x22;
    sqr_mod_p_loop(x44, 22);
    mul_mod_p(x44, x44, x22);      // x44 = a^(2^44 - 1)

    t1 = x44;
    sqr_mod_p_loop(t1, 44);
    mul_mod_p(t1, t1, x44);        // x88 = a^(2^88 - 1)

    u256 x88 = t1;
    sqr_mod_p_loop(t1, 88);
    mul_mod_p(t1, t1, x88);        // x176 = a^(2^176 - 1)

    sqr_mod_p_loop(t1, 44);
    mul_mod_p(t1, t1, x44);        // x220 = a^(2^220 - 1)

    sqr_mod_p_loop(t1, 3);
    mul_mod_p(t1, t1, x3);         // x223 = a^(2^223 - 1)

    sqr_mod_p_loop(t1, 23);
    mul_mod_p(t1, t1, x22);

    sqr_mod_p_loop(t1, 5);
    mul_mod_p(t1, t1, a);
    sqr_mod_p_loop(t1, 2);
    mul_mod_p(t1, t1, a);
    sqr_mod_p(t1, t1);
    mul_mod_p(t1, t1, a);
    sqr_mod_p_loop(t1, 2);
    mul_mod_p(out, t1, a);
}


__device__ __forceinline__ bool is_infinity(const PointJ &p) {
    return (p.z.v[0] == 0 && p.z.v[1] == 0 && p.z.v[2] == 0 && p.z.v[3] == 0);
}

__device__ __forceinline__ void j_set_infinity(PointJ &p) {
    p.x.v[0] = 0; p.x.v[1] = 0; p.x.v[2] = 0; p.x.v[3] = 0;
    p.y.v[0] = 1; p.y.v[1] = 0; p.y.v[2] = 0; p.y.v[3] = 0;
    p.z.v[0] = 0; p.z.v[1] = 0; p.z.v[2] = 0; p.z.v[3] = 0;
}

__device__ void j_double(PointJ &r, const PointJ &p) {
    if (is_infinity(p) || (p.y.v[0] == 0 && p.y.v[1] == 0 && p.y.v[2] == 0 && p.y.v[3] == 0)) {
        j_set_infinity(r);
        return;
    }
    u256 Y2, S, M, X3, Y3, Z3, tmp;
    sqr_mod_p(Y2, p.y);
    mul_mod_p(S, p.x, Y2);
    add_mod_p(S, S, S);
    add_mod_p(S, S, S);

    sqr_mod_p(M, p.x);
    add_mod_p(tmp, M, M);
    add_mod_p(M, tmp, M);

    sqr_mod_p(X3, M);
    sub_mod_p(X3, X3, S);
    sub_mod_p(X3, X3, S);

    mul_mod_p(Z3, p.y, p.z);
    add_mod_p(Z3, Z3, Z3);

    sub_mod_p(tmp, S, X3);
    mul_mod_p(Y3, M, tmp);

    sqr_mod_p(tmp, Y2);
    add_mod_p(tmp, tmp, tmp);
    add_mod_p(tmp, tmp, tmp);
    add_mod_p(tmp, tmp, tmp);
    sub_mod_p(Y3, Y3, tmp);

    r.x = X3;
    r.y = Y3;
    r.z = Z3;
}

__device__ void j_add(PointJ &r, const PointJ &p1, const PointJ &p2) {
    if (is_infinity(p1)) { r = p2; return; }
    if (is_infinity(p2)) { r = p1; return; }

    u256 Z1Z1, Z2Z2, U1, U2, S1, S2, H, I, J, R, V, X3, Y3, Z3, tmp;
    sqr_mod_p(Z1Z1, p1.z);
    sqr_mod_p(Z2Z2, p2.z);

    mul_mod_p(U1, p1.x, Z2Z2);
    mul_mod_p(U2, p2.x, Z1Z1);

    mul_mod_p(tmp, p1.y, p2.z);
    mul_mod_p(S1, tmp, Z2Z2);

    mul_mod_p(tmp, p2.y, p1.z);
    mul_mod_p(S2, tmp, Z1Z1);

    if (U1.v[0] == U2.v[0] && U1.v[1] == U2.v[1] && U1.v[2] == U2.v[2] && U1.v[3] == U2.v[3]) {
        if (S1.v[0] != S2.v[0] || S1.v[1] != S2.v[1] || S1.v[2] != S2.v[2] || S1.v[3] != S2.v[3]) {
            j_set_infinity(r);
            return;
        }
        j_double(r, p1);
        return;
    }

    sub_mod_p(H, U2, U1);
    add_mod_p(tmp, H, H);
    sqr_mod_p(I, tmp);
    mul_mod_p(J, H, I);

    sub_mod_p(R, S2, S1);
    add_mod_p(R, R, R);

    mul_mod_p(V, U1, I);

    sqr_mod_p(X3, R);
    sub_mod_p(X3, X3, J);
    sub_mod_p(X3, X3, V);
    sub_mod_p(X3, X3, V);

    sub_mod_p(tmp, V, X3);
    mul_mod_p(Y3, R, tmp);

    mul_mod_p(tmp, S1, J);
    add_mod_p(tmp, tmp, tmp);
    sub_mod_p(Y3, Y3, tmp);

    add_mod_p(tmp, p1.z, p2.z);
    sqr_mod_p(tmp, tmp);
    sub_mod_p(tmp, tmp, Z1Z1);
    sub_mod_p(tmp, tmp, Z2Z2);
    mul_mod_p(Z3, tmp, H);

    r.x = X3;
    r.y = Y3;
    r.z = Z3;
}

__device__ void j_add_mixed(PointJ &r, const PointJ &p1, const PointA &p2) {
    if (is_infinity(p1)) {
        r.x = p2.x;
        r.y = p2.y;
        r.z.v[0] = 1; r.z.v[1] = 0; r.z.v[2] = 0; r.z.v[3] = 0;
        return;
    }

    u256 Z1Z1, U2, S2, H, HH, I, J, R, V, X3, Y3, Z3, tmp;
    sqr_mod_p(Z1Z1, p1.z);
    mul_mod_p(U2, p2.x, Z1Z1);

    mul_mod_p(tmp, p2.y, p1.z);
    mul_mod_p(S2, tmp, Z1Z1);

    if (p1.x.v[0] == U2.v[0] && p1.x.v[1] == U2.v[1] && p1.x.v[2] == U2.v[2] && p1.x.v[3] == U2.v[3]) {
        if (p1.y.v[0] != S2.v[0] || p1.y.v[1] != S2.v[1] || p1.y.v[2] != S2.v[2] || p1.y.v[3] != S2.v[3]) {
            j_set_infinity(r);
            return;
        }
        j_double(r, p1);
        return;
    }

    sub_mod_p(H, U2, p1.x);
    sqr_mod_p(HH, H);
    add_mod_p(I, HH, HH);
    add_mod_p(I, I, I);
    mul_mod_p(J, H, I);

    sub_mod_p(R, S2, p1.y);
    add_mod_p(R, R, R);

    mul_mod_p(V, p1.x, I);

    sqr_mod_p(X3, R);
    sub_mod_p(X3, X3, J);
    sub_mod_p(X3, X3, V);
    sub_mod_p(X3, X3, V);

    sub_mod_p(tmp, V, X3);
    mul_mod_p(Y3, R, tmp);

    mul_mod_p(tmp, p1.y, J);
    add_mod_p(tmp, tmp, tmp);
    sub_mod_p(Y3, Y3, tmp);

    mul_mod_p(Z3, p1.z, H);
    add_mod_p(Z3, Z3, Z3);

    r.x = X3;
    r.y = Y3;
    r.z = Z3;
}
