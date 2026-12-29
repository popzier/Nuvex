#include <metal_stdlib>
using namespace metal;
struct W { half d[8]; half dm[8]; uchar metadata[96]; uchar4 qs[256]; };
struct X { float d; char4 qs[64]; short sums[16]; };

inline uint2 scales(device const uchar *p, uint col) {
    const uint i=col&3;
    const uint2 sm=uint2(p[i],p[i+4]);
    uint q=p[8+i];
    return col < 4 ? sm & 63u : (sm >> 6u << 4u) | (uint2(q, q>>4) & 15u);
}

kernel void projection(device const W *weights [[buffer(0)]],
                       constant X *x [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint &base [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    // 32 lanes work on 8 output columns. Each lane contributes 8 of
    // the 32 integer products in each half of a packed Q4 group.
    const uint col=tid%8, i=(tid%32)/8;
    const uint idx=tid/32*8+col;
    float4 acc=0;
    for(uint b=0;b<8;b++) {
        device const W &w=weights[tid/32*8+b];
        float4 act;
        for(uint r=0;r<4;r++) act[r]=x[b+8*r].d;
        float4 factor=float(w.d[col])*act;
        int4 bias=0;
        for(uint s=0;s<4;s++) {
            const uint k=64*s+16*i+2*col;
            const uchar4 q0=w.qs[k], q1=w.qs[k+1];
            const float4 lo0=float4(q0&uchar(15)), lo1=float4(q1&uchar(15));
            const float4 hi0=float4(q0>>4), hi1=float4(q1>>4);
            const uint2 sm0=scales(w.metadata+s*24,col);
            const uint2 sm1=scales(w.metadata+s*24+12,col);
            float4 dot0, dot1;
            for(uint r=0;r<4;r++) {
                constant X &a=x[b+8*r];
                const uint p=s*16+i*2;
                dot0[r]=dot(lo0,float4(a.qs[p]))+dot(lo1,float4(a.qs[p+1]));
                dot1[r]=dot(hi0,float4(a.qs[p+8]))+dot(hi1,float4(a.qs[p+9]));
                const uint j=s*4;
                bias[r]+=int(sm0.y)*(int(a.sums[j])+int(a.sums[j+1]))+
                         int(sm1.y)*(int(a.sums[j+2])+int(a.sums[j+3]));
            }
            dot0+=simd_shuffle_xor(dot0,8);dot1+=simd_shuffle_xor(dot1,8);
            dot0+=simd_shuffle_xor(dot0,16);dot1+=simd_shuffle_xor(dot1,16);
            acc=fma(dot0*float(sm0.x),factor,acc);
            acc=fma(dot1*float(sm1.x),factor,acc);
        }
        acc=fma(-float4(bias),float(w.dm[col])*act,acc);
    }
    if (i==0) for(uint r=0;r<4;r++) out[base+idx+248320*r]=acc[r];
}

struct Group { half d[32]; half dm[32]; uchar4 sm[4][32]; uchar4 qs[32][32]; };
kernel void transpose(device const W *src [[buffer(0)]], device Group *dst [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    const uint col=tid%8, j=tid%32;
    for(uint b=0; b<8;b++) {
        device const W &w=src[tid/8*8+b];
        device Group &z=dst[tid/32*8+b];
        z.d[j]=w.d[col];z.dm[j]=w.dm[col];
        for(uint s=0;s<4;s++) {
            uint2 a=scales(w.metadata+s*24,col), b2=scales(w.metadata+s*24+12,col);
            z.sm[s][j]=uchar4(uchar2(a),uchar2(b2));
            for(uint i=0;i<8;i++) z.qs[8*s+i][j]=w.qs[64*s+16*(i/2)+2*col+i%2];
        }
    }
}

kernel void linear(device const Group *weights [[buffer(0)]],
                   constant X *x [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   constant uint &base [[buffer(3)]],
                   uint tid [[thread_position_in_grid]]) {
    const uint col=tid%32;
    float4 acc=0;
    for(uint b=0;b<8;b++) {
        device const Group &w=weights[tid/32*8+b];
        float4 act;
        for(uint r=0;r<4;r++) act[r]=x[b+8*r].d;
        float4 factor=float(w.d[col])*act;
        int4 bias=0;
        for(uint s=0;s<4;s++) {
            const uchar4 sm=w.sm[s][col];
            float4 dot0=0,dot1=0;
            #pragma clang loop unroll(full)
            for(uint i=0;i<8;i++){
                const uchar4 q=w.qs[8*s+i][col];
                const float4 lo=float4(q&uchar(15)),hi=float4(q>>4);
                for(uint r=0;r<4;r++) {
                    constant X &a=x[b+8*r];
                    const uint p=s*16+i;
                    dot0[r]+=dot(lo,float4(a.qs[p]));
                    dot1[r]+=dot(hi,float4(a.qs[p+8]));
                }
            }
            for(uint r=0;r<4;r++) {
                constant X &a=x[b+8*r];
                const uint j=s*4;
                bias[r]+=int(sm.y)*(int(a.sums[j])+int(a.sums[j+1]))+
                         int(sm.w)*(int(a.sums[j+2])+int(a.sums[j+3]));
            }
            acc=fma(dot0*float(sm.x),factor,acc);
            acc=fma(dot1*float(sm.z),factor,acc);
        }
        acc=fma(-float4(bias),float(w.dm[col])*act,acc);
    }
    for(uint r=0;r<4;r++) out[base+tid+248320*r]=acc[r];
}
