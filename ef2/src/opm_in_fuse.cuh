// Included in msa16 at outerProductMean. The projection is row-major W[128][64].
#pragma once
namespace opm_in_fuse {

// Keep the same four consecutive channels per lane, two reductions and affine order as layerNormVK<128, B16, half>.
__device__ __forceinline__ uint2 norm(uint2 raw, float4 sc, float4 of) {
  const B16* p = reinterpret_cast<const B16*>(&raw);
  const float2 a = ld2f(p), b = ld2f(p + 2);
  float v[4] = {a.x, a.y, b.x, b.y}, sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += v[i];
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  const float mean = sum / 128;
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[i] -= mean; var += v[i] * v[i]; }
#pragma unroll
  for (int i = 16; i; i >>= 1) var += __shfl_xor_sync(~0u, var, i);
  const float inv = rsqrtf(var / 128 + 1e-5f);
  return make_uint2(emuU32(__floats2half2_rn(v[0] * inv * sc.x + of.x, v[1] * inv * sc.y + of.y)),
                    emuU32(__floats2half2_rn(v[2] * inv * sc.z + of.z, v[3] * inv * sc.w + of.w)));
}

template <bool E8>
__global__ void __launch_bounds__(128, 5)
project(const B16* __restrict__ m, const float* __restrict__ mask, const float* __restrict__ scale,
        const float* __restrict__ offset, const half* __restrict__ W, uint4* __restrict__ a, uint4* __restrict__ b,
        unsigned S, unsigned T, unsigned tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) half w[128 * 64], x[64 * 128];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row0 = (warp >> 1) * 32, col0 = (warp & 1) * 32;
  uint4* out = (warp & 1) ? b : a;
  auto sw = [](int r, int c) { return c ^ ((r & 7) * 8); };
#pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    const int r = i / 8, c = i % 8 * 8;
    cpAsync16(w + r * 64 + sw(r, c), W + i * 8, true);
  }
  cpCommit();
  const float4 sc = __ldg(reinterpret_cast<const float4*>(scale) + lane);
  const float4 of = __ldg(reinterpret_cast<const float4*>(offset) + lane);
  cpWait<0>();
  __syncthreads();

  // 64 consecutive rows for half, 32 sequences at each of two tokens for E4M3.
  const unsigned ns = (S + 31) / 32;
#pragma unroll 1
  for (unsigned tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const unsigned s0 = E8 ? tile % ns * 32 : 0, t0 = E8 ? tile / ns * 2 : 0;
    const unsigned rows = S * T;
    auto row = [&](int y) {
      if constexpr (E8) {
        const unsigned s = s0 + (y & 31), t = t0 + (y >> 5);
        return s < S && t < T ? s * T + t : rows;
      } else {
        return tile * 64 + y;
      }
    };
    const unsigned mr = row(row0 + lane);
    const float kLane = mr < rows ? __ldg(mask + mr) : 0.f;
#pragma unroll 2
    for (int i = 0; i < 16; ++i) {
      const int y = warp * 16 + i;
      const unsigned r = row(y);
      const uint2 raw = r < rows ? __ldg(reinterpret_cast<const uint2*>(m) + (size_t)r * 32 + lane) : make_uint2(0, 0);
      *reinterpret_cast<uint2*>(x + y * 128 + sw(y, lane * 4)) = norm(raw, sc, of);
    }
    __syncthreads();
    // A warp owns 32 rows and either the left or the right 32 channels.
    float d[2][4][4] = {};
    const int r = lane & 15, c = lane >> 4 << 3;
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
      uint32_t av[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) ldsm4(av[i], x + (row0 + i * 16 + r) * 128 + sw(r, k + c));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t bv[4];
        ldsm4t(bv, w + (k + r) * 64 + sw(r, col0 + j * 16 + c));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          mma16816(d[i][2 * j], av[i], bv[0], bv[1]);
          mma16816(d[i][2 * j + 1], av[i], bv[2], bv[3]);
        }
      }
    }
    __syncthreads();  // All readers of x finished. Each warp now reuses only its own 16 input rows.
    half* h = x + warp * 16 * 128;
    uint8_t* bytes = reinterpret_cast<uint8_t*>(h);
    auto trans = [](int ch, int s) { return ch * 32 + (s ^ ((ch & 4) << 2)); };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int y = i * 8 + (lane >> 2);
      const float k = __shfl_sync(~0u, kLane, y);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = j * 8 + (lane & 3) * 2;
        const float* q = &d[i / 2][j][i % 2 * 2];
        const half2 v = __floats2half2_rn(q[0], q[1]);  // ltGemm's half output, before either mask
        if constexpr (E8) {
          const float2 f = __half22float2(v);
          const auto e = __nv_cvt_float2_to_fp8x2(make_float2(f.x * k, f.y * k), __NV_SATFINITE, __NV_E4M3);
          bytes[trans(ch, y)] = (uint8_t)e;
          bytes[trans(ch + 1, y)] = (uint8_t)(e >> 8);
        } else {
          *reinterpret_cast<half2*>(h + stageSw<32>(y, ch)) = __hmul2(v, __float2half2_rn(k));
        }
      }
    }
    __syncwarp();
    if constexpr (E8) {
      const unsigned t = t0 + (warp >> 1), s = s0 + (lane & 1) * 16;
      if (t < T && s < S) {  // S is a multiple of 16. Adjacent lanes cover a full 32-byte row or its 16-byte tail.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int ch = i * 16 + (lane >> 1);
          out[((size_t)t * 32 + ch) * (S / 16) + s / 16] =
              *reinterpret_cast<const uint4*>(bytes + trans(ch, (lane & 1) * 16));
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int y = i * 8 + (lane >> 2);
        const unsigned at = tile * 64 + row0 + y;
        if (at < rows) out[(size_t)at * 4 + (lane & 3)] =
            *reinterpret_cast<const uint4*>(h + stageSw<32>(y, (lane & 3) * 8));
      }
    }
    __syncwarp();  // next tile's norm writes this warp's slice again
  }
#endif
}

struct DeviceCaps {
  bool ok[2] = {false, false};
  unsigned gridCap[2] = {0u, 0u};
};

inline bool probeKernel(const void* kernel, int sms, unsigned& gridCapOut) {
  cudaFuncAttributes f{};
  if (cudaFuncGetAttributes(&f, kernel) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (f.binaryVersion < 80 || f.ptxVersion < 80 ||
      f.maxThreadsPerBlock < 128 || f.sharedSizeBytes > 48 * 1024) return false;
  int blocksPerSm = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, kernel, 128, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    blocksPerSm = 1;
  }
  gridCapOut = (unsigned)std::max(1, sms) * (unsigned)std::max(1, blocksPerSm);
  return true;
}

inline DeviceCaps probeDevice(int device) {
  DeviceCaps caps{};
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0) {
    (void)cudaGetLastError();
    return caps;
  }
  caps.ok[0] = probeKernel((const void*)project<false>, sms, caps.gridCap[0]);
  caps.ok[1] = probeKernel((const void*)project<true>, sms, caps.gridCap[1]);
  return caps;
}

inline bool lookupCaps(int device, cudaStreamCaptureStatus cap, DeviceCaps& out) {
  static std::mutex mu;
  static std::map<int, DeviceCaps> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(device);
  if (it != cache.end()) {
    out = it->second;
    return true;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  out = cache.emplace(device, probeDevice(device)).first->second;
  return true;
}

inline bool warm() {
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int device = 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaGetDevice(&device) != cudaSuccess || cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  DeviceCaps caps{};
  return lookupCaps(device, cap, caps) && (caps.ok[0] || caps.ok[1]);
}

template <bool E8>
inline bool ready(const B16* m, const float* mask, const float* sc, const float* of, const half* W,
                  void* a, void* b, int S, int T, int Cm, int Hh, unsigned& gridCapOut) {
  if (Cm != 128 || Hh != 32 || S <= 0 || T <= 0 || (E8 && (S & 15)) || (size_t)S * T > INT32_MAX) return false;
  if (!m || !mask || !sc || !of || !W || !a || !b || ((uintptr_t)mask & 3) ||
      (((uintptr_t)m | (uintptr_t)sc | (uintptr_t)of | (uintptr_t)W | (uintptr_t)a | (uintptr_t)b) & 15)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int device = 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaGetDevice(&device) != cudaSuccess || cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap == cudaStreamCaptureStatusInvalidated) return false;
  DeviceCaps caps{};
  if (!lookupCaps(device, cap, caps) || !caps.ok[E8 ? 1 : 0] || caps.gridCap[E8 ? 1 : 0] == 0u) return false;
  gridCapOut = caps.gridCap[E8 ? 1 : 0];
  return true;
}

template <bool E8>
inline bool run(const B16* m, const float* mask, void* a, void* b, int S, int T, int Cm, int Hh, const std::string& Bn) {
  const float* sc = F(Bn + "normScale"), *of = F(Bn + "normOffset");
  const half* W = Fh(Bn + "projection");
  unsigned gridCap = 0u;
  if (!ready<E8>(m, mask, sc, of, W, a, b, S, T, Cm, Hh, gridCap)) return false;
  const unsigned tiles = E8 ? ((S + 31u) / 32) * ((T + 1u) / 2) : ((unsigned)S * T + 63) / 64;
  project<E8><<<std::min(tiles, gridCap), 128, 0, STREAM>>>(m, mask, sc, of, W, (uint4*)a, (uint4*)b, S, T, tiles);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) lfFailJob(std::string("OPM input projection: ") + cudaGetErrorString(err));
  return true;
}

}  // namespace opm_in_fuse
