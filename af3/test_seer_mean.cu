// Synthetic Hopper regression for the full Seer mean selector. From the repo root:
// nvcc -std=c++17 -arch=sm_90a -Iaf3 -O2 --use_fast_math --default-stream per-thread -DLF_FL_SEER_MEAN_REDUX=1 af3/test_seer_mean.cu af3/src/flash90_4x4_8_hot_tu.cu -lcuda -o /tmp/test-seer-mean
// /tmp/test-seer-mean
// /tmp/test-seer-mean --bench 961 965 15 1
#include <cuda_runtime.h>
#include "src/seer_meta.cuh"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using seer::ckCuda;
constexpr int heads = seer::SELECTOR_HEADS;
constexpr int channels = heads * 32;
constexpr uint64_t floorMask = 2;
constexpr uint64_t guard = 0xa5a5a5a5a5a5a5a5ull;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", what);
    std::exit(1);
  }
}

template <typename T>
T* alloc(size_t count) {
  T* ptr = nullptr;
  ckCuda(cudaMalloc(&ptr, count * sizeof(T)));
  return ptr;
}

__host__ __device__ float biasScore(int qt, int kt, int tiles) {
  const bool tied = kt == 2 || kt == 3 || kt == 31 || kt == 32 || kt == tiles - 1;
  const float tailPenalty = (qt >= 4 && kt == tiles - 1) ? 0.75f : 0.f;
  return (tied ? 0.f : -2.f) - (qt & 1) - tailPenalty;
}

__global__ void initBias(half* bias, int n, int stride, int tiles, bool transposed) {
  const size_t row = blockIdx.x;
  const int h = row / n, i = row % n;
  for (size_t j = threadIdx.x; j < static_cast<size_t>(stride); j += blockDim.x) {
    uint16_t bits = 0x7e00u;  // Padding is poisoned.
    if (j < static_cast<size_t>(n)) {
      const int qt = (transposed ? static_cast<int>(j) : i) / 64;
      const int kt = (transposed ? i : static_cast<int>(j)) / 64;
      // Three heads exercise -infinity, +infinity and NaN bias.
      if (qt == 1 && h < 3) bits = h == 0 ? 0xfc00u : (h == 1 ? 0x7c00u : 0x7e00u);
      else bits = __half_as_ushort(__float2half_rn(biasScore(qt, kt, tiles)));
    }
    bias[row * stride + j] = __ushort_as_half(bits);
  }
}

__global__ void initMeans(half* q, half* keys, int n, int tiles) {
  const int row = blockIdx.x;
  for (int i = threadIdx.x; i < tiles * channels; i += blockDim.x) {
    const int tile = i / channels, d = i % 32;
    const size_t off = static_cast<size_t>(row) * tiles * channels + i;
    // Only the final row group prefers the final key tile. The tail penalty
    // in bias makes the choice sensitive to dividing by the live row count.
    q[off] = row == 0 && i == 0 ? __ushort_as_half(0x7e00u) :
        __float2half_rn(row / 4 == (n - 1) / 4 && d == 0 ? 1.f : 0.f);
    keys[off] = __float2half_rn(tile == tiles - 1 && d == 0 ? 1.f : 0.f);
  }
}

uint64_t expectedMask(int qt, int tiles, int topK, bool finalGroup) {
  std::array<int, seer::MAX_TILES16> index;
  for (int t = 0; t < tiles; ++t) index[t] = t;
  const auto score = [&](int kt) {
    return biasScore(qt, kt, tiles) + (finalGroup && kt == tiles - 1 ? 1.f : 0.f);
  };
  std::stable_sort(index.begin(), index.begin() + tiles, [&](int a, int b) {
    return score(a) > score(b);
  });
  uint64_t mask = floorMask;
  for (int t = 0; t < std::min(tiles, std::max(3, topK)); ++t) mask |= uint64_t{1} << index[t];
  return mask;
}

void run(int n, int stride, bool transposed, int repeats) {
  constexpr int width = seer::MAX_TILES16;
  const int topK = repeats > 0 ? LF_FL16_SEER_K : 3;
  const int tiles = (n + 63) / 64, groups = (n + 3) / 4;
  const size_t metaCount = static_cast<size_t>(n) * tiles * channels;
  const size_t maskCount = static_cast<size_t>(groups) * heads * width;
  const size_t words = 16 + 2 * (maskCount + 16);
  const uint64_t full = ~uint64_t{0} >> (64 - tiles);
  cudaStream_t stream;
  ckCuda(cudaStreamCreate(&stream));
  half* bias = alloc<half>(static_cast<size_t>(heads) * n * stride);
  half* q = alloc<half>(metaCount);
  half* keys = alloc<half>(metaCount);
  float* maxima = alloc<float>(heads * width * width);
  uint32_t* sp = alloc<uint32_t>(words);
  ckCuda(cudaMemsetAsync(sp, 0xa5, words * sizeof(uint32_t), stream));
  initBias<<<heads * n, 128, 0, stream>>>(bias, n, stride, tiles, transposed);
  ckCuda(cudaGetLastError());
  initMeans<<<n, 128, 0, stream>>>(q, keys, n, tiles);
  ckCuda(cudaGetLastError());

  const auto launch = [&] {
    seer::launchMeanSelectorTU(bias, transposed, n, stride, heads, topK, floorMask,
                               q, keys, maxima, sp, stream);
    ckCuda(cudaGetLastError());
  };

  uint64_t ranked[2][width];
  for (int qt = 0; qt < tiles; ++qt) {
    ranked[0][qt] = expectedMask(qt, tiles, topK, false);
    ranked[1][qt] = expectedMask(qt, tiles, topK, true);
  }
  std::vector<uint32_t> host(words);
  const auto verify = [&] {
    ckCuda(cudaStreamSynchronize(stream));
    ckCuda(cudaMemcpy(host.data(), sp, words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    check(host[0] == 3u && host[1] == 2u && host[2] == static_cast<uint32_t>(tiles) &&
          host[3] == heads, "unexpected mean mask header");
    for (int i = 4; i < 16; ++i) check(host[i] == 0u, "stale mask header");
    for (size_t i = 16 + 2 * maskCount; i < host.size(); ++i)
      check(host[i] == 0xa5a5a5a5u, "mean mask guard overwritten");

    for (int g = 0; g < groups; ++g) {
      for (int h = 0; h < heads; ++h) {
        for (int qt = 0; qt < width; ++qt) {
          const size_t off = 16 + 2 * ((static_cast<size_t>(g) * heads + h) * width + qt);
          const uint64_t actual = host[off] | (uint64_t{host[off + 1]} << 32);
          const bool dense = g == 0 || (qt == 1 && h < 3);
          const uint64_t expected = qt >= tiles ? guard : (dense ? full : ranked[g == groups - 1][qt]);
          if (actual != expected) {
            std::fprintf(stderr, "n=%d stride=%d transposed=%d group=%d head=%d qt=%d got=%llx want=%llx\n",
                         n, stride, transposed, g, h, qt, static_cast<unsigned long long>(actual),
                         static_cast<unsigned long long>(expected));
            std::exit(1);
          }
        }
      }
    }
  };

  launch();
  verify();
  if (repeats > 0) {
    for (int warmup = 0; warmup < 3; ++warmup) launch();
    cudaEvent_t start, stop;
    ckCuda(cudaEventCreate(&start));
    ckCuda(cudaEventCreate(&stop));
    std::vector<float> elapsed(repeats);
    for (float& ms : elapsed) {
      ckCuda(cudaEventRecord(start, stream));
      launch();
      ckCuda(cudaEventRecord(stop, stream));
      ckCuda(cudaEventSynchronize(stop));
      ckCuda(cudaEventElapsedTime(&ms, start, stop));
    }
    verify();
    std::sort(elapsed.begin(), elapsed.end());
    const float median = 0.5f * (elapsed[(repeats - 1) / 2] + elapsed[repeats / 2]);
    std::printf("n=%d stride=%d transposed=%d topK=%d repeats=%d full-selector median=%.3f us min=%.3f us\n",
                n, stride, transposed, topK, repeats, median * 1000.f, elapsed.front() * 1000.f);
    ckCuda(cudaEventDestroy(start));
    ckCuda(cudaEventDestroy(stop));
  }

  ckCuda(cudaFree(sp));
  ckCuda(cudaFree(maxima));
  ckCuda(cudaFree(keys));
  ckCuda(cudaFree(q));
  ckCuda(cudaFree(bias));
  ckCuda(cudaStreamDestroy(stream));
}

int number(const char* text, int low, int high) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  check(end != text && *end == '\0' && value >= low && value <= high, "integer argument out of range");
  return static_cast<int>(value);
}

}  // namespace

int main(int argc, char** argv) {
  int device;
  cudaDeviceProp info{};
  ckCuda(cudaGetDevice(&device));
  ckCuda(cudaGetDeviceProperties(&info, device));
  check(info.major == 9 && info.minor == 0, "an sm_90a Hopper GPU is required");
  if (argc == 1) {
    run(2049, 2053, false, 0);  // First tile above bit 31 and a one-row tail.
    run(4095, 4099, true, 0);   // Bit 63, transposed bias and a three-row tail.
  } else {
    check((argc == 5 || argc == 6) && std::strcmp(argv[1], "--bench") == 0,
          "usage: test-seer-mean [--bench N STRIDE REPEATS [TRANSPOSED]]");
    const int n = number(argv[2], 193, seer::MAX_N16);
    const int stride = number(argv[3], n, INT_MAX);
    const int repeats = number(argv[4], 1, INT_MAX);
    const bool transposed = argc == 6 && number(argv[5], 0, 1) != 0;
    run(n, stride, transposed, repeats);
  }
  std::puts("Seer mean selector masks passed");
}
