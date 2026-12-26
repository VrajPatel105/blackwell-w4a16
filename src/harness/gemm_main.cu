// Harness for the plain FP16 GEMM kernels (02, 03, 04).
//
//   gemm_fp16                             correctness, every kernel, square and odd-shaped cases
//   gemm_fp16 2 --case 64x64x16           one kernel, one case (a case is <M>x<N>x<K>)
//   gemm_fp16 --decode                    the Llama-3-8B layer shapes at M = 16 and 128 instead
//   gemm_fp16 --bench                     correctness, then timing of every kernel that passes
//   gemm_fp16 --csv                       --bench, machine-readable rows on stdout
//   gemm_fp16 2 --profile 4096x4096x4096  one launch only, for ncu / nsys
//   gemm_fp16 --bench --peak 86.8         tensor-core peak in TFLOP/s used for the "% peak" column
//
// The reference is cuBLAS SGEMM on the same inputs converted to FP32.
// The output is poisoned with NaN before the kernel runs, and a failing kernel is never timed.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include "bench.cuh"
#include "compare.cuh"
#include "cublas_baseline.cuh"
#include "gemm_kernels.cuh"
#include "utils.cuh"
using namespace std;

struct Case { int M, N, K; };

// 64x64x16 is one 64x64 block and one 16-thick slice of K: the easiest case to debug.
// 1008x784x528 has three different sizes, all multiples of 16 but not of 32 or 64.
static const vector<Case> SQUARE_CASES = {
    {64, 64, 16}, {1024, 1024, 1024}, {1008, 784, 528}, {2048, 2048, 2048}, {4096, 4096, 4096}};

static const vector<Case> DECODE_CASES = {
    {16, 4096, 4096},  {128, 4096, 4096},  {16, 1024, 4096},  {128, 1024, 4096},
    {16, 14336, 4096}, {128, 14336, 4096}, {16, 4096, 14336}, {128, 4096, 14336}};

struct Args {
    int          kernel_id = -1;   // -1 = all
    bool         bench     = false;
    bool         csv       = false;
    bool         profile   = false;
    double       peak      = 86.8; // measured: FP16 inputs, FP32 accumulate, RTX 5080 Laptop
    vector<Case> cases     = SQUARE_CASES;
};

static void usage(const char* prog) {
    fprintf(stderr, "usage: %s [kernel_id|all] [--bench] [--csv] [--decode] [--case MxNxK] "
                    "[--profile MxNxK] [--peak TFLOPs]\n", prog);
    exit(EXIT_FAILURE);
}

static Case parse_case(const char* s, const char* prog) {
    Case c{0, 0, 0};
    if (sscanf(s, "%dx%dx%d", &c.M, &c.N, &c.K) != 3 || c.M <= 0 || c.N <= 0 || c.K <= 0) usage(prog);
    return c;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const char* s = argv[i];
        if      (strcmp(s, "--bench") == 0)                 a.bench = true;
        else if (strcmp(s, "--csv") == 0)                   a.csv = a.bench = true;
        else if (strcmp(s, "--decode") == 0)                a.cases = DECODE_CASES;
        else if (strcmp(s, "--case") == 0 && i + 1 < argc)  a.cases = {parse_case(argv[++i], argv[0])};
        else if (strcmp(s, "--peak") == 0 && i + 1 < argc)  a.peak = atof(argv[++i]);
        else if (strcmp(s, "--profile") == 0 && i + 1 < argc) {
            a.cases   = {parse_case(argv[++i], argv[0])};
            a.profile = true;
        }
        else if (strcmp(s, "all") == 0)                     a.kernel_id = -1;
        else if (s[0] >= '0' && s[0] <= '9')                a.kernel_id = atoi(s);
        else usage(argv[0]);
    }
    if (a.peak <= 0.0) usage(argv[0]);
    if (a.profile && a.kernel_id < 0) {
        fprintf(stderr, "--profile needs a specific kernel id\n");
        exit(EXIT_FAILURE);
    }
    return a;
}

static int choose_iterations(float one_launch_ms) {
    if (one_launch_ms <= 0.0f) return 10000;
    return max(5, min(10000, int(200.0f / one_launch_ms)));
}

static vector<half> random_matrix(size_t n, unsigned seed) {
    mt19937 rng(seed);
    uniform_real_distribution<float> dist(-1.0f, 1.0f);
    vector<half> v(n);
    for (half& x : v) x = __float2half(dist(rng));
    return v;
}

template <typename T>
static T* upload(const vector<T>& host) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d, host.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static vector<float> to_float(const vector<half>& h) {
    vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = __half2float(h[i]);
    return f;
}

// FP32 reference. Row-major C = A.B is column-major C^T = B^T . A^T, so the operands are swapped.
static vector<float> reference(const vector<half>& A, const vector<half>& B, const Case& c) {
    float* dA = upload(to_float(A));
    float* dB = upload(to_float(B));
    float* dC = nullptr;
    vector<float> C(size_t(c.M) * c.N);
    CUDA_CHECK(cudaMalloc((void**)&dC, C.size() * sizeof(float)));

    cublasHandle_t handle;
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_BASE_CHECK(cublasCreate(&handle));
    CUBLAS_BASE_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, c.N, c.M, c.K,
                                  &alpha, dB, c.N, dA, c.K, &beta, dC, c.N));
    CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUBLAS_BASE_CHECK(cublasDestroy(handle));
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return C;
}

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    bool found = args.kernel_id < 0;
    for (const GemmEntry& e : GEMM_KERNELS) found = found || e.id == args.kernel_id;
    if (!found) {
        fprintf(stderr, "no kernel with id %d\n", args.kernel_id);
        return 1;
    }

    void*  d_flush     = nullptr;
    size_t flush_bytes = 0;
    if (args.bench && !args.profile) {
        int dev = 0, l2 = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
        flush_bytes = max<size_t>(2 * size_t(l2), size_t(64) << 20);
        CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
        if (args.csv)
            printf("id,name,M,N,K,pass,max_abs_err,num_nan,ms,tflops,pct_peak,cublas_ms,cublas_tflops,pct_cublas\n");
        else
            printf("%-17s  %-14s  %-5s  %9s  %9s  %8s  %7s  %9s  %9s\n", "MxNxK", "kernel", "check",
                   "max_err", "ms", "TFLOP/s", "% peak", "cuBLAS TF", "% cuBLAS");
    }

    bool any_fail = false;
    for (const Case& c : args.cases) {
        const string name      = to_string(c.M) + "x" + to_string(c.N) + "x" + to_string(c.K);
        const size_t out_bytes = size_t(c.M) * c.N * sizeof(half);

        const vector<half> hA = random_matrix(size_t(c.M) * c.K, 1);
        const vector<half> hB = random_matrix(size_t(c.K) * c.N, 2);
        half* A = upload(hA);
        half* B = upload(hB);
        half* C = nullptr;
        CUDA_CHECK(cudaMalloc((void**)&C, out_bytes));

        vector<float> expected;
        if (!args.profile) expected = reference(hA, hB, c);

        const double flops     = 2.0 * c.M * c.N * c.K;
        float        cublas_ms = -1.0f;   // measured once per case, on the first passing kernel

        for (const GemmEntry& e : GEMM_KERNELS) {
            if (args.kernel_id >= 0 && e.id != args.kernel_id) continue;
            auto run = [&]() { e.fn(A, B, C, c.M, c.N, c.K, 0); };

            CUDA_CHECK(cudaMemset(C, 0xFF, out_bytes));
            run();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            if (args.profile) continue;

            vector<half> out(expected.size());
            CUDA_CHECK(cudaMemcpy(out.data(), C, out_bytes, cudaMemcpyDeviceToHost));
            const CheckResult r = compare(out, expected);
            any_fail = any_fail || !r.pass;

            if (!args.bench || !r.pass) {
                if (args.csv)
                    printf("%d,%s,%d,%d,%d,0,%.6e,%d,,,,,,\n", e.id, e.name, c.M, c.N, c.K, r.max_abs_err, r.num_nan);
                else
                    printf("%-17s  %-14s  %-5s  max_err=%g  nan=%d\n", name.c_str(), e.name,
                           r.pass ? "PASS" : "FAIL", r.max_abs_err, r.num_nan);
                continue;
            }

            auto flush = [&]() { CUDA_CHECK(cudaMemsetAsync(d_flush, 0, flush_bytes, 0)); };
            const float ms = time_kernels(run, 5, choose_iterations(time_kernels(run, 1, 1, flush)), flush);

            if (cublas_ms < 0.0f) {
                CublasBaseline cb;
                cb.init(c.M, c.N, c.K);
                auto run_cb = [&]() { cb.run(A); };
                cublas_ms = time_kernels(run_cb, 5, choose_iterations(time_kernels(run_cb, 1, 1, flush)), flush);
                CUDA_CHECK(cudaDeviceSynchronize());
                cb.destroy();
            }

            const double tf    = flops / (ms * 1e-3) / 1e12;
            const double cb_tf = flops / (cublas_ms * 1e-3) / 1e12;
            if (args.csv)
                printf("%d,%s,%d,%d,%d,1,%.6e,%d,%.6f,%.3f,%.2f,%.6f,%.3f,%.2f\n", e.id, e.name, c.M, c.N, c.K,
                       r.max_abs_err, r.num_nan, ms, tf, tf / args.peak * 100.0, cublas_ms, cb_tf, tf / cb_tf * 100.0);
            else
                printf("%-17s  %-14s  %-5s  %9.2e  %9.4f  %8.2f  %7.1f  %9.2f  %9.1f\n", name.c_str(), e.name, "PASS",
                       r.max_abs_err, ms, tf, tf / args.peak * 100.0, cb_tf, tf / cb_tf * 100.0);
            fflush(stdout);
        }
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
    }
    if (d_flush) cudaFree(d_flush);
    return any_fail ? 1 : 0;
}