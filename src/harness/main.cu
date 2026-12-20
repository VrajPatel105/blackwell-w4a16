// Harness for the W4A16 kernels.
//
//   w4a16                              correctness only, every kernel, every case
//   w4a16 1                            correctness only, kernel id 1
//   w4a16 --list                       print "<id> <name>" for every kernel and exit (nothing runs on the GPU)
//   w4a16 --bench                      correctness, then timing of every kernel that passes
//   w4a16 --bench --case 4096x4096_1   one case only (a case is <K>x<N>_<M>)
//   w4a16 --csv                        --bench, machine-readable rows on stdout (progress on stderr)
//   w4a16 1 --profile 4096x14336_1     one launch only, for ncu / nsys
//   w4a16 --bench --ceiling 779        use this bandwidth ceiling (GB/s) instead of measuring it
//
// For each case: load the fixture, run the kernel on a NaN-poisoned output, compare
// against the oracle, and only if it passes, time it.
// Timing flushes L2 before every launch, so the number is DRAM bandwidth and not cache.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <cuda_fp16.h>
#include "io.cuh"
#include "kernels.cuh"
#include "utils.cuh"
#include "compare.cuh"
#include "bench.cuh"
#include "cublas_baseline.cuh"
using namespace std;

static const char* FIXTURE_ROOT = "fixtures";

// (K, N) of the Llama-3-8B linear layers, and the values of M. Must match oracle/make_fixtures.py.
static const vector<pair<int, int>> SHAPES = {{4096, 4096}, {4096, 1024}, {4096, 14336}, {14336, 4096}};
static const vector<int>            MS     = {1, 2, 4, 8, 16, 32, 64, 128, 17};

static vector<string> all_cases() {
    vector<string> cases;
    for (const auto& s : SHAPES)
        for (int m : MS)
            cases.push_back(to_string(s.first) + "x" + to_string(s.second) + "_" + to_string(m));
    return cases;
}

struct Args {
    int    kernel_id    = -1;    // -1 = all
    bool   bench        = false;
    bool   csv          = false;
    bool   list         = false;
    string case_name;            // empty = all cases
    string profile_case;         // not empty = single launch on this case
    double ceiling      = 0.0;   // GB/s, 0 = measure
};

static void usage(const char* prog) {
    fprintf(stderr,
        "usage: %s [kernel_id|all] [--list] [--bench] [--csv] [--case K x N _ M] [--profile CASE] [--ceiling GBps]\n"
        "  %s                                correctness only\n"
        "  %s --list                         kernel ids and names\n"
        "  %s --bench                        correctness + timing\n"
        "  %s --csv                          timing as CSV on stdout\n"
        "  %s 1 --profile 4096x14336_1       one launch of kernel 1, for ncu\n",
        prog, prog, prog, prog, prog, prog);
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const char* s = argv[i];
        if (strcmp(s, "--bench") == 0) {
            a.bench = true;
        } else if (strcmp(s, "--csv") == 0) {
            a.csv = true;
            a.bench = true;
        } else if (strcmp(s, "--list") == 0) {
            a.list = true;
        } else if (strcmp(s, "--case") == 0 && i + 1 < argc) {
            a.case_name = argv[++i];
        } else if (strcmp(s, "--profile") == 0 && i + 1 < argc) {
            a.profile_case = argv[++i];
        } else if (strcmp(s, "--ceiling") == 0 && i + 1 < argc) {
            a.ceiling = atof(argv[++i]);
        } else if (strcmp(s, "all") == 0) {
            a.kernel_id = -1;
        } else if (s[0] >= '0' && s[0] <= '9') {
            a.kernel_id = atoi(s);
        } else {
            usage(argv[0]);
            exit(EXIT_FAILURE);
        }
    }
    if (!a.profile_case.empty() && a.kernel_id < 0) {
        fprintf(stderr, "--profile needs a specific kernel id\n");
        exit(EXIT_FAILURE);
    }
    return a;
}

static int choose_iterations(float one_launch_ms) {
    constexpr float TARGET_MS = 200.0f;
    constexpr int   MIN_ITERS = 5;
    constexpr int   MAX_ITERS = 10000;
    if (one_launch_ms <= 0.0f) return MAX_ITERS;
    int iters = int(TARGET_MS / one_launch_ms);
    return max(MIN_ITERS, min(MAX_ITERS, iters));
}

static constexpr int WARMUP = 5;

static void print_header(bool csv) {
    if (csv) {
        printf("id,name,case,K,N,M,pass,max_abs_err,num_nan,ms,bytes,gb_per_s,ceiling_gb_per_s,pct_ceiling,cublas_ms,speedup\n");
    } else {
        printf("%-14s  %-22s  %-5s  %11s  %10s  %9s  %10s  %10s  %8s\n",
               "case", "kernel", "check", "max_abs_err", "ms", "GB/s", "% ceiling", "cuBLAS ms", "speedup");
    }
}

// timing columns are blank / "-" when the kernel failed its check
static void print_row(bool csv, const KernelEntry& e, const string& case_name, int K, int N, int M,
                      const CheckResult& r, float ms, double bytes, double gbps, double ceiling, double pct,
                      float cublas_ms, double speedup) {
    if (csv) {
        if (r.pass)
            printf("%d,%s,%s,%d,%d,%d,1,%.6e,%d,%.6f,%.0f,%.2f,%.2f,%.2f,%.6f,%.3f\n",
                   e.id, e.name, case_name.c_str(), K, N, M, r.max_abs_err, r.num_nan, ms, bytes, gbps, ceiling, pct,
                   cublas_ms, speedup);
        else
            printf("%d,%s,%s,%d,%d,%d,0,%.6e,%d,,,,%.2f,,,\n",
                   e.id, e.name, case_name.c_str(), K, N, M, r.max_abs_err, r.num_nan, ceiling);
        return;
    }
    if (r.pass)
        printf("%-14s  %-22s  %-5s  %11.2e  %10.5f  %9.1f  %10.2f  %10.5f  %7.2fx\n",
               case_name.c_str(), e.name, "PASS", r.max_abs_err, ms, gbps, pct, cublas_ms, speedup);
    else
        printf("%-14s  %-22s  %-5s  %11.2e  %10s  %9s  %10s  %10s  %8s\n",
               case_name.c_str(), e.name, "FAIL", r.max_abs_err, "-", "-", "-", "-", "-");
    fflush(stdout);
}

// one fixture on the device
struct DeviceCase {
    KernelInputs  in;
    vector<float> expected;
    vector<void*> allocations;
    double        bytes = 0.0;    // what the kernel has to move

    template <typename T>
    T* upload(const vector<T>& host) {
        T* d = nullptr;
        CUDA_CHECK(cudaMalloc((void**)&d, host.size() * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
        allocations.push_back(d);
        return d;
    }

    void make_output() {
        CUDA_CHECK(cudaMalloc((void**)&in.C, expected.size() * sizeof(half)));
        allocations.push_back(in.C);
    }

    // scratch for cross-block partial sums; allocated once per case, outside any timed region.
    // Poisoned with 0xFF (a NaN in fp32), so a partial that was never written shows up as NaN in C.
    void make_workspace(size_t bytes) {
        if (bytes == 0) return;
        CUDA_CHECK(cudaMalloc((void**)&in.workspace, bytes));
        CUDA_CHECK(cudaMemset(in.workspace, 0xFF, bytes));
        allocations.push_back(in.workspace);
    }

    void free_all() {
        for (void* p : allocations) cudaFree(p);
        allocations.clear();
    }
};

static size_t workspace_for(const KernelEntry& e, const KernelInputs& in) {
    return e.workspace_bytes ? e.workspace_bytes(in.M, in.K, in.N) : 0;
}

static DeviceCase load_case(const string& case_name) {
    Fixture f = load_fixture(FIXTURE_ROOT, case_name);

    DeviceCase c;
    c.in.W     = c.upload(f.W);
    c.in.A     = c.upload(f.A);
    c.in.scale = c.upload(f.scales);
    c.in.M     = f.M;
    c.in.N     = f.N;
    c.in.K     = f.K;
    c.expected = f.expected;

    // packed weights (4 bits each), fp16 scales, A in, C out
    c.bytes = 0.5 * double(f.K) * f.N
            + double(f.K / f.group_size) * f.N * sizeof(half)
            + double(f.M) * f.K * sizeof(half)
            + double(f.M) * f.N * sizeof(half);

    c.make_output();
    return c;
}

int main(int argc, char** argv) {

    const Args args = parse_args(argc, argv);

    // --list: nothing else runs
    if (args.list) {
        for (int i = 0; i < NUM_KERNELS; ++i)
            printf("%d %s\n", KERNELS[i].id, KERNELS[i].name);
        return 0;
    }

    vector<string> cases = all_cases();
    if (!args.case_name.empty())    cases = {args.case_name};
    if (!args.profile_case.empty()) cases = {args.profile_case};

    // profile mode: exactly one launch, nothing else (for ncu)
    if (!args.profile_case.empty()) {
        const KernelEntry* entry = nullptr;
        for (int i = 0; i < NUM_KERNELS; ++i)
            if (KERNELS[i].id == args.kernel_id) entry = &KERNELS[i];
        if (!entry) {
            fprintf(stderr, "no kernel with id %d\n", args.kernel_id);
            return 1;
        }

        DeviceCase c = load_case(cases[0]);
        c.make_workspace(workspace_for(*entry, c.in));
        CUDA_CHECK(cudaMemset(c.in.C, 0xFF, c.expected.size() * sizeof(half)));

        fprintf(stderr, "profiling %s on %s (single launch)\n", entry->name, cases[0].c_str());
        entry->fn(c.in, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        c.free_all();
        return 0;
    }

    // bandwidth ceiling and L2 flush buffer (bench mode only)
    double ceiling = args.ceiling;
    void*  d_flush = nullptr;
    size_t flush_bytes = 0;
    if (args.bench) {
        if (ceiling <= 0.0) {
            ceiling = measure_bandwidth_ceiling();
            fprintf(stderr, "bandwidth ceiling: %.1f GB/s (measured, device-to-device copy)\n", ceiling);
        } else {
            fprintf(stderr, "bandwidth ceiling: %.1f GB/s (given)\n", ceiling);
        }

        int dev = 0, l2_bytes = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
        flush_bytes = max<size_t>(2 * size_t(l2_bytes), size_t(64) << 20);
        CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
        fprintf(stderr, "L2 flush buffer: %.0f MiB (L2 is %.0f MiB)\n",
                flush_bytes / 1048576.0, l2_bytes / 1048576.0);

        print_header(args.csv);
    }

    bool any_fail = false;

    for (const string& case_name : cases) {

        for (int i = 0; i < NUM_KERNELS; ++i) {
            const KernelEntry& e = KERNELS[i];
            if (args.kernel_id >= 0 && e.id != args.kernel_id) continue;

            DeviceCase c = load_case(case_name);
            c.make_workspace(workspace_for(e, c.in));
            const int M = c.in.M, N = c.in.N, K = c.in.K;
            const size_t out_bytes = c.expected.size() * sizeof(half);
            vector<half> h_out(c.expected.size());

            auto run_kernel = [&]() {
                e.fn(c.in, 0);
            };

            // poison the output, run once, check against the oracle
            CUDA_CHECK(cudaMemset(c.in.C, 0xFF, out_bytes));
            run_kernel();
            CUDA_CHECK(cudaGetLastError());          // a bad launch configuration shows up here, not as silent NaNs
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), c.in.C, out_bytes, cudaMemcpyDeviceToHost));

            const CheckResult r = compare(h_out, c.expected);
            if (!r.pass) any_fail = true;

            if (!args.bench) {
                printf("%s: %s  max_err=%g  nan=%d  [%s]\n",
                       case_name.c_str(), r.pass ? "PASS" : "FAIL", r.max_abs_err, r.num_nan, e.name);
            } else if (!r.pass) {
                print_row(args.csv, e, case_name, K, N, M, r, 0.0f, 0.0, 0.0, ceiling, 0.0, 0.0f, 0.0);
            } else {
                auto flush_l2 = [&]() {
                    CUDA_CHECK(cudaMemsetAsync(d_flush, 0, flush_bytes, 0));
                };

                const float est_ms = time_kernels(run_kernel, 1, 1, flush_l2);
                const float ms = time_kernels(run_kernel, WARMUP, choose_iterations(est_ms), flush_l2);
                const double gbps = c.bytes / (ms / 1e3) / 1e9;
                const double pct  = gbps / ceiling * 100.0;

                // cuBLAS FP16 baseline on the same shape, timed the same way (same L2 flush, same iteration rule)
                CublasBaseline cb;
                cb.init(M, N, K);
                auto run_cublas = [&]() { cb.run(c.in.A); };
                const float cb_est = time_kernels(run_cublas, 1, 1, flush_l2);
                const float cublas_ms = time_kernels(run_cublas, WARMUP, choose_iterations(cb_est), flush_l2);
                CUDA_CHECK(cudaDeviceSynchronize());
                cb.destroy();
                const double speedup = cublas_ms / ms;   // above 1 means your kernel is faster

                print_row(args.csv, e, case_name, K, N, M, r, ms, c.bytes, gbps, ceiling, pct, cublas_ms, speedup);
            }

            c.free_all();
        }
    }

    if (d_flush) cudaFree(d_flush);
    return any_fail ? 1 : 0;
}