import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import random
    import time
    from array import array

    import pycuda.autoinit
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule

    return SourceModule, array, cuda, random, time


@app.function
def gaussian_eliminate_cpu(A, b):
    n = len(A)
    A = [row.copy() for row in A]
    b = b.copy()

    for k in range(n - 1):
        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]

            for j in range(k, n):
                A[i][j] -= factor * A[k][j]

            b[i] -= factor * b[k]

    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        s = b[i]

        for j in range(i + 1, n):
            s -= A[i][j] * x[j]

        x[i] = s / A[i][i]

    return x


@app.cell
def _(SourceModule, array, cuda):
    kernel_code = """
    __global__ void eliminate(double *A, double *b, int n, int k) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i <= k || i >= n)
            return;

        double factor = A[i * n + k] / A[k * n + k];

        for (int j = k; j < n; j++)
            A[i * n + j] -= factor * A[k * n + j];

        b[i] -= factor * b[k];
    }
    """

    module = SourceModule(kernel_code)
    eliminate = module.get_function("eliminate")
    eliminate.prepare("PPii")

    def solve_gpu(A, b):
        n = len(A)

        A_flat = array("d", (v for row in A for v in row))
        b_flat = array("d", b)

        A_gpu = cuda.mem_alloc(len(A_flat) * A_flat.itemsize)
        b_gpu = cuda.mem_alloc(len(b_flat) * b_flat.itemsize)

        try:
            cuda.memcpy_htod(A_gpu, A_flat)
            cuda.memcpy_htod(b_gpu, b_flat)

            block = 256
            grid = (n + block - 1) // block

            for k in range(n - 1):
                eliminate.prepared_call(
                    (grid, 1),
                    (block, 1, 1),
                    int(A_gpu),
                    int(b_gpu),
                    n,
                    k,
                )

            cuda.Context.synchronize()

            cuda.memcpy_dtoh(A_flat, A_gpu)
            cuda.memcpy_dtoh(b_flat, b_gpu)

        finally:
            A_gpu.free()
            b_gpu.free()

        x = [0.0] * n

        for i in range(n - 1, -1, -1):
            s = b_flat[i]

            for j in range(i + 1, n):
                s -= A_flat[i * n + j] * x[j]

            x[i] = s / A_flat[i * n + i]

        return x

    return (solve_gpu,)


@app.cell
def _(random, time):
    def make_system(n, seed=42):
        rng = random.Random(seed)

        A = [
            [rng.uniform(-1, 1) for _ in range(n)]
            for _ in range(n)
        ]

        for i in range(n):
            A[i][i] += n

        b = [rng.uniform(-1, 1) for _ in range(n)]
        return A, b

    def residual(A, x, b):
        n = len(A)
        result = 0.0

        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n))
            result = max(result, abs(s - b[i]))

        return result

    def benchmark(func, A, b, repeat=3):
        func(A, b)

        times = []

        for _ in range(repeat):
            start = time.perf_counter()
            func(A, b)
            times.append(time.perf_counter() - start)

        return min(times)

    return benchmark, make_system, residual


@app.cell
def _(
    benchmark,
    gaussian_eliminate_cpu,
    make_system,
    residual,
    solve_gpu,
):
    sizes = [32, 64, 128, 256]

    print(f"{'N':>5} {'CPU, мс':>12} {'GPU, мс':>12} {'Ускорение':>12}")
    print("-" * 45)

    for n in sizes:
        A, b = make_system(n)

        cpu_time = benchmark(gaussian_eliminate_cpu, A, b)
        gpu_time = benchmark(solve_gpu, A, b)

        speedup = cpu_time / gpu_time

        print(
            f"{n:>5} "
            f"{cpu_time * 1000:>12.3f} "
            f"{gpu_time * 1000:>12.3f} "
            f"{speedup:>12.3f}"
        )

    A, b = make_system(6)

    x_cpu = gaussian_eliminate_cpu(A, b)
    x_gpu = solve_gpu(A, b)

    print("\nПроверка решения:")
    print(f"CPU: {residual(A, x_cpu, b):.3e}")
    print(f"GPU: {residual(A, x_gpu, b):.3e}")

