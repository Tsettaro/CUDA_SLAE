import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import time
    import random
    from array import array

    import pycuda.autoinit
    import pycuda.driver as cuda
    from pycuda.compiler import SourceModule

    return SourceModule, array, cuda, random, time


@app.function
def gaussian_eliminate_cpu(A, b):
    """
    A — список списков (n x n), b — список (n).
    Возвращает список x (n).
    """
    n = len(A)
    A = [row[:] for row in A]
    b = b[:]

    # Прямой ход
    for k in range(n - 1):
        pivot = A[k][k]
        for i in range(k + 1, n):
            factor = A[i][k] / pivot
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]

    # Обратная подстановка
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
    __global__ void gaussian_eliminate(double *A, double *b, int n, int k) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row <= k || row >= n) return;
        double factor = A[row * n + k] / A[k * n + k];
        for (int j = k; j < n; j++) {
            A[row * n + j] -= factor * A[k * n + j];
        }
        b[row] -= factor * b[k];
    }
    """

    mod = SourceModule(kernel_code)
    gaussian_eliminate_gpu_kernel = mod.get_function("gaussian_eliminate")
    gaussian_eliminate_gpu_kernel.prepare("PPii")


    def solve_gpu(A, b):
        """
        Решение СЛАУ на GPU через PyCUDA.
        A, b — списки Python (float). Возвращает список x.
        Внутри используется float32.
        """
        n = len(A)

        A_flat = array('d', (A[i][j] for i in range(n) for j in range(n)))
        b_arr = array('d', b)

        A_gpu = cuda.mem_alloc(A_flat.itemsize * len(A_flat))
        b_gpu = cuda.mem_alloc(b_arr.itemsize * len(b_arr))

        try:
            cuda.memcpy_htod(A_gpu, A_flat)
            cuda.memcpy_htod(b_gpu, b_arr)

            block_size = 256
            grid_size = (n + block_size - 1) // block_size
            for k in range(n - 1):
                gaussian_eliminate_gpu_kernel.prepared_call(
                    (grid_size, 1), (block_size, 1, 1),
                    int(A_gpu), int(b_gpu), n, k
                )

            cuda.Context.synchronize()

            A_host = array('d', [0.0] * (n * n))
            b_host = array('d', [0.0] * n)
            cuda.memcpy_dtoh(A_host, A_gpu)
            cuda.memcpy_dtoh(b_host, b_gpu)
        finally:
            A_gpu.free()
            b_gpu.free()

        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = b_host[i]
            for j in range(i + 1, n):
                s -= A_host[i * n + j] * x[j]
            x[i] = s / A_host[i * n + i]
        return x

    return (solve_gpu,)


@app.cell
def _(random, time):
    def residual(A, x, b):
        """Максимальная невязка ||A x - b||_inf."""
        n = len(A)
        max_r = 0.0
        for i in range(n):
            s = 0.0
            for j in range(n):
                s += A[i][j] * x[j]
            r = abs(s - b[i])
            if r > max_r:
                max_r = r
        return max_r
    
    def make_system(n, seed=42):
        """Генерирует диагонально доминирующую систему (A, b)."""
        random.seed(seed)
        A = [[random.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            A[i][i] += n  # диагональное доминирование
        b = [random.uniform(-1, 1) for _ in range(n)]
        return A, b


    def benchmark(func, *args, repeat=3, warmup=1):
        """Минимальное время выполнения среди repeat запусков после warmup."""
        for _ in range(warmup):
            func(*args)
        best = float("inf")
        for _ in range(repeat):
            t0 = time.perf_counter()
            func(*args)
            dt = time.perf_counter() - t0
            if dt < best:
                best = dt
        return best

    return benchmark, make_system, residual


@app.cell
def _(benchmark, make_system, residual, solve_gpu):
    sizes = [32, 64, 128, 256]

    print(f"{'n':>5} | {'CPU (ms)':>16} | {'GPU (ms)':>16} | {'CPU/GPU':>10}")
    print("-" * 60)

    for n in sizes:
        A, b = make_system(n)

        t_cpu = benchmark(gaussian_eliminate_cpu, A, b, repeat=3)
        t_gpu = benchmark(solve_gpu, A, b, repeat=3)
        ratio = t_cpu / t_gpu if t_gpu > 0 else float("nan")

        print(f"{n:>5} | {t_cpu * 1000:>16.2f} | {t_gpu * 1000:>16.2f} | {ratio:>10.2f}")

    n = 6
    A, b = make_system(n)
    x_cpu = gaussian_eliminate_cpu(A, b)
    x_gpu = solve_gpu(A, b)

    print(f"\nПроверка (n={n}):")
    print(f"  Невязка CPU: {residual(A, x_cpu, b):.2e}")
    print(f"  Невязка GPU: {residual(A, x_gpu, b):.2e}")


if __name__ == "__main__":
    app.run()
