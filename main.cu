#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

#define N 256
#define TAU 0.005f

__global__ void step(float *A, float *b, float *x, float *F, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float s = 0;
    for (int j = 0; j < n; j++)
	s += A[i * n + j] * x[j];

    F[i] = s - b[i];       // невязка
    x[i] -= TAU * F[i];    // шаг простой итерации
}

int main() {
    int n = N;
    size_t mat = n * n * sizeof(float);
    size_t vec = n * sizeof(float);

    float *A = (float*)malloc(mat), *b = (float*)malloc(vec), *x = (float*)malloc(vec);
    float *F = (float*)malloc(vec);
    srand(42);
    for (int i = 0; i < n * n; i++) 
	A[i] = rand() / (float)RAND_MAX * 2 - 1;

    for (int i = 0; i < n; i++) { 
	A[i * n + i] += n; b[i] = rand() / (float)RAND_MAX * 2 - 1;
	x[i] = 0;
    }

    float *Ad, *bd, *xd, *Fd;
    cudaMalloc(&Ad, mat); cudaMalloc(&bd, vec);
    cudaMalloc(&xd, vec); cudaMalloc(&Fd, vec);
    cudaMemcpy(Ad, A, mat, cudaMemcpyHostToDevice);
    cudaMemcpy(bd, b, vec, cudaMemcpyHostToDevice);
    cudaMemcpy(xd, x, vec, cudaMemcpyHostToDevice);

    int block = 256, grid = (n + block - 1) / block;

    for (int iter = 0; iter < 5000; iter++) {
        step<<<grid, block>>>(Ad, bd, xd, Fd, n);
        cudaDeviceSynchronize();
        cudaMemcpy(F, Fd, vec, cudaMemcpyDeviceToHost);
        float norm = 0;
        for (int i = 0; i < n; i++) 
		if (fabsf(F[i]) > norm) norm = fabsf(F[i]);
        if (norm < 1e-5f) { printf("iter=%d, norm=%.2e\n", iter, norm); break; }
    }

    cudaMemcpy(x, xd, vec, cudaMemcpyDeviceToHost);
    printf("x[0]=%f\n", x[0]);

    cudaFree(Ad); cudaFree(bd); cudaFree(xd); cudaFree(Fd);
    free(A); free(b); free(x); free(F);
    return 0;
}
