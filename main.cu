#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N 256

__global__ void gauss_step(float *A, float *b, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row <= k || row >= n) return;

    float factor = A[row * n + k] / A[k * n + k];
    for (int j = k; j < n; j++)
        A[row * n + j] -= factor * A[k * n + j];
    b[row] -= factor * b[k];
}

int main() {
    int n = N;
    size_t mat = n * n * sizeof(float);
    size_t vec = n * sizeof(float);

    float *A = (float*)malloc(mat), *b = (float*)malloc(vec), *x = (float*)malloc(vec);
    float *A_orig = (float*)malloc(mat), *b_orig = (float*)malloc(vec);

    srand(42);
    for (int i = 0; i < n * n; i++)
        A[i] = rand() / (float)RAND_MAX * 2 - 1;
    for (int i = 0; i < n; i++) {
        A[i * n + i] += n;
        b[i] = rand() / (float)RAND_MAX * 2 - 1;
    }
    memcpy(A_orig, A, mat);
    memcpy(b_orig, b, vec);

    float *Ad, *bd;
    cudaMalloc(&Ad, mat);
    cudaMalloc(&bd, vec);
    cudaMemcpy(Ad, A, mat, cudaMemcpyHostToDevice);
    cudaMemcpy(bd, b, vec, cudaMemcpyHostToDevice);

    int block = 256, grid = (n + block - 1) / block;

    for (int k = 0; k < n - 1; k++)
        gauss_step<<<grid, block>>>(Ad, bd, n, k);
    cudaDeviceSynchronize();

    cudaMemcpy(A, Ad, mat, cudaMemcpyDeviceToHost);
    cudaMemcpy(b, bd, vec, cudaMemcpyDeviceToHost);

    for (int i = n - 1; i >= 0; i--) {
        float s = b[i];
        for (int j = i + 1; j < n; j++) s -= A[i * n + j] * x[j];
        x[i] = s / A[i * n + i];
    }

    float norm = 0;
    for (int i = 0; i < n; i++) {
        float s = 0;
        for (int j = 0; j < n; j++) s += A_orig[i * n + j] * x[j];
        float r = fabsf(s - b_orig[i]);
        if (r > norm) norm = r;
    }

    printf("x[0]=%f, norm=%.2e\n", x[0], norm);

    cudaFree(Ad); cudaFree(bd);
    free(A); free(b); free(x);
    free(A_orig); free(b_orig);
}