#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <cuda_runtime.h>

typedef float DataType;

#define CUDA_CHECK(call) \
{ \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("CUDA Error: %s at %s:%d\n", cudaGetErrorString(error), __FILE__, __LINE__); \
        exit(1); \
    } \
}

__global__ void gemm(DataType *A, DataType *B, DataType *C, 
                     int numARows, int numAColumns, 
                     int numBRows, int numBColumns) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < numARows && col < numBColumns) {
        DataType sum = 0.0;
        for (int k = 0; k < numAColumns; k++) {
            sum += A[row * numAColumns + k] * B[k * numBColumns + col];
        }
        C[row * numBColumns + col] = sum;
    }
}

__global__ void tiled_gemm(DataType *A, DataType *B, DataType *C,
    int numARows, int numAColumns,
    int numBRows, int numBColumns,
    int tileDim /*T*/) {
extern __shared__ DataType shmem[];
DataType *As = shmem;
DataType *Bs = shmem + tileDim * tileDim;

int tx = threadIdx.x;
int ty = threadIdx.y;

int row = blockIdx.y * tileDim + ty;
int col = blockIdx.x * tileDim + tx;

DataType sum = 0.0f;

int K = numAColumns;

int numPhases = (K + tileDim - 1) / tileDim;

for (int ph = 0; ph < numPhases; ++ph) {
int Acol = ph * tileDim + tx;
int Brow = ph * tileDim + ty;

if (row < numARows && Acol < K) {
As[ty * tileDim + tx] = A[row * K + Acol];
} else {
As[ty * tileDim + tx] = 0.0f;
}

if (Brow < K && col < numBColumns) {
Bs[ty * tileDim + tx] = B[Brow * numBColumns + col];
} else {
Bs[ty * tileDim + tx] = 0.0f;
}

__syncthreads();

for (int k = 0; k < tileDim; ++k) {
sum += As[ty * tileDim + k] * Bs[k * tileDim + tx];
}

__syncthreads();
}

if (row < numARows && col < numBColumns) {
C[row * numBColumns + col] = sum;
}
}

void gemm_cpu(DataType *A, DataType *B, DataType *C,
             int numARows, int numAColumns,
             int numBRows, int numBColumns) {
    for (int i = 0; i < numARows; i++) {
        for (int j = 0; j < numBColumns; j++) {
            DataType sum = 0.0;
            for (int k = 0; k < numAColumns; k++) {
                sum += A[i * numAColumns + k] * B[k * numBColumns + j];
            }
            C[i * numBColumns + j] = sum;
        }
    }
}

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

bool verify_results(DataType *gpu_result, DataType *cpu_result, int size, float tolerance = 2*1e-2) {
    int errors = 0;
    for (int i = 0; i < size; i++) {
        float diff = abs(gpu_result[i] - cpu_result[i]);
        if (diff > tolerance) {
            errors++;
            if (errors < 10) {
                printf("Error at index %d: GPU %.6f, CPU %.6f, diff %.6f\n", 
                       i, gpu_result[i], cpu_result[i], diff);
            }
        }
    }
    return errors == 0;
}

void print_matrix_if_small(DataType *matrix, int rows, int cols) {
    if (rows <= 50 && cols <= 50) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                printf("%6.2f ", matrix[i * cols + j]);
            }
            printf("\n");
        }
    } else {
        printf("matrix too big to print cleanly (limit 50x50)\n");
    }
}

void run_test(int numARows, int numAColumns, int numBRows, int numBColumns) {
    
    printf("\n========================================\n");
    printf("Matrix A: (%d x %d), Matrix B: (%d x %d)\n", 
           numARows, numAColumns, numBRows, numBColumns);
    printf("========================================\n");
    
    int numCRows = numARows;
    int numCColumns = numBColumns;
    
    size_t sizeA = numARows * numAColumns * sizeof(DataType);
    size_t sizeB = numBRows * numBColumns * sizeof(DataType);
    size_t sizeC = numCRows * numCColumns * sizeof(DataType);
    
    DataType *hostA = (DataType*)malloc(sizeA);
    DataType *hostB = (DataType*)malloc(sizeB);
    DataType *hostC = (DataType*)malloc(sizeC);
    DataType *resultRef = (DataType*)malloc(sizeC);
    
    for (int i = 0; i < numARows * numAColumns; i++) {
        hostA[i] = (DataType)(rand() % 100) / 10.0f;
    }
    for (int i = 0; i < numBRows * numBColumns; i++) {
        hostB[i] = (DataType)(rand() % 100) / 10.0f;
    }
    
    printf("\nCPU reference result:\n");
    double cpu_start = get_time();
    gemm_cpu(hostA, hostB, resultRef, numARows, numAColumns, numBRows, numBColumns);
    double cpu_end = get_time();
    verify_results(resultRef, resultRef, numCRows * numCColumns);
    printf("CPU time: %.3f ms\n", (cpu_end - cpu_start) * 1000);
    
    DataType *deviceA, *deviceB, *deviceC;
    CUDA_CHECK(cudaMalloc(&deviceA, sizeA));
    CUDA_CHECK(cudaMalloc(&deviceB, sizeB));
    CUDA_CHECK(cudaMalloc(&deviceC, sizeC));
    
    CUDA_CHECK(cudaMemcpy(deviceA, hostA, sizeA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(deviceB, hostB, sizeB, cudaMemcpyHostToDevice));
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    printf("\nCUDA gemm result:\n");
    dim3 blockDim(16, 16);
    dim3 gridDim((numBColumns + blockDim.x - 1) / blockDim.x,
                 (numARows + blockDim.y - 1) / blockDim.y);
    
    cudaEventRecord(start);
    gemm<<<gridDim, blockDim>>>(deviceA, deviceB, deviceC, 
                                numARows, numAColumns, numBRows, numBColumns);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gemm_time;
    cudaEventElapsedTime(&gemm_time, start, stop);
    print_matrix_if_small(hostC, numCRows, numCColumns);
    printf("timing: %.3f ms\n", gemm_time);
    
    CUDA_CHECK(cudaMemcpy(hostC, deviceC, sizeC, cudaMemcpyDeviceToHost));
    
    if (verify_results(hostC, resultRef, numCRows * numCColumns)) {
        printf("Results match CPU ✓\n");
    } else {
        printf("Results verification FAILED!\n");
    }   
    
    int tileSizes[][2] = {{8, 8}, {16, 16}, {32, 32}};
    int numTileSizes = 3;
    
    for (int i = 0; i < numTileSizes; i++) {

        int tileDim = tileSizes[i][0];
    
        printf("\nCUDA tiled_gemm with tile [%d x %d] result:\n",
               tileDim, tileDim);
    
        dim3 tiledBlockDim(tileDim, tileDim);
        dim3 tiledGridDim((numBColumns + tileDim - 1) / tileDim,
                          (numARows + tileDim - 1) / tileDim);
    
        size_t sharedMemSize = 2 * tileDim * tileDim * sizeof(DataType);
    
        cudaEventRecord(start);
        tiled_gemm<<<tiledGridDim, tiledBlockDim, sharedMemSize>>>(
            deviceA, deviceB, deviceC,
            numARows, numAColumns, numBRows, numBColumns,
            tileDim
        );
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
    
        float tiled_time;
        cudaEventElapsedTime(&tiled_time, start, stop);
        print_matrix_if_small(hostC, numCRows, numCColumns);
        printf("Timing: %.3f ms\n", tiled_time);
    
        CUDA_CHECK(cudaMemcpy(hostC, deviceC, sizeC, cudaMemcpyDeviceToHost));
    
        if (verify_results(hostC, resultRef, numCRows * numCColumns)) {
            printf("Results match CPU ✓\n");
        } else {
            printf("Results verification FAILED!\n");
        }
    }    
    
    cudaFree(deviceA);
    cudaFree(deviceB);
    cudaFree(deviceC);
    free(hostA);
    free(hostB);
    free(hostC);
    free(resultRef);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Usage:\n");
        printf("  Square matrix:      %s <dimension>\n", argv[0]);
        printf("  Rectangular matrix: %s <numARows> <numAColumns> <numBRows> <numBColumns>\n", argv[0]);
        return 1;
    }
    
    if (argc == 2) {
        int dim = atoi(argv[1]);
        printf("Input matrix dim: %d\n", dim);
        run_test(dim, dim, dim, dim);
    } 
    else if (argc == 5) {
        int numARows = atoi(argv[1]);
        int numAColumns = atoi(argv[2]);
        int numBRows = atoi(argv[3]);
        int numBColumns = atoi(argv[4]);
        
        if (numAColumns != numBRows) {
            printf("Error: numAColumns (%d) must equal numBRows (%d)\n", 
                   numAColumns, numBRows);
            return 1;
        }
        
        run_test(numARows, numAColumns, numBRows, numBColumns);
    }
    else {
        printf("Error: Invalid number of arguments\n");
        printf("Usage:\n");
        printf("  Square matrix:      %s <dimension>\n", argv[0]);
        printf("  Rectangular matrix: %s <numARows> <numAColumns> <numBRows> <numBColumns>\n", argv[0]);
        return 1;
    }
    
    return 0;
}