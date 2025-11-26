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
                          int tileX, int tileY) {
    extern __shared__ DataType shared_mem[];
    DataType *tileA = shared_mem;
    DataType *tileB = shared_mem + tileY * tileX;
    
    int row = blockIdx.y * tileY + threadIdx.y;
    int col = blockIdx.x * tileX + threadIdx.x;
    
    DataType sum = 0.0;
    
    int numTiles = (numAColumns + tileX - 1) / tileX;
    
    for (int t = 0; t < numTiles; t++) {
        int tileRow = threadIdx.y;
        int tileCol = threadIdx.x;
        int globalRow = blockIdx.y * tileY + tileRow;
        int globalCol = t * tileX + tileCol;
        
        if (globalRow < numARows && globalCol < numAColumns) {
            tileA[tileRow * tileX + tileCol] = A[globalRow * numAColumns + globalCol];
        } else {
            tileA[tileRow * tileX + tileCol] = 0.0;
        }
        
        globalRow = t * tileX + tileRow;
        globalCol = blockIdx.x * tileX + tileCol;
        
        if (globalRow < numBRows && globalCol < numBColumns) {
            tileB[tileRow * tileX + tileCol] = B[globalRow * numBColumns + globalCol];
        } else {
            tileB[tileRow * tileX + tileCol] = 0.0;
        }
        
        __syncthreads();
        
        if (row < numARows && col < numBColumns) {
            for (int k = 0; k < tileX; k++) {
                sum += tileA[threadIdx.y * tileX + k] * tileB[k * tileX + threadIdx.x];
            }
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

bool verify_results(DataType *gpu_result, DataType *cpu_result, int size, float tolerance = 1e-3) {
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

int main(int argc, char **argv) {
    if (argc != 2) {
        printf("Usage: %s <matrix_dimension>\n", argv[0]);
        return 1;
    }
    
    int dim = atoi(argv[1]);
    printf("Input matrix dim: %d\n", dim);
    
    int numARows = dim;
    int numAColumns = dim;
    int numBRows = dim;
    int numBColumns = dim;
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
    
    printf("CPU reference result:\n");
    double cpu_start = get_time();
    gemm_cpu(hostA, hostB, resultRef, numARows, numAColumns, numBRows, numBColumns);
    double cpu_end = get_time();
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
    printf("timing: %.3f ms\n", gemm_time);
    
    CUDA_CHECK(cudaMemcpy(hostC, deviceC, sizeC, cudaMemcpyDeviceToHost));
    if (verify_results(hostC, resultRef, numCRows * numCColumns)) {
        printf("Results verified successfully!\n");
    } else {
        printf("Results verification FAILED!\n");
    }
    
    int tileSizes[][2] = {{4, 4}, {8, 8}, {16, 16}, {32, 32}};
    int numTileSizes = 4;
    
    for (int i = 0; i < numTileSizes; i++) {
        int tileX = tileSizes[i][0];
        int tileY = tileSizes[i][1];
        
        printf("\nCUDA tiled_gemm with tile [%d, %d] result:\n", tileX, tileY);
        
        dim3 tiledBlockDim(tileX, tileY);
        dim3 tiledGridDim((numBColumns + tileX - 1) / tileX,
                         (numARows + tileY - 1) / tileY);
        
        size_t sharedMemSize = 2 * tileX * tileY * sizeof(DataType);
        
        cudaEventRecord(start);
        tiled_gemm<<<tiledGridDim, tiledBlockDim, sharedMemSize>>>(
            deviceA, deviceB, deviceC,
            numARows, numAColumns, numBRows, numBColumns,
            tileX, tileY);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float tiled_time;
        cudaEventElapsedTime(&tiled_time, start, stop);
        printf("timing: %.3f ms\n", tiled_time);
        
        CUDA_CHECK(cudaMemcpy(hostC, deviceC, sizeC, cudaMemcpyDeviceToHost));
        if (verify_results(hostC, resultRef, numCRows * numCColumns)) {
            printf("Results verified successfully!\n");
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
    
    return 0;
}
