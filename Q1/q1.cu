#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <random>

#define NUM_BINS 4096
#define BLOCK_SIZE 256
#define MAX_COUNT 127

#define CUDA_CHECK(call) \
{ \
    cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("CUDA Error: %s at %s:%d\n", cudaGetErrorString(error), __FILE__, __LINE__); \
        exit(1); \
    } \
}

__global__ void histogram_kernel(unsigned int *input, unsigned int *bins,
                                 unsigned int num_elements,
                                 unsigned int num_bins) {
    
    extern __shared__ unsigned int shared_histogram[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int i = tid; i < num_bins; i += blockDim.x) {
        shared_histogram[i] = 0;
    }
    __syncthreads();
    
    for (int i = gid; i < num_elements; i += gridDim.x * blockDim.x) {
        unsigned int element = input[i];
        if (element < num_bins) {
            atomicAdd(&shared_histogram[element], 1);
        }
    }
    __syncthreads();
    
    for (int i = tid; i < num_bins; i += blockDim.x) {
        if (shared_histogram[i] > 0) {
            atomicAdd(&bins[i], shared_histogram[i]);
        }
    }
}

__global__ void convert_kernel(unsigned int *bins, unsigned int num_bins) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    for (int i = tid; i < num_bins; i += gridDim.x * blockDim.x) {
        if (bins[i] > MAX_COUNT) {
            bins[i] = MAX_COUNT;
        }
    }
}

void histogram_cpu(unsigned int *input, unsigned int *bins, 
                   unsigned int num_elements, unsigned int num_bins) {
    for (int i = 0; i < num_elements; i++) {
        if (input[i] < num_bins) {
            bins[input[i]]++;
        }
    }
    
    for (int i = 0; i < num_bins; i++) {
        if (bins[i] > MAX_COUNT) {
            bins[i] = MAX_COUNT;
        }
    }
}

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main(int argc, char **argv) {
    
    if (argc != 3) {
        printf("Usage: %s <input_length> <distribution>\n", argv[0]);
        return 1;
    }
    
    int inputLength = atoi(argv[1]);
    printf("The input length is %d\n", inputLength);
    
    unsigned int *hostInput;
    unsigned int *hostBins;
    unsigned int *resultRef;
    unsigned int *deviceInput;
    unsigned int *deviceBins;

    hostInput = (unsigned int*)malloc(inputLength * sizeof(unsigned int));
    hostBins = (unsigned int*)malloc(NUM_BINS * sizeof(unsigned int));
    resultRef = (unsigned int*)malloc(NUM_BINS * sizeof(unsigned int));

    const char *dist = "uniform";
    if (argc >= 3) {
        dist = argv[2];
    }

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<unsigned int> uniform_dis(0, NUM_BINS - 1);

    double mu = NUM_BINS / 2.0;
    double sigma = NUM_BINS / 16.0;
    std::normal_distribution<double> normal_dis(mu, sigma);

    if (strcmp(dist, "normal") == 0) {
        for (int i = 0; i < inputLength; i++) {
            int v = (int) std::round(normal_dis(gen));
            if (v < 0) v = 0;
            if (v >= NUM_BINS) v = NUM_BINS - 1;
            hostInput[i] = (unsigned int)v;
        }
        printf("Using normal distribution (mu=%.1f, sigma=%.1f)\n", mu, sigma);
    } else {
        for (int i = 0; i < inputLength; i++) {
            hostInput[i] = uniform_dis(gen);
        }
        printf("Using uniform distribution\n");
    }

    memset(resultRef, 0, NUM_BINS * sizeof(unsigned int));
    
    double cpu_start = get_time();
    histogram_cpu(hostInput, resultRef, inputLength, NUM_BINS);
    double cpu_end = get_time();
    printf("CPU time: %f ms\n", (cpu_end - cpu_start) * 1000);

    CUDA_CHECK(cudaMalloc(&deviceInput, inputLength * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&deviceBins, NUM_BINS * sizeof(unsigned int)));

    CUDA_CHECK(cudaMemcpy(deviceInput, hostInput, inputLength * sizeof(unsigned int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(deviceBins, 0, NUM_BINS * sizeof(unsigned int)));

    int numBlocks = (inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (numBlocks > 65536) numBlocks = 65536;
    
    printf("Launching kernel with %d blocks, %d threads per block\n", numBlocks, BLOCK_SIZE);
    printf("Shared memory per block: %lu bytes\n", NUM_BINS * sizeof(unsigned int));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    
    histogram_kernel<<<numBlocks, BLOCK_SIZE, NUM_BINS * sizeof(unsigned int)>>>(
        deviceInput, deviceBins, inputLength, NUM_BINS);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    int convertBlocks = (NUM_BINS + BLOCK_SIZE - 1) / BLOCK_SIZE;
    convert_kernel<<<convertBlocks, BLOCK_SIZE>>>(deviceBins, NUM_BINS);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, start, stop);
    printf("GPU time: %f ms\n", gpu_time);

    memset(hostBins, 0, NUM_BINS * sizeof(unsigned int));
    CUDA_CHECK(cudaMemcpy(hostBins, deviceBins, NUM_BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < NUM_BINS; i++) {
        if (hostBins[i] != resultRef[i]) {
            errors++;
            if (errors < 10) {
                printf("Error at bin %d: GPU %d, CPU %d\n", i, hostBins[i], resultRef[i]);
            }
        }
    }
    
    if (errors == 0) {
        printf("Results verified successfully!\n");
    } else {
        printf("Found %d errors!\n", errors);
    }

    unsigned int total_count = 0;
    unsigned int saturated_bins = 0;
    for (int i = 0; i < NUM_BINS; i++) {
        total_count += hostBins[i];
        if (hostBins[i] == MAX_COUNT) {
            saturated_bins++;
        }
    }
    printf("Total count: %u, Saturated bins: %u\n", total_count, saturated_bins);

    char outname[256];
    snprintf(outname, sizeof(outname), "hist_%s_N%d.txt", dist, inputLength);
    FILE* fout = fopen(outname, "w");

    if (!fout) {
        printf("Error opening output file!\n");
    } else {
        for (int i = 0; i < NUM_BINS; i++) {
            fprintf(fout, "%u\n", hostBins[i]);
        }
        fclose(fout);
        printf("Histogram written to %s\n", outname);
    }

    cudaFree(deviceInput);
    cudaFree(deviceBins);
    free(hostInput);
    free(hostBins);
    free(resultRef);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
