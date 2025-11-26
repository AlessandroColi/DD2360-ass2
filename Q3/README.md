This question was answered in Google Collab. To replicate, upload the notebook `ass2q3.apynb` to Collab and press run-all. The main code file is also submitted separately for easier readability, which can be compiled and executed as follows:
```
nvcc -arch=sm_75 -o tiled_gemm q3.cu
./tiled_gemm <numARows> <numAColumns> <numBRows> <numBColumns> \\ For any sized matrices
./tiled_gemm <dimension> \\ For 2 square matrices of the same size
```
