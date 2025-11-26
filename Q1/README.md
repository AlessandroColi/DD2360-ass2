This question was answered in Google Collab. To replicate, upload the notebook `ass2q1.apynb` to Collab and press run-all. The main code file is also submitted separately for easier readability, which can be compiled and executed as follows:
```
nvcc -arch=sm_75 -o histogram q1.cu
./histogram <input_length> <distribution>
```
