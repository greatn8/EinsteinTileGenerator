NVCC = nvcc
CXXFLAGS = -O3 -std=c++17 -arch=sm_80 --use_fast_math

TARGET = einstein_hunter_v3_fixed
SRC = einstein_hunter_v3_fixed.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET) --min 8 --max 14 --batch 131072 --gpu-iters 32 --cpu-checks 1000 --period 10 --nodes 200000 --patch-radius 42 --patch-trials 80 --out records_einstein_v3

hard: $(TARGET)
	./$(TARGET) \
	  --min 8 \
	  --max 18 \
	  --batch 1048576 \
	  --gpu-iters 64 \
	  --cpu-checks 3000 \
	  --period 12 \
	  --nodes 500000 \
	  --patch-radius 60 \
	  --patch-trials 120 \
	  --candidate-tiles 70 \
	  --strong-tiles 220 \
	  --out records_einstein_v3_hard

veryhard: $(TARGET)
	./$(TARGET) \
	  --min 8 \
	  --max 22 \
	  --batch 2097152 \
	  --gpu-iters 128 \
	  --cpu-checks 5000 \
	  --period 14 \
	  --nodes 1000000 \
	  --patch-radius 72 \
	  --patch-trials 160 \
	  --candidate-tiles 90 \
	  --strong-tiles 280 \
	  --out records_einstein_v3_veryhard

clean:
	rm -f $(TARGET)