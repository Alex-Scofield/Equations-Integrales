# Equations-Integrales
This repository hosts a project done during our second year of Masters' degree at Université Paris-Saclay.

Certain scripts may produce static files, such as plots of explicit or numerical solutions and convergence rates depending on parameters.

## Quick start

### Dependencies
* C++20 compiler (`g++` or `clang++`)
* **OpenMPI** & **FFTW3** & **Eigen** (with MPI support enabled)
* **Python 3** (`numpy`, `matplotlib`) for post-processing and animations

### Install dependencies 

* **macOS (Homebrew) :** `brew install open-mpi fftw eigen`
* **Ubuntu / Debian :** `sudo apt install g++ libopenmpi-dev libfftw3-dev libeigen3-dev`

### Build and run for BEM_CPP_LOW_RANK_MPI

```bash
# Compile with the provided Makefile
make

# Run in parallel on 4 MPI processes for exemple; if not specified (no -np Number then it's on all cpu)
mpirun -np 4 ./solver

# Plot with python
python3 plot.py
```

### Build and run for BEM_FFT

```bash
python3 bem_fft.py && python3 Scripts/plot_numerical.py
```

## Repository Structure

## BEM_FFT

This folder hold the 1st version of the solver that was made during the class, it use a Bondary Elements Method and we added FFT to solve the Neumann Trace in the case of the circle.

<p align="center">
  <img src="results/timing_complexity.png" alt="diff fft" width="650">
</p>

<p align="center">
  <img src="results/cplot_numerical_hdd.png" alt="diff fft" width="650">
</p>

<p align="center">
  <img src="results/compare_cpp_python.png" alt="diff fft" width="650">
</p>

## BEM_CPP_LOW_RANK_MPI

This folder is a latter version of the code in cpp, we use a low rank approximation along the Bondary Elements Method to solve the Helmholtz equation. 

We managed to get a 262144 degres of liberty and a 300x300 mesh size.
```bash
>>make clean && make && mpirun ./solver
rm -f *.o solver
mpicxx -O3 -std=c++20 -I/opt/homebrew/include -I/opt/homebrew/include/eigen3 -c main.cpp -o *.o
mpicxx *.o -L/opt/homebrew/lib -lfftw3 -o solver
rm -f *.o
Matrice prete a etre inversée
Matrice inversée
N = 262144 elements, grille 300x300
resolution (p+mesh) low rank: 8.14448 s
evaluation champ + csv : 451.705 s
temps total: 459.85s

```  
<p align="center">
  <img src="results/solution_cpp.png" alt="diff fft" width="650">
</p>

### Results

Png of the projet

### TPs

Histroy of TPs we made


