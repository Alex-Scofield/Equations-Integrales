#ifndef HEADERS_HPP
#define HEADERS_HPP

#include <iostream>
#include <cmath>
#include <numbers>
#include <vector>
#include <complex>
#include <chrono> 
#include <fstream>
#include <numeric>
#include <functional>
#include <algorithm>
#include <mpi.h>
#include <Eigen/Dense>

using namespace std;
using namespace std::literals::complex_literals;

//////////////////////////////////////////////////////
////////////////// SPECIAL TYPE //////////////////////
//////////////////////////////////////////////////////

using Point = std::array<double, 2>;
using cplx  = std::complex<double>;
struct Segment { Point a, b; };

//////////////////////////////////////////////////////
/////////////////// VARIABLES ////////////////////////
//////////////////////////////////////////////////////

namespace variables
{
    inline constexpr int nq = 3;
    inline constexpr double k = 5.0;
    inline constexpr double R = 1.0;
    inline constexpr int mesh_size = 262144;
    inline constexpr int explicite_degree = 8;
    inline constexpr cplx GAMMA_EULER = 0.5772156649;
    inline constexpr int resolution = 150;
    inline constexpr double lo = -10.0;
    inline constexpr double hi = 10.0;
}

#endif /* HEADERS_HPP */
