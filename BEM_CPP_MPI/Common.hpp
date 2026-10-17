#ifndef HEADERS_HPP
#define HEADERS_HPP

#include <iostream>
#include <cmath>
#include <numbers>
#include <vector>
#include <fftw3.h>
#include <complex>
#include <chrono> 
#include <fstream>
#include <numeric>
#include <functional>
#include <Eigen/Dense>
#include <boost/math/special_functions/hankel.hpp>
#include <algorithm>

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

const int nq=5;
const double k=5;
const double R=1.0;
const int mesh_size=8192;
const int explicite_degree= 8;
const cplx GAMMA_EULER = 0.5772156649;
const int resolution= 150;
const double lo = -10.0, hi = 10.0;


#endif /* HEADERS_HPP */
