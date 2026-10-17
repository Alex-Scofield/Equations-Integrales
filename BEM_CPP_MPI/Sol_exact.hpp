#ifndef SOL_EXACT_HPP
#define SOL_EXACT_HPP
#include "Common.hpp"
#include "Mesh.hpp"

class Sol_exact{
    public:
    cplx trace_normale(
        double theta, 
        double k, 
        double a, 
        int degree
    );
        
    cplx onde_incidente(
        double a, 
        double theta, 
        double k
    );
    cplx p_explicit_hdd(
        double theta, 
        double k, 
        double a, 
        int degree
    );
    std::pair<std::vector<cplx>, std::vector<cplx>> coeff_explicit_hdd(
        int degree, 
        double a, 
        double k
    );
   cplx explicit_hdd(
    int degree, 
    double a, 
    double k, 
    double r, 
    double theta
    );
};
#endif