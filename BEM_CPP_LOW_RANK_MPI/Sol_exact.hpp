#ifndef SOL_EXACT_HPP
#define SOL_EXACT_HPP
#include "Common.hpp"
#include <boost/math/special_functions/hankel.hpp>

//////////////////////////////////////////////////////
/////////////////// SOLUTION EXPLICITE ///////////////
//////////////////////////////////////////////////////

class Sol_exact{
    public:
    cplx trace_normale(double theta, double k, double a, int degree){
        cplx q=0;
        for (int n=-degree; n<degree+1;n++){
            cplx coeff=-std::pow((-1i),n)* boost::math::cyl_bessel_j(n, k*a)/boost::math::cyl_hankel_1(n, k*a)*(k/2)*(boost::math::cyl_hankel_1(n-1,k*a)-boost::math::cyl_hankel_1(n+1, k*a));
            q+= coeff*std::exp(1i*static_cast<double>(n)*theta);
        }
        return q;
    }
        
    cplx onde_incidente(double a, double theta, double k){
        return std::exp(-1i*k*a*std::cos(theta));
    }

    cplx p_explicit_hdd(double theta, double k, double a, int degree){
        return -trace_normale(theta, k, a, degree)+1i*k*std::cos(theta)*onde_incidente(a, theta, k);
    }

    std::pair<std::vector<cplx>, std::vector<cplx>> coeff_explicit_hdd(int degree, double a, double k){
        std::vector<cplx> coeff_pos(degree+1);
        std::vector<cplx> coeff_neg(degree+1);
        for (int i=0; i<degree+1; i++){
            if (i==0){
                cplx Hp= boost::math::cyl_hankel_1(i, k*a);
                cplx Jp= boost::math::cyl_bessel_j(i, k*a);
                coeff_pos[i]=-std::pow((-1i),i)*Jp/Hp;
            }
            else{
                cplx Hp= boost::math::cyl_hankel_1(i, k*a);
                cplx Jp= boost::math::cyl_bessel_j(i, k*a);
                cplx Hn= boost::math::cyl_hankel_1(-i, k*a);
                cplx Jn= boost::math::cyl_bessel_j(-i, k*a);
                coeff_pos[i]=-std::pow((-1i),i)*Jp/Hp;
                coeff_neg[i]=-std::pow((-1i),-i)*Jn/Hn;
            }
        }
        return {coeff_pos, coeff_neg};
    }

   cplx explicit_hdd(int degree, double a, double k, double r, double theta){
        const double ka = k*a, kr = k*r;
        cplx sol = 0.0;
        for (int m = 0; m <= degree; ++m){
            const cplx c = std::polar(1.0, -m*std::numbers::pi/2)          // (-i)^m
            * boost::math::cyl_bessel_j(m, ka) / boost::math::cyl_hankel_1(m, ka)
            * boost::math::cyl_hankel_1(m, kr);
            sol -= (m == 0 ? 1.0 : 2.0*std::cos(m*theta)) * c;
        }
        return sol;
    }
};

#endif