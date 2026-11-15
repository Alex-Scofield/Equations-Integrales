#ifndef QUADRATURE_HPP
#define QUADRATURE_HPP
#include "Common.hpp"
#include "Kernel.hpp"

class Quadrature {
private:
    int nq;
    std::vector<double> roots;
    std::vector<double> weights;

    void gauss_legendre() {
        roots.resize(nq); weights.resize(nq);
        const double pi = std::acos(-1.0);
        for (int i = 0; i < (nq + 1) / 2; ++i) {
            double x = std::cos(pi * (i + 0.75) / (nq + 0.5));   // estimation initiale
            double dp = 0.0;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1.0, p1 = x;                          // P_0, P_1
                for (int k = 2; k <= nq; ++k) {                   // récurrence de Legendre
                    double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                    p0 = p1; p1 = p2;
                }
                // p1 = P_nq(x), p0 = P_{nq-1}(x)
                dp = nq * (x * p1 - p0) / (x * x - 1.0);          // P'_nq(x)
                double dx = p1 / dp;
                x -= dx;
                if (std::abs(dx) < 1e-15) break;
            }
            roots[i] = -x;
            roots[nq - 1 - i] = x;
            weights[i] = weights[nq - 1 - i] = 2.0 / ((1.0 - x * x) * dp * dp);
        }
    }
public:
    // Constructeur
    explicit Quadrature(int order) : nq(order){
        if (order <= 0) {
            throw std::invalid_argument("L'ordre de quadrature doit etre positif");
        }
        gauss_legendre();
    }
    //Approximate integral of f over the line segment joining a to b by Gauss Legendre qudrature of degree n
    cplx segment_quadrature(const std::function<cplx(const Point&)> &f,const  Point &a,const Point &b)const{
        const Point a_plus_b {(a[0]+b[0])/2, (a[1]+b[1])/2};
        const Point a_moins_b {(b[0]-a[0])/2, (b[1]-a[1])/2};
        const double jac= std::sqrt((a_moins_b[0])*(a_moins_b[0]) + (a_moins_b[1])*(a_moins_b[1]));
        std::complex<double> sum=0.0;
        for (int k=0; k<nq; k++){
            const std::array<double, 2> interpolation_points {a_plus_b[0]+a_moins_b[0]*roots[k], a_plus_b[1]+a_moins_b[1]*roots[k]};
            sum+= weights[k]*f(interpolation_points);
        }
        return sum*jac;
    }
    cplx green_segment_quadrature(const Point &x, const Point &a, const Point &b)const{
        const Point a_plus_b {(a[0]+b[0])/2, (a[1]+b[1])/2};
        const Point a_moins_b {(b[0]-a[0])/2, (b[1]-a[1])/2};
        const double jac= std::sqrt((a_moins_b[0])*(a_moins_b[0]) + (a_moins_b[1])*(a_moins_b[1]));
        std::complex<double> sum=0.0;
        auto f=[&](const Point& y){return green_hdd(x,y);};
        for (int k=0; k<nq; k++){
            const std::array<double, 2> interpolation_points {a_plus_b[0]+a_moins_b[0]*roots[k], a_plus_b[1]+a_moins_b[1]*roots[k]};
            sum+= weights[k]*f(interpolation_points);
        }
        return sum*jac;
    }
};

#endif
