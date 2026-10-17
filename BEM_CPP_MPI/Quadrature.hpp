#ifndef QUADRATURE_HPP
#define QUADRATURE_HPP
#include "Common.hpp"

class Quadrature {
private:
    int nq;
    std::vector<double> roots;
    std::vector<double> weights;

    void gauss_legendre();

public:
    explicit Quadrature(int order);

    cplx segment_quadrature(
        const std::function<cplx(const Point&)>& f,
        const Point& a,
        const Point& b
    ) const;

    cplx green_segment_quadrature(
        const Point& x,
        const Point& a,
        const Point& b
    ) const;
};

#endif
