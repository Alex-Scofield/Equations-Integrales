#ifndef KERNEL_HPP
#define KERNEL_HPP
#include "Common.hpp"
#include <boost/math/special_functions/hankel.hpp>

// onde incidente
cplx u_inc(const Point &x){
    return std::exp(-1i*variables::k*std::sqrt((x[0])*(x[0]) + (x[1])*(x[1]))*std::cos(std::atan2(x[1], x[0])));
} 

// green function
cplx green_hdd(const Point &x, const Point &y){
    Point diff={x[0]-y[0],x[1]-y[1]};
    double r= std::sqrt((diff[0])*(diff[0]) + (diff[1])*(diff[1]));
    if (r< 1e-12){
        return cplx(0.0,0.0);
    }
    return (1i/4.0)*boost::math::cyl_hankel_1(0,variables::k*r);
} 

#endif