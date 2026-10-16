#ifndef KERNEL_HPP
#define KERNEL_HPP
#include "Common.hpp"

cplx u_inc(
    const Point &x
) const;
cplx green_hdd(
    const Point &x, 
    const Point &y
) const;
#endif