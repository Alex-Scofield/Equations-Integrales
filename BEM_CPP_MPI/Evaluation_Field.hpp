#ifndef EVALUATION_FIELD_HPP
#define EVALUATION_FIELD_HPP
#include "Common.hpp"

class Evaluation_field{
    public:
    explicit Evaluation_field();

    std::vector<cplx> green_element_matrix(
        const Point &x,
        const std::vector<Segment> &segs
    ) const;

    cplx apply_integral_representation_constant_interpolation( 
        const Point &x, 
        const std::vector<Segment> &segs, 
        const std::vector<cplx> &p
    ) const;
};

#endif