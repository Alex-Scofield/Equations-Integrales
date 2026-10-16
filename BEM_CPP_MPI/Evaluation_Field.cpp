#include "Common.hpp"
#include "Evaluation_Field.hpp"

// Constructor

Evaluation_field::Evaluation_field();

std::vector<cplx> Evaluation_field::green_element_matrix(const Point &x,const std::vector<Segment> &segs){
    int taille_segement=segs.size();
    std::vector<cplx>A(taille_segement);
    for (int k=0; k<taille_segement; k++){
        A[k]=green_segment_quadrature(x, segs[k].a, segs[k].b);
    }
    return A;
}

cplx Evaluation_field::apply_integral_representation_constant_interpolation( const Point &x, const std::vector<Segment> &segs, const std::vector<cplx> &p){
    const auto tempA=green_element_matrix(x, segs);
    return std::inner_product(tempA.begin(), tempA.end(), p.begin(), cplx(0.0));
}
