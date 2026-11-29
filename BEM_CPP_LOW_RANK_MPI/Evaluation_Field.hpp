#ifndef EVALUATION_FIELD_HPP
#define EVALUATION_FIELD_HPP
#include "Common.hpp"
#include "Quadrature.hpp"

extern Quadrature quad;
Quadrature quad_far(2);
extern int myRank;
extern int nbTask;

class Evaluation_field{
    public:
    explicit Evaluation_field(){};

    std::vector<cplx> green_element_matrix(const Point &x,const std::vector<Segment> &segs)const{
        int taille_segement=segs.size();
        std::vector<cplx>A(taille_segement);
        for (int k=0; k<taille_segement; k++){
            A[k]=quad.green_segment_quadrature(x, segs[k].a, segs[k].b);
        }
        return A;
    }

    cplx eigen_apply_integral_representation_constant_interpolation( const Point &x, 
        const std::vector<Segment> &segs, const Eigen::VectorXcd &p)const{
        cplx sum=0.;
        for (int k=0; k<variables::mesh_size; k++){
            sum+=quad.green_segment_quadrature(x, segs[k].a, segs[k].b)*p(k);
        }
        return sum;
    }
};

#endif