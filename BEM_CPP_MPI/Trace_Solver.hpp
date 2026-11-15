#ifndef TRACE_SOLVER_HPP
#define TRACE_SOLVER_HPP
#include "Common.hpp"
#include "Quadrature.hpp"

Quadrature quad(variables::nq);

class Trace_Solver{
    public:
    explicit Trace_Solver(){};

    Eigen::MatrixXcd A_construction_p_hdd(const std::vector<Segment> &segs)const{
        int N=segs.size();
        Eigen::MatrixXcd A(N, N);
        const Point diff={ segs[0].b[0] - segs[0].a[0], segs[0].b[1] - segs[0].a[1] };
        cplx c= (1i/4.0 -1/(2*std::numbers::pi)*(std::log(variables::k/2)+variables::GAMMA_EULER))*std::hypot(diff[0], diff[1])*std::hypot(diff[0], diff[1]);
        for (int i=0; i<N; i++){
            auto lambda_x= [&segs, i](Point x){return quad.green_segment_quadrature(x, segs[i].a, segs[i].b); };
            for (int j=0; j<i; j++){
                if (j!=i){
                    A(i,j)=quad.segment_quadrature(lambda_x , segs[j].a, segs[j].b);
                    A(j,i)=A(i,j);
                }
            }
            A(i,i)=c;
        }
        return A;
    } 

    Eigen::VectorXcd _rhs_construction_p_hdd_eigen(const std::vector<Segment> &segs, 
        const std::function<cplx(const Point&)> &u_inc)const{
        const int N=segs.size();
        Eigen::VectorXcd temp(N);
        for (int i=0; i<N; i++){
            temp(i)=-quad.segment_quadrature(u_inc, segs[i].a, segs[i].b);
        }
        return temp;
    } 
    std::vector<cplx> p_numerical(const std::vector<Segment> &segs, 
        const std::function<cplx(const Point&)> &u_inc)const{
        int n= segs.size();
        Eigen::MatrixXcd A(n,n);
        A= A_construction_p_hdd(segs);
        Eigen::VectorXcd b(n);
        b= _rhs_construction_p_hdd_eigen(segs, u_inc);
        Eigen::VectorXcd x = A.partialPivLu().solve(b);
        std::vector<cplx> result(x.data(), x.data() + x.size());
        return result;
    } 
};

#endif