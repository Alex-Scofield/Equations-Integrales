#include "Common.hpp"
#include "Trace_Solver.hpp"
#include <Eigen/Dense>


//Constructor 
Trace_Solver::Trace_Solver();

Eigen::MatrixXcd A_construction_p_hdd(const std::vector<Segment> &segs){
        int N=segs.size();
        Eigen::MatrixXcd A(N, N);
        cplx c= 1i/4.0 -1/(2*std::numbers::pi)*(std::log(k/2)+GAMMA_EULER);
        for (int i=0; i<N; i++){
            for (int j=0; j<N; j++){
                if (j!=i){
                    auto lambda_x= [this, &segs, i](Point x){return green_segment_quadrature(x, segs[i].a, segs[i].b); };
                    A(i,j)=segement_quadrature(lambda_x , segs[j].a, segs[j].b);
                }
            }
            const Point diff={ segs[i].b[0] - segs[i].a[0], segs[i].b[1] - segs[i].a[1] };
            A(i,i)=c*std::hypot(diff[0], diff[1])*std::hypot(diff[0], diff[1]);
        }
        return A;
    }
    
std::vector<cplx> Trace_Solver::_rhs_construction_p_hdd_std(const std::vector<Segment> &segs, const std::function<cplx(const Point&)> &u_inc){
    std::vector<cplx>temp(segs.size());
    for (int i=0; i<segs.size(); i++){
        temp[i]=-segement_quadrature(u_inc, segs[i].a, segs[i].b);
    }
    return temp;
}

std::vector<cplx> Trace_Solver::p_numerical(const std::vector<Segment> &segs, const std::function<cplx(const Point&, const Point&)> &G, const std::function<cplx(const Point&)> &u_inc){
    int n= segs.size();
    Eigen::MatrixXcd A(n,n);
    A= A_construction_p_hdd(segs);
    Eigen::VectorXcd b(n);
    b= _rhs_construction_p_hdd_eigen(segs, u_inc);
    Eigen::VectorXcd x = A.partialPivLu().solve(b);
    std::vector<cplx> result(x.data(), x.data() + x.size());
    return result;
}
