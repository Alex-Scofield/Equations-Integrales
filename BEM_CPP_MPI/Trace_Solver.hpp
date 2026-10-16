#ifndef TRACE_SOLVER_HPP
#define TRACE_SOLVER_HPP
#include "Common.hpp"
#include <Eigen/Dense>


class Trace_Solver{
    public:
    explicit Trace_Solver();

    Eigen::MatrixXcd A_construction_p_hdd(
        const std::vector<Segment> &segs
    ) const;

    std::vector<cplx> _rhs_construction_p_hdd_std(
        const std::vector<Segment> &segs,
        const std::function<cplx(const Point&)> &u_inc
    ) const;

    std::vector<cplx> p_numerical(
        const std::vector<Segment> &segs,
        const std::function<cplx(const Point&, const Point&)> &G, 
        const std::function<cplx(const Point&)> &u_inc
    ) const;
};

#endif