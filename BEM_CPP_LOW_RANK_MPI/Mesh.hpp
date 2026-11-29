#ifndef MESH_HPP
#define MESH_HPP
#include "Common.hpp"

//////////////////////////////////////////////////////
////////////////////// MESH //////////////////////////
//////////////////////////////////////////////////////

//Returns N 1d elements of a disk of rafdius R in the format [a, b] with a and b the endpoints of the element
std::vector<Point> mesh_disk(int N, double R)
{
    std::vector<Point>list(N);
    for (int k=0; k<N; k++){
        const auto theta= 2.0*std::numbers::pi*k/N;
        list[k]={R*std::cos(theta),R*std::sin(theta)};
    }
    return list;
}

//Returns a list of segments from an order list of points defining a 1D mesh
std::vector<Segment> mesh_to_segments(const std::vector<Point> &pts)
{
    const int N=pts.size();
    std::vector<Segment>segs(N);
    for (int i=0; i<(N-1); i++){
        segs[i]={pts[i], pts[i+1]};
    }
    segs[N-1]={pts[N-1],pts[0]};
    return segs;
}

#endif