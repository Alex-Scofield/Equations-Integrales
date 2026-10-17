#ifndef MESH_HPP
#define MESH_HPP
#include "Common.hpp"

std::vector<Point> mesh_disk(
    int N, 
    double R
);

std::vector<Segment> mesh_to_segments(
    const std::vector<Point> &pts
);
#endif