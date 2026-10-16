#include "Common.hpp"
#include "Kernel.hpp"
#include "Evaluation_Field.hpp"
#include "Quadrature.hpp"
#include "Trace_Solver.hpp"


//////////////////////////////////////////////////////
////////////////////// MESH //////////////////////////
//////////////////////////////////////////////////////

//Returns N 1d elements of a disk of rafdius R in the format [a, b] with a and b the endpoints of the element
std::vector<Point> mesh_disk(int N, double R){
    std::vector<Point>list(N);
    for (int k=0; k<N; k++){
        const auto theta= 2.0*std::numbers::pi*k/N;
        list[k]={R*std::cos(theta),R*std::sin(theta)};
    }
    return list;
}

//Returns a list of segments from an order list of points defining a 1D mesh
std::vector<Segment> mesh_to_segments(const std::vector<Point> &pts){
    const auto N=pts.size();
    std::vector<Segment>segs(N);
    for (int i=0; i<(N-1); i++){
        segs[i]={pts[i], pts[i+1]};
    }
    segs[N-1]={pts[N-1],pts[0]};
    return segs;
}


//////////////////////////////////////////////////////
////////////////CLASS SOLUTION EXPLICITE//////////////
//////////////////////////////////////////////////////

class sol_exact{
    public:
    cplx trace_normale(double theta, double k, double a, int degree){
        cplx q=0;
        for (int n=-degree; n<degree+2;n++){
            cplx coeff=-std::pow((-1i),n)* boost::math::cyl_bessel_j(n, k*a)/boost::math::cyl_hankel_1(n, k*a)*(k/2)*(boost::math::cyl_hankel_1(n-1,k*a)-boost::math::cyl_hankel_1(n+1, k*a));
            q+= coeff*std::exp(1i*static_cast<double>(n)*theta);
        }
        return q;
    }
    cplx onde_incidente(double a, double theta, double k){
        return std::exp(-1i*k*a*std::cos(theta));
    }
    cplx p_explicit_hdd(double theta, double k, double a, int degree){
        return -trace_normale(theta, k, a, degree)+1i*k*std::cos(theta)*onde_incidente(a, theta, k);
    }
    std::pair<std::vector<cplx>, std::vector<cplx>> coeff_explicit_hdd(int degree, double a, double k){
        std::vector<cplx> coeff_pos(degree+1);
        std::vector<cplx> coeff_neg(degree+1);
        for (int i=0; i<degree+1; i++){
            if (i==0){
                cplx Hp= boost::math::cyl_hankel_1(i, k*a);
                cplx Jp= boost::math::cyl_bessel_j(i, k*a);
                coeff_pos[i]=-std::pow((-1i),i)*Jp/Hp;
            }
            else{
                cplx Hp= boost::math::cyl_hankel_1(i, k*a);
                cplx Jp= boost::math::cyl_bessel_j(i, k*a);
                cplx Hn= boost::math::cyl_hankel_1(-i, k*a);
                cplx Jn= boost::math::cyl_bessel_j(-i, k*a);
                coeff_pos[i]=-std::pow((-1i),i)*Jp/Hp;
                coeff_neg[i]=-std::pow((-1i),-i)*Jp/Hp;
            }
        }
        return {coeff_pos, coeff_neg};
    }
    /*
    cplx explicit_hdd(int degree, double a , double k, double r, double theta){
        auto [coeff_pos, coeff_neg] = coeff_explicit_hdd(degree, a, k);        
        cplx sol=0.0;
        for (int i=0; i<coeff_pos.size(); i++){
            if (i==0){
                sol+= coeff_pos[0]*boost::math::cyl_hankel_1(i, k*r);
            }
            else{
                sol+= coeff_pos[i]*boost::math::cyl_hankel_1(i, k*r)*std::exp(1i*static_cast<double>(i)*theta);
                sol+= coeff_neg[i-1]*boost::math::cyl_hankel_1(-i, k*r)*std::exp(1i*static_cast<double>(-i)*theta);
            }
        }
        return sol;
    }*/
   cplx explicit_hdd(int degree, double a, double k, double r, double theta){
    const double ka = k*a, kr = k*r;
    cplx sol = 0.0;
    for (int m = 0; m <= degree; ++m){
        const cplx c = std::polar(1.0, -m*std::numbers::pi/2)          // (-i)^m
                     * boost::math::cyl_bessel_j(m, ka) / boost::math::cyl_hankel_1(m, ka)
                     * boost::math::cyl_hankel_1(m, kr);
        sol -= (m == 0 ? 1.0 : 2.0*std::cos(m*theta)) * c;
    }
    return sol;
}
};

//////////////////////////////////////////////////////
////////////////////// MAIN //////////////////////////
//////////////////////////////////////////////////////

int main(int argc, char* argv) {
    using clock = std::chrono::steady_clock;
    auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    Trace_Solver trace_solver;
    

    // 1) Maillage + résolution (p)
    auto t_start = clock::now();
    const std::vector<Segment> segs_mesh = mesh_to_segments(mesh_disk(mesh_size, R));
    const std::vector<cplx> trace_neumann = bem.p_numerical(segs_mesh, green_hdd, u_inc);
    auto t_solve = clock::now();

    // 2) Évaluation du champ sur la grille
    std::vector<double> buf;
    buf.reserve(4 * resolution * resolution);
    for (int iy = 0; iy < resolution; ++iy) {
        const double y = lo + (hi - lo) * iy / (resolution - 1);
        for (int ix = 0; ix < resolution; ++ix) {
            const double x = lo + (hi - lo) * ix / (resolution - 1);
            if (x*x + y*y <= R*R) continue;                  // on saute l'intérieur du disque
            const cplx u = bem.apply_integral_representation_constant_interpolation(
                               Point{x, y}, segs_mesh, trace_neumann);
            buf.insert(buf.end(), {x, y, u.real(), u.imag()});
        }
    }
    auto t_eval = clock::now();

    // 3) Écriture du CSV
    std::ofstream out("../results/numerical_cpp.csv");
    if (!out) { std::cerr << "impossible d'ouvrir le fichier de sortie\n"; return 1; }
    out << std::setprecision(17) << "x,y,re,im\n";
    for (size_t i = 0; i + 3 < buf.size(); i += 4)
        out << buf[i] << "," << buf[i+1] << "," << buf[i+2] << "," << buf[i+3] << "\n";
    out.close();
    auto t_write = clock::now();

    std::cout << "N = " << mesh_size << " elements, grille " << resolution << "x" << resolution << "\n"
              << "resolution (p+mesh) : " << seconds(t_start, t_solve) << " s\n"
              << "evaluation champ : " << seconds(t_solve, t_eval)  << " s\n"
              << "ecriture CSV     : " << seconds(t_eval, t_write)  << " s\n";
    return 0;
}