#include <iostream>
#include <cmath>
#include <numbers>
#include <vector>
#include <fftw3.h>
#include <complex>
#include <chrono> 
#include <fstream>
#include <numeric>
#include <functional>
#include <Eigen/Dense>
#include <boost/math/special_functions/hankel.hpp>
#include <algorithm>
#include <mpi.h>

using namespace std;
using namespace std::literals::complex_literals;

using Point = std::array<double, 2>;
using cplx  = std::complex<double>;
struct Segment { Point a, b; };


//////////////////////////////////////////////////////
/////////////////// VARIABLES ////////////////////////
//////////////////////////////////////////////////////

int nq=5;
double k=5;
double R=1.0;
int mesh_size=8192;
int explicite_degree= 8;
cplx GAMMA_EULER = 0.5772156649;
int resolution= 150;
const double lo = -10.0, hi = 10.0;

//////////////////////////////////////////////////////
////////////////////// FUNCTIONS /////////////////////
//////////////////////////////////////////////////////

// onde incidente
cplx u_inc(const Point &x){
    return std::exp(-1i*k*std::sqrt((x[0])*(x[0]) + (x[1])*(x[1]))*std::cos(std::atan2(x[1], x[0])));
}

// green function
cplx green_hdd(const Point &x, const Point &y){
    Point diff={x[0]-y[0],x[1]-y[1]};
    double r= std::sqrt((diff[0])*(diff[0]) + (diff[1])*(diff[1]));
    if (r< 1e-12){
        return cplx(0.0,0.0);
    }
    return (1i/4.0)*boost::math::cyl_hankel_1(0,k*r);
}

//////////////////////////////////////////////////////
////////// CLASS FAST FOURIER TRANSFORM //////////////
//////////////////////////////////////////////////////

class FFT1D
{
    private:
    int N_fft;
    fftw_complex *in;
    fftw_complex *out;
    fftw_plan pfft;
    fftw_plan pifft;

    public:
    FFT1D(const FFT1D&) = delete;             
    FFT1D& operator=(const FFT1D&) = delete;   

    explicit FFT1D(int N): N_fft(N){
        in = (fftw_complex*) fftw_malloc(N_fft * sizeof(fftw_complex));
        out = (fftw_complex*) fftw_malloc(N_fft * sizeof(fftw_complex));
        pfft = fftw_plan_dft_1d(N_fft, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        pifft = fftw_plan_dft_1d(N_fft, in, out, FFTW_BACKWARD, FFTW_ESTIMATE);
    }
    // Calcule la FFT directe (équivalent à np.fft.fft)
    // input : vecteur de taille Nx contenant les données spatiales psi(xn)
    // output : vecteur de taille Nx qui recevra les coefficients c_ktilde
    void appliquer_fft(const std::vector<cplx>& input, std::vector<cplx>& output) {
        std::copy(input.begin(), input.end(), reinterpret_cast<cplx*>(in));
        fftw_execute(pfft);
        cplx* out_ptr = reinterpret_cast<cplx*>(out);
        std::copy(out_ptr , out_ptr + N_fft, output.begin());
        
    }
    // Calcule la FFT inverse (équivalent à np.fft.ifft)
    // input : coefficients c_ktilde
    // output : données retournées dans l'espace réel psi(xn)
    void appliquer_ifft(const std::vector<cplx>& input, std::vector<cplx>& output) {
        std::copy(input.begin(), input.end(), reinterpret_cast<cplx*>(in));
        fftw_execute(pifft);
        double norm = static_cast<double>(N_fft);
        cplx* out_ptr = reinterpret_cast<cplx*>(out);
        std::copy(out_ptr , out_ptr + N_fft, output.begin());
        for (int i = 0; i < N_fft; ++i) {
            output[i] /= norm;
        }
    }
    ~FFT1D(){
        fftw_destroy_plan(pifft);
        fftw_destroy_plan(pfft);
        fftw_free(in);
        fftw_free(out);
    }
};

//////////////////////////////////////////////////////
///////// CLASS GAUSS-LAGRANGE INTERPOLATION /////////
//////////////////////////////////////////////////////

class bemcode{

    private:
    FFT1D fft1d;
    int N_bemcode;
    std::vector<double> roots, weights;
    //Returns the n Gauss-Legendre roots and weights on [-1, 1] in std::vector
    void gauss_legendre(int nq, std::vector<double>& xi, std::vector<double>& w) {
        xi.resize(nq); w.resize(nq);
        const double pi = std::acos(-1.0);
        for (int i = 0; i < (nq + 1) / 2; ++i) {
            double x = std::cos(pi * (i + 0.75) / (nq + 0.5));   // estimation initiale
            double dp = 0.0;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1.0, p1 = x;                          // P_0, P_1
                for (int k = 2; k <= nq; ++k) {                   // récurrence de Legendre
                    double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                    p0 = p1; p1 = p2;
                }
                // p1 = P_nq(x), p0 = P_{nq-1}(x)
                dp = nq * (x * p1 - p0) / (x * x - 1.0);          // P'_nq(x)
                double dx = p1 / dp;
                x -= dx;
                if (std::abs(dx) < 1e-15) break;
            }
            xi[i] = -x;
            xi[nq - 1 - i] = x;
            w[i] = w[nq - 1 - i] = 2.0 / ((1.0 - x * x) * dp * dp);
        }
    }

    public:
    bemcode(int N): N_bemcode(N), fft1d(N){
        gauss_legendre(nq, roots, weights);
    }
    //Approximate integral of f over the line segment joining a to b by Gauss Legendre qudrature of degree n
    cplx segement_quadrature(const std::function<cplx(const Point&)> &f,const  Point &a,const Point &b){
        const Point a_plus_b {(a[0]+b[0])/2, (a[1]+b[1])/2};
        const Point a_moins_b {(b[0]-a[0])/2, (b[1]-a[1])/2};
        const double jac= std::sqrt((a_moins_b[0])*(a_moins_b[0]) + (a_moins_b[1])*(a_moins_b[1]));
        std::complex<double> sum=0.0;
        for (int k=0; k<nq; k++){
            const std::array<double, 2> interpolation_points {a_plus_b[0]+a_moins_b[0]*roots[k], a_plus_b[1]+a_moins_b[1]*roots[k]};
            sum+= weights[k]*f(interpolation_points);
        }
        return sum*jac;
    }
    cplx green_segment_quadrature(const Point &x, const Point &a, const Point &b){
        const Point a_plus_b {(a[0]+b[0])/2, (a[1]+b[1])/2};
        const Point a_moins_b {(b[0]-a[0])/2, (b[1]-a[1])/2};
        const double jac= std::sqrt((a_moins_b[0])*(a_moins_b[0]) + (a_moins_b[1])*(a_moins_b[1]));
        std::complex<double> sum=0.0;
        auto f=[&](const Point& y){return green_hdd(x,y);};
        for (int k=0; k<nq; k++){
            const std::array<double, 2> interpolation_points {a_plus_b[0]+a_moins_b[0]*roots[k], a_plus_b[1]+a_moins_b[1]*roots[k]};
            sum+= weights[k]*f(interpolation_points);
        }
        return sum*jac;
    }

    std::vector<cplx> green_element_matrix(const Point &x,const std::vector<Segment> &segs){
        int taille_segement=segs.size();
        std::vector<cplx>A(taille_segement);
        for (int k=0; k<taille_segement; k++){
            A[k]=green_segment_quadrature(x, segs[k].a, segs[k].b);
        }
        return A;
    }
    cplx apply_integral_representation_constant_interpolation( const Point &x, const std::vector<Segment> &segs, const std::vector<cplx> &p){
        const auto tempA=green_element_matrix(x, segs);
        return std::inner_product(tempA.begin(), tempA.end(), p.begin(), cplx(0.0));
    }

    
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

    Eigen::VectorXcd _rhs_construction_p_hdd_eigen(const std::vector<Segment> &segs, const std::function<cplx(const Point&)> &u_inc){
        Eigen::VectorXcd temp(segs.size());
        for (int i=0; i<segs.size(); i++){
            temp(i)=-segement_quadrature(u_inc, segs[i].a, segs[i].b);
        }
        return temp;
    }

    std::vector<cplx> _rhs_construction_p_hdd_std(const std::vector<Segment> &segs, const std::function<cplx(const Point&)> &u_inc){
        std::vector<cplx>temp(segs.size());
        for (int i=0; i<segs.size(); i++){
            temp[i]=-segement_quadrature(u_inc, segs[i].a, segs[i].b);
        }
        return temp;
    }

    std::vector<cplx> p_numerical(const std::vector<Segment> &segs, const std::function<cplx(const Point&, const Point&)> &G, const std::function<cplx(const Point&)> &u_inc){
        int n= segs.size();
        Eigen::MatrixXcd A(n,n);
        A= A_construction_p_hdd(segs);
        Eigen::VectorXcd b(n);
        b= _rhs_construction_p_hdd_eigen(segs, u_inc);
        Eigen::VectorXcd x = A.partialPivLu().solve(b);
        std::vector<cplx> result(x.data(), x.data() + x.size());
        return result;
    }

    std::vector<cplx> p_fft_hdd(const std::vector<Segment> &segs, const std::function<cplx(const Point&, const Point&)> &G, const std::function<cplx(const Point&)> &u_inc){
        int n= segs.size();
        std::vector<cplx> b(n);        
        std::vector<cplx> A(n);
        std::vector<cplx> result_b(n);
        std::vector<cplx> result_a(n);
        std::vector<cplx> temp(n);
        std::vector<cplx> p_ifft(n);
        b = _rhs_construction_p_hdd_std(segs,u_inc);
        cplx c= 1i/4.0 -1/(2*std::numbers::pi)*(std::log(k/2)+GAMMA_EULER);
        const double L = std::sqrt((segs[0].b[0]-segs[0].a[0])*(segs[0].b[0]-segs[0].a[0]) + (segs[0].b[1]-segs[0].a[1])*(segs[0].b[1]-segs[0].a[1]));
        A[0]=c*L*L;
        auto lambda_x= [this, &segs, &G](Point x){return green_segment_quadrature(x, segs[0].a, segs[0].b); };
        for (int i=1; i<n; i++){
            A[i]=segement_quadrature(lambda_x , segs[i].a, segs[i].b);
        }
        fft1d.appliquer_fft(b, result_b);
        fft1d.appliquer_fft(A, result_a);
        for (int i=0; i<n; i++){
            temp[i]=result_b[i]/result_a[i];
        }
        fft1d.appliquer_ifft(temp, p_ifft);
        return p_ifft;
    }
};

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
    MPI_Init(&argc, &argv){
        int myRank;
        int nbTask;
        MPI_Comm_size(MPI_COMM_WORLD, &nbTask);
        MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
        int n_start = myRank*(mesh_size/nbTask+1);
        int n_end = std::min((myRank+1)*(mesh_size/nbTask+1)-1, mesh_size-1);
        int n_size = (n_end - n_start)>=0 ? n_end - n_start + 1 : 0;
        using clock = std::chrono::steady_clock;
        auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

        bemcode bem(mesh_size);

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

    }
    MPI_Finalize();
    return 0;
}

