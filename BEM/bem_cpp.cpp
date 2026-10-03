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

using namespace std;
using namespace std::literals::complex_literals;

using Point = std::array<double, 2>;
using cplx  = std::complex<double>;
struct Segment { Point a, b; };


//////////////////////////////////////////////////////
/////////////////// VARIABLES ////////////////////////
//////////////////////////////////////////////////////

int Nx=128;
int Ny=128;
int nq=5;
double k=5;
double R=1.0;
int mesh_size=40;
int explicite_degree= 8;
cplx GAMMA_EULER = 0.5772156649;
int resolution= 250;
const double lo = -10.0, hi = 10.0;


//////////////////////////////////////////////////////
////////// CLASS FAST FOURIER TRANSFORM //////////////
//////////////////////////////////////////////////////

class FFT2D
{
    private:
    fftw_complex *in;
    fftw_complex *out;
    fftw_plan pfft;
    fftw_plan pifft;

    public:
    FFT2D(const FFT2D&) = delete;             
    FFT2D& operator=(const FFT2D&) = delete;   

    FFT2D(){
        in = (fftw_complex*) fftw_malloc(Nx * Ny * sizeof(fftw_complex));
        out = (fftw_complex*) fftw_malloc(Nx * Ny * sizeof(fftw_complex));
        pfft = fftw_plan_dft_2d(Nx, Ny, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        pifft = fftw_plan_dft_2d(Nx, Ny, in, out, FFTW_BACKWARD, FFTW_ESTIMATE);
    }
    // Calcule la FFT directe (équivalent à np.fft.fft)
    // input : vecteur de taille Nx contenant les données spatiales psi(xn)
    // output : vecteur de taille Nx qui recevra les coefficients c_ktilde
    void appliquer_fft(const std::vector<std::vector<std::complex<double>>>& input, std::vector<std::vector<std::complex<double>>>& output) {
        // Copie ultra-rapide par ligne
        std::complex<double>* in_ptr = reinterpret_cast<std::complex<double>*>(in);
        for (int i = 0; i < Nx; ++i) {
            std::copy(input[i].begin(), input[i].end(), in_ptr + i * Ny);
        }
    
        fftw_execute(pfft);

        // Récupération ultra-rapide par ligne
        std::complex<double>* out_ptr = reinterpret_cast<std::complex<double>*>(out);
        for (int i = 0; i < Nx; ++i) {
            std::copy(out_ptr + i * Ny, out_ptr + (i + 1) * Ny, output[i].begin());
        }
    }
    // Calcule la FFT inverse (équivalent à np.fft.ifft)
    // input : coefficients c_ktilde
    // output : données retournées dans l'espace réel psi(xn)
    void appliquer_ifft(const std::vector<std::vector<std::complex<double>>>& input, std::vector<std::vector<std::complex<double>>>& output) {
        std::complex<double>* in_ptr = reinterpret_cast<std::complex<double>*>(in);
        for (int i = 0; i < Nx; ++i) {
            std::copy(input[i].begin(), input[i].end(), in_ptr + i * Ny);
        }

        fftw_execute(pifft);

        double norm = static_cast<double>(Nx * Ny);
        std::complex<double>* out_ptr = reinterpret_cast<std::complex<double>*>(out);
        for (int i = 0; i < Nx; ++i) {
            std::copy(out_ptr + i * Ny, out_ptr + (i + 1) * Ny, output[i].begin());
            // Normalisation de la ligne
            for (int j = 0; j < Ny; ++j) {
                output[i][j] /= norm;
            }
        }
    }
    ~FFT2D(){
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
    bemcode(){
        gauss_legendre(nq, roots, weights);
    }
    //Approximate integral of f over the line segment joining a to b by Gauss Legendre qudrature of degree n
    cplx segement_quadrature(const std::function<cplx(const Point&)> &f,const  Point &a,const Point &b){
        const Point a_plus_b {(a[0]+b[0])/2, (a[1]+b[1])/2};
        const Point a_moins_b {(b[0]-a[0])/2, (b[1]-a[1])/2};
        const double jac= std::hypot(a_moins_b[0], a_moins_b[1]);
        std::complex<double> sum=0.0;
        for (int k=0; k<nq; k++){
            const std::array<double, 2> interpolation_points {a_plus_b[0]+a_moins_b[0]*roots[k], a_plus_b[1]+a_moins_b[1]*roots[k]};
            sum+= weights[k]*f(interpolation_points);
        }
        return sum*jac;
    }
    cplx green_segment_quadrature(const std::function<cplx(const Point&, const Point&)> &G, const Point &x, const Point &a, const Point &b){
        return segement_quadrature([&](const Point& y) { return G(x, y); }, a, b);
    }
    std::vector<cplx> green_element_matrix(const std::function<cplx(const Point&, const Point&)> &G, const Point &x,const std::vector<Segment> &segs){
        int taille_segement=segs.size();
        std::vector<cplx>A(taille_segement);
        for (int k=0; k<taille_segement; k++){
            A[k]=green_segment_quadrature(G, x, segs[k].a, segs[k].b);
        }
        return A;
    }
    cplx apply_integral_representation_constant_interpolation( const Point &x, const std::function<cplx(const Point&, const Point&)> &G, const std::vector<Segment> &segs, const std::vector<cplx> &p){
        const auto tempA=green_element_matrix(G, x, segs);
        return std::inner_product(tempA.begin(), tempA.end(), p.begin(), cplx(0.0));
    }
    
    std::vector<std::vector<cplx>> A_construction_p_hdd(const std::vector<Segment> &segs, const std::function<cplx(const Point&, const Point&)> &G){
        int N=segs.size();
        std::vector<std::vector<cplx>>A(N, std::vector<cplx>(N));
        cplx c= 1i/4.0 -1/(2*std::numbers::pi)*(std::log(k/2)+GAMMA_EULER);
        for (int i=0; i<N; i++){
            for (int j=0; j<N; j++){
                if (j!=i){
                    auto lambda_x= [this, &segs, i, &G](Point x){return green_segment_quadrature(G, x, segs[i].a, segs[i].b); };
                    A[i][j]=segement_quadrature(lambda_x , segs[j].a, segs[j].b);
                }
            }
            const Point diff={ segs[i].b[0] - segs[i].a[0], segs[i].b[1] - segs[i].a[1] };
            A[i][i]=c*std::hypot(diff[0], diff[1])*std::hypot(diff[0], diff[1]);
        }
        return A;
    }

    std::vector<cplx> _rhs_construction_p_hdd(const std::vector<Segment> &segs, const std::function<cplx(const Point&)> &u_inc){
        std::vector<cplx>temp(segs.size());
        for (int i=0; i<segs.size(); i++){
            temp[i]=-segement_quadrature(u_inc, segs[i].a, segs[i].b);
        }
        return temp;
    }

    std::vector<cplx> p_numerical(const std::vector<Segment> &segs, const std::function<cplx(const Point&, const Point&)> &G, const std::function<cplx(const Point&)> &u_inc){
        int n= segs.size();
        std::vector<std::vector<cplx>> Astd = A_construction_p_hdd(segs, G);
        std::vector<cplx> bstd= _rhs_construction_p_hdd(segs, u_inc);
        Eigen::MatrixXcd A(n,n);
        Eigen::VectorXcd b(n);
        for (int i = 0; i < n; ++i) {
            b(i) = bstd[i];
            for (int j = 0; j < n; ++j){
                A(i, j) = Astd[i][j];
            }
        }
        Eigen::VectorXcd x = A.partialPivLu().solve(b);
        std::vector<cplx> std_x(n);
        Eigen::VectorXcd::Map(&std_x[0], n) = x;
        std::vector<cplx> result(x.data(), x.data() + x.size());
        return result;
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
////////////////////// FUNCTIONS /////////////////////
//////////////////////////////////////////////////////

// onde incidente
cplx u_inc(const Point &x){
    return std::exp(-1i*k*std::hypot(x[0], x[1])*std::cos(std::atan2(x[1], x[0])));
}

// green function
cplx green_hdd(const Point &x, const Point &y){
    Point diff={x[0]-y[0],x[1]-y[1]};
    double r= std::hypot(diff[0], diff[1]);
    if (r< 1e-12){
        return cplx(0.0,0.0);
    }
    return (1i/4.0)*boost::math::cyl_hankel_1(0,k*r);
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

int main(int argc, char** argv){ 
    bemcode bemcode;
    sol_exact exact;
    auto debut_fft = std::chrono::high_resolution_clock::now();
    std::vector<Point> Mesh=mesh_disk(mesh_size, R);
    std::vector<Segment> segs_mesh=mesh_to_segments(Mesh);
    std::vector<cplx> trace_neuman=bemcode.p_numerical(segs_mesh, green_hdd,u_inc);
    std::ofstream out("../results/numerical_cpp.csv");   
    if (!out) { std::cerr << "impossible d'ouvrir le fichier de sortie\n"; return 1; }
    out << std::setprecision(17) << "x,y,re,im\n";
    for (int iy = 0; iy < resolution; ++iy) {
    const double y = lo + (hi - lo) * iy / (resolution - 1);
    for (int ix = 0; ix < resolution; ++ix) {
        const double x = lo + (hi - lo) * ix / (resolution - 1);
        if (x*x + y*y <= R*R) continue;              
        const cplx u = bemcode.apply_integral_representation_constant_interpolation(
            Point{x, y}, green_hdd, segs_mesh, trace_neuman);
            out << x << "," << y << "," << u.real() << "," << u.imag() << "\n";
        }
    }
    auto fin_fft = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> temps_total = fin_fft - debut_fft;
    std::cout << "Temps total pour " << resolution*resolution << " points: " << temps_total.count() << " ms\n";
    return 0;

}