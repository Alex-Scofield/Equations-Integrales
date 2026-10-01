#include<iostream>
#include<cmath>
#include<numbers>
#include<vector>
#include<fftw3.h>
#include<complex>
#include<chrono> 
#include<fstream>
#include<numeric>
#include<functional>

using namespace std;
using namespace std::literals::complex_literals;
using Point = std::array<double, 2>;
using cplx  = std::complex<double>;
struct Segment { Point a, b; };


//////////////////////////////////////////////////////
/////////////////// VARIABLES ////////////////////////
//////////////////////////////////////////////////////

int Nx=124;
int Ny=124;
int nq=3;
std::vector<std::vector<double>>list1(Nx,std::vector<double>(Ny));
std::vector<std::vector<double>>list2(Nx,std::vector<double>(Ny));
std::vector<std::vector<double>>list3(Nx,std::vector<double>(Ny));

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

class interpolation{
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
    interpolation(){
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
};

//////////////////////////////////////////////////////
////////////////////// MESH //////////////////////////
//////////////////////////////////////////////////////

//Returns N 1d elements of a disk of rafdius R in the format [a, b] with a and b the endpoints of the element
std::vector<Point> mesh_disk(int N, double R){
    std::vector<Point>list(N);
    for (int k=0; k<N; k++){
        const auto theta= 2.0*std::numbers::pi*(k/N);
        list[k]={R*std::cos(theta),R*std::sin(theta)};
    }
    return list;
}

//Returns a list of segments from an order list of points defining a 1D mesh
std::vector<Segment> mesh_to_segments(const std::vector<Point> &pts){
    const auto N=pts.size();
    std::vector<Segment>segs(N);
    for (int i=0; i<(N-2); i++){
        segs[i]={pts[i], pts[i+1]};
    }
    segs[N-1]={pts[N-1],pts[0]};
    return segs;
}

cplx fontion(const Point &x){
    return x[0]+x[1];
}

int main(int argc, char** argv){ 
    interpolation interpol;
    Point orign= {0.0, 0.0};
    Point un= {1.0, 1.0};

    cplx val_integral=interpol.segement_quadrature(fontion, orign, un);
    std::cout << val_integral.real();
    return 0;
}