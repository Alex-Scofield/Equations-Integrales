#include "Common.hpp"
#include "Evaluation_Field.hpp"
#include "Kernel.hpp"
#include "Mesh.hpp"
#include "Quadrature.hpp"
#include "Sol_exact.hpp"
#include "Trace_Solver.hpp"


//////////////////////////////////////////////////////
////////////////////// MAIN //////////////////////////
//////////////////////////////////////////////////////

int main(int , char* []) {

    using clock = std::chrono::steady_clock;
    auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    Trace_Solver trace_solver;
    Evaluation_field evaluation_field;
    

    // 1) Maillage + résolution (p)
    auto t_start = clock::now();
    const std::vector<Segment> segs_mesh = mesh_to_segments(mesh_disk(variables::mesh_size, variables::R));
    const std::vector<cplx> trace_neumann = trace_solver.p_numerical(segs_mesh, u_inc);
    auto t_solve = clock::now();

    // 2) Évaluation du champ sur la grille
    std::vector<double> buf;
    buf.reserve(4 * variables::resolution * variables::resolution);
    for (int iy = 0; iy < variables::resolution; ++iy) {
        const double y = variables::lo + (variables::hi - variables::lo) * iy / (variables::resolution - 1);
        for (int ix = 0; ix < variables::resolution; ++ix) {
            const double x = variables::lo + (variables::hi - variables::lo) * ix / (variables::resolution - 1);
            if (x*x + y*y <= variables::R*variables::R) continue;                  // on saute l'intérieur du disque
            const cplx u = evaluation_field.apply_integral_representation_constant_interpolation(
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

    std::cout << "N = " << variables::mesh_size << " elements, grille " << variables::resolution << "x" << variables::resolution << "\n"
              << "resolution (p+mesh) : " << seconds(t_start, t_solve) << " s\n"
              << "evaluation champ : " << seconds(t_solve, t_eval)  << " s\n"
              << "ecriture CSV     : " << seconds(t_eval, t_write)  << " s\n";
    return 0;
}