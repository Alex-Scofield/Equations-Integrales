#ifndef COMS_MPI_HPP
#define COMS_MPI_HPP
#include "Common.hpp"

extern int myRank;
extern int nbTask;
extern Evaluation_field evaluation_field;

void mpi_vector_coms_build(const int &local_n0, const int &y_size, std::vector<int> &counts, std::vector<int> &displs){
    // 1. Chaque CPU partage son 'local_n0' avec tous les autres
    std::vector<int> all_local_n0(nbTask);
    MPI_Allgather(&local_n0, 1, MPI_INT, all_local_n0.data(), 1, MPI_INT, MPI_COMM_WORLD);

    // 2. Allocation des vecteurs counts et displs (utilisés par Scatterv/Gatherv)
    int total_elements = 0;
    for (int i = 0; i < nbTask; ++i) {
        counts[i] = all_local_n0[i] * y_size;
        displs[i] = total_elements;
        total_elements += counts[i];
    }
}

void writing_result_field(const int &resolution, const double &low, const double &high, const double &r, 
    const std::vector<Segment> &segs, const Eigen::VectorXcd &trace){
        std::vector<double> buf;
        
        int nStart_Field=myRank*(int(resolution/nbTask)+1);
        int nEnd_Field=((myRank+1)*(int(resolution/nbTask)+1)-1)<resolution-1 ? ((myRank+1)*(int(resolution/nbTask)+1)-1) : resolution-1; 
        int nSize_Field=nEnd_Field-nStart_Field;

            std::vector<double> buf_global;
            std::vector<int> displs;
            std::vector<int> counts;
            counts.resize(nbTask);
            displs.resize(nbTask);
        buf.reserve(4 * resolution * nSize_Field);
        for (int iy = nStart_Field; iy <= nEnd_Field; ++iy) {
            const double y = low + (high - low) * iy / (resolution - 1); 
            for (int ix = 0; ix < resolution; ++ix) {
                const double x = low + (high - low) * ix / (resolution - 1);
                if (x*x + y*y <= r*r) continue; // on saute l'intérieur du disque
                const cplx u = evaluation_field.eigen_apply_integral_representation_constant_interpolation(Point{x, y}, segs, trace);
                buf.insert(buf.end(), {x, y, u.real(), u.imag()});
            }
        }
        int local_count = buf.size();
        MPI_Gather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (myRank==0){
            int total_elements = 0;
            for (int i = 0; i < nbTask; ++i) {
                displs[i] = total_elements;
                total_elements += counts[i];
            }
            buf_global.resize(total_elements);
        }
        MPI_Gatherv(buf.data(), local_count, MPI_DOUBLE,
                buf_global.data(), counts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);
        if (myRank==0){
            // 3) Écriture du CSV (dans le sous-dossier results/ du répertoire courant)
            std::filesystem::create_directories("results"); // Crée le dossier s'il n'existe pas
            std::ofstream out("results/numerical_cpp.csv");
            out << std::setprecision(17) << "x,y,re,im\n";
            for (size_t i = 0; i + 3 < buf_global.size(); i += 4) {
                out << buf_global[i] << "," << buf_global[i+1] << "," << buf_global[i+2] << "," << buf_global[i+3] << "\n";
            }
            out.close();
        }
    }

#endif