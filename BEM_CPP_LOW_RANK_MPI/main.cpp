#include "Common.hpp"
#include "Evaluation_Field.hpp"
#include "Kernel.hpp"
#include "Mesh.hpp"
#include "Quadrature.hpp"
#include "Sol_exact.hpp"
#include "Trace_Solver.hpp"
#include "Trace_low_rank.hpp"
#include "coms_mpi.hpp"


//////////////////////////////////////////////////////
////////////////////// MAIN //////////////////////////
//////////////////////////////////////////////////////
int N_test = variables::mesh_size;
int nleaf_test = 16;
double eps = 1e-5;
int myRank;
int nbTask;
int nStart;
int nEnd; 
/*
int main(int argc, char** argv) {
    if (argc>=4){
        N_test=std::atoi(argv[1]);
        nleaf_test=std::atoi(argv[2]);
        eps=std::atof(argv[3]);
    }
    MPI_Init(&argc, &argv);
    {
        int myRank;
        int nbTask;
        MPI_Comm_size(MPI_COMM_WORLD, &nbTask);
        MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
        if (myRank==0){
            using clock = std::chrono::steady_clock;
            auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };


            std::cout << "N_test: " << N_test << " nleaf_test: " << nleaf_test << " eps: " <<eps<< std::endl;
            // 1) Création du maillage et des DOFs (milieux des segments)
            const std::vector<Segment> segs = mesh_to_segments(mesh_disk(N_test, variables::R));
            std::vector<DOF> dofs(N_test);
            for (int k = 0; k < N_test; ++k) {
                dofs[k] = DOF{
                    0.5 * (segs[k].a[0] + segs[k].b[0]),
                    0.5 * (segs[k].a[1] + segs[k].b[1]),
                    k
                };
            }

            // 2) Construction de l'arbre et assemblage de la H-matrice
            auto t0 = clock::now();
            std::vector<DOFTree*> leaves;
            DOFTree tree(std::move(dofs), leaves, nleaf_test);
            Tree_Box h_struct(tree);
            H_Matrix H_mat(h_struct, segs, eps);
            auto t1 = clock::now();

            std::cout<< " | Temps assemblage H-mat : " << seconds(t0, t1) << " s\n";

            // 3) Construction de la matrice dense de référence avec le même eval_point
            Eigen::MatrixXcd A_dense(N_test, N_test);
            for (int i = 0; i < N_test; ++i) {
                for (int j = 0; j < N_test; ++j) {
                    A_dense(i, j) = eval_point(segs, i, j);
                }
            }

            // 4) Comparaison des produits matrice-vecteur
            Eigen::VectorXcd x = Eigen::VectorXcd::Random(N_test);

            auto t2 = clock::now();
            //Eigen::VectorXcd y_dense = A_dense * x;
            auto t3 = clock::now();
            Eigen::VectorXcd y_hmat = H_mat.Hmatvec(x);
            auto t4 = clock::now();

            //const double err_rel = (y_dense - y_hmat).norm() / y_dense.norm();
            std::cout << "Erreur relative Hmatvec : " << err_rel << " (cible eps = " << eps << ")\n"
                    << "Temps matvec dense : " << seconds(t2, t3) * 1000.0 << " ms | "
                    << "Temps matvec H-mat : " << seconds(t3, t4) * 1000.0 << " ms\n";

        }
    }
    MPI_Finalize();
    return 0;

}*/

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    {
        MPI_Comm_size(MPI_COMM_WORLD, &nbTask);
        MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
        nStart = myRank*(int(variables::mesh_size/nbTask)+1);
        nEnd = ((myRank+1)*(int(variables::mesh_size/nbTask)+1)-1)<variables::mesh_size - 1 ? ((myRank+1)*(int(variables::mesh_size/nbTask)+1)-1) : variables::mesh_size-1; 
        MPI_Barrier(MPI_COMM_WORLD);
        double time_init = MPI_Wtime();

            Trace_Solver trace_solver;
            Evaluation_field evaluation_field;

            // 1) Maillage + résolution (p)
            const std::vector<Segment> segs_mesh = mesh_to_segments(mesh_disk(variables::mesh_size, variables::R));
            // auto t_start = clock::now();
            // const std::vector<cplx> trace_neumann = trace_solver.p_numerical(segs_mesh, u_inc);
            // auto t_solve = clock::now();

            // 1) Création du maillage et des DOFs (milieux des segments)
            std::vector<DOF> dofs(variables::mesh_size);
            for (int k = 0; k < variables::mesh_size; ++k) {
                dofs[k] = DOF{
                    0.5 * (segs_mesh[k].a[0] + segs_mesh[k].b[0]),
                    0.5 * (segs_mesh[k].a[1] + segs_mesh[k].b[1]),
                    k
                };
            }
            // 2) Construction de l'arbre et assemblage de la H-matrice
            std::vector<DOFTree*> leaves;
            DOFTree tree(std::move(dofs), leaves, nleaf_test);
            Tree_Box h_struct(tree);
            H_Matrix H_mat(h_struct, segs_mesh, eps);
            Eigen::VectorXcd trace_low_rank = Eigen::VectorXcd::Zero(variables::mesh_size);
            Eigen::VectorXcd rhs = trace_solver._rhs_construction_p_hdd_eigen(segs_mesh, u_inc);
            if (myRank==0){
                std::cout << "Matrice pres a etre inverser"<< std::endl;
            }
            GMRES(H_mat, rhs, trace_low_rank, 500, 60, 1e-6);
            
            MPI_Barrier(MPI_COMM_WORLD);
            double time_1 = MPI_Wtime();
            if (myRank==0){
                std::cout << "Matrice inversée"<< std::endl;
            }
            // 2) Évaluation du champ sur la grille
            
            writing_result_field(variables::resolution, variables::lo, variables::hi, variables::R, segs_mesh, trace_low_rank);
            MPI_Barrier(MPI_COMM_WORLD);
            double time_end = MPI_Wtime();
            if (myRank==0){
                std::cout << "N = " << variables::mesh_size << " elements, grille " << variables::resolution << "x" << variables::resolution << "\n"
                        << "resolution (p+mesh) : " << time_1 -time_init << " s\n"
                        << "evaluation champ + csv : " << time_end -time_1<< " s\n"
                        << "temps total: " << time_end -time_init << "s\n";
            }
        
    }
    MPI_Finalize();
    return 0;
}