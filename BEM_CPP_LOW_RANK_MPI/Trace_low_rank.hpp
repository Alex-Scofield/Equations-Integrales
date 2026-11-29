#include "Common.hpp"
#include "Mesh.hpp"
#include "Quadrature.hpp"
#include <random> 

extern Quadrature quad;
double eta= 3.0;
extern int myRank;
extern int nbTask;

//////////////////////////////////////////////////////
////////////////// SPECIAL TYPE //////////////////////
//////////////////////////////////////////////////////
struct DOF {
    double pos_x;
    double pos_y;
    int index;
};

class DOFTree;

std::array<double,4> Box_size(const DOFTree &X);
double Node_size(const DOFTree &X);
double Distance_box(const DOFTree &X, const DOFTree &Y);
bool eta_admissible(const DOFTree &X, const DOFTree &Y, const double &eta);

//////////////////////////////////////////////////////
//////////////////// TREE CLASS //////////////////////
//////////////////////////////////////////////////////

class DOFTree{
    public:
    std::vector<DOF> DOFs;
    int Nleaf;
    int level;
    std::unique_ptr<DOFTree> child1;
    std::unique_ptr<DOFTree> child2;

    
    DOFTree(std::vector<DOF> dofs, 
        std::vector<DOFTree*>& list_leaves,
        int nleaf, int lvl = 0)

        : DOFs(std::move(dofs)), Nleaf(nleaf), level(lvl) 
        {   
            construct_children_median(list_leaves);
        }
    private:

    double position_bool(DOF dof, bool direction){
        if (direction){
            return dof.pos_x;
        }
        else{
            return dof.pos_y;
        }
    }
    
    void construct_children_median(std::vector<DOFTree*>& list){
        if (DOFs.size() <= static_cast<size_t>(Nleaf)){
            list.push_back(this);
            child1=nullptr;
            child2=nullptr;
            return;
        }
        int n = DOFs.size();
        std::array<double, 4>Box_val;
        Box_val=Box_size(*this);
        bool direction_x=true;
        if (std::abs(Box_val[1] - Box_val[0]) <= std::abs(Box_val[3]- Box_val[2])){
            direction_x=false;
        }
        auto mid = DOFs.begin() + n / 2;
        std::nth_element(DOFs.begin(), mid, DOFs.end(), [this, direction_x](const DOF& a, const DOF& b) {
            return position_bool(a, direction_x) < position_bool(b, direction_x);
        });
        
        std::vector<DOF> DOFs1(DOFs.begin(), mid);
        std::vector<DOF> DOFs2(mid, DOFs.end());
        child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1);
        child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1);
    }
};

//////////////////////////////////////////////////////
/////////////// CLUSTER FUNCTIONS ////////////////////
//////////////////////////////////////////////////////

std::array<double,4> Box_size(const DOFTree &X){
    double min_x = X.DOFs[0].pos_x;
    double max_x = X.DOFs[0].pos_x;
    double min_y = X.DOFs[0].pos_y;
    double max_y = X.DOFs[0].pos_y;
    for (const auto& dof : X.DOFs) {
        if (dof.pos_x < min_x) min_x = dof.pos_x;
        if (dof.pos_x > max_x) max_x = dof.pos_x;
        if (dof.pos_y < min_y) min_y = dof.pos_y;
        if (dof.pos_y > max_y) max_y = dof.pos_y;
    }
    return {min_x, max_x, min_y, max_y};
}

double Node_size(const DOFTree &X){
    if (X.DOFs.empty()) return 0.0;
    std::array<double, 4> Box_val;
    Box_val = Box_size(X);
    return std::sqrt((Box_val[1]-Box_val[0])*(Box_val[1]-Box_val[0])+(Box_val[3]-Box_val[2])*(Box_val[3]-Box_val[2]));
}

double Distance_box(const DOFTree &X, const DOFTree &Y){
    std::array<double, 4> Box_val_x;
    Box_val_x = Box_size(X);
    std::array<double, 4> Box_val_y;
    Box_val_y = Box_size(Y);
    double delta_x=std::max({0.0, Box_val_x[0] - Box_val_y[1], Box_val_y[0] - Box_val_x[1]});
    double delta_y=std::max({0.0, Box_val_x[2] - Box_val_y[3], Box_val_y[2] - Box_val_x[3]});
    return std::sqrt(delta_x*delta_x+delta_y*delta_y);
}

bool eta_admissible(const DOFTree &X, const DOFTree &Y, const double &eta){
    double min = Node_size(X)<Node_size(Y) ? Node_size(X) : Node_size(Y);
    if (min<=eta*Distance_box(X,Y)){    
        return true;
    }
    else return false;
}

//////////////////////////////////////////////////////
//////////////////// CLASS TREE BOX //////////////////
//////////////////////////////////////////////////////

class Tree_Box{
    private:
    void construct_bloc(const DOFTree &X, const DOFTree &Y){
        const bool is_diag =(&X==&Y);
        if(is_diag ){
            if (eta_admissible(X, Y, eta)){
                std::vector<int>indices_X;
                std::vector<int>indices_Y;
                indices_X.reserve(X.DOFs.size());
                indices_Y.reserve(Y.DOFs.size());
                for (int i=0; i<X.DOFs.size(); i++){
                    indices_X.push_back(X.DOFs[i].index);
                }
                for (int i=0; i<Y.DOFs.size(); i++){
                    indices_Y.push_back(Y.DOFs[i].index);
                }
                LIST_BLOCK_MATRIX_ADMISSIBLES.push_back({std::move(indices_X), std::move(indices_Y)});
            }
            else if((X.child1==nullptr&& X.child2==nullptr) || (Y.child1==nullptr&& Y.child2==nullptr)){
                std::vector<int>indices_X;
                std::vector<int>indices_Y;
                indices_X.reserve(X.DOFs.size());
                indices_Y.reserve(Y.DOFs.size());
                for (int i=0; i<X.DOFs.size(); i++){
                    indices_X.push_back(X.DOFs[i].index);
                }
                for (int i=0; i<Y.DOFs.size(); i++){
                    indices_Y.push_back(Y.DOFs[i].index);
                }
                LIST_BLOCK_MATRIX_DIAG.push_back({std::move(indices_X), std::move(indices_Y)});
            }
            else{
                construct_bloc(*X.child1, *Y.child1);
                construct_bloc(*X.child1, *Y.child2);
                construct_bloc(*X.child2, *Y.child2);
            }
        }
        else{
            if (eta_admissible(X, Y, eta)){
                std::vector<int>indices_X;
                std::vector<int>indices_Y;
                indices_X.reserve(X.DOFs.size());
                indices_Y.reserve(Y.DOFs.size());
                for (int i=0; i<X.DOFs.size(); i++){
                    indices_X.push_back(X.DOFs[i].index);
                }
                for (int i=0; i<Y.DOFs.size(); i++){
                    indices_Y.push_back(Y.DOFs[i].index);
                }
                LIST_BLOCK_MATRIX_ADMISSIBLES.push_back({std::move(indices_X), std::move(indices_Y)});
            }
            else if((X.child1==nullptr&& X.child2==nullptr) || (Y.child1==nullptr&& Y.child2==nullptr)){
                std::vector<int>indices_X;
                std::vector<int>indices_Y;
                indices_X.reserve(X.DOFs.size());
                indices_Y.reserve(Y.DOFs.size());
                for (int i=0; i<X.DOFs.size(); i++){
                    indices_X.push_back(X.DOFs[i].index);
                }
                for (int i=0; i<Y.DOFs.size(); i++){
                    indices_Y.push_back(Y.DOFs[i].index);
                }
                LIST_BLOCK_MATRIX_NON_ADMISSIBLES.push_back({std::move(indices_X), std::move(indices_Y)});
            }
            else{
                construct_bloc(*X.child1, *Y.child1);
                construct_bloc(*X.child1, *Y.child2);
                construct_bloc(*X.child2, *Y.child1);
                construct_bloc(*X.child2, *Y.child2);
            }
        }
    }
    public:
    std::vector<std::array<std::vector<int>, 2>> LIST_BLOCK_MATRIX_NON_ADMISSIBLES;
    std::vector<std::array<std::vector<int>, 2>> LIST_BLOCK_MATRIX_ADMISSIBLES;
    std::vector<std::array<std::vector<int>, 2>> LIST_BLOCK_MATRIX_DIAG;
    Tree_Box(const DOFTree &TREE)
    {
        construct_bloc(TREE, TREE);
    }
};

//////////////////////////////////////////////////////
/////////////////// CALCULS COEFFS ///////////////////
//////////////////////////////////////////////////////

cplx eval_point(const std::vector<Segment> &segs, const int &i, const int &j){
    if (j!=i){
        auto lambda_x= [&segs, i](Point x){return quad.green_segment_quadrature(x, segs[i].a, segs[i].b); };
        return (quad.segment_quadrature(lambda_x , segs[j].a, segs[j].b));
    }
    else{
        const Point diff={ segs[0].b[0] - segs[0].a[0], segs[0].b[1] - segs[0].a[1] };
        const double h_2=std::hypot(diff[0], diff[1])*std::hypot(diff[0], diff[1]);
        return (1i/4.0 -1/(2*std::numbers::pi)*(std::log(variables::k/2)+variables::GAMMA_EULER+std::log(std::sqrt(h_2))+ 3./2. ))*h_2;
    }
}

Eigen::VectorXcd eval_ligne(const std::vector<Segment> &segs, const std::vector<int> &X, const std::vector<int> &Y, const int &i){
    int x_size= X.size();
    int y_size= Y.size();
    Eigen::VectorXcd ligne(y_size);
    auto lambda_x= [&segs, &X, i](Point x){return quad.green_segment_quadrature(x, segs[X[i]].a, segs[X[i]].b); };
    for (int j=0; j<y_size; j++){
        ligne[j]=quad.segment_quadrature(lambda_x , segs[Y[j]].a, segs[Y[j]].b);
    }
    return ligne;
}

Eigen::VectorXcd eval_colone(const std::vector<Segment> &segs, const std::vector<int> &X, const std::vector<int> &Y, const int &j){
    int x_size= X.size();
    int y_size= Y.size();
    Eigen::VectorXcd colone(x_size);
    auto lambda_y= [&segs, &Y, j](Point x){return quad.green_segment_quadrature(x, segs[Y[j]].a, segs[Y[j]].b); };
    for (int i=0; i<x_size; i++){
        colone[i]=quad.segment_quadrature(lambda_y , segs[X[i]].a, segs[X[i]].b);
    }
    return colone;
}

//////////////////////////////////////////////////////
//////////////////// ACA PARTIAL /////////////////////
//////////////////////////////////////////////////////

std::array<Eigen::MatrixXcd, 2>aca_pp(const std::vector<Segment> &segs, const std::vector<int> &X, const std::vector<int> &Y, double eps) {
    const int m = X.size();
    const int n = Y.size();
    const Eigen::Index kmax = std::min(m, n);

    // Mélange aléatoire des indices de lignes
    std::vector<Eigen::Index> row_indices(m);
    std::iota(row_indices.begin(), row_indices.end(), 0);
    std::mt19937 gen(42); // Remplacer 42 par std::random_device{}() pour un tirage non déterministe
    std::shuffle(row_indices.begin(), row_indices.end(), gen);

    std::vector<bool> used_cols(n, false);
    std::vector<Eigen::VectorXcd> histU;
    std::vector<Eigen::VectorXcd> histV;

    double norm_approx_sq = 0.0;

    for (Eigen::Index step = 0; step < kmax; ++step) {
        const Eigen::Index ik = row_indices[step];

        // Résidu sur la ligne ik : R_row = A(ik, :) - somme(U_l(ik) * V_l)
        Eigen::VectorXcd R_row = eval_ligne(segs, X, Y, ik);
        for (size_t l = 0; l < histU.size(); ++l) {
            R_row -= histU[l](ik) * histV[l];
        }

        // Recherche du pivot maximum parmi les colonnes non utilisées
        Eigen::Index jk = -1;
        double val_max = 0.0;
        for (Eigen::Index j = 0; j < n; ++j) {
            if (!used_cols[j]) {
                const double abs_val = std::abs(R_row(j));
                if (abs_val > val_max) {
                    val_max = abs_val;
                    jk = j;
                }
            }
        }

        if (jk == -1 || val_max == 0.0) {
            break;
        }
        used_cols[jk] = true;

        const std::complex<double> delta = R_row(jk);

        // Calcul du vecteur colonne U
        Eigen::VectorXcd U = eval_colone(segs, X, Y, jk);
        for (size_t l = 0; l < histU.size(); ++l) {
            U -= histU[l] * histV[l](jk);
        }
        U /= delta;

        const Eigen::VectorXcd& V = R_row;

        // Mise à jour de la norme de Frobenius au carré de l'approximation
        const double normU = U.norm();
        const double normV = V.norm();
        double cross_terms = 0.0;
        for (size_t l = 0; l < histU.size(); ++l) {
            cross_terms += std::real(histU[l].dot(U) * histV[l].dot(V));
        }
        norm_approx_sq += (normU * normU) * (normV * normV) + 2.0 * cross_terms;

        histU.push_back(std::move(U));
        histV.push_back(std::move(V));

        if (normU * normV <= eps * std::sqrt(norm_approx_sq)) {
            break;
        }
    }

    const size_t rank = histU.size();
    Eigen::MatrixXcd U(m, rank);
    Eigen::MatrixXcd V(n, rank);

    for (size_t l = 0; l < rank; ++l) {
        U.col(l) = histU[l];
        V.col(l) = histV[l];
    }

    return {std::move(U), std::move(V)};
}

//////////////////////////////////////////////////////
////////////////////// H-MATRIX //////////////////////
//////////////////////////////////////////////////////

struct Dense{
    const std::vector<int>* Indices_X;
    const std::vector<int>* Indices_Y;
    Eigen::MatrixXcd Matrice_dense_X_Y;
};

struct Low_Rank{
    const std::vector<int>* Indices_X;
    const std::vector<int>* Indices_Y;
    std::array<Eigen::MatrixXcd, 2> UV;
};

class H_Matrix{
    private:
    std::vector<Dense> list_dense;
    std::vector<Dense> list_diag;
    std::vector<Low_Rank> list_low_rank;
    void Matrix_Storage(const std::vector<Segment> &segs, const Tree_Box &Mesh_Tesselation, const double &eps){
        const int size_non_admissible=Mesh_Tesselation.LIST_BLOCK_MATRIX_NON_ADMISSIBLES.size();
        list_dense.reserve((size_non_admissible / nbTask) + 1);
        for (int k=0; k<size_non_admissible;k++){
            if(k%nbTask==myRank){
                const auto& Pair= Mesh_Tesselation.LIST_BLOCK_MATRIX_NON_ADMISSIBLES[k];
                const auto& Index_X = Pair[0];
                const auto& Index_Y = Pair[1];
                int size_x = Index_X.size();
                int size_y = Index_Y.size();
                Eigen::MatrixXcd M(size_x, size_y);
                for (int i=0; i<size_x; i++){
                    for (int j=0; j<size_y; j++){
                        M(i,j)= eval_point(segs, Index_X[i], Index_Y[j]);
                    }
                }
                list_dense.push_back({&Index_X, &Index_Y, std::move(M)});
            }
        }
        const int size_diag=Mesh_Tesselation.LIST_BLOCK_MATRIX_DIAG.size();
        list_diag.reserve((size_diag/nbTask)+1);
        for (int k=0; k<size_diag; k++){
            if(k%nbTask==myRank){
                const auto& Pair=Mesh_Tesselation.LIST_BLOCK_MATRIX_DIAG[k];
                const auto& Index_X = Pair[0];
                const auto& Index_Y = Pair[1];
                int size_x = Index_X.size();
                int size_y = Index_Y.size();
                Eigen::MatrixXcd M(size_x, size_y);
                for (int i=0; i<size_x; i++){
                    for (int j=0; j<i; j++){
                        M(i,j)= eval_point(segs, Index_X[i], Index_Y[j]);
                        M(j,i)=M(i,j);
                    }
                }
                list_diag.push_back({&Index_X, &Index_Y, std::move(M)});
            }
        }
        const int size_admissible=Mesh_Tesselation.LIST_BLOCK_MATRIX_ADMISSIBLES.size();
        list_low_rank.reserve((size_admissible/nbTask)+1);
        for (int k=0; k<size_admissible; k++){
            if(k%nbTask==myRank){
                const auto& Pair=Mesh_Tesselation.LIST_BLOCK_MATRIX_ADMISSIBLES[k];
                const auto& Index_X = Pair[0];
                const auto& Index_Y = Pair[1];
                list_low_rank.push_back({&Index_X, &Index_Y, aca_pp(segs, Index_X, Index_Y, eps)});
            }
        }
        return;
    }
    public:
    H_Matrix(const Tree_Box &Mesh_Tesselation, const std::vector<Segment> &segs, const double &eps)
    {
        Matrix_Storage(segs, Mesh_Tesselation, eps);
    }
    Eigen::VectorXcd Hmatvec(const Eigen::VectorXcd &x) const{
        int x_size= x.size();
        Eigen::VectorXcd result_loc = Eigen::VectorXcd::Zero(x_size);
        Eigen::VectorXcd result(x_size);
        for (const auto& dense : list_dense){
            const auto& index_x =*dense.Indices_X;
            const auto& index_y =*dense.Indices_Y;
            Eigen::VectorXcd x_loc(index_y.size());
            for (int j=0; j< index_y.size(); j++){
                x_loc(j) = x(index_y[j]);
            }
            Eigen::VectorXcd x_loc_transpose(index_x.size());
            for (int j=0; j< index_x.size(); j++){
                x_loc_transpose(j) = x(index_x[j]);
            }
            Eigen::VectorXcd y_loc = dense.Matrice_dense_X_Y * x_loc;
            Eigen::VectorXcd y_loc_transpose = dense.Matrice_dense_X_Y.transpose() * x_loc_transpose;
            for (int i=0; i< index_x.size(); i++){
                result_loc[index_x[i]]+=y_loc[i];
            }
            for (int i=0; i< index_y.size(); i++){
                result_loc[index_y[i]]+=y_loc_transpose[i];
            }
        }
        for (const auto& diag : list_diag){
            const auto& index_x =*diag.Indices_X;
            const auto& index_y =*diag.Indices_Y;
            Eigen::VectorXcd x_loc(index_y.size());
            for (int j=0; j< index_y.size(); j++){
                x_loc(j) = x(index_y[j]);
            }
            Eigen::VectorXcd y_loc = diag.Matrice_dense_X_Y * x_loc;
            for (int i=0; i< index_x.size(); i++){
                result_loc[index_x[i]]+=y_loc[i];
            }
        }
        for (const auto& low_rank : list_low_rank){
            const auto& index_x =*low_rank.Indices_X;
            const auto& index_y =*low_rank.Indices_Y;
            Eigen::VectorXcd x_loc(index_y.size());
            for (int j=0; j< index_y.size(); j++){
                x_loc(j) = x(index_y[j]);
            }
            Eigen::VectorXcd x_loc_transpose(index_x.size());
            for (int j=0; j< index_x.size(); j++){
                x_loc_transpose(j) = x(index_x[j]);
            }
            Eigen::VectorXcd y_loc = low_rank.UV[0]*(low_rank.UV[1].transpose()*x_loc);
            Eigen::VectorXcd y_loc_transpose = low_rank.UV[1]*(low_rank.UV[0].transpose()*x_loc_transpose);
            for (int i=0; i< index_x.size(); i++){
                result_loc[index_x[i]]+=y_loc[i];
            }
            for (int i=0; i< index_y.size(); i++){
                result_loc[index_y[i]]+=y_loc_transpose[i];
            }
        }
        MPI_Allreduce(result_loc.data(), result.data(), x_size, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD);
        return result;
    }
};

//////////////////////////////////////////////////////
//////////////////// GMRES SOLVER ////////////////////
//////////////////////////////////////////////////////

void GMRES(const H_Matrix &Matrix_Green, const Eigen::VectorXcd &b, Eigen::VectorXcd &x, const int &iter_max, const int &max_restart, const double & tol){
    double norme_b= b.norm();
    if (norme_b<=1e-14){
        x.setZero();
        return;
    }
    std::vector<Eigen::VectorXcd> V;
    V.reserve(iter_max + 1);
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(iter_max + 1, iter_max);
    for (int restart=0; restart<max_restart; restart++){
        Eigen::VectorXcd r = b - Matrix_Green.Hmatvec(x);
        double beta = r.norm();
        if (beta/norme_b<=tol){
            return;
        }
        V.clear(); 
        V.push_back(r / beta);
        H.setZero();
        Eigen::VectorXcd y;
        int iter=0;
        while (iter<iter_max)
        {
            Eigen::VectorXcd w = Matrix_Green.Hmatvec(V[iter]);
            for (int i=0; i<=iter; i++){
                H(i, iter)=V[i].dot(w);
                w-=H(i, iter)*V[i];
            }
            double h_next = w.norm();
            if (h_next>1e-10){
                H(iter + 1, iter) = h_next;
                V.push_back(w/h_next);
            }
            Eigen::MatrixXcd H_sub= H.block(0, 0, iter + 2, iter + 1);
            Eigen::VectorXcd e1_beta=Eigen::VectorXcd::Zero(iter + 2);
            e1_beta(0)=beta;
            y = H_sub.colPivHouseholderQr().solve(e1_beta);
            double z=(e1_beta - H_sub * y).norm();
            if (h_next<=1e-10 || z/norme_b<= tol){
                break;
            }
            iter++;
        }
        for (Eigen::Index i = 0; i < y.size(); ++i){
            x += y(i)*V[i];
        }
    }
    return;
}   

//////////////////////////////////////////////////////
////////////////// TRACE DE NEUMANN //////////////////
//////////////////////////////////////////////////////








