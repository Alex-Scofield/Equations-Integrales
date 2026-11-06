#include <iostream>
#include <cmath>
#include <numbers>
#include <vector>
#include <complex>
#include <chrono> 
#include <fstream>
#include <numeric>
#include <functional>
#include <algorithm>
#include <memory>
#include <utility>


using namespace std;
using namespace std::literals::complex_literals;
double eta= 3.0;

//////////////////////////////////////////////////////
////////////////// SPECIAL TYPE //////////////////////
//////////////////////////////////////////////////////

using Point = std::array<double, 2>;
using cplx  = std::complex<double>;
struct Segment { Point a, b; };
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

// !!!!!!!!!!!!!!!!!!! NEED TO CHECK THAT THE DOFS
// SO THE SIZE OF THE MESH IS A POWER OF 2 !!!!!!!!

class DOFTree{
    public:
    std::vector<DOF> DOFs;
    int Nleaf;
    int level;
    std::unique_ptr<DOFTree> child1;
    std::unique_ptr<DOFTree> child2;
    DOFTree(std::vector<DOF> dofs, std::vector<DOFTree*>& list_leaves, int nleaf, int lvl = 0) 
        : DOFs(std::move(dofs)), Nleaf(nleaf), level(lvl) 
        {   
            construct_children_median(list_leaves);
        }
    private:
    std::vector<DOF> interclasser(std::vector<DOF> A, std::vector<DOF> B, bool direction){
        if(A.empty()){
            return B;
        }
        if(B.empty()){
            return A;
        }
        if (direction){
            if(A[0].pos_x<=B[0].pos_x){
                std::vector<DOF> suite = interclasser(std::vector<DOF>(A.begin() + 1, A.end()), B, direction);
                suite.insert(suite.begin(), std::move(A[0]));
                return suite;
            }
            else{
                std::vector<DOF> suite = interclasser(A, std::vector<DOF>(B.begin() + 1, B.end()), direction);
                suite.insert(suite.begin(), std::move(B[0]));
                return suite;
            }
        }
        else{
            if(A[0].pos_y<=B[0].pos_y){
                std::vector<DOF> suite = interclasser(std::vector<DOF>(A.begin() + 1, A.end()), B, direction);
                suite.insert(suite.begin(), std::move(A[0]));
                return suite;
            }
            else{
                std::vector<DOF> suite = interclasser(A, std::vector<DOF>(B.begin() + 1, B.end()), direction);
                suite.insert(suite.begin(), std::move(B[0]));
                return suite;
            }
        }
    }
    
    void tri_fusion_DOF(std::vector<DOF>& T,bool direction){
        int size = T.size();
        if (size<=1){
            return;
        }
        else{
            std::vector<DOF> A(T.begin(), T.begin()+size/2);
            std::vector<DOF> B(T.begin()+size/2, T.end());
            tri_fusion_DOF(A, direction); 
            tri_fusion_DOF(B, direction); 
            T=interclasser(std::move(A), std::move(B), direction);
        }
    }

    std::vector<DOF> interclasser_index(std::vector<DOF> A, std::vector<DOF> B){
        if(A.empty()){
            return B;
        }
        if(B.empty()){
            return A;
        }
        if(A[0].index<=B[0].index){
                std::vector<DOF> suite = interclasser_index(std::vector<DOF>(A.begin() + 1, A.end()), B);
                suite.insert(suite.begin(), std::move(A[0]));
                return suite;
            }
            else{
                std::vector<DOF> suite = interclasser_index(A, std::vector<DOF>(B.begin() + 1, B.end()));
                suite.insert(suite.begin(), std::move(B[0]));
                return suite;
            }
    }
    
    void tri_fusion_DOF_index(std::vector<DOF>& T){
        int size = T.size();
        if (size<=1){
            return;
        }
        else{
            std::vector<DOF> A(T.begin(), T.begin()+size/2);
            std::vector<DOF> B(T.begin()+size/2, T.end());
            tri_fusion_DOF_index(A); 
            tri_fusion_DOF_index(B); 
            T=interclasser_index(std::move(A), std::move(B));
        }
    }

    void construct_children_median(std::vector<DOFTree*>& list){
        if (DOFs.size() % 2 !=0) {
                throw std::invalid_argument("MESH NEED TO BE A POWER OF 2");
            }
        if (DOFs.size() <= static_cast<size_t>(Nleaf)){
            list.push_back(this);
            child1=nullptr;
            child2=nullptr;
            return;
        }
        int n = DOFs.size();
        std::vector<DOF> DOFs1(DOFs.begin(), DOFs.begin()+ n/2);
        std::vector<DOF> DOFs2(DOFs.begin()+n/2, DOFs.end());
        child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1);
        child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1);
    }
    
    void construct_children_middle(std::vector<DOFTree*>& list){
        if (DOFs.size() <= static_cast<size_t>(Nleaf)){
            list.push_back(this);
            child1=nullptr;
            child2=nullptr;
            return;
        }
        std::vector<DOF> DOFs1;
        std::vector<DOF> DOFs2;
        std::vector<DOF> temp_frontiere;
        std::array<double, 4>Box_val;
        Box_val=Box_size(*this);
        double cutoff_point=(Box_val[1]+ Box_val[0])/2;
        std::function<double(DOF)> cut_direction = [](DOF X) { return X.pos_x; };
        bool direction_x=true;
        if (abs(Box_val[1] - Box_val[0]) <= abs(Box_val[3]- Box_val[2])){
            direction_x=false;
            cutoff_point=(Box_val[3]+ Box_val[2])/2;
            cut_direction = [](DOF X) { return X.pos_y; };
        }    
        tri_fusion_DOF_index(this->DOFs);
        for (auto dof : this->DOFs){
            if (cut_direction(dof)>cutoff_point+1e-10){
                DOFs1.push_back(dof);
            }
            else if (cut_direction(dof)<cutoff_point-1e-10){
                DOFs2.push_back(dof);
            }
            else{
                temp_frontiere.push_back(dof);
            }
        }
        tri_fusion_DOF_index(temp_frontiere);
        if(temp_frontiere.size()%2==0 && temp_frontiere.size()!=0){
            for (int i=0; i<temp_frontiere.size()/2; i++){
                if (DOFs1[0].index<=DOFs2[0].index){
                    DOFs1.insert(DOFs1.begin(), temp_frontiere[i]);
                    DOFs2.insert(DOFs2.begin(), temp_frontiere[i+temp_frontiere.size()/2]);
                }
                else{
                    DOFs2.insert(DOFs2.begin(), temp_frontiere[i]);
                    DOFs1.insert(DOFs1.begin(), temp_frontiere[i+temp_frontiere.size()/2]);
                }
            }
        }
        
        if(temp_frontiere.size()%2==1){
            for (auto dof : temp_frontiere){
                if (DOFs1.size()<= DOFs2.size()){
                    DOFs1.insert(DOFs1.begin(), dof);
                }
                else {
                    DOFs2.insert(DOFs2.begin(), dof);
                }
            }
        }

        if (DOFs1.size()==0 || DOFs2.size()==0){
            list.push_back(this);
            child1=nullptr;
            child2=nullptr;
        }
        tri_fusion_DOF_index(DOFs1);
        tri_fusion_DOF_index(DOFs2);
        // std::cout<< "DOFs1[0].index: " << DOFs1[0].index<< std::endl;
        //  std::cout<< "DOFs2[0].index: " << DOFs2[0].index<< std::endl;
        //  std::cout <<"//////////////////"<< std::endl;
        if (DOFs1[0].index<=DOFs2[0].index){
            child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1);
            child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1);
        }
        else{
            child1=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1);
            child2=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1);
        }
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
    return (Box_val[1]-Box_val[0])*(Box_val[1]-Box_val[0])+(Box_val[3]-Box_val[2])*(Box_val[3]-Box_val[2]);
}

double Distance_box(const DOFTree &X, const DOFTree &Y){
    std::array<double, 4> Box_val_x;
    Box_val_x = Box_size(X);
    std::array<double, 4> Box_val_y;
    Box_val_y = Box_size(Y);
    double delta_x=std::max({0.0, Box_val_x[0] - Box_val_y[1], Box_val_y[0] - Box_val_x[1]});
    double delta_y=std::max({0.0, Box_val_x[2] - Box_val_y[3], Box_val_y[2] - Box_val_x[3]});
    return delta_x*delta_x+delta_y*delta_y;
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

class H_matrix{
    private:
    void construct_bloc_matrix(const DOFTree &X, const DOFTree &Y){
        if (eta_admissible(X, Y, eta)){
            LIST_BLOCK_MATRIX.push_back({std::cref(X),std::cref(Y), 1});
        }
        else if((X.child1==nullptr&& X.child2==nullptr) || 
        (Y.child1==nullptr&& Y.child2==nullptr)){
            LIST_BLOCK_MATRIX.push_back({std::cref(X),std::cref(Y), 0});
        }
        else{
            construct_bloc_matrix(*X.child1, *Y.child1);
            construct_bloc_matrix(*X.child1, *Y.child2);
            construct_bloc_matrix(*X.child2, *Y.child1);
            construct_bloc_matrix(*X.child2, *Y.child2);
        }
    }
    public:
    std::vector<DOFTree*> &NODE_LIST;
    std::vector<std::tuple<std::reference_wrapper<const DOFTree>, std::reference_wrapper<const DOFTree>, int>> LIST_BLOCK_MATRIX;
    H_matrix(const DOFTree &TREE, std::vector<DOFTree*> &node_list )
    :NODE_LIST(node_list) {
        construct_bloc_matrix(TREE, TREE);
    }
};

//////////////////////////////////////////////////////
/////////////////////// MAIN /////////////////////////
//////////////////////////////////////////////////////

///MAIN IS MOSTLY AI

int main() {
    int N=std::pow(2,10);
    int Nleaf=std::pow(2, 4);
    std::vector<DOF> DOFs(N);
    for (int k=0; k<N; k++){
        const auto theta= 2.0*std::numbers::pi*k/N;
        DOFs[k]={std::cos(theta),std::sin(theta),k};
    }

    int square_size= N;
    std::vector<DOF> DOFsquare(square_size);
    // On divise le carré en 4 portions égales (une par côté)
    int points_par_cote = square_size / 4;
     
    
    // --- PORTION 1 : Flanc Gauche (Partie basse) ---
    // Part de (0, 0.5) et descend jusqu'à juste avant (0, 0)
    for (int i = 0; i < points_par_cote / 2; i++) {
        double t = (double)i / (points_par_cote / 2);
        double y_val = 0.5 - 0.5 * t;
        DOFsquare[i] = {0.0, y_val, i};
    }

    // --- PORTION 2 : Côté Bas ---
    // Part de (0, 0) et va de gauche à droite jusqu'à juste avant (1, 0)
    for (int i = points_par_cote / 2; i < points_par_cote / 2 + points_par_cote; i++) {
        double t = (double)(i - points_par_cote / 2) / points_par_cote;
        DOFsquare[i] = {t, 0.0, i};
    }

    // --- PORTION 3 : Côté Droit ---
    // Part de (1, 0) et monte de bas en haut jusqu'à juste avant (1, 1)
    for (int i = points_par_cote / 2 + points_par_cote; i < points_par_cote / 2 + 2 * points_par_cote; i++) {
        double t = (double)(i - (points_par_cote / 2 + points_par_cote)) / points_par_cote;
        DOFsquare[i] = {1.0, t, i};
    }

    // --- PORTION 4 : Côté Haut ---
    // Part de (1, 1) et va de droite à gauche jusqu'à juste avant (0, 1)
    for (int i = points_par_cote / 2 + 2 * points_par_cote; i < points_par_cote / 2 + 3 * points_par_cote; i++) {
        double t = (double)(i - (points_par_cote / 2 + 2 * points_par_cote)) / points_par_cote;
        DOFsquare[i] = {1.0 - t, 1.0, i};
    }

    // --- PORTION 5 : Flanc Gauche (Partie haute) ---
    // Part de (0, 1) et descend jusqu'à juste avant (0, 0.5) pour boucler le circuit
    for (int i = points_par_cote / 2 + 3 * points_par_cote; i < square_size; i++) {
        double t = (double)(i - (points_par_cote / 2 + 3 * points_par_cote)) / (points_par_cote / 2);
        double y_val = 1.0 - 0.5 * t;
        DOFsquare[i] = {0.0, y_val, i};
    }

    /*
    
    for (int i=0 ;i<square_size/4; i++){
        DOFsquare[i]={4.0*i/square_size, 1.0, i};
    }
    for (int i=square_size/4 ;i<2*square_size/4; i++){
        DOFsquare[i]={1.0, 4.0*(i+1-(square_size/4))/square_size, i};
    }
    for (int i=2*square_size/4 ;i<3*square_size/4; i++){
        DOFsquare[i]={4.0*(3*square_size/4-i)/square_size, 0.0, i};
    }
    for (int i=3*square_size/4 ;i<square_size; i++){
        DOFsquare[i]={0.0, 4.0*(i-(3*square_size/4))/square_size, i};
    }*/

    
    std::vector<DOFTree*> node_list;
    DOFTree racine(DOFsquare, node_list, Nleaf, 0);
    int taille=node_list.size();
    // for (int i=0; i<taille; i++){
    //     //      std::cout<< "Index: " << node_list[i]->DOFs.data()->index << std::endl;
    //     //}
    //     for (const auto& dof : node_list[i]->DOFs) {
    //         std::cout << "Index: " << dof.index 
    //                  << " | X: " << dof.pos_x 
    //                  << " | Y: " << dof.pos_y << std::endl;

    //     }
    //     std::cout<< "//////" <<std::endl;
    // }
    
    H_matrix h_mat(racine, node_list);
    double sum=0.0;
    for (const auto& pair_bloc :h_mat.LIST_BLOCK_MATRIX){
        const DOFTree& node_x = std::get<0>(pair_bloc).get(); 
        const DOFTree& node_y = std::get<1>(pair_bloc).get();
        int est_admissible  = std::get<2>(pair_bloc);
        int row_min = node_x.DOFs.front().index;
        int row_max = node_x.DOFs.back().index;
        int col_min = node_y.DOFs.front().index;
        int col_max = node_y.DOFs.back().index;
        sum+= (row_max-row_min+1)*(col_max-col_min+1);
    }
    std::cout<< std::setprecision(17) << "Valeur de la somme " << sum <<std::endl;
    std::cout << std::setprecision(17) << "Valeur attendue de la somme " <<N*N<< std::endl;


    std::ofstream fichier("matrix_partition.txt");
    if (!fichier.is_open()) {
        std::cerr << "Erreur d'ouverture du fichier !" << std::endl;
        return 1;
    }

    for (const auto& block : h_mat.LIST_BLOCK_MATRIX) {
        // Extraction des éléments du tuple avec std::get
        const DOFTree& X = std::get<0>(block).get();
        const DOFTree& Y = std::get<1>(block).get();
        int est_admissible = std::get<2>(block);

        int min_idx_x = X.DOFs[0].index; int max_idx_x = X.DOFs[0].index;
        for (const auto& d : X.DOFs) {
            if (d.index < min_idx_x) min_idx_x = d.index;
            if (d.index > max_idx_x) max_idx_x = d.index;
        }

        int min_idx_y = Y.DOFs[0].index; int max_idx_y = Y.DOFs[0].index;
        for (const auto& d : Y.DOFs) {
            if (d.index < min_idx_y) min_idx_y = d.index;
            if (d.index > max_idx_y) max_idx_y = d.index;
        }

        // Format : min_X max_X min_Y max_Y type
        fichier << min_idx_x << " " << max_idx_x << " " << min_idx_y << " " << max_idx_y << " " << est_admissible << "\n";
    }

    fichier.close();
    std::cout << "Fichier exporte avec succes !" << std::endl;
    ////////////////////////////////////////////////////
    //////////////////////////SHOW THE MESH/////////////
    ////////////////////////////////////////////////////

        std::ofstream fichier_feuilles("arbre_feuilles.bin", std::ios::binary);
    if (!fichier_feuilles) {
        std::cerr << "Erreur : Impossible de créer le fichier binaire." << std::endl;
        return 1;
    }
    
    // 1. Écriture du nombre total de feuilles
    uint64_t nb_feuilles = node_list.size();
    fichier_feuilles.write(reinterpret_cast<const char*>(&nb_feuilles), sizeof(nb_feuilles));

    // 2. Écriture des données de chaque feuille
    for (const auto* feuille : node_list) {
        // Taille de la feuille actuelle
        uint64_t taille_feuille = feuille->DOFs.size();
        fichier_feuilles.write(reinterpret_cast<const char*>(&taille_feuille), sizeof(taille_feuille));

        // Bloc mémoire des DOFs de la feuille d'un seul coup (ultra rapide)
        fichier_feuilles.write(reinterpret_cast<const char*>(feuille->DOFs.data()), taille_feuille * sizeof(DOF));
    }

    fichier_feuilles.close();
    std::cout << "Structure de l'arbre exportée avec succès (" << nb_feuilles << " feuilles)." << std::endl;
    return 0;
}


/*
int main(){
    int N=std::pow(2,6);
    std::vector<DOF> DOFs(N);
    for (int k=0; k<N; k++){
        const auto theta= 2.0*std::numbers::pi*k/N;
        DOFs[k]={std::cos(theta),std::sin(theta),k};
    }

    int square_size= N;
    std::vector<DOF> DOFsquare(square_size);
    for (int i=0 ;i<=square_size/4; i++){
        DOFsquare[i]={4.0*i/square_size, 1.0, i};
    }
    for (int i=square_size/4+1 ;i<2*square_size/4; i++){
        DOFsquare[i]={4.0*(i-(square_size/4))/square_size, 0.0, i};
    }
    for (int i=2*square_size/4 ;i<3*square_size/4; i++){
        DOFsquare[i]={0.0, 4.0*(i-(2*square_size/4))/square_size, i};
    }
    for (int i=3*square_size/4 ;i<square_size; i++){
        DOFsquare[i]={1.0, 4.0*(i-(3*square_size/4))/square_size, i};
    }

    
    std::vector<DOFTree*> node_list;
    DOFTree racine(DOFsquare, node_list, std::pow(2, 3), 0);
    //node_list = tri_fusion_DOF(node_list);    
    int taille=node_list.size();
    for (int i=0; i<taille; i++){
        std::cout<< node_list[i]->DOFs.data()->index<<std::endl;
    }
    H_matrix h_matrice(racine, node_list);

    std::cout<< "taille matrice "<<h_matrice.LIST_BLOCK_MATRIX.size()<<std::endl;
    std::cout<< "N "<<N<<std::endl;
    std::cout<< "profondeur "<< std::log2(N/4)<<std::endl;

    double sum=0.0;
    for (const auto& pair_bloc :h_matrice.LIST_BLOCK_MATRIX){
        const DOFTree& node_x = pair_bloc[0].get(); 
        const DOFTree& node_y = pair_bloc[1].get();
        int row_min = node_x.DOFs.front().index;
        int row_max = node_x.DOFs.back().index;
        int col_min = node_y.DOFs.front().index;
        int col_max = node_y.DOFs.back().index;
        sum+= (row_max-row_min+1)*(col_max-col_min+1);
    }
    std::cout<< std::setprecision(17) << "Valeur de la somme " << sum <<std::endl;
    std::cout << std::setprecision(17) << "Valeur attendue de la somme " <<N*N<< std::endl;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////DATA FOR PYTHON AI/////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        // --- EXPORTATION DU PARTITIONNEMENT DE LA H-MATRICE (CONFORME PAIRES) ---
    std::ofstream fichier_hmat("partition_hmatrice.bin", std::ios::binary);
    if (!fichier_hmat) {
        std::cerr << "Erreur : Impossible de créer le fichier de la H-Matrice." << std::endl;
        return 1;
    }

    // 1. Écriture du nombre total de blocs
    uint64_t nb_blocs = h_matrice.LIST_BLOCK_MATRIX.size(); 
    fichier_hmat.write(reinterpret_cast<const char*>(&nb_blocs), sizeof(nb_blocs));

    // 2. Écriture de chaque paire de cluster
    for (const auto& paire_bloc : h_matrice.LIST_BLOCK_MATRIX) {
        // CORRECTION ICI : On extrait la paire {Ligne, Colonne} depuis le std::array/std::pair
        const DOFTree& noeud_row = paire_bloc[0].get(); 
        const DOFTree& noeud_col = paire_bloc[1].get();

        // Extraction des bornes géométriques des indices portés par chaque cluster
        int row_min = noeud_row.DOFs.front().index;
        int row_max = noeud_row.DOFs.back().index;
        int col_min = noeud_col.DOFs.front().index;
        int col_max = noeud_col.DOFs.back().index;
        
        // Calcul du critère d'admissibilité (1 = Rang faible / Bleu, 0 = Rang plein / Rouge)
        bool admissible = eta_admissible(noeud_row, noeud_col, eta); 

        // Écriture du bloc d'un seul coup
        fichier_hmat.write(reinterpret_cast<const char*>(&row_min), sizeof(int));
        fichier_hmat.write(reinterpret_cast<const char*>(&row_max), sizeof(int));
        fichier_hmat.write(reinterpret_cast<const char*>(&col_min), sizeof(int));
        fichier_hmat.write(reinterpret_cast<const char*>(&col_max), sizeof(int));
        fichier_hmat.write(reinterpret_cast<const char*>(&admissible), sizeof(bool));
    }

    fichier_hmat.close();
    std::cout << "Partitionnement H-Matrice exporté avec succès (" << nb_blocs << " blocs)." << std::endl;
    std::cout << "Taille mesh " << N << std::endl; 

    ////////////////////////////////////////////////////
    //////////////////////////SHOW THE MESH/////////////
    ////////////////////////////////////////////////////

        std::ofstream fichier("arbre_feuilles.bin", std::ios::binary);
    if (!fichier) {
        std::cerr << "Erreur : Impossible de créer le fichier binaire." << std::endl;
        return 1;
    }
    
    // 1. Écriture du nombre total de feuilles
    uint64_t nb_feuilles = node_list.size();
    fichier.write(reinterpret_cast<const char*>(&nb_feuilles), sizeof(nb_feuilles));

    // 2. Écriture des données de chaque feuille
    for (const auto* feuille : node_list) {
        // Taille de la feuille actuelle
        uint64_t taille_feuille = feuille->DOFs.size();
        fichier.write(reinterpret_cast<const char*>(&taille_feuille), sizeof(taille_feuille));

        // Bloc mémoire des DOFs de la feuille d'un seul coup (ultra rapide)
        fichier.write(reinterpret_cast<const char*>(feuille->DOFs.data()), taille_feuille * sizeof(DOF));
    }

    fichier.close();
    std::cout << "Structure de l'arbre exportée avec succès (" << nb_feuilles << " feuilles)." << std::endl;
    //FOR SQUARE
    // --- CODE D'EXPORTATION ---
    std::ofstream file("dof_data.csv");
    if (!file.is_open()) {
        std::cerr << "Erreur lors de l'ouverture du fichier !" << std::endl;
        return 1;
    }

    // Écriture de l'en-tête (header)
    file << "x,y,id\n";

    // Écriture des données
    for (const auto& dof : DOFsquare) {
        file << dof.pos_x << "," << dof.pos_y << "," << dof.index << "\n";
    }

    file.close();
    std::cout << "Donnees exportees avec succes dans dof_data.csv" << std::endl;

    return 0;
}*/
