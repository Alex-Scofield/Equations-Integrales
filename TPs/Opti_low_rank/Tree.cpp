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
#include <array>
#include <cstdint>
#include <iomanip>
#include <random>
#include <string>
#include <stdexcept>



using namespace std;
using namespace std::literals::complex_literals;
double eta= 3.0;
int N=std::pow(2, 13);
int Nleaf=std::pow(2,3);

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

enum class SplitMethod {
    Median,
    Middle,
    Mixte
};

class DOFTree{
    public:
    std::vector<DOF> DOFs;
    int Nleaf;
    int level;
    std::unique_ptr<DOFTree> child1;
    std::unique_ptr<DOFTree> child2;

    SplitMethod method_;

    void get_leaves(std::vector<DOFTree*>& list){
        if (child1 !=nullptr){
            child1->get_leaves(list);
        }
        if (child2 !=nullptr){
            child2->get_leaves(list);
        }
        if (child1==nullptr && child2==nullptr){
            if (std::find(list.begin(), list.end(), this)==list.end()){
                list.push_back(this);
            }
        }
    }

    void rename (){
        std::vector<DOFTree*> leaves_list;
        this->get_leaves(leaves_list);
        int indice=0;
        for (auto* leaf : leaves_list){
            for (auto& Dof : leaf->DOFs){
                Dof.index=indice;
                indice++;
            }
        }
    }

    DOFTree(std::vector<DOF> dofs, 
        std::vector<DOFTree*>& list_leaves,
        int nleaf, int lvl = 0,
        SplitMethod method = SplitMethod::Mixte)

        : DOFs(std::move(dofs)), Nleaf(nleaf), level(lvl), method_(method) 
        {   
            switch (method_) {
                case SplitMethod::Median:
                    construct_children_median(list_leaves);
                    break;

                case SplitMethod::Middle:
                    construct_children_middle(list_leaves);
                    break;

                case SplitMethod::Mixte:
                    construct_children_mixte(list_leaves);
                    break;
            }
        }
    private:
    std::vector<DOF> interclasser(const std::vector<DOF>& A, const std::vector<DOF>& B, bool direction) {
        std::vector<DOF> resultat;
        resultat.reserve(A.size() + B.size()); // Alloue la mémoire globale d'un seul coup

        size_t i = 0; // Index pour parcourir A
        size_t j = 0; // Index pour parcourir B

        // Boucle principale : on compare les éléments de A et B un par un
        while (i < A.size() && j < B.size()) {
            if (direction) {
                // Si X est strictement plus petit, ou si X est égal ET Y est plus grand
                if (A[i].pos_x < B[j].pos_x || (A[i].pos_x == B[j].pos_x && A[i].pos_y >= B[j].pos_y)) {
                    resultat.push_back(A[i]);
                    i++;
                } else {
                    resultat.push_back(B[j]);
                    j++;
                }
            } else {
                // Si Y est strictement plus petit, ou si Y est égal ET X est plus grand
                if (A[i].pos_y < B[j].pos_y || (A[i].pos_y == B[j].pos_y && A[i].pos_x >= B[j].pos_x)) {
                    resultat.push_back(A[i]);
                    i++;
                } else {
                    resultat.push_back(B[j]);
                    j++;
                }
            }
        }

        // S'il reste des éléments dans A, on les ajoute à la fin
        while (i < A.size()) {
            resultat.push_back(A[i]);
            i++;
        }

        // S'il reste des éléments dans B, on les ajoute à la fin
        while (j < B.size()) {
            resultat.push_back(B[j]);
            j++;
        }

        return resultat;
    }

    void tri_fusion_DOF(std::vector<DOF>& T, bool direction) {
        int size = T.size();
        if (size <= 1) {
            return;
        } else {
            // Création des deux sous-tableaux
            std::vector<DOF> A(T.begin(), T.begin() + size / 2);
            std::vector<DOF> B(T.begin() + size / 2, T.end());
            
            // Appels récursifs (diviser)
            tri_fusion_DOF(A, direction); 
            tri_fusion_DOF(B, direction); 
            
            // Fusion itérative efficace (régner)
            T = interclasser(A, B, direction);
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

    double moyenne_cluster(const std::vector<DOF>& A, bool direction){
        int taille_temp_moyenne = A.size();
        double moyenne_temp=0.0;
        for (int i=0; i< taille_temp_moyenne; i++){
            moyenne_temp+= position_bool(A[i], direction);
        }
        return moyenne_temp/taille_temp_moyenne;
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
        std::array<double, 4>Box_val;
        Box_val=Box_size(*this);
        bool direction_x=true;
        if (abs(Box_val[1] - Box_val[0]) <= abs(Box_val[3]- Box_val[2])){
            direction_x=false;
        }
        tri_fusion_DOF(DOFs, direction_x);
        std::vector<DOF> DOFs1(DOFs.begin(), DOFs.begin()+ n/2);
        std::vector<DOF> DOFs2(DOFs.begin()+n/2, DOFs.end());
        child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1, method_);
        child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1, method_);
    }
    
    double position_bool(DOF dof, bool direction){
        if (direction){
            return dof.pos_x;
        }
        else{
            return dof.pos_y;
        }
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
        
        for (auto dof : this->DOFs){
            if (cut_direction(dof)<=cutoff_point){
                DOFs1.push_back(dof);
            }
            else {
                DOFs2.push_back(dof);
            }
            
        }
        child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1, method_);
        child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1, method_);
        
        /*
        
        if (position_bool(DOFs1[0], direction_x) <=position_bool(DOFs2[0], direction_x)){
            child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1, method_);
            child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1, method_);
        }
        else{
            child1=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1, method_);
            child2=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1, method_);
        }*/
    }

    void construct_children_mixte(std::vector<DOFTree*>& list){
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
        tri_fusion_DOF(this->DOFs, direction_x);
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
        tri_fusion_DOF(temp_frontiere, not direction_x);
        if(temp_frontiere.size()%2==1){
            if (DOFs1.size()<= DOFs2.size()){
                DOFs1.push_back(temp_frontiere[0]);
            }
            else {
                DOFs2.push_back(temp_frontiere[0]);
            }
            
        }
        if(temp_frontiere.size()%2==0 && temp_frontiere.size()!=0){
            for (int i=0; i<temp_frontiere.size()/2; i++){
                if (position_bool(DOFs1.back(), direction_x)<=position_bool(DOFs2.front(), direction_x)){
                    DOFs1.push_back(temp_frontiere[i]);
                    DOFs2.insert(DOFs2.begin(), temp_frontiere[i+temp_frontiere.size()/2]);
                }
                else{
                    DOFs2.push_back(temp_frontiere[i]);
                    DOFs1.insert(DOFs1.begin(), temp_frontiere[i+temp_frontiere.size()/2]);
                }
            }
        }
        
        if (DOFs1.size()==0 || DOFs2.size()==0){
            list.push_back(this);
            child1=nullptr;
            child2=nullptr;
            return;
        }
        tri_fusion_DOF(DOFs1, direction_x);
        tri_fusion_DOF(DOFs2, direction_x);
        if(DOFs1.size()==DOFs2.size()+2 && (position_bool(DOFs1.back(), not direction_x)<=position_bool(DOFs2.front(), not direction_x))){
            DOFs2.push_back(DOFs1.front());
            DOFs1.erase(DOFs1.begin() , DOFs1.begin()+1);
        }
        else if(DOFs1.size()==DOFs2.size()+2 && (position_bool(DOFs1.front(), direction_x)<=position_bool(DOFs2.back(), direction_x))){
            DOFs2.push_back(DOFs1.front());
            DOFs1.erase(DOFs1.begin() , DOFs1.begin()+1);
        }
        else if(DOFs2.size()==DOFs1.size()+2 && (position_bool(DOFs2.back(), direction_x)<=position_bool(DOFs1.front(), direction_x))){
            DOFs1.insert(DOFs1.begin(), std::make_move_iterator(DOFs2.end() - 1), std::make_move_iterator(DOFs2.end()));
            DOFs2.erase(DOFs2.end() - 1, DOFs2.end());
        }
        else if(DOFs2.size()==DOFs1.size()+2 && (position_bool(DOFs2.front(), not direction_x)<=position_bool(DOFs1.back(), not direction_x))){
            DOFs1.insert(DOFs1.begin(), std::make_move_iterator(DOFs2.end() - 1), std::make_move_iterator(DOFs2.end()));
            DOFs2.erase(DOFs2.end() - 1, DOFs2.end());
        }
        
        if (position_bool(DOFs1.back(), not direction_x)<=position_bool(DOFs2.front(), not direction_x)){
            child1=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1, method_);
            child2=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1, method_);
        }
        else{
            child1=std::make_unique<DOFTree>(std::move(DOFs2), list, Nleaf, level + 1, method_);
            child2=std::make_unique<DOFTree>(std::move(DOFs1), list, Nleaf, level + 1, method_);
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

///MAIN IS AI


// Réindexe les DOFs de tous les nœuds de l'arbre.
// old_to_new[ancien_indice] donne le nouvel indice.
void reindex_tree(DOFTree& node, const std::vector<int>& old_to_new) {
    for (auto& dof : node.DOFs) {
        dof.index = old_to_new[dof.index];
    }

    if (node.child1 != nullptr) {
        reindex_tree(*node.child1, old_to_new);
    }

    if (node.child2 != nullptr) {
        reindex_tree(*node.child2, old_to_new);
    }
}


void run_case(
    const std::vector<DOF>& input_dofs,
    const std::string& name,
    SplitMethod method
) {
    std::cout << "\n====================================\n";
    std::cout << "Configuration : " << name << "\n";
    std::cout << "====================================\n";

    // 1. Construction de l'arbre
    std::vector<DOFTree*> node_list;

    DOFTree racine(input_dofs, node_list, Nleaf, 0, method);

    // 2. Construction de la correspondance ancien indice -> nouvel indice
    // L'ordre des feuilles définit le nouvel ordre des DOFs.
    std::vector<int> old_to_new(N, -1);

    int new_index = 0;

    for (const auto* leaf : node_list) {
        for (const auto& dof : leaf->DOFs) {
            if (dof.index < 0 || dof.index >= N) {
                throw std::runtime_error("Indice de DOF invalide.");
            }

            if (old_to_new[dof.index] != -1) {
                throw std::runtime_error("Un DOF apparait plusieurs fois dans les feuilles.");
            }

            old_to_new[dof.index] = new_index;
            ++new_index;
        }
    }

    if (new_index != N) {
        throw std::runtime_error(
            "Le nombre de DOFs dans les feuilles est different de N."
        );
    }

    // 3. On applique la nouvelle numérotation à TOUS les nœuds.
    // C'est important car les blocs de la H-matrice peuvent
    // contenir des nœuds qui ne sont pas des feuilles.
    reindex_tree(racine, old_to_new);

    // 4. Association nouvel indice -> numéro de feuille
    std::vector<int> leaf_id(N, -1);

    for (int i = 0; i < static_cast<int>(node_list.size()); ++i) {
        for (const auto& dof : node_list[i]->DOFs) {
            leaf_id[dof.index] = i;
        }
    }

    // 5. Construction de la H-matrice
    H_matrix h_mat(racine, node_list);

    int nb_admissible = 0;
    int nb_non_admissible = 0;

    double sum = 0.0;

    // 6. Export des blocs de la H-matrice
    std::ofstream matrix_file(name + "_matrix.csv");

    if (!matrix_file.is_open()) {
        throw std::runtime_error("Impossible d'ouvrir le fichier matrix CSV.");
    }

    matrix_file << "row_min,row_max,col_min,col_max,admissible\n";

    for (const auto& block : h_mat.LIST_BLOCK_MATRIX) {
        const DOFTree& X = std::get<0>(block).get();
        const DOFTree& Y = std::get<1>(block).get();

        const int admissible = std::get<2>(block);

        if (admissible) {
            ++nb_admissible;
        } else {
            ++nb_non_admissible;
        }

        // Bornes des indices du premier nœud
        auto [min_x, max_x] = std::minmax_element(
            X.DOFs.begin(), X.DOFs.end(),
            [](const DOF& a, const DOF& b) {
                return a.index < b.index;
            }
        );

        // Bornes des indices du deuxième nœud
        auto [min_y, max_y] = std::minmax_element(
            Y.DOFs.begin(), Y.DOFs.end(),
            [](const DOF& a, const DOF& b) {
                return a.index < b.index;
            }
        );

        const int row_min = min_x->index;
        const int row_max = max_x->index;
        const int col_min = min_y->index;
        const int col_max = max_y->index;

        matrix_file
            << row_min << ","
            << row_max << ","
            << col_min << ","
            << col_max << ","
            << admissible << "\n";

        sum += static_cast<double>(X.DOFs.size())
             * static_cast<double>(Y.DOFs.size());
    }

    matrix_file.close();

    // 7. Export des DOFs
    // original_index : indice dans le maillage initial
    // new_index      : indice après réorganisation par l'arbre
    // leaf_id        : feuille à laquelle appartient le DOF
    std::ofstream dof_file(name + "_dofs.csv");

    if (!dof_file.is_open()) {
        throw std::runtime_error("Impossible d'ouvrir le fichier DOFs CSV.");
    }

    dof_file << "x,y,new_index,original_index,leaf_id\n";

    for (const auto& dof : input_dofs) {
        const int original_index = dof.index;
        const int reordered_index = old_to_new[original_index];

        dof_file
            << std::setprecision(17)
            << dof.pos_x << ","
            << dof.pos_y << ","
            << reordered_index << ","
            << original_index << ","
            << leaf_id[reordered_index] << "\n";
    }

    dof_file.close();

    // 8. Résumé
    std::cout << "Nombre de feuilles : " << node_list.size() << "\n";
    std::cout << "Blocs admissibles : " << nb_admissible << "\n";
    std::cout << "Blocs non admissibles : " << nb_non_admissible << "\n";

    std::cout << std::setprecision(17)
              << "Somme des tailles des blocs : " << sum << "\n";

    std::cout << "Valeur attendue : "
              << static_cast<double>(N) * N << "\n";

    std::cout << "Fichiers crees : "
              << name << "_dofs.csv et "
              << name << "_matrix.csv\n";
}


int main() {
    std::cout << "N = " << N
              << " | Nleaf = " << Nleaf
              << " | eta = " << eta << "\n";

    if (N % 4 != 0) {
        std::cerr << "N doit etre divisible par 4 pour le carre.\n";
        return 1;
    }

    try {
        // =========================================
        // 1. MAILLAGE CIRCULAIRE
        // =========================================

        std::vector<DOF> DOFs_circle(N);

        for (int i = 0; i < N; ++i) {
            const double theta =
                2.0 * std::numbers::pi * i / N;

            DOFs_circle[i] = {
                std::cos(theta),
                std::sin(theta),
                i
            };
        }


        // =========================================
        // 2. MAILLAGE CARRE ORDONNE
        // =========================================

        std::vector<DOF> DOFs_square(N);

        const int points_per_side = N / 4;

        // Côté supérieur : gauche -> droite
        for (int j = 0; j < points_per_side; ++j) {
            const double t = static_cast<double>(j) / points_per_side;

            const int i = j;
            DOFs_square[i] = {t, 1.0, i};
        }

        // Côté droit : haut -> bas
        for (int j = 0; j < points_per_side; ++j) {
            const double t = static_cast<double>(j) / points_per_side;

            const int i = points_per_side + j;
            DOFs_square[i] = {1.0, 1.0 - t, i};
        }

        // Côté inférieur : droite -> gauche
        for (int j = 0; j < points_per_side; ++j) {
            const double t = static_cast<double>(j) / points_per_side;

            const int i = 2 * points_per_side + j;
            DOFs_square[i] = {1.0 - t, 0.0, i};
        }

        // Côté gauche : bas -> haut
        for (int j = 0; j < points_per_side; ++j) {
            const double t = static_cast<double>(j) / points_per_side;

            const int i = 3 * points_per_side + j;
            DOFs_square[i] = {0.0, t, i};
        }


        // =========================================
        // 3. MEME CARRE, MAIS ORDRE MELANGE
        // =========================================

        std::vector<DOF> DOFs_random_square = DOFs_square;

        // Graine fixe : on obtient toujours le même mélange.
        std::mt19937 generator(42);

        std::shuffle(
            DOFs_random_square.begin(),
            DOFs_random_square.end(),
            generator
        );

        // =========================================
        // 3. Square side shuffled
        // =========================================

        std::vector<DOF> DOFsquare_shuffled(N);
        for (int i=0 ;i<=N/4; i++){
            DOFsquare_shuffled[i]={4.0*i/N, 1.0, i};
        }
        for (int i=N/4 ;i<2*N/4; i++){
            DOFsquare_shuffled[i]={1.0, 4.0*(i+1-(N/4))/N, i};
        }
        for (int i=2*N/4 ;i<3*N/4; i++){
            DOFsquare_shuffled[i]={4.0*(3*N/4-i)/N, 0.0, i};
        }
        for (int i=3*N/4 ;i<N; i++){
            DOFsquare_shuffled[i]={0.0, 4.0*(i-(3*N/4))/N, i};
        }

        // =========================================
        // 4. METHODES DE CONSTRUCTION
        // =========================================

        const std::vector<std::pair<std::string, SplitMethod>> methods = {
            {"median", SplitMethod::Median},
            {"middle", SplitMethod::Middle},
            {"mixte",  SplitMethod::Mixte}
        };


        // =========================================
        // 5. EXECUTION DES 9 CONFIGURATIONS
        // =========================================

        for (const auto& [method_name, method] : methods) {

            run_case(
                DOFs_circle,
                "circle_" + method_name,
                method
            );

            run_case(
                DOFs_square,
                "square_" + method_name,
                method
            );

            run_case(
                DOFs_random_square,
                "random_square_" + method_name,
                method
            );

            run_case(
                DOFsquare_shuffled,
                "square_shuffled_" + method_name,
                method
            );
        }

    }
    catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }

    std::cout << "\nToutes les configurations sont terminees.\n";

    return 0;
}


