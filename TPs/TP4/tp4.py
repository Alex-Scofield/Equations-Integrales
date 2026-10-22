import numpy as np
import matplotlib.pyplot as plt

class DOF():
    def __init__(self, pos_x, pos_y, index):
        self.pos_x = pos_x
        self.pos_y = pos_y
        self.index = index


class DOFTree():
    def __init__(self, DOFs, Nleaf, level=0):
        self.DOFs = DOFs
        self.level = level
        self.Nleaf = Nleaf
        self.child1, self.child2 = self.construct_children()

    def rename_DOFs(self):
        leaves = self.get_leaves([])
        DOFs = [DOF for leaf in leaves for DOF in leaf.DOFs]
        for i, DOF in enumerate(DOFs):
           DOF.index = i

    def boundary_box(self):
        if len(self.DOFs) == 0:
            raise ValueError("Every inner node must have some DOFs")
        xmin = self.DOFs[0].pos_x
        xmax = xmin
        ymin = self.DOFs[0].pos_y
        ymax = ymin

        xmin_dof = self.DOFs[0]
        xmax_dof = xmin_dof
        ymin_dof = xmin_dof
        ymax_dof = xmin_dof

        for DOF in self.DOFs:
            if DOF.pos_x < xmin:
                xmin = DOF.pos_x
                xmin_dof = DOF
            if DOF.pos_x > xmax:
                xmax = DOF.pos_x
                xmax_dof = DOF
            if DOF.pos_y < ymin:
                ymin = DOF.pos_y
                ymin_dof = DOF
            if DOF.pos_y > ymax:
                ymax = DOF.pos_y
                ymin_dof = DOF

        return [xmin, xmax, ymin, ymax]


    def divisible(self):
        return len(self.DOFs) > self.Nleaf 

    def divide_DOFs(self):
        boundary_box = self.boundary_box()
        DOFs1 = []
        DOFs2 = []
        cut_direction = lambda DOF : DOF.pos_x
        cutoff_point = (boundary_box[1] + boundary_box[0]) / 2

        if boundary_box[1] - boundary_box[0] < boundary_box[3] - boundary_box[2]:
            cut_direction = lambda DOF : DOF.pos_y
            cutoff_point = (boundary_box[3] + boundary_box[2]) / 2

        for DOF in self.DOFs:
            if cut_direction(DOF) > cutoff_point:
                DOFs1.append(DOF)
            else:
                DOFs2.append(DOF)

        return DOFs1, DOFs2

    def construct_children(self):
        if self.divisible():
            DOFs1, DOFs2 = self.divide_DOFs()
            child1 = DOFTree(DOFs1, self.Nleaf, level=self.level + 1)
            child2 = DOFTree(DOFs2, self.Nleaf, level=self.level + 1)
            return child1, child2

        child1 = None
        child2 = None
        return child1, child2

    def get_leaves(self, leaves):
        if self.child1 != None:
            leaves = self.child1.get_leaves(leaves)
        if self.child2 != None:
            leaves = self.child2.get_leaves(leaves)

        if self.child1 == None and self.child2 == None:
            if self not in leaves:
                leaves.append(self)
    
        return leaves

    
    def get_level(self, level, nodes):
        if self.level == level:
            nodes.append(self)
        if self.level < level:
            if self.child1 != None:
                nodes = self.child1.get_level(level, nodes)
            if self.child2 != None:
                nodes = self.child2.get_level(level, nodes)
        return nodes


    def plot_leaves(self, ax):
        leaves = self.get_leaves([])
        colors = plt.cm.rainbow(np.linspace(0, 1, len(leaves)))
        np.random.shuffle(colors)

        for i, leaf in enumerate(leaves):
            x = [DOF.pos_x for DOF in leaf.DOFs]
            y = [DOF.pos_y for DOF in leaf.DOFs]
            ax.scatter(x, y, color=colors[i])

        ax.set_title("DOF distribution by leaves")
        ax.set_aspect('equal')
        return ax

    def plot_level(self, level, ax):
        nodes = self.get_level(level, [])
        colors = plt.cm.rainbow(np.linspace(0, 1, len(nodes)))
        np.random.shuffle(colors)

        for i, node in enumerate(nodes):
            x = [DOF.pos_x for DOF in node.DOFs]
            y = [DOF.pos_y for DOF in node.DOFs]
            ax.scatter(x, y, color=colors[i])

        ax.set_title(f"DOF distribution by node in level {level}")
        ax.set_aspect('equal')

    def depth(self):
        # A slightly faster version is plausible (reduces the need to store and iterate through leaves)
        # The deepest point is necessarily a leaf, so this method should work nonetheless
        leaves = self.get_leaves([])
        return max([leaf.level for leaf in leaves])



def check_leaves(tree, leaves):
    if tree == None:
        return
    assert((tree in leaves) == (tree.child1 == None and tree.child2 == None))
    check_leaves(tree.child1, leaves)
    check_leaves(tree.child2, leaves)

def check_all_DOFs_in_leaves(tree):
    leaves = tree.get_leaves([])
    leave_DOFs = [DOF for leaf in leaves for DOF in leaf.DOFs]
    assert(set(leave_DOFs) == set(tree.DOFs) and len(leave_DOFs) == len(tree.DOFs))


# PROBLEM PARAMETERS
N = 2**11
thetas = np.linspace(0, 2*np.pi, N) 
DOFs = [DOF(np.cos(theta), np.sin(theta), i) for i, theta in enumerate(thetas)]
tree = DOFTree(DOFs, 40)
tree.rename_DOFs() # TODO test this function

# CHECK LEAF CONSTRUCTION
leaves = tree.get_leaves([])
check_all_DOFs_in_leaves(tree)
check_leaves(tree, leaves)

# PLOTS
fig = plt.figure()
fig.tight_layout()
ax = fig.subplots(1)
tree.plot_leaves(ax)
fig.savefig("leaf_DOFs.png")

fig = plt.figure()
fig.tight_layout()
ax = fig.subplots(1)
level = 3
tree.plot_level(level, ax)
fig.savefig(f"level{level}_DOFs.png")


# PLOT RELATIONSHIP BETWEEN Nleaf and depth
Nleafs = np.arange(1, N)
depths = [DOFTree(DOFs, Nleaf).depth() for Nleaf in Nleafs]
fig = plt.figure()
fig.tight_layout()
ax = fig.subplots(1)
ax.scatter(Nleafs, depths, s=5)
x = np.linspace(1, N, 1000)
# TODO FIX AND ADD VLINES AT 1/2**n ax.plot(x, 1 + np.log2(N)  - np.log2(x), linestyle="--", c="r")
ax.set_title(r"Depth of tree as a function of $N_{\text{leaf}}$")
ax.set_xlabel(r"$N_{\text{leaf}}$")
ax.set_ylabel("Depth")
fig.savefig("tree_depths.png")
