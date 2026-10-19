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

        
def get_leaves(tree, leaves=[]):
    node = tree
    if node.child1 != None:
        leaves = get_leaves(node.child1, leaves)
    if node.child2 != None:
        leaves = get_leaves(node.child2, leaves)

    if node.child1 == None and node.child2 == None:
        leaves.append(node)
    
    return leaves

    
def get_level(tree, level, nodes=[]):
    if tree == None:
        return nodes
    if tree.level == level:
        nodes.append(tree)
    if tree.level < level:
        nodes = get_level(tree.child1, level, nodes)
        nodes = get_level(tree.child2, level, nodes)
    return nodes


def check_leaves(tree, leaves):
    if tree == None:
        return
    assert((tree in leaves) == (tree.child1 == None and tree.child2 == None))
    check_leaves(tree.child1, leaves)
    check_leaves(tree.child2, leaves)


# PROBLEM PARAMETERS
N = 2000
thetas = np.linspace(0, 2*np.pi, N) 
DOFs = [DOF(np.cos(theta), np.sin(theta), i) for i, theta in enumerate(thetas)]
tree = DOFTree(DOFs, 50)


# CHECK LEAF CONSTRUCTION
leaves = get_leaves(tree)

for i, leaf in enumerate(leaves):
    assert(leaf.child1 == None)
    assert(leaf.child2 == None)

check_leaves(tree, leaves)

# PLOT A LEVEL
lev = get_level(tree, 6)
fig = plt.figure()
fig.tight_layout()
ax = fig.subplots(1)

colors = plt.cm.rainbow(np.linspace(0, 1, len(lev)))
np.random.shuffle(colors)


for i, leaf in enumerate(lev):
    x = [DOF.pos_x for DOF in leaf.DOFs]
    y = [DOF.pos_y for DOF in leaf.DOFs]
    ax.scatter(x, y, color=colors[i])

ax.set_aspect('equal')
plt.show()

