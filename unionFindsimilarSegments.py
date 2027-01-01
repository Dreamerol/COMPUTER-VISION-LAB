import numpy as np


class Node:
    def __init__(self, index, value):
        self.index = index
        self.value = value
        self.internal = 0

class Edge:
    def __init__(self, fro , to, w):
        self.fro = fro
        self.to = to
        self.w = w


class UnionFind:

    def __init__(self, size, nodes):
        self.parent = [i for i in range(size)]
        self.sizes = np.ones(size)
        self.nodes = nodes

    def find(self, a):
        if self.parent[a] != a:
            return self.find(self.parent[a]) # we call a class method with self
        else:
            return a
        
    def union(self, a, b, w):
        pa = self.find(a)
        pb = self.find(b)
        if pa == pb:
            return

        # the edges come sorted, so w is the biggest difference inside of the new segment
        if(self.sizes[pa] > self.sizes[pb]):
            self.parent[pb] = pa
            self.sizes[pa] += self.sizes[pb] 
            self.nodes[pa].internal = w

        else:
            self.parent[pa] = pb
            self.sizes[pb] += self.sizes[pa] 
            self.nodes[pb].internal = w


def valid(x, y, image):
    if x < 0 or x >= image.shape[0] or y < 0 or y >= image.shape[1]:
        return False
    return True
def find_coordinates(x, y, image):
    nbrs = []
    vec = [[x-1, y], [x+1, y], [x, y-1], [x, y+1]]
    
    for item in vec:
        if valid(item[0], item[1], image):
            nbrs.append(item)
    return nbrs

def find_edges(image):
    h, w = image.shape
    edges = []
    connect = set()

    for i in range(h):
        for j in range(w):
            for x, y in find_coordinates(i, j, image):
                fr = i*w + j
                to = x*w + y
                if (fr, to) in connect or (to, fr) in connect:
                    continue
                connect.add((fr, to))
                # the weight is how different the two pixels are
                edges.append(Edge(fr, to, abs(int(image[i][j]) - int(image[x][y]))))

    edges.sort(key=lambda k: k.w)
    return edges

# bigger k -> bigger segments
def segment(image, k=4):
    image_flat = image.flatten()
    nodes = [Node(i, image_flat[i]) for i in range(len(image_flat))]
    un = UnionFind(len(nodes), nodes)

    for edge in find_edges(image):
        fr = un.find(edge.fro)
        to = un.find(edge.to)
        w = edge.w
        if w <= min(un.nodes[fr].internal + k/un.sizes[fr], un.nodes[to].internal + k/un.sizes[to]):
            un.union(fr, to, w)

    pixels = {}
    for i in range(len(un.parent)):
        pixels.setdefault(un.find(i), []).append(i)
    return pixels


# x is the row and y is the column, the same as in image[x][y]
def form_region(pixels, width):
    xs = []
    ys = []
    for p in pixels:
        x = p // width
        y = p % width

        xs.append(x)
        ys.append(y)
    return [min(xs), max(xs), min(ys), max(ys)]

def is_dot_inside(dot, region):
    x, y = dot
    xmin,xmax,ymin, ymax = region
    if x <= xmax and x >= xmin and y <= ymax and y >= ymin:
        return True
    return False


# two regions are neighbours if a dot of the first one, or a dot next to it, is in the second one
def are_nbrs(region_one, region_two):
    xmin,xmax,ymin, ymax = region_one
    for x in range(xmin, xmax + 1):
        for y in range(ymin, ymax + 1):
            for dot in [[x, y], [x-1, y], [x+1, y], [x, y-1], [x, y+1]]:
                if(is_dot_inside(dot, region_two)):
                    return True

    return False


def make_color_hist(region, image):
    bins = {}

    bins[0] = 0
    bins[63] = 0
    bins[128] = 0
    bins[167] = 0

    x1,x2,y1,y2 = region
    for i in range(x1, x2 + 1, 1):
        for j in range(y1, y2 + 1, 1):
            if image[i][j] >= 167:
                bins[167] += 1
            elif image[i][j] >= 128:
                bins[128] += 1

            elif image[i][j] >= 63:
                bins[63] += 1
            else:
                bins[0] += 1
    return bins


def compute_possible_dots(dot, image):
    [x, y] = dot
    nbrs = []
    for i in range(-1, 2, 1):
        for j in range(-1, 2, 1):
            if (i, j) != (0, 0) and valid(x+i, y+j, image): # without the dot itself
                nbrs.append([x+i, y+j])
    return nbrs

# local binary patterns - each of the 8 neighbours gives one bit, so the number is from 0 to 255
def make_texture_diagram(region, image):
    xmin,xmax,ymin, ymax = region
    bins = {}
    for i in range(0, 256, 1):
        bins[i] = 0
    for i in range(xmin, xmax + 1, 1):
        for j in range(ymin, ymax + 1, 1):
            dots = compute_possible_dots([i, j], image)
            sum = 0
            for l, d in enumerate(dots):
                sum += 2**(7-l)*int(image[i][j] < image[d[0]][d[1]])
            bins[sum] += 1
    return bins

# 1 -> the same diagrams, 0 -> nothing in common
# we divide by the number of pixels, so a small and a big region can be compared
def similarity(bins_one, bins_two):
    total_one = sum(bins_one.values())
    total_two = sum(bins_two.values())
    return sum(min(bins_one[i]/total_one, bins_two[i]/total_two) for i in bins_one)


def to_combine(regions, image):
    if len(regions) < 5:
        return regions    
    for i in range(len(regions)):
        for j in range(i+1, len(regions), 1):
            if are_nbrs(regions[i], regions[j]):
                probs_color = similarity(make_color_hist(regions[i], image), make_color_hist(regions[j], image))
                probs_text = similarity(make_texture_diagram(regions[i], image), make_texture_diagram(regions[j], image))

                if probs_color >= 0.7 and probs_text >= 0.7:
                    new_reg = [min(regions[i][0], regions[j][0]), max(regions[i][1], regions[j][1]), min(regions[i][2], regions[j][2]), max(regions[i][3], regions[j][3])]
                    others = [regions[n] for n in range(len(regions)) if n != i and n != j]
                    return to_combine(others + [new_reg], image)

    # no more similar neighbours
    return regions

# CNN we get image[region] - we get the pixels within the region -> extract them to feature vectors -> we pass them to CNN -> SVM them   
  
class SVM:
    def __init__(self, learning_rate, n_features):
        self.learning_rate = learning_rate
        self.w = np.random.randn(n_features)
        self.b = 0.4

    def forward(self, x, y):
        return y*(x @ self.w.T + self.b)

    def train(self, x, y):
        out = self.forward(x, y)
        mask = out < 1 # only the wrong ones and the ones too close to the line

        dw = -np.sum(y[mask, None]*x[mask], axis=0)
        db = -np.sum(y[mask], axis=0)

        self.w -= self.learning_rate * dw
        self.b -= self.learning_rate * db

# y[mask, None] - adds another dimension


if __name__ == "__main__":
    image = np.array([[1, 2, 3],
                      [4, 3, 2],
                      [5, 6, 90]])

    regions = [form_region(pixels, image.shape[1]) for pixels in segment(image).values()]
    print(regions)
    print(to_combine(regions, image))
