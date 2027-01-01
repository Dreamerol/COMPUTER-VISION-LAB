import os
import numpy as np
import torch.nn as nn
import torch
import matplotlib.pyplot as plt

# your own square picture, or a random one if there is no image.png
image = plt.imread("image.png")[:, :, :3] if os.path.exists("image.png") else np.random.rand(32, 32, 3)

hyperparameters = {
    'patch_size' : 4,
    'image_size' : image.shape[0]

}

def get_patches():
    patches = []
    for i in range(0, hyperparameters["image_size"], hyperparameters["patch_size"]): # the patches do not overlap
        for j in range(0, hyperparameters["image_size"], hyperparameters["patch_size"]):
            vec = image[i:i + hyperparameters["patch_size"], j:j + hyperparameters["patch_size"]].reshape([1, -1])
            patches.append(vec)

    return patches

class PatchEmbedder(nn.Module):
    def __init__(self, image_size, inChannels, patch_size):
        super().__init__()  # out channels -> the number of features in a vector
        out_num = patch_size[0]*patch_size[1]*inChannels
        self.first_layer = nn.Conv2d(in_channels=inChannels, out_channels=out_num,
                                      kernel_size=patch_size,
                                      stride=patch_size)
        self.image_size = image_size
        self.inChannels = inChannels
        self.patch_size = patch_size

    def forward(self, x):
        x = self.first_layer(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x

class PositionEncoder(nn.Module):
    def __init__(self, vec_size, num_vectors):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1,1,vec_size))
        pos = torch.zeros(num_vectors, vec_size)
        for i in range(num_vectors):
            for j in range(vec_size):
                if j % 2 == 0:
                    pos[i][j] = np.sin(i/10000**(j/vec_size))
                else:
                    pos[i][j] = np.cos(i/10000**((j-1)/vec_size))
        self.register_buffer("pos", pos) # it is not trained, but it goes with the model

    def forward(self, x):
        tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((tokens, x), dim=1) # the cls token is first, the classifier reads position 0
        x = x + self.pos
        return x
    

class AttentionHead(nn.Module):
    def __init__(self, vec_size, head_size):
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(vec_size, head_size)
        self.key = nn.Linear(vec_size, head_size)
        self.value = nn.Linear(vec_size, head_size)

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attention = Q @ K.transpose(-2, -1)
        attention = attention / np.sqrt(self.head_size)
        attention = torch.softmax(attention, dim=-1) # each row has sum 1
        attention = attention @ V
        return attention


class MultiHead(nn.Module):
    def __init__(self, n_heads, vec_size):
        super().__init__()
        self.n_heads = n_heads
        self.head_size = vec_size // self.n_heads
        self.lin = nn.Linear(vec_size, vec_size)
        self.mah = nn.ModuleList([AttentionHead(vec_size, self.head_size) for _ in range(n_heads)])

    def forward(self, x):
        out = torch.cat([mah(x) for mah in self.mah], dim=-1)
        out = self.lin(out)
        return out 


class Encoder(nn.Module):
    def __init__(self, n_heads, vec_size, alpha=3):
        super().__init__()
        self.n_heads = n_heads
        self.vec_size = vec_size

        self.ln1 = nn.LayerNorm(vec_size)
        self.mha = MultiHead(self.n_heads, self.vec_size)
        self.ln2 = nn.LayerNorm(vec_size)
        self.help = nn.Sequential(
            nn.Linear(vec_size, vec_size * alpha),
            nn.GELU(),
            nn.Linear(vec_size * alpha, vec_size),
        )

    def forward(self, x):
        out = x + self.mha(self.ln1(x))
        out = out + self.help(self.ln2(out))
        return out

class VisionTransformer(nn.Module):
    def __init__(self, image_size, patch_size, n_heads, vec_size, n_classes):
        super().__init__()
        assert image_size[0] % patch_size[0] == 0 and image_size[1] % patch_size[1] == 0
        assert vec_size % n_heads == 0
        assert vec_size == patch_size[0]*patch_size[1]*3 # one patch is one vector
        self.num_vectors = (image_size[0] // patch_size[0])*(image_size[1] // patch_size[1]) + 1

        self.patchCReater = PatchEmbedder(image_size, 3, patch_size)
        self.pos = PositionEncoder(vec_size, self.num_vectors)
        self.layers = nn.Sequential(*[Encoder(n_heads, vec_size) for _ in range(n_heads)])
        self.classifier = nn.Sequential(
            nn.Linear(vec_size, n_classes),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        out = self.patchCReater(x)
        out = self.pos(out)
        out = self.layers(out)
        out = self.classifier(out[:, 0, :])
        return out


# =========================================== #
# ========= ADVANCED ARCHITECTURES ========== #
# =========================================== #

# Custom Layers

hyper_parameters = {
    "number_blocks" : 3,
    "list_channels" : [1, 2, 3, 4], # one more than the blocks
    "kernel_size" : 3,
    "pool_size" : 2

}
class ConvMini(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out

class WrapperConv(nn.Module):

    def __init__(self, n_blocks, list_ch, ksizeConv, ksizePool):
        super().__init__()
        self.convos = nn.Sequential(*[ConvMini(list_ch[i], list_ch[i+1], ksizeConv) for i in range(n_blocks)])
        self.pool = nn.MaxPool2d(ksizePool)
        self.sigm = nn.Sigmoid()

    def forward(self, x):
        out = self.convos(x)
        out = self.pool(out)
        out = self.sigm(out)
        return out

# model = WrapperConv(hyper_parameters["number_blocks"], hyper_parameters["list_channels"], hyper_parameters["kernel_size"], hyper_parameters["pool_size"])

class ObjectDoer:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __call__(self, x, y):
        return x*y

print(ObjectDoer(3, 4)(5, 6)) # __call__ -> the object is used like a function

# Quantization -> for decreasing the TOPS and the speed of execution of the operations
# quantizing model weights

model = WrapperConv(1, [2, 3], 3, 2)
# we can quantize all them at once
# there is a problem when there are outliers
# lets convert INT8 into 8 bits


# INT8 -> whole numbers from -127 to 127, so the biggest weight becomes 127
# we return the scale too, because weight = quantized / scale
def quantize(weight):
    s = 127 / weight.abs().max()
    return torch.round(weight*s), s

# the functions change the weights of the model in-place
# no_grad, because this is not a part of the training
@torch.no_grad()
def quantize_whole_layer(layer):
    q, s = quantize(layer.weight)
    layer.weight.copy_(q)
    return s

def quantize_all_weights(model):
    return quantize_whole_layer(model.fc)

def quantize_whole(model):
    return [quantize_whole_layer(layer) for layer in model.layers]

@torch.no_grad()
def quantize_channel(layer):
    # broadcasting - one scale for each output channel, so one outlier spoils only its own channel
    others = tuple(range(1, layer.weight.dim()))
    ss = 127 / layer.weight.abs().amax(dim=others, keepdim=True)
    layer.weight.copy_(torch.round(layer.weight*ss))
    return ss

def quantize_per_channel(model):
    return [quantize_channel(layer) for layer in model.layers]
    

#we can create more advanced wrapper module for other models

class ModelOne(nn.Module):
    def __init__(self, inCh, outCh, kSize):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=inCh, out_channels=outCh, kernel_size=kSize, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.conv(x))
        return out        

class ModelTwo(nn.Module):
    def __init__(self, inCh, outCh, kSize):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=inCh, out_channels=outCh, kernel_size=kSize, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.pool((self.conv(x))))
        return out        

class WrapperMore(nn.Module):
    def __init__(self, model_one : nn.Module, model_two : nn.Module):
        super().__init__()
        self.first = nn.AvgPool2d(kernel_size=2)
        self.second = nn.ReLU()
        self.model_one = model_one
        self.model_two = model_two


    def forward(self, x):
        out = self.model_one.forward(x)
        out = self.first(out)
        out = self.second(out)
        out = self.model_two.forward(out)
        return out

if __name__ == "__main__":
    print(len(get_patches()), "patches")

    # two classes, patches 4x4 with 3 channels -> vectors with 48 numbers
    size = hyperparameters["image_size"]
    patch = hyperparameters["patch_size"]
    transformer = VisionTransformer((size, size), (patch, patch), 4, patch*patch*3, 2)
    picture = torch.from_numpy(image).float().permute(2, 0, 1)[None]
    print(transformer(picture))

    input = torch.randn([10, 3, 25, 25])

    modelOne = ModelOne(3, 4, 3)
    modelTwo = ModelTwo(4, 2, 3)

    wrapper = WrapperMore(modelOne, modelTwo)
    h = wrapper.forward(input)
    print(h.shape)
