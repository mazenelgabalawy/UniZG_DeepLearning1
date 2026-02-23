import torch
import torch.nn as nn
import torch.nn.functional as F
from dataset import MNISTMetricDataset
from torch.utils.data import DataLoader

class BNReluConv(nn.Sequential):
    def __init__(self, num_maps_in, num_maps_out, k=3, bias=True, max_groups=8):
        super().__init__()

        # pick largest g <= max_groups that divides num_maps_in (nn.GroupNorm requires num_channels % num_groups == 0)
        g = min(max_groups, num_maps_in)
        while g > 1 and (num_maps_in % g) != 0:
            g -= 1

        self.append(nn.GroupNorm(num_groups=g, num_channels=num_maps_in))
        self.append(nn.ReLU(inplace=True))
        self.append(nn.Conv2d(num_maps_in, num_maps_out, kernel_size=k, padding=k // 2, bias=bias))

class SimpleMetricEmbedding(nn.Module):
    def __init__(self, input_channels, emb_size=32):
        super().__init__()
        self.emb_size = emb_size
        
        self.block1 = BNReluConv(input_channels, emb_size, k=3)
        self.pool1  = nn.MaxPool2d(kernel_size=3, stride=2)

        self.block2 = BNReluConv(emb_size, emb_size, k=3)
        self.pool2  = nn.MaxPool2d(kernel_size=3, stride=2)

        self.block3 = BNReluConv(emb_size, emb_size, k=3)
        self.pool3  = nn.MaxPool2d(kernel_size=3, stride=2)

    def get_features(self, img):
        # Returns tensor with dimensions BATCH_SIZE, EMB_SIZE
        x = self.block1(img)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.pool3(x)

        # Global average pooling
        x = x.mean(dim=(2, 3))   # (B, emb_size)
        return x

    def loss(self, anchor, positive, negative):
        a_x = self.get_features(anchor)
        p_x = self.get_features(positive)
        n_x = self.get_features(negative)
        
        d_ap = F.pairwise_distance(a_x, p_x, p=2)
        d_an = F.pairwise_distance(a_x, n_x, p=2)
        margin = 1.0
        loss = F.relu(d_ap - d_an + margin).mean() # Relu clamps between 0 and +inf
        return loss
    
class IdentityModel(nn.Module):
    def __init__(self):
        super(IdentityModel, self).__init__()

    def get_features(self, img):
        # YOUR CODE HERE
        feats = img.view(img.size(0), -1)
        
        # Normalize the features to have unit length
        feats = feats / (torch.linalg.vector_norm(feats, dim=1, keepdim=True) + 1e-8)
        
        return feats

