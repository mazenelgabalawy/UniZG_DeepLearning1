from torch.utils.data import Dataset
from collections import defaultdict
from random import choice
import torchvision


class MNISTMetricDataset(Dataset):
    def __init__(self, root="/tmp/mnist/", split='train', remove_class=None):
        super().__init__()
        assert split in ['train', 'test', 'traineval']
        self.root = root
        self.split = split
        mnist_ds = torchvision.datasets.MNIST(self.root, train='train' in split, download=True)
        self.images, self.targets = mnist_ds.data.float() / 255., mnist_ds.targets
        self.classes = list(range(10))
        
        if remove_class is not None:
            # Filter out images with target class equal to remove_class
            mask = self.targets != remove_class
            self.images = self.images[mask]
            self.targets = self.targets[mask]
            self.classes.remove(remove_class)
            

        self.target2indices = defaultdict(list)
        for i in range(len(self.images)):
            self.target2indices[self.targets[i].item()] += [i]

    def _sample_negative(self, index):
        target_id = self.targets[index].item() # class of the anchor
        negative_targets = [t for t in self.classes if t != target_id] # all classes except the anchor's class
        negative_target = choice(negative_targets) # randomly choose a different class
        return choice(self.target2indices[negative_target]) # randomly choose an index from that class

    def _sample_positive(self, index):
        target_id = self.targets[index].item()
        positive_indices = self.target2indices[target_id] # all indices with the same class as the anchor
        positive_indices = [i for i in positive_indices if i != index]  # exclude the anchor itself
        return choice(positive_indices)
    
    def __getitem__(self, index):
        anchor = self.images[index].unsqueeze(0)
        target_id = self.targets[index].item()
        if self.split in ['traineval', 'val', 'test']:
            return anchor, target_id
        else:
            positive = self._sample_positive(index)
            negative = self._sample_negative(index)
            positive = self.images[positive]
            negative = self.images[negative]
            return anchor, positive.unsqueeze(0), negative.unsqueeze(0), target_id

    def __len__(self):
        return len(self.images)

# Test code to visualize samples
if __name__ == "__main__":
    dataset = MNISTMetricDataset(split='train')
    positive_sample = dataset._sample_positive(0)
    negative_sample = dataset._sample_negative(0)

    torchvision.utils.save_image(dataset.images[0], 'anchor_sample.png')
    torchvision.utils.save_image(dataset.images[positive_sample], 'positive_sample.png')
    torchvision.utils.save_image(dataset.images[negative_sample], 'negative_sample.png')
