"""MNIST loaders with the RGB input expected by torchvision ResNet18."""

import torch
from keras.datasets import mnist
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


class MNISTImages(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index], mode="L")
        return self.transform(image), int(self.labels[index])


def load_mnist(batch_size=32, image_size=224, validation_fraction=0.1):
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])
    train_data = MNISTImages(x_train, y_train, transform)
    test_data = MNISTImages(x_test, y_test, transform)
    validation_size = int(len(train_data) * validation_fraction)
    train_data, validation_data = random_split(
        train_data,
        [len(train_data) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=batch_size)
    test_loader = DataLoader(test_data, batch_size=batch_size)
    return train_loader, validation_loader, test_loader
