import kfp
from kfp import dsl
import argparse
import torchvision
import torchvision.transforms as transforms

def preprocess_data(output_path: str):
    """Preprocess CIFAR10 dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Download dataset
    trainset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    print(f"Training samples: {len(trainset)}")
    print(f"Test samples: {len(testset)}")
    
    # Save metadata
    with open(output_path, 'w') as f:
        f.write(f"train_samples:{len(trainset)}\n")
        f.write(f"test_samples:{len(testset)}\n")
    
    print("Preprocessing completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_path', type=str, required=True)
    args = parser.parse_args()
    preprocess_data(args.output_path)