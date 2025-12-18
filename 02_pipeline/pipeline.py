import kfp
from kfp import dsl
from kfp.components import create_component_from_func
import os

# Tạo components từ functions
preprocess_op = create_component_from_func(
    func=preprocess_component.preprocess_data,
    base_image='python:3.9',
    packages_to_install=['torch', 'torchvision']
)

train_op = create_component_from_func(
    func=train_component.train_model,
    base_image='python:3.9',
    packages_to_install=['torch', 'torchvision']
)

# Định nghĩa pipeline
@dsl.pipeline(
    name='alexnet-cifar10-pipeline',
    description='A simple pipeline for AlexNet training on CIFAR10'
)
def alexnet_pipeline(
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.001
):
    # Preprocessing task
    preprocess_task = preprocess_op(
        output_path='/tmp/data_info.txt'
    )
    
    # Training task
    train_task = train_op(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        model_path='/tmp/model.pth',
        metrics_path='/tmp/metrics.txt'
    ).after(preprocess_task)
    
    # Outputs
    train_task.set_memory_limit('2G')
    train_task.set_cpu_limit('2')

if __name__ == '__main__':
    # Compile pipeline
    kfp.compiler.Compiler().compile(
        pipeline_func=alexnet_pipeline,
        package_path='alexnet_pipeline.yaml'
    )
    print("Pipeline compiled to alexnet_pipeline.yaml")