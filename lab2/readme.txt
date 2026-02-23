The test metrics for train.py and train_l2reg.py, can be found at the end of the file as comments. train.py additionaly the size of the image at each
layer in the network and the receptive filed as well as the amount of memory required,
while train_l2reg.py has comment on regularization effect, then the comments on the plots of the kernels with different regularization values.

Further, the figures of the weight matrices for train.py during the training process can be found under the output/output_train directory,
while the figures for the train_l2reg.py can be found under output/out_l2reg* directories.

The interactive python notebooks for the convolutional model for MNIST and CIFAR contain all the results pre-run, however, the weight matrices can be found 
in the ouput directory under out_convolutional_model for the MNIST dataset (Task3) and out_cifar_convolutional_model for the CIFAR10 dataset (Task4)

The bonus requirment of using the hinge loss is implemented at the end of the CIFAR notebook with kernels saved in out_cifar_convolutional_model_hinge
