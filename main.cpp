#include <iostream>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <vector>
#include <fstream>
#include <cstdlib>

#include "Dataloader.h"
#include "Model.h"
#include "Card.h"

int main(int argc, char *argv[])
{

#ifdef _WIN32
    std::system("cls"); // Windows
#else
    std::system("clear"); // Linux / macOS
#endif

    // ml::Model m = ml::ModelBuilder()
    //                   .train_dataloader("../assets/multiclass_mnist/mnist_train.csv", 32, 10, 784, 255.0f, 7500)
    //                   .test_dataloader("../assets/multiclass_mnist/mnist_test.csv", 1, 10, 784, 255.0f, 200)
    //                   .shuffle()
    //                   .epoch(100)
    //                   .learning_rate(1e-2f)
    //                   .test_interval(5)
    //                   .LINEAR(784, 256)
    //                   .RELU()
    //                   .LINEAR(256, 128)
    //                   .RELU()
    //                   .LINEAR(128, 64)
    //                   .RELU()
    //                   .LINEAR(64, 10)
    //                   .SOFTMAX()
    //                   .CCE();
    // multi class example that works
    // using softmax

    // ml::Model m = ml::ModelBuilder()
    //                   .train_dataloader("../assets/binary_mnist/mnist_train.csv", 32, 1, 784, 255.0f, 7500)
    //                   .test_dataloader("../assets/binary_mnist/mnist_test.csv", 1, 1, 784, 255.0f, 200)
    //                   .shuffle()
    //                   .epoch(100)
    //                   .learning_rate(1e-2f)
    //                   .test_interval(5)
    //                   .LINEAR(784, 256)
    //                   .RELU()
    //                   .LINEAR(256, 128)
    //                   .RELU()
    //                   .LINEAR(128, 64)
    //                   .RELU()
    //                   .LINEAR(64, 1)
    //                   .SIGMOID()
    //                   .BCE();
    // // binary class model example using bce and sigmoid()

    ml::Model m = ml::ModelBuilder()
                      .train_dataloader("../assets/multiclass_mnist/mnist_train.csv", 32, 1, 784, 255.0f, 7500)
                      .test_dataloader("../assets/multiclass_mnist/mnist_test.csv", 1, 1, 784, 255.0f, 200)
                      .shuffle()
                      .epoch(100)
                      .learning_rate(1e-4f)
                      .test_interval(5)
                      .LINEAR(784, 1024)
                      .RELU()
                      .LINEAR(1024, 512)
                      .RELU()
                      .LINEAR(512, 256)
                      .RELU()
                      .LINEAR(256, 128)
                      .RELU()
                      .LINEAR(128, 64)
                      .RELU()
                      .LINEAR(64, 1)
                      .MSE();
    // regression model
    // but im using the multiclass dataset just to test it all out

    m.print_architecture();
    m.shape_check();

    m.train();
}