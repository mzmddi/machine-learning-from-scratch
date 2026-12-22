#ifndef BATCH_H
#define BATCH_H

#include <Eigen/Core>

struct Batch
{
    int samples_in_batch = 0;

    bool all_batches_done = false;

    Eigen::VectorXf batch_loss;

    Eigen::MatrixXf batch_sample;
    Eigen::MatrixXf batch_label;
    Eigen::MatrixXf batch_grad_prod;
};

#endif