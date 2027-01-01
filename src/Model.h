#ifndef MODEL_H
#define MODEL_H

#include <Eigen/Core>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

#include "Card.h"
#include "Dataloader.h"
#include "Optimizer.h"
#include "Batch.h"

namespace ml
{
    class Model
    {
    public:
        void print_architecture();
        void train();
        void normalize_datasets();
        void shape_check();

        std::vector<std::unique_ptr<Card>> cardstack;

        std::unique_ptr<DataLoader> test_dl;
        std::unique_ptr<DataLoader> train_dl;

        int epoch = 10;
        int test_interval = 2;

        float learning_rate = 1e-1f;

        std::unordered_map<std::string, bool> gates = {
            {"GATE_TEST_DL", false},
            {"GATE_TRAIN_DL", false},
            {"GATE_LOSS_SET", false},
            {"GATE_CARD_SHAPES_COMPATIBLE", false},
            {"GATE_ARCHITECTURE_STRUCTURE", false},
            {"GATE_OPTMIZER_SET", false},
            {"GATE_OBJECTIVE_FUNC_MATCHES", false}};

        int EPOCH_COUNTER = epoch;
        int EPOCH_REACHED = 1;
        double EPOCH_TOTAL_CURRENT_LOSS = 0.0f;
        double EPOCH_AVG_CURRENT_LOSS = 0.0f;

    private:
        friend class ModelBuilder;
        Model() {};

        void print_state();
        void do_forward_pass(Batch &b);
        void do_one_epoch(Batch &b);
        void do_backward_pass(Batch &b);
        void do_an_update();
        void reset_grad(Batch &b);
        void do_one_test_pass();
        void check_gates(std::vector<std::string> gates);
        void check_all_gates();
    };

    class ModelBuilder
    {
    private:
        ml::Model model;

    public:
        ModelBuilder &train_dataloader(std::string filename, int batch_size, int num_of_classes, int num_of_features, float normalization_value, int num_of_batch_in_pool);
        ModelBuilder &test_dataloader(std::string filename, int batch_size, int num_of_classes, int num_of_features, float normalization_value, int num_of_batch_in_pool);

        ModelBuilder &learning_rate(float lr);
        ModelBuilder &test_interval(int ti);
        ModelBuilder &epoch(int e);

        ModelBuilder &shuffle();

        ModelBuilder &LINEAR(int in, int out);
        ModelBuilder &RELU();
        ModelBuilder &LEAKYRELU();
        ModelBuilder &SOFTMAX();
        ModelBuilder &SIGMOID();

        ModelBuilder &CCE();
        ModelBuilder &BCE();
        ModelBuilder &MSE();

        // ModelBuilder &SGD_opt();
        // ModelBuilder &MOMENTUM_opt();
        // ModelBuilder &ADAM_opt();

        operator Model() { return std::move(model); };
    };
};

#endif