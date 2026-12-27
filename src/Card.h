#ifndef CARD_H
#define CARD_H

#include <Eigen/Core>

#include "Batch.h"

namespace ml
{

    class Card
    {
    public:
        Eigen::MatrixXf input_batch;

        virtual void print() = 0;

        virtual bool has_weight() { return false; }
        virtual bool is_regression() { return false; }

        virtual void forward(Batch &b) = 0;
        virtual void backward(Batch &b) = 0;
        virtual void update(float lr) {};
        virtual void reset_grad() {};
        virtual void check_shape(Batch &b) {};
        void check_nan_inf_forward(Batch &b);
        void check_nan_inf_backward(Batch &b);

        virtual ~Card() {}
    };

    class LinearCard : public Card
    {
        int in, out;

        Eigen::MatrixXf weight;
        Eigen::MatrixXf gradient;

    public:
        LinearCard(int in, int out);
        void print() override;
        bool has_weight() override { return true; };
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void update(float lr) override;
        void reset_grad() override;
        void check_shape(Batch &b) override;
        ~LinearCard() override {};
    };

    class ReluCard : public Card
    {

    public:
        ReluCard();
        void print() override;
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void check_shape(Batch &b) override;
        ~ReluCard() override {}
    };

    class LeakyReluCard : public Card
    {
        float alpha_for_leak = 0.01f;

    public:
        LeakyReluCard();
        void print() override;
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        ~LeakyReluCard() override {}
    };

    class SoftmaxCard : public Card
    {

    public:
        SoftmaxCard();
        void print() override;
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void check_shape(Batch &b) override;
        ~SoftmaxCard() override {}
    };

    class CCECard : public Card
    {
    public:
        CCECard() {};
        void print() override;
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void check_shape(Batch &b) override;
        ~CCECard() override {};
    };

    class SigmoidCard : public Card
    {
    public:
        SigmoidCard();
        void print() override;
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void check_shape(Batch &b) override;
        ~SigmoidCard() override {}
    };

    class BCECard : public Card
    {
    public:
        BCECard() {};
        void print() override;
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void check_shape(Batch &b) override;
        ~BCECard() override {};
    };

    class MSECard : public Card
    {
    public:
        MSECard() {};
        void print() override;
        bool is_regression() override { return true; };
        void forward(Batch &b) override;
        void backward(Batch &b) override;
        void check_shape(Batch &b) override;
        ~MSECard() override {};
    };

};

#endif