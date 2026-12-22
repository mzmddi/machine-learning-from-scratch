#ifndef OPTIMIZER_H
#define OPTIMIZER_H

// --- NOTES ---

// --- INCLUDES ---

#include <iostream>

// --- CODE ---

namespace ml
{

    class Optimizer
    {
    public:
        virtual void update() { std::cout << "OPTIMIZER BASE UPDATE()" << std::endl; };

        virtual ~Optimizer() {};
    };

    class SGD : public Optimizer
    {
    public:
        void update() override;

        ~SGD() {};
    };

    class ADAM : public Optimizer
    {
    public:
        void update() override;

        ~ADAM() {};
    };
};

#endif