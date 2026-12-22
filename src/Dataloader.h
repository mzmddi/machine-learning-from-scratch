#ifndef DATALOADER_H
#define DATALOADER_H

#include <Eigen/Core>
#include <string>
#include <vector>
#include <fstream>
#include <random>

#include "Batch.h"

class DataLoader
{
public:
    DataLoader(std::string filename, int batch_size, int num_of_classes, int num_of_features, float normalization_value, int num_of_batches_in_pool);

    void print();
    void shuffle();
    void normalize() { this->NORMALIZE = true; };
    void get_batch(Batch &b);
    void reset(Batch &b);

    ~DataLoader() { this->file.close(); };

private:
    std::unordered_map<std::string, bool> gates = {
        {"GATE_FILE_STREAM_SET", false},
        {"GATE_OFFSET_MAP_DONE", false},
        {"GATE_FEATURE_SIZE_SET", false},
        {"GATE_NUM_OF_CLASSES_SET", false},
        {"GATE_NORMALIZATION_VALUE_SET", false}};
    // doesnt do anything yet since i didnt make the gate checking logic
    std::vector<uint64_t> file_map;
    std::vector<float> pool_data;
    std::vector<float> pool_label;

    int batch_size = 1;
    int num_of_features = -1;
    int num_batch_in_pool = 100;
    int num_of_classes = -1;
    int current_pool_size = 0;
    int current_filemap_index_reached = 0;
    int current_pool_index_reached = 0;

    float normalization_value = -1.0f;

    std::string filename;

    std::ifstream file;

    std::mt19937 rng;

    bool NORMALIZE = false;
    bool LAST_POOL = false;

    void initialize();
    void open_ifstream();
    void get_file_map();
    void get_pool();
    void normalize_batch(Batch &b);
};
#endif