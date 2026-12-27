
// --- NOTES ---
/*
add window_size in the constructor of DataLoader
*/
// --- INCLUDE ---

#include <fstream>
#include <iostream>
#include <random>
#include <iomanip>

#include "Dataloader.h"
#include "Batch.h"
// --- CODE ---

void DataLoader::normalize_batch(Batch &b)
{
    // When implementing the "transfer the data from csv to binary file", maybe normalising all of the data at once could be a better choice than to do this operaiton at every batch surrender
    if (NORMALIZE)
    {
        b.batch_sample /= this->normalization_value;
    }
}

void DataLoader::print()
{

    int lw = 30;
    int vw = 14;

    std::cout << "\n============ DataLoader::print() ============" << std::endl;
    std::cout << std::left << std::setw(lw) << "Num of features: " << std::right << std::setw(vw) << this->num_of_features << std::endl;
    std::cout << std::left << std::setw(lw) << "Num of classes: " << std::right << std::setw(vw) << this->num_of_classes << std::endl;
    std::cout << std::left << std::setw(lw) << "NORMALIZATION BOOL: " << std::right << std::setw(vw) << this->NORMALIZE << std::endl;
    std::cout << std::left << std::setw(lw) << "Normalization value:  " << std::right << std::setw(vw) << this->normalization_value << std::endl;
    std::cout << std::left << std::setw(lw) << "Batch size: " << std::right << std::setw(vw) << this->batch_size << std::endl;
    std::cout << std::left << std::setw(lw) << "Num batch in pool: " << std::right << std::setw(vw) << this->num_batch_in_pool << std::endl;
    std::cout << std::left << std::setw(lw) << "Filename: " << std::right << std::setw(vw) << this->filename << std::endl;
    std::cout << std::left << std::setw(lw) << "Filemap size: " << std::right << std::setw(vw) << this->file_map.size() << std::endl;

    for (const auto &[gate_name, gate_value] : this->gates)
    {
        std::cout << std::left << std::setw(lw) << gate_name << std::right << std::setw(vw) << gate_value << std::endl;
    }
    std::cout << "=============================================\n"
              << std::endl;
}

void DataLoader::open_ifstream()
{

    std::ifstream file_1(this->filename);

    if (!file_1.is_open())
    {
        std::cout << "Could not open file " << filename << " in DataLoader::open_ifstream()" << std::endl;
        std::exit(1);
    };

    this->file = std::move(file_1);
}

void DataLoader::get_file_map()
{
    this->file.clear();

    std::string line;
    std::getline(this->file, line);
    std::stringstream ss(line);
    std::string cell;
    std::vector<std::string> row;

    while (std::getline(ss, cell, ','))
    {
        row.push_back(cell);
    }

    this->file.clear();
    this->file.seekg(0, std::ios::beg);

    uint64_t current_offset = this->file.tellg();

    std::string line_1;

    while (current_offset != static_cast<uint64_t>(-1) && std::getline(this->file, line_1))
    {
        this->file_map.push_back(current_offset);

        current_offset = this->file.tellg();
    }
}

void DataLoader::shuffle()
{
    std::shuffle(this->file_map.begin(), this->file_map.end(), this->rng);
}

void DataLoader::get_pool()
{

    this->pool_data.clear();
    this->pool_label.clear();

    int start = this->current_filemap_index_reached;
    int total_lines = this->file_map.size();

    if (start >= total_lines)
    {
        this->LAST_POOL = true;
        this->current_pool_size = 0;
        return;
    }

    int target_pool_size = this->batch_size * this->num_batch_in_pool;

    if (target_pool_size > total_lines - start)
    {
        target_pool_size = total_lines - start;
    }

    for (int i = 0; i < target_pool_size; i++)
    {

        this->file.clear();

        int current_line = start + i;

        if (current_line >= total_lines)
        {

            this->LAST_POOL = true;
            target_pool_size = i;
            break;
        };

        this->file.seekg(this->file_map[current_line]);
        std::string line;

        if (std::getline(this->file, line))
        {
            std::stringstream ss(line);
            std::string cell;
            std::vector<std::string> row;

            while (std::getline(ss, cell, ','))
            {
                row.push_back(cell);
            }

            for (int j = 0; j < row.size(); j++)
            {
                if (j == 0)
                {
                    this->pool_label.push_back(std::stof(row[j]));
                }

                else
                {
                    this->pool_data.push_back(std::stof(row[j]));
                };
            };
        };
    };

    this->current_pool_size = this->pool_data.size() / this->num_of_features;
    this->current_filemap_index_reached += target_pool_size;
};

void DataLoader::initialize()
{
    this->open_ifstream();
    this->get_file_map();
}

DataLoader::DataLoader(std::string filename, int batch_size, int num_of_classes, int num_of_features, float normalization_value, int num_of_batch_in_pool) : filename(filename), batch_size(batch_size), num_of_classes(num_of_classes), num_of_features(num_of_features), normalization_value(normalization_value), num_batch_in_pool(num_of_batch_in_pool)
{

    if (this->normalization_value > 1.0f)
    {
        this->NORMALIZE = true;
        this->gates["GATE_NORMALIZATION_VALUE_SET"] = true;
    }
    this->initialize();

    if (this->num_of_classes < 1)
    {
        std::cout << "Number of classes for the Dataloader cannot be less than 1. It is currently: " << this->num_of_classes << std::endl;
        std::cout << "Exiting now." << std::endl;
        std::exit(1);
    }

    if (this->num_of_features < 1)
    {
        std::cout << "Number of features for the Dataloader cannot be less than 1. It is currently: " << this->num_of_features << std::endl;
        std::cout << "Exiting now." << std::endl;
        std::exit(1);
    }

    this->gates["GATE_NUM_OF_CLASSES_SET"] = true;
    this->gates["GATE_FEATURE_SIZE_SET"] = true;
    this->gates["GATE_OFFSET_MAP_DONE"] = true;
    this->gates["GATE_FILE_STREAM_SET"] = true;
}

void DataLoader::get_batch(Batch &b)
{

    if (this->current_pool_index_reached >= this->current_pool_size)
    {
        if (this->LAST_POOL)
        {
            b.all_batches_done = true;
            return;
        };

        this->get_pool();

        this->current_pool_index_reached = 0;
    }

    int target_amount = this->batch_size;

    if (target_amount > this->current_pool_size - this->current_pool_index_reached)
    {
        // if theres less samples in the pool than the batch size, just form a batch with the remaining
        // this happens only in the last pool, when whatever is remaining in the file is put in a pool

        target_amount = this->current_pool_size - this->current_pool_index_reached;
    }

    if (target_amount <= 0)
    {
        b.all_batches_done = true;
        return;
    }

    Eigen::MatrixXf b_data = Eigen::MatrixXf::Zero(this->num_of_features, target_amount);

    Eigen::MatrixXf b_label = Eigen::MatrixXf::Zero(this->num_of_classes, target_amount);

    for (int i = 0; i < target_amount; i++)
    {

        for (int j = 0; j < this->num_of_features; j++)
        {

            b_data(j, i) = this->pool_data[((this->current_pool_index_reached + i) * this->num_of_features) + j];
        };

        // if (num_of_classes < 3)
        // {
        //     b_label(0, i) = this->pool_label[this->current_pool_index_reached + i];
        // }
        // else if (num_of_classes > 2)
        // {
        //     int label_position = static_cast<int>(this->pool_label[this->current_pool_index_reached + i]);
        //     b_label(label_position, i) = 1.0f;
        // };
        if (this->num_of_classes == 1)
        {
            b_label(0, i) = this->pool_label[this->current_pool_index_reached + i];
        }
        else
        {
            int label_position = static_cast<int>(this->pool_label[this->current_pool_index_reached + i]);
            b_label(label_position, i) = 1.0f;
        };
    };

    this->current_pool_index_reached += target_amount;

    b.batch_sample = b_data;
    b.batch_label = b_label;

    this->normalize_batch(b);

    b.samples_in_batch = target_amount;
}

void DataLoader::reset(Batch &b)
{
    this->LAST_POOL = false;

    this->current_pool_size = 0;
    this->current_filemap_index_reached = 0;
    this->current_pool_index_reached = 0;

    b.all_batches_done = false;
}
