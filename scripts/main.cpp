#include "dataset.hpp"


int main() {
    std::string dataset_name = "MSSPACEV1M";
    std::string dataset_path = "/users/cfoste18/scratch/ICDE/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000";

    swarm::Dataset dataset;
    dataset.load(dataset_path, dataset_name);
    dataset.print_info();
}