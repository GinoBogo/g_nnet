/**
 * @file main.c
 *
 * @brief RNN sine-wave forecasting example.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include <limits.h> // INT_MAX
#include <math.h>   // fabs, sqrt
#include <stdbool.h>
#include <stdio.h>  // FILE, NULL, fprintf, printf, puts
#include <stdlib.h> // atexit, exit, strtol
#include <string.h> // strcmp

#include "data_reader.h"
#include "data_writer.h"
#include "g_rnn.h"

// -----------------------------------------------------------------------------
// Neural Network Layout
// -----------------------------------------------------------------------------

#include "rnn_layout.h"

// -----------------------------------------------------------------------------
// Error Codes, Constants & Network Modes
// -----------------------------------------------------------------------------

#define RNN_INIT_SEED 42u
#define RNN_WEIGHT_CAPACITY 1024

typedef enum {
    ERR_NONE = 0,
    ERR_ARGS = 1,
    ERR_NULL = 2,
    ERR_FILE = 3,
    ERR_DATA = 4
} error_codes_t;

typedef enum {
    TRAINING   = 0,
    INFERENCE  = 1,
    VALIDATION = 2
} network_modes_t;

// -----------------------------------------------------------------------------
// File Handles & Options
// -----------------------------------------------------------------------------

char *rnn_weights_cfg = "rnn_weights.cfg";
char *rnn_dataset_set = "sine_dataset.set1";
char *rnn_outputs_set = "sine_outputs.set1";
char *rnn_weights_out = "rnn_weights.out";
char *rnn_outputs_out = "rnn_outputs.out";
int   training_epochs = 200;

FILE *file_weights_cfg = NULL;
FILE *file_dataset_set = NULL;
FILE *file_outputs_set = NULL;
FILE *file_weights_out = NULL;
FILE *file_outputs_out = NULL;

/**
 * @brief Return the executable name from a program path.
 *
 * @param[in] path  Program path; may be NULL.
 * @return Pointer to the part after the last path separator.
 */
static const char *program_name(const char *path) {
    const char *name = (path != NULL) ? path : "";

    for (const char *p = name; *p != '\0'; ++p) {
        if (*p == '/') {
            name = p + 1; // part after the last path separator
        }
    }

    return name;
}

/**
 * @brief Close every file handle opened by the example.
 */
static void cleanup_resources(void) {
    data_reader_close(&file_weights_cfg);
    data_reader_close(&file_dataset_set);
    data_reader_close(&file_outputs_set);
    data_writer_close(&file_weights_out);
    data_writer_close(&file_outputs_out);
}

/**
 * @brief Compute the total number of flat RNN weights from layer dimensions.
 *
 * @param[in] layout  Initialized layout bundle.
 * @return Total weight count, or -1 if invalid.
 */
static int rnn_weight_count(const rnn_layout_t *layout) {
    if (layout == NULL) {
        return -1;
    }

    long long total = 0;

    for (int k = 0; k < layout->layers_len; ++k) {
        const g_elman_t *layer = &layout->layers[k];
        const long long I = (long long)layer->in_size;
        const long long H = (long long)layer->hidden_size;
        const long long O = (long long)layer->out_size;

        total += (H * I) + H + (H * H) + (O * H) + O;

        if (total > INT_MAX) {
            return -1;
        }
    }

    return (int)total;
}

/**
 * @brief Write all flat RNN weights to a file.
 *
 * @param[in,out] file     Destination weight file; must be non-NULL.
 * @param[in]     weights  Flat weight vector.
 * @param[in]     count    Number of weights.
 */
static void save_weights_to_file(FILE *file, float *weights, int count) {
    if ((file == NULL) || (weights == NULL) || (count <= 0)) {
        exit(ERR_NULL);
    }

    if (!data_writer_next_remark(file, "RNN weights")) {
        exit(ERR_DATA);
    }

    f_vector_t vector = {weights, count};
    if (!data_writer_next_vector(file, &vector)) {
        exit(ERR_DATA);
    }
}

/**
 * @brief Read flat RNN weights from a file and apply them to the layout.
 *
 * @param[in,out] file    Source weight file; must be non-NULL.
 * @param[in,out] layout  Initialized layout bundle.
 * @param[out]    weights Destination flat weight vector.
 * @param[in]     count   Number of weights.
 * @return true on success; false otherwise.
 */
static bool load_weights_from_file(FILE *file, rnn_layout_t *layout, float *weights, int count) {
    if ((file == NULL) || (layout == NULL) || (weights == NULL) || (count <= 0)) {
        return false;
    }

    f_vector_t vector = {weights, count};
    if (!data_reader_next_vector(file, &vector)) {
        return false;
    }

    return layout->rnn.Set_Weights(&layout->rnn, weights, count);
}

/**
 * @brief Train the network online for the configured number of epochs.
 *
 * Rewinds the dataset readers between epochs and writes per-sample
 * predictions from the final epoch only.
 *
 * @param[in,out] layout       Layout to train.
 * @param[out]    weights      Flat weight buffer.
 * @param[in]     weight_count Number of weights.
 */
static void training_mode(rnn_layout_t *layout, float *weights, int weight_count) {
    f_vector_t actual_outputs = layout->target;

    // load targets from file
    file_outputs_set = data_reader_open(rnn_outputs_set);
    if (file_outputs_set == NULL) {
        rnn_layout_destroy(layout);
        exit(ERR_FILE);
    }

    // save weights to file
    file_weights_out = data_writer_open(rnn_weights_out);
    if (file_weights_out == NULL) {
        rnn_layout_destroy(layout);
        exit(ERR_FILE);
    }

    const int last_layer = layout->layers_len - 1;

    int total_inputs  = 0;
    int total_targets = 0;

    for (int epoch = 0; epoch < training_epochs; ++epoch) {
        if (epoch > 0) {
            rewind(file_dataset_set);
            rewind(file_outputs_set);
        }

        // load dataset from file
        while (data_reader_next_vector(file_dataset_set, &layout->input)) {
            total_inputs++;
            layout->rnn.Step_Forward(&layout->rnn);

            // load actual targets from file
            if (data_reader_next_vector(file_outputs_set, &actual_outputs)) {
                total_targets++;
                layout->rnn.Step_Errors(&layout->rnn, &actual_outputs);

                layout->rnn.Step_Adjust(&layout->rnn);

                layout->rnn.Step_Backward(&layout->rnn);
            }

            // save final-epoch outputs to file
            if (epoch == (training_epochs - 1)) {
                if (!data_writer_next_vector(file_outputs_out, &layout->layers[last_layer].y)) {
                    rnn_layout_destroy(layout);
                    exit(ERR_DATA);
                }
            }
        }
    }

    if (total_inputs != total_targets) {
        printf("[WARN] Input/target row count mismatch: %d inputs, %d targets\n", total_inputs, total_targets);
    }

    if (!layout->rnn.Get_Weights(&layout->rnn, weights, weight_count)) {
        rnn_layout_destroy(layout);
        exit(ERR_DATA);
    }

    save_weights_to_file(file_weights_out, weights, weight_count);
}

/**
 * @brief Run a forward-only pass and save predicted 16-step outputs.
 *
 * @param[in,out] layout  Layout to evaluate.
 */
static void inference_mode(rnn_layout_t *layout) {
    const int last_layer = layout->layers_len - 1;

    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &layout->input)) {
        layout->rnn.Step_Forward(&layout->rnn);

        // save outputs to file
        if (!data_writer_next_vector(file_outputs_out, &layout->layers[last_layer].y)) {
            rnn_layout_destroy(layout);
            exit(ERR_DATA);
        }
    }
}

/**
 * @brief Evaluate predicted 16-step outputs against targets and print metrics.
 *
 * Reports MSE, RMSE, MAE, maximum absolute error, and R-squared over all
 * sample-by-step output values.
 *
 * @param[in,out] layout  Layout to validate.
 */
static void validation_mode(rnn_layout_t *layout) {
    f_vector_t actual_outputs = layout->target;

    // load targets from file
    file_outputs_set = data_reader_open(rnn_outputs_set);
    if (file_outputs_set == NULL) {
        rnn_layout_destroy(layout);
        exit(ERR_FILE);
    }

    const int last_layer = layout->layers_len - 1;
    const int P          = layout->layers[last_layer].y.len;

    if (P != RNN_OUTPUT_LEN) {
        printf("[ERROR] Unexpected network output width: %d\n", P);
        rnn_layout_destroy(layout);
        exit(ERR_DATA);
    }

    int          total_inputs         = 0;
    int          total_samples        = 0;
    long long    total_values         = 0;
    double       sum_squared_error    = 0.0;
    double       sum_absolute_error   = 0.0;
    double       max_absolute_error   = 0.0;
    double       sum_target           = 0.0;
    double       sum_target_sq        = 0.0;

    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &layout->input)) {
        total_inputs++;
        layout->rnn.Step_Forward(&layout->rnn);

        f_vector_t *predicted_outputs = &layout->layers[last_layer].y;

        // save predicted outputs to file
        if (!data_writer_next_vector(file_outputs_out, predicted_outputs)) {
            rnn_layout_destroy(layout);
            exit(ERR_DATA);
        }

        if (data_reader_next_vector(file_outputs_set, &actual_outputs)) {
            total_samples++;

            for (int i = 0; i < P; ++i) {
                const double prediction = (double)predicted_outputs->ptr[i];
                const double target     = (double)actual_outputs.ptr[i];
                const double error      = prediction - target;
                const double abs_error  = fabs(error);

                sum_squared_error += error * error;
                sum_absolute_error += abs_error;

                if (abs_error > max_absolute_error) {
                    max_absolute_error = abs_error;
                }

                sum_target += target;
                sum_target_sq += target * target;
                total_values++;
            }
        }
    }

    if (total_inputs != total_samples) {
        printf("[WARN] Input/target row count mismatch: %d inputs, %d targets\n", total_inputs, total_samples);
    }

    if ((total_samples == 0) || (total_values == 0)) {
        printf("[WARN] No samples validated\n");
        return;
    }

    const double count = (double)total_values;
    const double mse   = sum_squared_error / count;
    const double mae   = sum_absolute_error / count;

    printf("[INFO] Total samples processed: %d\n", total_samples);
    printf("[INFO] Total values processed: %lld\n", total_values);
    printf("[INFO] Mean squared error: %.6f\n", mse);
    printf("[INFO] Root mean squared error: %.6f\n", sqrt(mse));
    printf("[INFO] Mean absolute error: %.6f\n", mae);
    printf("[INFO] Maximum absolute error: %.6f\n", max_absolute_error);

    const double sum_target_centered = sum_target_sq - (sum_target * sum_target) / count;

    if ((total_values > 1) && (sum_target_centered > 0.0)) {
        const double r2 = 1.0 - (sum_squared_error / sum_target_centered);
        printf("[INFO] R2 score: %.6f\n", r2);
    } else {
        printf("[WARN] R2 score unavailable (zero target variance)\n");
    }
}

/**
 * @brief Parse command-line arguments and select the network mode.
 *
 * @param[in]     argc  Argument count.
 * @param[in]     argv  Argument vector.
 * @param[out]    mode  Selected mode on success.
 */
static void process_arguments(int argc, char *argv[], network_modes_t *mode) {
    const char *filename = program_name(argv[0]);

    if (argc == 1) {
        fprintf(stderr, "Error: No arguments provided\n");
        fprintf(stderr, "For more information use: %s --help\n", filename);
        exit(ERR_ARGS);
    }

    int mode_set = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if ((strcmp(arg, "--train") == 0) || (strcmp(arg, "-t") == 0)) {
            *mode    = TRAINING;
            mode_set = 1;
        }

        else if ((strcmp(arg, "--infer") == 0) || (strcmp(arg, "-i") == 0)) {
            *mode    = INFERENCE;
            mode_set = 1;
        }

        else if ((strcmp(arg, "--valid") == 0) || (strcmp(arg, "-v") == 0)) {
            *mode    = VALIDATION;
            mode_set = 1;
        }

        else if ((strcmp(arg, "--help") == 0) || (strcmp(arg, "-h") == 0)) {
            // clang-format off
            fprintf(stderr, "Usage:\n");
            fprintf(stderr, "  %s -t [options]\n", filename);
            fprintf(stderr, "  %s -i [options]\n", filename);
            fprintf(stderr, "  %s -v [options]\n", filename);
            fprintf(stderr, "  %s -h\n", filename);
            fprintf(stderr, "Commands:\n");
            fprintf(stderr, "  -t, --train               Run in training mode\n");
            fprintf(stderr, "  -i, --infer               Run in inference mode\n");
            fprintf(stderr, "  -v, --valid               Run in validation mode\n");
            fprintf(stderr, "  -h, --help                Show this help message\n");
            fprintf(stderr, "Options:\n");
            fprintf(stderr, "  -w, --weights-cfg <file>  The weights cfg file (default: %s)\n", rnn_weights_cfg);
            fprintf(stderr, "  -d, --dataset-set <file>  The dataset set file (default: %s)\n", rnn_dataset_set);
            fprintf(stderr, "  -s, --outputs-set <file>  The outputs set file (default: %s)\n", rnn_outputs_set);
            fprintf(stderr, "  -x, --weights-out <file>  The weights out file (default: %s)\n", rnn_weights_out);
            fprintf(stderr, "  -o, --outputs-out <file>  The outputs out file (default: %s)\n", rnn_outputs_out);
            fprintf(stderr, "  -e, --epochs <n>          Training epochs (default: %d)\n", training_epochs);
            // clang-format on
            exit(ERR_NONE);
        }

        else if ((strcmp(arg, "--weights-cfg") == 0) || (strcmp(arg, "-w") == 0)) {
            if (i + 1 < argc) {
                rnn_weights_cfg = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --weights-cfg\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--dataset-set") == 0) || (strcmp(arg, "-d") == 0)) {
            if (i + 1 < argc) {
                rnn_dataset_set = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --dataset-set\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--outputs-set") == 0) || (strcmp(arg, "-s") == 0)) {
            if (i + 1 < argc) {
                rnn_outputs_set = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --outputs-set\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--weights-out") == 0) || (strcmp(arg, "-x") == 0)) {
            if (i + 1 < argc) {
                rnn_weights_out = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --weights-out\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--outputs-out") == 0) || (strcmp(arg, "-o") == 0)) {
            if (i + 1 < argc) {
                rnn_outputs_out = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --outputs-out\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--epochs") == 0) || (strcmp(arg, "-e") == 0)) {
            if (i + 1 < argc) {
                const char *value  = argv[++i];
                char       *end    = NULL;
                const long  epochs = strtol(value, &end, 10);

                if ((end == value) || (*end != '\0') || (epochs <= 0) || (epochs > 1000)) {
                    fprintf(stderr, "Error: Invalid value for --epochs\n");
                    exit(ERR_ARGS);
                }

                training_epochs = (int)epochs;
            } else {
                fprintf(stderr, "Error: Missing argument for --epochs\n");
                exit(ERR_ARGS);
            }
        }

        else {
            fprintf(stderr, "Error: Unknown argument '%s'\n", arg);
            fprintf(stderr, "For more information use: %s --help\n", filename);
            exit(ERR_ARGS);
        }
    }

    if (!mode_set) {
        fprintf(stderr, "Error: No mode provided (-t, -i or -v)\n");
        fprintf(stderr, "For more information use: %s --help\n", filename);
        exit(ERR_ARGS);
    }
}

/**
 * @brief Run the sine-forecast RNN example.
 *
 * @param[in] argc  Argument count.
 * @param[in] argv  Argument vector.
 * @return Process exit status.
 */
int main(int argc, char *argv[]) {
    network_modes_t network_mode = TRAINING;

    // process command-line arguments
    process_arguments(argc, argv, &network_mode);

    switch (network_mode) {
        case TRAINING:
            printf("Network mode: training\n");
            printf(" ―→█   Weights file: %s\n", rnn_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", rnn_dataset_set);
            printf(" ―→█   Outputs file: %s\n", rnn_outputs_set);
            printf(" ―→█   Epochs:       %d\n", training_epochs);
            printf("   █―→ Weights file: %s\n", rnn_weights_out);
            printf("   █―→ Outputs file: %s\n", rnn_outputs_out);
            break;
        case INFERENCE:
            printf("Network mode: inference\n");
            printf(" ―→█   Weights file: %s\n", rnn_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", rnn_dataset_set);
            printf("   █―→ Outputs file: %s\n", rnn_outputs_out);
            break;
        case VALIDATION:
            printf("Network mode: validation\n");
            printf(" ―→█   Weights file: %s\n", rnn_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", rnn_dataset_set);
            printf(" ―→█   Outputs file: %s\n", rnn_outputs_set);
            printf("   █―→ Outputs file: %s\n", rnn_outputs_out);
            break;
        default:
            exit(ERR_ARGS);
    }

    // register cleanup handler
    atexit(cleanup_resources);

    // network layout & structure
    rnn_layout_t layout;

    if (!rnn_layout_init(&layout)) {
        fprintf(stderr, "Error: Unable to initialize the RNN layout\n");
        return ERR_DATA;
    }

    const int weight_count = rnn_weight_count(&layout);

    if ((weight_count <= 0) || (weight_count > RNN_WEIGHT_CAPACITY)) {
        fprintf(stderr, "Error: Invalid RNN weight count\n");
        rnn_layout_destroy(&layout);
        return ERR_DATA;
    }

    static float weights[RNN_WEIGHT_CAPACITY] = {0};

    // load weights from file
    file_weights_cfg = data_reader_open(rnn_weights_cfg);
    if (file_weights_cfg == NULL) {
        printf("[ALERT] Creating random weights file '%s'...\n", rnn_weights_cfg);
        layout.rnn.Init_Weights_Seeded(&layout.rnn, 0.0f, RNN_INIT_SEED);

        if (!layout.rnn.Get_Weights(&layout.rnn, weights, weight_count)) {
            rnn_layout_destroy(&layout);
            exit(ERR_DATA);
        }

        // save random weights to file
        file_weights_cfg = data_writer_open(rnn_weights_cfg);
        if (file_weights_cfg == NULL) {
            rnn_layout_destroy(&layout);
            exit(ERR_FILE);
        }

        save_weights_to_file(file_weights_cfg, weights, weight_count);
    } else {
        if (!load_weights_from_file(file_weights_cfg, &layout, weights, weight_count)) {
            rnn_layout_destroy(&layout);
            exit(ERR_DATA);
        }
    }

    // load dataset from file
    file_dataset_set = data_reader_open(rnn_dataset_set);
    if (file_dataset_set == NULL) {
        rnn_layout_destroy(&layout);
        exit(ERR_FILE);
    }

    // save outputs to file
    file_outputs_out = data_writer_open(rnn_outputs_out);
    if (file_outputs_out == NULL) {
        rnn_layout_destroy(&layout);
        exit(ERR_FILE);
    }

    // execution mode
    switch (network_mode) {
        case TRAINING:
            training_mode(&layout, weights, weight_count);
            break;
        case INFERENCE:
            inference_mode(&layout);
            break;
        case VALIDATION:
            validation_mode(&layout);
            break;
        default:
            exit(ERR_ARGS);
    }

    rnn_layout_destroy(&layout);

    cleanup_resources();

    puts("... Done!");
    return ERR_NONE;
}

// -----------------------------------------------------------------------------
// End of File
