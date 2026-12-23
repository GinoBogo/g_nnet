/**
 * @file main.c
 *
 * @brief MLP 7-segment LED recognition example.
 *
 * @date November, 2024
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2024 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include <math.h>   // INFINITY
#include <stdio.h>  // FILE, NULL, fprintf, printf, puts
#include <stdlib.h> // atexit, exit
#include <string.h> // strcmp

#include "data_reader.h"
#include "data_writer.h"
#include "g_mlp.h"

// -----------------------------------------------------------------------------
// Neural Network Layout
// -----------------------------------------------------------------------------

#include "mlp_layout.h"

// -----------------------------------------------------------------------------
// Error Codes & Network Modes
// -----------------------------------------------------------------------------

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
// File Handles
// -----------------------------------------------------------------------------

char *mlp_weights_cfg = "mlp_weights.cfg";
char *mlp_dataset_set = "mlp_dataset.set1";
char *mlp_outputs_set = "mlp_outputs.set1";
char *mlp_weights_out = "mlp_weights.out";
char *mlp_outputs_out = "mlp_outputs.out";

FILE *file_weights_cfg = NULL;
FILE *file_dataset_set = NULL;
FILE *file_outputs_set = NULL;
FILE *file_weights_out = NULL;
FILE *file_outputs_out = NULL;

static const char *program_name(const char *path) {
    const char *name = (path != NULL) ? path : "";

    for (const char *p = name; *p != '\0'; ++p) {
        if (*p == '/') {
            name = p + 1; // part after the last path separator
        }
    }

    return name;
}

static void cleanup_resources(void) {
    data_reader_close(&file_weights_cfg);
    data_reader_close(&file_dataset_set);
    data_reader_close(&file_outputs_set);
    data_writer_close(&file_weights_out);
    data_writer_close(&file_outputs_out);
}

// -----------------------------------------------------------------------------
// Network Mode: TRAINING
// -----------------------------------------------------------------------------

static void save_weights_to_file(FILE *file, g_pages_t *pages) {
    if ((file == NULL) || (pages == NULL)) {
        exit(ERR_NULL);
    }

    char remark[32] = {0};
    for (int k = 0; k < pages->len; ++k) {
        snprintf(remark, sizeof(remark), "Layer %d weights", k);

        data_writer_next_remark(file, remark);
        data_writer_next_matrix(file, &pages->ptr[k].w);
    }
}

static void training_mode(g_mlp_t *network, g_pages_t *pages) {
    // layer 3: actual outputs
    f_vector_t actual_outputs;
    actual_outputs.ptr = &OUT_YT[0];
    actual_outputs.len = SIZEOF(OUT_YT);

    // load outputs from file
    file_outputs_set = data_reader_open(mlp_outputs_set);
    if (file_outputs_set == NULL) {
        network->Destroy(network);
        exit(ERR_FILE);
    }

    // save weights to file
    file_weights_out = data_writer_open(mlp_weights_out);
    if (file_weights_out == NULL) {
        network->Destroy(network);
        exit(ERR_FILE);
    }

    const int L = pages->len - 1;

    int total_inputs  = 0;
    int total_targets = 0;

    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &pages->ptr[0].x)) {
        total_inputs++;
        network->Step_Forward(network);

        // load actual outputs from file
        if (data_reader_next_vector(file_outputs_set, &actual_outputs)) {
            total_targets++;
            network->Step_Errors(network, &actual_outputs);

            network->Step_Adjust(network);

            network->Step_Backward(network);
        }

        // save outputs to file
        if (!data_writer_next_vector(file_outputs_out, &pages->ptr[L].y)) {
            network->Destroy(network);
            exit(ERR_DATA);
        }
    }

    if (total_inputs != total_targets) {
        printf("[WARN] Input/target row count mismatch: %d inputs, %d targets\n", total_inputs, total_targets);
    }

    save_weights_to_file(file_weights_out, pages);
}

// -----------------------------------------------------------------------------
// Network Mode: INFERENCE
// -----------------------------------------------------------------------------

static void inference_mode(g_mlp_t *network, g_pages_t *pages) {
    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &pages->ptr[0].x)) {
        network->Step_Forward(network);

        // save outputs to file
        const int L = pages->len - 1;
        if (!data_writer_next_vector(file_outputs_out, &pages->ptr[L].y)) {
            network->Destroy(network);
            exit(ERR_DATA);
        }
    }
}

// -----------------------------------------------------------------------------
// Network Mode: VALIDATION
// -----------------------------------------------------------------------------

static void validation_mode(g_mlp_t *network, g_pages_t *pages) {
    // layer 3: actual outputs
    f_vector_t actual_outputs;
    actual_outputs.ptr = &OUT_YT[0];
    actual_outputs.len = SIZEOF(OUT_YT);

    // load outputs from file
    file_outputs_set = data_reader_open(mlp_outputs_set);
    if (file_outputs_set == NULL) {
        network->Destroy(network);
        exit(ERR_FILE);
    }

    const int L = pages->len - 1;
    const int P = pages->ptr[L].y.len;

    int   total_samples = 0;
    int   total_errors  = 0;
    int   total_inputs  = 0;
    float binarized[SIZEOF(OUT_YT)];

    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &pages->ptr[0].x)) {
        total_inputs++;
        network->Step_Forward(network);

        float y_max = -INFINITY;
        for (int i = 0; i < P; ++i) {
            if (pages->ptr[L].y.ptr[i] > y_max) {
                y_max = pages->ptr[L].y.ptr[i];
            }
        }

        // binarize into a copy, leaving the network output untouched
        for (int i = 0; i < P; ++i) {
            binarized[i] = (pages->ptr[L].y.ptr[i] < y_max) ? 0.0f : 1.0f;
        }

        if (data_reader_next_vector(file_outputs_set, &actual_outputs)) {
            total_samples++;

            for (int i = 0; i < P; ++i) {
                if (binarized[i] != actual_outputs.ptr[i]) {
                    total_errors++;
                    break;
                }
            }
        }

        // save binarized outputs to file
        f_vector_t binarized_vector;
        binarized_vector.ptr = binarized;
        binarized_vector.len = P;

        if (!data_writer_next_vector(file_outputs_out, &binarized_vector)) {
            network->Destroy(network);
            exit(ERR_DATA);
        }
    }

    if (total_inputs != total_samples) {
        printf("[WARN] Input/target row count mismatch: %d inputs, %d targets\n", total_inputs, total_samples);
    }

    if (total_samples == 0) {
        printf("[WARN] No samples validated\n");
    }

    const float accuracy = (total_samples > 0) ? (float)(total_samples - total_errors) / (float)total_samples : 0.0f;
    printf("[INFO] Total samples processed: %d\n", total_samples);
    printf("[INFO] Total errors recognised: %d\n", total_errors);
    printf("[INFO] Neural Network accuracy: %.1f%%\n", 100.0f * accuracy);
}

// -----------------------------------------------------------------------------
// Argument Processing
// -----------------------------------------------------------------------------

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
            fprintf(stderr, "  -w, --weights-cfg <file>  The weights cfg file (default: %s)\n", mlp_weights_cfg);
            fprintf(stderr, "  -d, --dataset-set <file>  The dataset set file (default: %s)\n", mlp_dataset_set);
            fprintf(stderr, "  -s, --outputs-set <file>  The outputs set file (default: %s)\n", mlp_outputs_set);
            fprintf(stderr, "  -x, --weights-out <file>  The weights out file (default: %s)\n", mlp_weights_out);
            fprintf(stderr, "  -o, --outputs-out <file>  The outputs out file (default: %s)\n", mlp_outputs_out);
            // clang-format on
            exit(ERR_NONE);
        }

        else if ((strcmp(arg, "--weights-cfg") == 0) || (strcmp(arg, "-w") == 0)) {
            if (i + 1 < argc) {
                mlp_weights_cfg = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --weights-cfg\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--dataset-set") == 0) || (strcmp(arg, "-d") == 0)) {
            if (i + 1 < argc) {
                mlp_dataset_set = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --dataset-set\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--outputs-set") == 0) || (strcmp(arg, "-s") == 0)) {
            if (i + 1 < argc) {
                mlp_outputs_set = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --outputs-set\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--weights-out") == 0) || (strcmp(arg, "-x") == 0)) {
            if (i + 1 < argc) {
                mlp_weights_out = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --weights-out\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--outputs-out") == 0) || (strcmp(arg, "-o") == 0)) {
            if (i + 1 < argc) {
                mlp_outputs_out = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --outputs-out\n");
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

// -----------------------------------------------------------------------------
// Main Entry Point
// -----------------------------------------------------------------------------

int main(int argc, char *argv[]) {
    network_modes_t network_mode = TRAINING;

    // process command-line arguments
    process_arguments(argc, argv, &network_mode);

    switch (network_mode) {
        case TRAINING:
            printf("Network mode: training\n");
            printf(" ―→█   Weights file: %s\n", mlp_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", mlp_dataset_set);
            printf(" ―→█   Outputs file: %s\n", mlp_outputs_set);
            printf("   █―→ Weights file: %s\n", mlp_weights_out);
            printf("   █―→ Outputs file: %s\n", mlp_outputs_out);
            break;
        case INFERENCE:
            printf("Network mode: inference\n");
            printf(" ―→█   Weights file: %s\n", mlp_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", mlp_dataset_set);
            printf("   █―→ Outputs file: %s\n", mlp_outputs_out);
            break;
        case VALIDATION:
            printf("Network mode: validation\n");
            printf(" ―→█   Weights file: %s\n", mlp_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", mlp_dataset_set);
            printf(" ―→█   Outputs file: %s\n", mlp_outputs_set);
            printf("   █―→ Outputs file: %s\n", mlp_outputs_out);
            break;
        default:
            exit(ERR_ARGS);
    }

    // register cleanup handler
    atexit(cleanup_resources);

    // network layout & structure
    g_pages_t pages = mlp_layout_to_pages();

    g_mlp_t network;

    mlp_layout_configure(&network);

    if (network.Create(&network, &pages)) {
        // load weights from file
        file_weights_cfg = data_reader_open(mlp_weights_cfg);
        if (file_weights_cfg == NULL) {
            printf("[ALERT] Creating random weights file '%s'...\n", mlp_weights_cfg);
            network.Init_Weights(&network, 0.5f);

            // save random weights to file
            file_weights_cfg = data_writer_open(mlp_weights_cfg);
            if (file_weights_cfg == NULL) {
                exit(ERR_FILE);
            }

            save_weights_to_file(file_weights_cfg, &pages);
        } else {
            for (int k = 0; k < pages.len; ++k) {
                if (!data_reader_next_matrix(file_weights_cfg, &pages.ptr[k].w)) {
                    network.Destroy(&network);
                    exit(ERR_DATA);
                }
            }
        }

        // load dataset from file
        file_dataset_set = data_reader_open(mlp_dataset_set);
        if (file_dataset_set == NULL) {
            network.Destroy(&network);
            exit(ERR_FILE);
        }

        // save outputs to file
        file_outputs_out = data_writer_open(mlp_outputs_out);
        if (file_outputs_out == NULL) {
            network.Destroy(&network);
            exit(ERR_FILE);
        }

        // execution mode
        switch (network_mode) {
            case TRAINING:
                training_mode(&network, &pages);
                break;
            case INFERENCE:
                inference_mode(&network, &pages);
                break;
            case VALIDATION:
                validation_mode(&network, &pages);
                break;
            default:
                exit(ERR_ARGS);
        }

        network.Destroy(&network);
    }

    cleanup_resources();

    puts("... Done!");
    return ERR_NONE;
}

// -----------------------------------------------------------------------------
// End of File
