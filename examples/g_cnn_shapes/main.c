/**
 * @file main.c
 *
 * @brief CNN shapes classification example.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include <stdio.h>  // FILE, NULL, fprintf, printf, puts
#include <stdlib.h> // atexit, exit, strtol
#include <string.h> // strcmp

#include "data_reader.h"
#include "data_writer.h"
#include "g_cnn.h"

// -----------------------------------------------------------------------------
// CNN Layout
// -----------------------------------------------------------------------------

#include "cnn_layout.h"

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
// File Handles & Options
// -----------------------------------------------------------------------------

char *cnn_weights_cfg = "cnn_weights.cfg";
char *cnn_dataset_set = "cnn_dataset.set1";
char *cnn_outputs_set = "cnn_outputs.set1";
char *cnn_weights_out = "cnn_weights.out";
char *cnn_outputs_out = "cnn_outputs.out";

int training_epochs = 1;

FILE *file_weights_cfg = NULL;
FILE *file_dataset_set = NULL;
FILE *file_outputs_set = NULL;
FILE *file_weights_out = NULL;
FILE *file_outputs_out = NULL;

static const char *class_names[CNN_OUTPUT_LEN] = {"square", "circle", "cross"};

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

static int vector_argmax(const f_vector_t *vector) {
    int best = 0;

    if ((vector != NULL) && (vector->ptr != NULL) && (vector->len > 0)) {
        for (int i = 1; i < vector->len; ++i) {
            if (vector->ptr[i] > vector->ptr[best]) {
                best = i;
            }
        }
    }

    return best;
}

// -----------------------------------------------------------------------------
// Weight File I/O
// -----------------------------------------------------------------------------

static void save_weights_to_file(FILE *file, cnn_layout_t *layout) {
    if ((file == NULL) || (layout == NULL)) {
        exit(ERR_NULL);
    }

    char remark[64] = {0};

    for (int k = 0; k < layout->conv_len; ++k) {
        const g_conv_t *conv  = &layout->conv[k];
        f_matrix_t      w_mat = {conv->w.ptr, conv->out_c, conv->in_c * conv->kh * conv->kw};
        f_matrix_t      b_mat = {conv->b.ptr, conv->out_c, 1};

        snprintf(remark, sizeof(remark), "Conv %d weights", k);
        data_writer_next_remark(file, remark);
        data_writer_next_matrix(file, &w_mat);

        snprintf(remark, sizeof(remark), "Conv %d bias", k);
        data_writer_next_remark(file, remark);
        data_writer_next_matrix(file, &b_mat);
    }

    for (int k = 0; k < layout->pages.len; ++k) {
        snprintf(remark, sizeof(remark), "Layer %d weights", k);
        data_writer_next_remark(file, remark);
        data_writer_next_matrix(file, &layout->pages.ptr[k].w);
    }
}

static bool load_weights_from_file(FILE *file, cnn_layout_t *layout) {
    if ((file == NULL) || (layout == NULL)) {
        return false;
    }

    for (int k = 0; k < layout->conv_len; ++k) {
        g_conv_t  *conv  = &layout->conv[k];
        f_matrix_t w_mat = {conv->w.ptr, conv->out_c, conv->in_c * conv->kh * conv->kw};
        f_matrix_t b_mat = {conv->b.ptr, conv->out_c, 1};

        if (!data_reader_next_matrix(file, &w_mat)) {
            return false;
        }
        if (!data_reader_next_matrix(file, &b_mat)) {
            return false;
        }
    }

    for (int k = 0; k < layout->pages.len; ++k) {
        if (!data_reader_next_matrix(file, &layout->pages.ptr[k].w)) {
            return false;
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// Network Mode: TRAINING
// -----------------------------------------------------------------------------

static void training_mode(cnn_layout_t *layout) {
    f_vector_t actual_outputs = layout->target;

    // load outputs from file
    file_outputs_set = data_reader_open(cnn_outputs_set);
    if (file_outputs_set == NULL) {
        cnn_layout_destroy(layout);
        exit(ERR_FILE);
    }

    // save weights to file
    file_weights_out = data_writer_open(cnn_weights_out);
    if (file_weights_out == NULL) {
        cnn_layout_destroy(layout);
        exit(ERR_FILE);
    }

    const int L = layout->pages.len - 1;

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
            layout->cnn.Step_Forward(&layout->cnn);

            // load actual outputs from file
            if (data_reader_next_vector(file_outputs_set, &actual_outputs)) {
                total_targets++;
                layout->cnn.Step_Errors(&layout->cnn, &actual_outputs);

                layout->cnn.Step_Adjust(&layout->cnn);

                layout->cnn.Step_Backward(&layout->cnn);
            }

            // save outputs to file
            if (!data_writer_next_vector(file_outputs_out, &layout->pages.ptr[L].y)) {
                cnn_layout_destroy(layout);
                exit(ERR_DATA);
            }
        }
    }

    if (total_inputs != total_targets) {
        printf("[WARN] Input/target row count mismatch: %d inputs, %d targets\n", total_inputs, total_targets);
    }

    save_weights_to_file(file_weights_out, layout);
}

// -----------------------------------------------------------------------------
// Network Mode: INFERENCE
// -----------------------------------------------------------------------------

static void inference_mode(cnn_layout_t *layout) {
    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &layout->input)) {
        layout->cnn.Step_Forward(&layout->cnn);

        // save outputs to file
        const int L = layout->pages.len - 1;
        if (!data_writer_next_vector(file_outputs_out, &layout->pages.ptr[L].y)) {
            cnn_layout_destroy(layout);
            exit(ERR_DATA);
        }
    }
}

// -----------------------------------------------------------------------------
// Network Mode: VALIDATION
// -----------------------------------------------------------------------------

static void validation_mode(cnn_layout_t *layout) {
    f_vector_t actual_outputs = layout->target;

    // load outputs from file
    file_outputs_set = data_reader_open(cnn_outputs_set);
    if (file_outputs_set == NULL) {
        cnn_layout_destroy(layout);
        exit(ERR_FILE);
    }

    const int L = layout->pages.len - 1;
    const int P = layout->pages.ptr[L].y.len;

    if (P != CNN_OUTPUT_LEN) {
        printf("[ERROR] Unexpected network output width: %d\n", P);
        cnn_layout_destroy(layout);
        exit(ERR_DATA);
    }

    int   total_samples                = 0;
    int   total_errors                 = 0;
    int   total_inputs                 = 0;
    int   class_total[CNN_OUTPUT_LEN]  = {0};
    int   class_errors[CNN_OUTPUT_LEN] = {0};
    float prediction[CNN_OUTPUT_LEN]   = {0.0f};

    // load dataset from file
    while (data_reader_next_vector(file_dataset_set, &layout->input)) {
        total_inputs++;
        layout->cnn.Step_Forward(&layout->cnn);

        const int predicted_class = vector_argmax(&layout->pages.ptr[L].y);

        for (int i = 0; i < P; ++i) {
            prediction[i] = (i == predicted_class) ? 1.0f : 0.0f;
        }

        if (data_reader_next_vector(file_outputs_set, &actual_outputs)) {
            total_samples++;

            const int target_class = vector_argmax(&actual_outputs);

            if ((target_class >= 0) && (target_class < CNN_OUTPUT_LEN)) {
                class_total[target_class]++;
            }

            if (predicted_class != target_class) {
                total_errors++;

                if ((target_class >= 0) && (target_class < CNN_OUTPUT_LEN)) {
                    class_errors[target_class]++;
                }
            }
        }

        // save predicted one-hot outputs to file
        f_vector_t prediction_vector;
        prediction_vector.ptr = prediction;
        prediction_vector.len = P;

        if (!data_writer_next_vector(file_outputs_out, &prediction_vector)) {
            cnn_layout_destroy(layout);
            exit(ERR_DATA);
        }
    }

    if (total_inputs != total_samples) {
        printf("[WARN] Input/target row count mismatch: %d inputs, %d targets\n", total_inputs, total_samples);
    }

    if (total_samples == 0) {
        printf("[WARN] No samples validated\n");
    }

    printf("[INFO] Total samples processed: %d\n", total_samples);
    printf("[INFO] Total errors recognised: %d\n", total_errors);

    for (int i = 0; i < CNN_OUTPUT_LEN; ++i) {
        const float class_acc = (class_total[i] > 0) ? (float)(class_total[i] - class_errors[i]) / (float)class_total[i] : 0.0f;
        printf("[INFO] Class '%s' accuracy: %.1f%% (%d/%d)\n",
               class_names[i],
               100.0f * class_acc,
               class_total[i] - class_errors[i],
               class_total[i]);
    }

    const float accuracy = (total_samples > 0) ? (float)(total_samples - total_errors) / (float)total_samples : 0.0f;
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
            fprintf(stderr, "  -w, --weights-cfg <file>  The weights cfg file (default: %s)\n", cnn_weights_cfg);
            fprintf(stderr, "  -d, --dataset-set <file>  The dataset set file (default: %s)\n", cnn_dataset_set);
            fprintf(stderr, "  -s, --outputs-set <file>  The outputs set file (default: %s)\n", cnn_outputs_set);
            fprintf(stderr, "  -x, --weights-out <file>  The weights out file (default: %s)\n", cnn_weights_out);
            fprintf(stderr, "  -o, --outputs-out <file>  The outputs out file (default: %s)\n", cnn_outputs_out);
            fprintf(stderr, "  -e, --epochs <n>          Training epochs (default: %d)\n", training_epochs);
            // clang-format on
            exit(ERR_NONE);
        }

        else if ((strcmp(arg, "--weights-cfg") == 0) || (strcmp(arg, "-w") == 0)) {
            if (i + 1 < argc) {
                cnn_weights_cfg = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --weights-cfg\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--dataset-set") == 0) || (strcmp(arg, "-d") == 0)) {
            if (i + 1 < argc) {
                cnn_dataset_set = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --dataset-set\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--outputs-set") == 0) || (strcmp(arg, "-s") == 0)) {
            if (i + 1 < argc) {
                cnn_outputs_set = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --outputs-set\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--weights-out") == 0) || (strcmp(arg, "-x") == 0)) {
            if (i + 1 < argc) {
                cnn_weights_out = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --weights-out\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--outputs-out") == 0) || (strcmp(arg, "-o") == 0)) {
            if (i + 1 < argc) {
                cnn_outputs_out = argv[++i];
            } else {
                fprintf(stderr, "Error: Missing argument for --outputs-out\n");
                exit(ERR_ARGS);
            }
        }

        else if ((strcmp(arg, "--epochs") == 0) || (strcmp(arg, "-e") == 0)) {
            if (i + 1 < argc) {
                char *end    = NULL;
                long  epochs = strtol(argv[++i], &end, 10);

                if ((end == argv[i]) || (*end != '\0') || (epochs <= 0) || (epochs > 1000)) {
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
            printf(" ―→█   Weights file: %s\n", cnn_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", cnn_dataset_set);
            printf(" ―→█   Outputs file: %s\n", cnn_outputs_set);
            printf(" ―→█   Epochs:       %d\n", training_epochs);
            printf("   █―→ Weights file: %s\n", cnn_weights_out);
            printf("   █―→ Outputs file: %s\n", cnn_outputs_out);
            break;
        case INFERENCE:
            printf("Network mode: inference\n");
            printf(" ―→█   Weights file: %s\n", cnn_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", cnn_dataset_set);
            printf("   █―→ Outputs file: %s\n", cnn_outputs_out);
            break;
        case VALIDATION:
            printf("Network mode: validation\n");
            printf(" ―→█   Weights file: %s\n", cnn_weights_cfg);
            printf(" ―→█   Dataset file: %s\n", cnn_dataset_set);
            printf(" ―→█   Outputs file: %s\n", cnn_outputs_set);
            printf("   █―→ Outputs file: %s\n", cnn_outputs_out);
            break;
        default:
            exit(ERR_ARGS);
    }

    // register cleanup handler
    atexit(cleanup_resources);

    // network layout & structure
    cnn_layout_t layout;

    if (!cnn_layout_init(&layout)) {
        fprintf(stderr, "Error: Unable to initialize the CNN layout\n");
        return ERR_DATA;
    }

    // load weights from file
    file_weights_cfg = data_reader_open(cnn_weights_cfg);
    if (file_weights_cfg == NULL) {
        printf("[ALERT] Creating random weights file '%s'...\n", cnn_weights_cfg);
        layout.cnn.Init_Weights(&layout.cnn, 0.0f);

        // save random weights to file
        file_weights_cfg = data_writer_open(cnn_weights_cfg);
        if (file_weights_cfg == NULL) {
            cnn_layout_destroy(&layout);
            exit(ERR_FILE);
        }

        save_weights_to_file(file_weights_cfg, &layout);
    } else {
        if (!load_weights_from_file(file_weights_cfg, &layout)) {
            cnn_layout_destroy(&layout);
            exit(ERR_DATA);
        }
    }

    // load dataset from file
    file_dataset_set = data_reader_open(cnn_dataset_set);
    if (file_dataset_set == NULL) {
        cnn_layout_destroy(&layout);
        exit(ERR_FILE);
    }

    // save outputs to file
    file_outputs_out = data_writer_open(cnn_outputs_out);
    if (file_outputs_out == NULL) {
        cnn_layout_destroy(&layout);
        exit(ERR_FILE);
    }

    // execution mode
    switch (network_mode) {
        case TRAINING:
            training_mode(&layout);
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

    cnn_layout_destroy(&layout);

    cleanup_resources();

    puts("... Done!");
    return ERR_NONE;
}

// -----------------------------------------------------------------------------
// End of File
