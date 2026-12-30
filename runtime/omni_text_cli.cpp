#include "common.h"
#include "ggml.h"
#include "omni.h"
#include "omni-version.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

namespace fs = std::filesystem;

struct Arguments {
    std::string model;
    std::string audio_model;
    std::string audio;
    std::string output;
    std::string output_dir;
    std::string ref_audio;
    int context_size = 4096;
    int gpu_layers = 0;
};

static void usage(const char *program) {
    std::cerr
        << "Senses Hearing MiniCPM-o 5.5 local audio inference wrapper\n"
        << "Usage: " << program
        << " --model PATH --audio-model PATH --audio PATH --output PATH --output-dir PATH"
        << " [--ref-audio PATH] [--ctx-size N] [--gpu-layers N]\n"
        << "Uses the pinned llama.cpp-omni O5 C++ API; no network or model download.\n";
}

static bool parse_args(int argc, char **argv, Arguments &args) {
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            usage(argv[0]);
            return false;
        }
        if (i + 1 >= argc) {
            std::cerr << "missing value for " << key << "\n";
            return false;
        }
        const std::string value = argv[++i];
        if (key == "--model") args.model = value;
        else if (key == "--audio-model") args.audio_model = value;
        else if (key == "--audio") args.audio = value;
        else if (key == "--output") args.output = value;
        else if (key == "--output-dir") args.output_dir = value;
        else if (key == "--ref-audio") args.ref_audio = value;
        else if (key == "--ctx-size") args.context_size = std::stoi(value);
        else if (key == "--gpu-layers") args.gpu_layers = std::stoi(value);
        else {
            std::cerr << "unknown argument: " << key << "\n";
            return false;
        }
    }
    return !args.model.empty() && !args.audio_model.empty() && !args.audio.empty()
        && !args.output.empty() && !args.output_dir.empty()
        && args.context_size > 0 && args.gpu_layers >= 0;
}

static void stop_and_join(omni_context *ctx) {
    if (!ctx) return;
    omni_stop_threads(ctx);
    if (ctx->llm_thread.joinable()) ctx->llm_thread.join();
    if (ctx->use_tts && ctx->tts_thread.joinable()) ctx->tts_thread.join();
    if (ctx->use_tts && ctx->t2w_thread.joinable()) ctx->t2w_thread.join();
}

int main(int argc, char **argv) {
    Arguments args;
    if (!parse_args(argc, argv, args)) {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) return 0;
        usage(argv[0]);
        return 2;
    }

    std::error_code ec;
    for (const auto *path : {&args.model, &args.audio_model, &args.audio}) {
        if (!fs::is_regular_file(*path, ec) || ec) {
            std::cerr << "required input is not a regular file: " << *path << "\n";
            return 3;
        }
        ec.clear();
    }
    fs::create_directories(args.output_dir, ec);
    if (ec) {
        std::cerr << "cannot create isolated runtime output directory: " << ec.message() << "\n";
        return 3;
    }
    fs::create_directories(fs::path(args.output).parent_path(), ec);
    if (ec) {
        std::cerr << "cannot create result directory: " << ec.message() << "\n";
        return 3;
    }

    ggml_time_init();
    common_init();

    common_params params;
    params.model.path = args.model;
    params.apm_model = args.audio_model;
    params.n_ctx = args.context_size;
    params.n_gpu_layers = args.gpu_layers;

    // Audio-only O5 simplex inference. TTS and vision are deliberately disabled;
    // the wrapper reads generated text from the public omni_context text queue.
    omni_context *ctx = omni_init(
        &params,
        /*media_type=*/1,
        /*use_tts=*/false,
        /*tts_bin_dir=*/"",
        /*tts_gpu_layers=*/-1,
        /*token2wav_device=*/"cpu",
        /*duplex_mode=*/false,
        /*existing_model=*/nullptr,
        /*existing_ctx=*/nullptr,
        args.output_dir,
        omni::OmniVersion::O5,
        /*fc_mode=*/false
    );
    if (!ctx) {
        std::cerr << "omni_init failed for pinned MiniCPM-o 5.5 pipeline\n";
        return 4;
    }
    if (!args.ref_audio.empty()) ctx->ref_audio_path = args.ref_audio;

    ctx->async = true;
    ctx->system_prompt_initialized = false;
    const bool original_async = ctx->async;
    ctx->async = false;

    // The upstream single-audio test driver documents index 0 as system-prompt
    // initialization; the first user audio must be submitted at index 1.
    const bool initialized = stream_prefill(ctx, "", "", 0, 2, "");
    const bool audio_prefilled = initialized
        && stream_prefill(ctx, args.audio, "", 1, 2, "");

    ctx->async = original_async;
    if (!audio_prefilled) {
        stop_and_join(ctx);
        omni_free(ctx);
        std::cerr << "audio prefill failed\n";
        return 5;
    }

    const bool decoded = stream_decode(ctx, args.output_dir, -1);
    stop_and_join(ctx);

    std::string text;
    {
        std::lock_guard<std::mutex> lock(ctx->text_mtx);
        while (!ctx->text_queue.empty()) {
            std::string part = std::move(ctx->text_queue.front());
            ctx->text_queue.pop_front();
            if (part == "__IS_LISTEN__" || part == "__END_OF_TURN__") continue;
            text += part;
        }
    }
    omni_free(ctx);

    if (!decoded || text.empty()) {
        std::cerr << "runtime completed without a non-empty generated text response\n";
        return 6;
    }

    std::ofstream result(args.output, std::ios::binary | std::ios::trunc);
    if (!result) {
        std::cerr << "cannot write inference output\n";
        return 7;
    }
    result.write(text.data(), static_cast<std::streamsize>(text.size()));
    result.close();
    if (!result) {
        std::cerr << "failed while writing inference output\n";
        return 7;
    }

    std::cout << "runtime_revision_pipeline=MiniCPM-o-5_5\n";
    std::cout << "output_bytes=" << text.size() << "\n";
    std::cout << "inference_completed=true\n";
    return 0;
}
